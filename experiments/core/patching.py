"""Model plumbing for the v2 runner (the experimental specification, sections 2, 3, 6): loading, the decoder's parts, the hooks
that record and overwrite hidden states, the float32 head with pre-cap and post-cap log-probabilities, and greedy
generation at batch size 1. Device-agnostic: CUDA bf16 on GPU, MPS or CPU on the Mac.

Patching. A forward hook on every decoder layer (and one on the input embedding) acts only while a run is armed:
  record  copies the layer's output at the named position ranges;
  patch   overwrites the layer's output at a range with stored states, every layer, so every later position attends to
          (attention layers) or integrates (Gated DeltaNet's recurrent state and causal convolution) the patched states.
The patch is applied in one full forward pass of the whole sequence (use_cache=False). The hooks fire only on a pass whose
length equals the armed length, so a patched prefill inside generate() is patched and its one-token decode steps are not.
Every armed pass asserts that each decoder layer's hook fired exactly once (a model that skipped or re-entered a layer, or
kept its layers elsewhere, fails loudly instead of running unpatched).

Head. The final normed hidden state comes from the model's own forward pass (model dtype) and is projected with a float32
copy of the output matrix at the rows needed (as code/exp_t3_cuda/hooks.py does). A model with a final logit softcap
(Gemma 2-4: cap * tanh(z / cap), cap 30) is read from the pre-cap logits z (primary) and the post-cap values are computed
beside them from the same z. load() checks this head against the model's own logits on one prompt and records the gap.
"""
import importlib.util
import json
import os
from pathlib import Path

import torch
from torch import nn


class _Armed:
    """The state the hooks read. mode None: the hooks return at once and change nothing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.mode, self.T = None, None
        self.rec = {}          # name -> (s, e): record every layer's output over [s, e)
        self.rec_embed = {}    # name -> (s, e): record the embedding output over [s, e)
        self.patch = []        # [(s, e, {layer: tensor})]
        self.patch_embed = []  # [(s, e, tensor)]
        self.add = []          # [(s, e, {layer: tensor})]: added to the layer's output over [s, e) (the planted push)
        self.embed_off = False # the negative test of the image path: the embedding site's patch is not applied
        self.store = {}        # name -> {layer index or "embed": tensor}
        self.fired = None


ARMED = _Armed()


def _seq_slice(h, s, e):
    return h[..., s:e, :]


def _layer_hook(i):
    def hook(mod, args, output):
        a = ARMED
        if a.mode is None:
            return None
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[-2] != a.T:          # a cached decode step (generation after a patched prefill)
            return None
        a.fired[i] += 1
        for name, (s, e) in a.rec.items():
            a.store.setdefault(name, {})[i] = _seq_slice(h, s, e).detach().clone()
        if not a.patch and not a.add:
            return None
        h = h.clone()
        for s, e, st in a.patch:
            if i in st:
                h[..., s:e, :] = st[i].to(h.dtype)
        for s, e, st in a.add:
            if i in st:
                h[..., s:e, :] = h[..., s:e, :] + st[i].to(h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
    return hook


EMBED_SITE = {"site": "embed"}   # "embed": the token-embedding output; "lm_in": the language model's inputs_embeds


def _embed_hook(mod, args, output):
    a = ARMED
    if a.mode is None or EMBED_SITE["site"] != "embed" or output.shape[-2] != a.T:
        return None
    a.fired["embed"] = a.fired.get("embed", 0) + 1
    for name, (s, e) in a.rec_embed.items():
        a.store.setdefault(name, {})["embed"] = _seq_slice(output, s, e).detach().clone()
    if not a.patch_embed or a.embed_off:
        return None
    h = output.clone()
    for s, e, t in a.patch_embed:
        h[..., s:e, :] = t.to(h.dtype)
    return h


def _lm_in_hook(mod, args, kwargs):
    """The image path's embedding site: a forward pre-hook on the language model, which multimodal wrappers call with
    inputs_embeds after merging the image features into the token embeddings. Recording and patching here reach the image
    block's input states (the token-embedding output there is overwritten by the merge)."""
    a = ARMED
    emb = kwargs.get("inputs_embeds")
    if a.mode is None or EMBED_SITE["site"] != "lm_in" or emb is None or emb.shape[-2] != a.T:
        return None
    a.fired["embed"] = a.fired.get("embed", 0) + 1
    for name, (s, e) in a.rec_embed.items():
        a.store.setdefault(name, {})["embed"] = emb[..., s:e, :].detach().clone()
    if not a.patch_embed or a.embed_off:
        return None
    emb = emb.clone()
    for s, e, t in a.patch_embed:
        emb[..., s:e, :] = t.to(emb.dtype)
    kwargs = dict(kwargs, inputs_embeds=emb)
    return args, kwargs


def setup_numerics(device):
    """OPERATIONS.md's CUDA numerics: deterministic algorithms, no TF32, no reduced-precision reductions."""
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.use_deterministic_algorithms(True, warn_only=True)


MISTRAL_TYPES = {"mistral", "mistral3", "ministral", "ministral3", "mixtral", "pixtral"}


def _model_types(cfg):
    out = {getattr(cfg, "model_type", None)}
    try:
        out.add(getattr(cfg.get_text_config(), "model_type", None))
    except Exception:
        pass
    return {t for t in out if t}


def revision_of(path):
    """The pinned revision: a REVISION file in the model folder, else the snapshot hash of a Hugging Face cache path."""
    p = Path(os.path.expanduser(path))
    if (p / "REVISION").exists():
        return (p / "REVISION").read_text().strip().splitlines()[0]
    if p.parent.name == "snapshots":
        return p.name
    return None


def model_key_of(path):
    """Repository id for a Hugging Face cache path (models--Org--Name/snapshots/rev), else SOURCE file, else the folder."""
    p = Path(os.path.expanduser(path))
    if p.parent.name == "snapshots" and p.parent.parent.name.startswith("models--"):
        return p.parent.parent.name[len("models--"):].replace("--", "/")
    if (p / "SOURCE").exists():
        return (p / "SOURCE").read_text().strip().splitlines()[0]
    return p.name


def kernel_report():
    """Which optional fast kernels transformers would pick up (they change numerics; recorded in the meta line)."""
    return {k: importlib.util.find_spec(k) is not None for k in ("fla", "causal_conv1d", "kernels", "flash_attn")}


def attn_for(cfg, attn, towers_eager=False, path=None):
    """The attention request: the plain string, or a per-sub-config dict with the text decoder on `attn` and every other
    tower (vision, audio) on eager."""
    if not towers_eager:
        return attn
    if cfg is None:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(path)
    out = {"": attn}
    for k in getattr(cfg, "sub_configs", {}) or {}:
        out[k] = attn if k == "text_config" else "eager"
    return out


class Model:
    def __init__(self, path, device="cpu", dtype="fp32", attn="sdpa", fix_mistral_regex="auto", multimodal=False):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        setup_numerics(device)
        path = os.path.expanduser(path)
        self.path, self.device = path, torch.device(device)
        self.dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dtype]
        cfg = AutoConfig.from_pretrained(path)
        types = _model_types(cfg)
        self.fix_mistral_regex = fix_mistral_regex == "on" or (fix_mistral_regex == "auto" and bool(types & MISTRAL_TYPES))
        tk = {"fix_mistral_regex": True} if self.fix_mistral_regex else {}
        self.tok = AutoTokenizer.from_pretrained(path, **tk)
        self.attn_requested = attn_for(cfg, attn)
        self.multimodal, self.proc = multimodal, None
        if multimodal:                         # the full checkpoint with its processor (the image path, vis.py)
            from transformers import AutoModelForImageTextToText, AutoProcessor
            pk = {"fix_mistral_regex": True} if self.fix_mistral_regex else {}
            try:
                self.proc = AutoProcessor.from_pretrained(path, **pk)
            except TypeError:
                self.proc = AutoProcessor.from_pretrained(path)
            m = self._load(AutoModelForImageTextToText, path, attn)
        else:
            try:
                m = self._load(AutoModelForCausalLM, path, attn)
            except ValueError as err:          # a vision-language checkpoint with no causal-LM mapping (e.g. mistral3)
                if "Unrecognized configuration class" not in str(err):
                    raise
                from transformers import AutoModelForImageTextToText
                m = self._load(AutoModelForImageTextToText, path, attn)
        self.model = m.to(self.device).eval()
        self.model_types = sorted(types)
        self.attn = getattr(self.model.config, "_attn_implementation", attn)
        self._find_parts()
        self._install()
        self.eos = self._eos_ids()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else sorted(self.eos)[0]
        # Pure greedy: the checkpoint's own generation config (sampling, repetition penalty: Qwen2.5 ships 1.1) would be
        # merged into any config passed to generate() wherever the passed value equals the library default. It is
        # replaced by one that carries only the special tokens; the original is kept for the meta line.
        from transformers import GenerationConfig
        self.orig_generation_config = self.model.generation_config.to_diff_dict()
        self.model.generation_config = GenerationConfig(eos_token_id=sorted(self.eos), pad_token_id=self.pad_id,
                                                        bos_token_id=getattr(self.tok, "bos_token_id", None))
        self.head_check = self._check_head()

    def _load(self, cls, path, attn):
        """With the requested attention everywhere; if a non-text tower (Gemma 4's audio tower) refuses it, the text
        decoder keeps it and the unused towers take eager attention (they never run on text-only prompts)."""
        try:
            return cls.from_pretrained(path, dtype=self.dtype, attn_implementation=attn)
        except ValueError as err:
            if "attention implementation" not in str(err) and "attn_implementation" not in str(err):
                raise
            self.attn_requested = attn_for(None, attn, towers_eager=True, path=path)
            return cls.from_pretrained(path, dtype=self.dtype, attn_implementation=self.attn_requested)

    # ---- the decoder's parts -------------------------------------------------------------------------------------
    def _find_parts(self):
        m = self.model
        self.base = getattr(m, m.base_model_prefix, None) or m.model
        cands = [getattr(self.base, "language_model", None), self.base, getattr(m, "language_model", None)]
        dec = next((c for c in cands if c is not None and isinstance(getattr(c, "layers", None), nn.ModuleList)), None)
        if dec is None:
            raise RuntimeError("no decoder layer list found")
        tcfg = m.config.get_text_config()
        n = getattr(tcfg, "num_hidden_layers", None) or len(dec.layers)
        self.decoder, self.layers = dec, list(dec.layers)[:n]
        self.n_layers = len(self.layers)
        self.layer_types = list(getattr(tcfg, "layer_types", None) or [])[:n]
        self.embed = m.get_input_embeddings()
        head = m.get_output_embeddings()
        self.W32 = head.weight.detach().float()          # no copy when the model is already float32
        self.b32 = head.bias.detach().float() if getattr(head, "bias", None) is not None else None
        self.cap = getattr(tcfg, "final_logit_softcapping", None)
        self.logits_kind = "precap" if self.cap else "native"

    def _install(self):
        for i, layer in enumerate(self.layers):
            if not getattr(layer, "_v2_hooked", False):
                layer.register_forward_hook(_layer_hook(i))
                layer._v2_hooked = True
        if not getattr(self.embed, "_v2_hooked", False):
            self.embed.register_forward_hook(_embed_hook)
            self.embed._v2_hooked = True
        if self.multimodal and not getattr(self.decoder, "_v2_lm_in_hooked", False):
            self.decoder.register_forward_pre_hook(_lm_in_hook, with_kwargs=True)
            self.decoder._v2_lm_in_hooked = True
        EMBED_SITE["site"] = "lm_in" if self.multimodal else "embed"

    def _eos_ids(self):
        s = set()
        for x in (self.tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            if isinstance(x, int):
                s.add(x)
            elif x:
                s |= {int(v) for v in x}
        try:
            g = json.load(open(os.path.join(self.path, "generation_config.json"))).get("eos_token_id")
            s |= set(g if isinstance(g, list) else [g])
        except (OSError, ValueError):
            pass
        return {x for x in s if x is not None}

    # ---- forward passes ------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def hidden(self, ids, rec=None, rec_embed=None, patch=None, patch_embed=None, add=None, img=None, embed_off=False):
        """Final normed hidden states [T, d] of one sequence, in one full forward pass; with the hooks armed as given.
        Returns (h, store) where store[name][layer] (and store[name]["embed"]) are the recorded slices. add: [(s, e,
        {layer: delta})], added to each listed layer's output over [s, e) (recorded slices are taken before it)."""
        a = ARMED
        a.reset()
        a.mode, a.T = "run", len(ids)
        a.rec, a.rec_embed = dict(rec or {}), dict(rec_embed or {})
        a.patch, a.patch_embed, a.add = list(patch or []), list(patch_embed or []), list(add or [])
        a.embed_off = embed_off
        a.fired = {i: 0 for i in range(self.n_layers)}
        try:
            h = self.base(**self.inputs(ids, img), use_cache=False).last_hidden_state[0]
            fired, store = dict(a.fired), a.store
        finally:
            a.reset()
        bad = [i for i in range(self.n_layers) if fired[i] != 1]
        assert not bad, f"decoder layer hooks fired {[fired[i] for i in bad[:5]]} times at layers {bad[:5]}"
        if rec_embed or patch_embed:
            assert fired.get("embed") == 1, "the embedding hook did not fire exactly once"
        return h, store

    @torch.inference_mode()
    def logprobs(self, h, rows):
        """{'pre': [n, V], 'post': [n, V] or absent}: float32 log-softmax at the given rows of the final hidden state."""
        z = h[torch.tensor(rows, device=h.device)].float() @ self.W32.T
        if self.b32 is not None:
            z = z + self.b32
        out = {"pre": torch.log_softmax(z, dim=-1)}
        if self.cap:
            out["post"] = torch.log_softmax(self.cap * torch.tanh(z / self.cap), dim=-1)
        return out

    @torch.inference_mode()
    def _check_head(self):
        """Max |own logits - this head's logits| on one prompt (post-cap where capped): records that the unembedding of
        the final normed state is the model's head (a model with an extra logit scale would show here)."""
        ids = self.tok.encode("The capital of France is", add_special_tokens=True)
        x = torch.tensor([ids], device=self.device)
        own = self.model(input_ids=x, use_cache=False).logits[0].float()
        h, _ = self.hidden(ids)
        z = h.float() @ self.W32.T
        if self.b32 is not None:
            z = z + self.b32
        if self.cap:
            z = self.cap * torch.tanh(z / self.cap)
        d = float((own - z).abs().max())
        same_argmax = bool((own.argmax(-1) == z.argmax(-1)).all())
        return {"max_abs_logit_gap": d, "argmax_agree": same_argmax, "own_logits_dtype": str(own.dtype)}

    @torch.inference_mode()
    def inputs(self, ids, img=None):
        """The forward pass's inputs: the ids, and for an image (vis.Img) its tensors (pixel values and geometry) and, where
        the processor makes them, mm_token_type_ids for these ids (Qwen3.5's M-RoPE, Gemma 4's image-block attention)."""
        kw = {"input_ids": torch.tensor([list(ids)], device=self.device)}
        if img is not None:
            kw.update(img.kw)
            if img.mm_types:
                kw["mm_token_type_ids"] = torch.tensor(self.proc.create_mm_token_type_ids([list(ids)]), device=self.device)
        return kw

    def generate(self, ids, max_new, patch=None, patch_embed=None, img=None):
        """Greedy, batch size 1, Hugging Face generate with its cache. With a patch, the prefill (the whole prompt) is
        patched and the decode steps run on the patched cache. Returns (new ids including the stop token if one was
        produced, truncated: bool)."""
        from transformers import GenerationConfig
        gc = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new, eos_token_id=sorted(self.eos),
                              pad_token_id=self.pad_id)
        a = ARMED
        a.reset()
        if patch or patch_embed:
            a.mode, a.T = "run", len(ids)
            a.patch, a.patch_embed = list(patch or []), list(patch_embed or [])
            a.fired = {i: 0 for i in range(self.n_layers)}
        try:
            kw = self.inputs(ids, img)
            out = self.model.generate(**kw, attention_mask=torch.ones_like(kw["input_ids"]), generation_config=gc)
            fired = dict(a.fired) if a.fired else None
        finally:
            a.reset()
        if fired is not None:
            assert all(fired[i] == 1 for i in range(self.n_layers)), "patched prefill did not reach every layer once"
        new = out[0, len(ids):].tolist()
        k = next((j for j, t in enumerate(new) if t in self.eos), None)
        if k is not None:
            return new[:k + 1], False
        return new, len(new) >= max_new

    def info(self):
        c = self.model.config
        return dict(path=self.path, model_types=self.model_types, class_name=type(self.model).__name__,
                    revision=revision_of(self.path), dtype=str(self.dtype).replace("torch.", ""), device=str(self.device),
                    attn_implementation=self.attn, attn_requested=self.attn_requested,
                    attn_text_decoder=getattr(self.decoder.config, "_attn_implementation", None), n_layers=self.n_layers,
                    layer_types=sorted(set(self.layer_types)) if self.layer_types else None,
                    final_logit_softcapping=self.cap, logits=self.logits_kind,
                    tokenizer=dict(cls=type(self.tok).__name__, fix_mistral_regex=self.fix_mistral_regex,
                                   eos=sorted(self.eos), pad=self.pad_id),
                    head_check=self.head_check, kernels=kernel_report(),
                    checkpoint_generation_config=self.orig_generation_config,
                    tie_word_embeddings=bool(getattr(c, "tie_word_embeddings", False)))
