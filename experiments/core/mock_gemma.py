"""Gemma 4 mocks for the v2 runner's Mac test (gemma-4-E2B-it and gemma-4-12B-it weights are not on this Mac).

Builds two tiny, randomly initialized checkpoints with the real transformers classes and the real Gemma 4 tokenizer:
  e2b      Gemma4ForConditionalGeneration from gemma-4-E2B-it's config (per-layer embeddings, KV sharing across layers,
           double-wide MLP, sliding and full attention, final logit softcap 30), shrunk;
  unified  Gemma4UnifiedForConditionalGeneration from gemma-4-12B-it's config (the P-core model's class: K = V
           attention, one global KV head, softcap 30), shrunk.
The tied embedding is scaled so logits exceed the cap and pre-cap and post-cap values differ. Then it checks the head:
  post: the runner's post-cap log-probs against log_softmax of the model's own (capped) logits;
  pre:  the runner's pre-cap log-probs against log_softmax of the model's lm_head applied to the final hidden state;
and that the two differ. The runner's identity and positive-control checks are run by smoke_test.py on the saved mocks.

Usage: python -I mock_gemma.py --out <dir> --e2b_config <E2B snapshot dir> --g12_dir <12B snapshot dir (config, tokenizer)>
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from patching import Model  # noqa: E402

TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")


def shrink_text(t, ple):
    t.update(hidden_size=64, intermediate_size=128, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
             global_head_dim=32, sliding_window=8, max_position_embeddings=4096)
    t["layer_types"] = ["sliding_attention", "sliding_attention", "full_attention"] * 2
    t["num_hidden_layers"] = 6
    if ple:
        t.update(hidden_size_per_layer_input=16, num_kv_shared_layers=2)
    else:
        t.update(num_kv_shared_layers=0)
        if t.get("num_global_key_value_heads"):
            t["num_global_key_value_heads"] = 1
    return t


def build(kind, cfg_path, tok_dir, out, scale):
    from transformers import AutoConfig, AutoModelForCausalLM
    c = json.load(open(cfg_path))
    shrink_text(c["text_config"], ple=(kind == "e2b"))
    if kind == "e2b":
        c["vision_config"].update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=2,
                                  num_hidden_layers=1, head_dim=16, global_head_dim=16)
        c["audio_config"].update(hidden_size=32, num_attention_heads=2, num_hidden_layers=1, output_proj_dims=64)
    else:
        for k in ("vision_config", "audio_config"):
            for f in ("mm_embed_dim", "output_proj_dims"):
                if f in c[k]:
                    c[k][f] = 64
        c["vision_config"]["mm_posemb_size"] = 16
        c["audio_config"].update(hidden_size=32, audio_embed_dim=32)
    d = out / f"gemma4-{kind}-mock"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(c, indent=1))
    for f in TOK_FILES:
        if (tok_dir / f).exists():
            shutil.copy(tok_dir / f, d / f)
    gc = Path(cfg_path).parent / "generation_config.json"
    if gc.exists():
        shutil.copy(gc, d / "generation_config.json")
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(d)
    attn = {"": "sdpa", **{k: ("sdpa" if k == "text_config" else "eager") for k in cfg.sub_configs}}
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation=attn)
    with torch.no_grad():
        m.get_input_embeddings().weight.mul_(scale)
    m.save_pretrained(d)
    (d / "REVISION").write_text(f"MOCK-{kind}-random-init-seed0-scale{scale}\n")
    return d


def check_head(d, device):
    M = Model(str(d), device=device, dtype="fp32")
    ids = M.tok.encode("Is Paris the capital of France? Answer with exactly one word: YES or NO.", add_special_tokens=True)
    x = torch.tensor([ids], device=M.device)
    with torch.no_grad():
        own = M.model(input_ids=x, use_cache=False).logits[0].float()
        h, _ = M.hidden(ids)
        raw = M.model.get_output_embeddings()(h).float()       # the lm_head before the cap
    rows = list(range(len(ids)))
    lp = M.logprobs(h, rows)
    post_gap = float((lp["post"] - torch.log_softmax(own, -1)).abs().max())
    pre_gap = float((lp["pre"] - torch.log_softmax(raw, -1)).abs().max())
    pre_vs_post = float((lp["pre"] - lp["post"]).abs().max())
    return {"class": type(M.model).__name__, "cap": M.cap, "logits_kind": M.logits_kind, "n_layers": M.n_layers,
            "max_abs_raw_logit": float(raw.abs().max()), "share_raw_logits_beyond_cap": float((raw.abs() > M.cap).float().mean()),
            "postcap_vs_model_logits_max_abs": post_gap, "precap_vs_lm_head_max_abs": pre_gap,
            "precap_vs_postcap_max_abs": pre_vs_post, "head_check": M.head_check,
            "argmax_pre_equals_post": bool((lp["pre"].argmax(-1) == lp["post"].argmax(-1)).all()),
            "pass": post_gap < 1e-4 and pre_gap < 1e-4 and pre_vs_post > 1e-2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--e2b_config", required=True)
    ap.add_argument("--g12_dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scale", type=float, default=200.0)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    rep = {}
    for kind, cfg in (("e2b", Path(a.e2b_config) / "config.json"), ("unified", Path(a.g12_dir) / "config.json")):
        d = build(kind, cfg, Path(a.g12_dir), out, a.scale)
        rep[kind] = {"dir": str(d), **check_head(d, a.device)}
    Path(a.report).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("class", "pass", "postcap_vs_model_logits_max_abs",
                                            "precap_vs_lm_head_max_abs", "precap_vs_postcap_max_abs",
                                            "share_raw_logits_beyond_cap")} for k, v in rep.items()}, indent=1))


if __name__ == "__main__":
    main()
