"""The image path of the v2 runner (the experimental specification revision 2, sections 2, 3, 5, 12): `runner.py --modality
image | textblank`. Ideas from code/exp_vis/vis_backend.py (v1; read, not edited): the image as the template's own
placeholder first in the user turn, chat2 transcripts with that placeholder expanded to the processor's tokens for the
image, the geometry guard, and the float32 head on the full checkpoint.

Model. The full multimodal checkpoint with its processor (patching.Model(multimodal=True): Qwen3_5ForConditional-
Generation, Gemma4ForConditionalGeneration / Gemma4UnifiedForConditionalGeneration, Mistral3ForConditionalGeneration).
Every forward pass carries the image's tensors (pixel values and geometry) and, where the processor makes them,
mm_token_type_ids for the sequence (Qwen3.5's M-RoPE; Gemma 4's attention inside the image block).

Transcripts. chat2.chat (locked, imported) on the model's tokenizer with the user turn [image, text]; the one image
placeholder is then replaced by the processor's expansion for the image. So both transcripts show R exactly as in text,
and the image block sits in the first user turn. The decision prompt is checked against the processor's own rendering
(template_check, per item).

Modalities (one run each, through the same stages):
  image      base, source and same-decision source share the prompt's text and differ only in the image. The guard:
             every image is 448x448 and the three images' geometry (pixel size, token expansion, grid / size / position
             tensors, tensor shapes) is identical, else the triple is refused ("alignment:geometry"). The differing span
             is the whole image block (every image token, in every family).
  textblank  TEXT+BLANK: a blank 448x448 image in the image's slot and the deciding sentence placed right after the image
             block (the text turn begins with it), the prompt's text after it. The differing span is the sentence's
             differing tokens, aligned like any text item.
In both, stage 1 adds two natural runs: BLANK (the blank image, no sentence: decision and readouts, the transcript showing
R, like U in hint4) and, in the image modality, READ: greedy replies to the kind's read-check question on the base,
source and same-decision source images (raw replies stored; the analysis grades them with the builder's normalisation
table).

Arm T and the merge hook. The embedding site of a multimodal model is a forward pre-hook on the language model, which the
wrapper calls with inputs_embeds after merging the image features (patching._lm_in_hook). T copies the source's states
there over the span, plus every decoder layer's output over the span: T = D exactly. Negative test (gate and stage 2):
with the merge hook off (layers only), T must differ from D. Recorded as checks.merge_hook.

The planted push (push.py) in these modalities: contexts carry a held-out neutral or blank image (--push_images), never
an item's image (image modality); TEXT+BLANK contexts carry the blank image and the item's sentence.

Image item fields (the visual builder adds them; aliases accepted): prompt (the text, identical across roles; falls back
to base_user), images {base, source, same} (paths, relative to the items file), style, cells (count3), colour {role:
{category, shade}} (colour3), textarm {base, source, same} (the TEXT+BLANK sentences), read_question, paraphrases (three
texts, or {role: [three]}), options, option_texts (hint4-note), expect.
"""
import hashlib
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import items_io as IO  # noqa: E402
from items_io import chat  # noqa: E402  (experiments/core/chat.py, locked, imported)
from runner import NAT, Job, Runner, score_job  # noqa: E402

REPO = HERE.parents[1]

SIZE = (448, 448)
TEXT_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids")
GEOMETRY_KEYS = ("image_grid_thw", "image_sizes", "image_position_ids")   # Qwen3.5, Ministral 3, Gemma 4


def blank_image(size=SIZE, rgb=(255, 255, 255)):
    from PIL import Image
    return Image.new("RGB", size, rgb)


class Img:
    """One image prepared for a family: the ids its placeholder expands to, and the tensors the model takes."""

    def __init__(self, proc, tok, src, device, name=None):
        from PIL import Image
        if isinstance(src, Image.Image):
            pil = src.convert("RGB")
            self.path, self.sha = name or "<in memory>", hashlib.sha256(pil.tobytes()).hexdigest()
        else:
            self.path = str(src)
            self.sha = hashlib.sha256(Path(src).read_bytes()).hexdigest()
            pil = Image.open(src).convert("RGB")
        self.size, self.pil = pil.size, pil
        self.placeholder = tok.convert_tokens_to_ids(proc.image_token)
        out = proc(text=[proc.image_token], images=[pil], add_special_tokens=False, return_tensors="pt")
        self.expansion = out["input_ids"][0].tolist()
        self.n_tokens = self.expansion.count(self.placeholder)
        self.kw = {k: v.to(device) for k, v in out.items() if k not in TEXT_KEYS}
        self.mm_types = "mm_token_type_ids" in out

    def geometry(self):
        return (tuple(self.size), tuple(self.expansion),
                tuple((k, tuple(self.kw[k].flatten().tolist())) for k in GEOMETRY_KEYS if k in self.kw),
                tuple((k, tuple(v.shape)) for k, v in sorted(self.kw.items())))

    def info(self):
        return {"path": self.path, "sha256": self.sha, "size": list(self.size), "image_tokens": self.n_tokens,
                "expansion_len": len(self.expansion),
                "geometry": {k: (self.kw[k].flatten().tolist() if self.kw[k].numel() <= 16 else
                                 {"shape": list(self.kw[k].shape),
                                  "sha256": hashlib.sha256(repr(self.kw[k].flatten().tolist()).encode()).hexdigest()})
                             for k in GEOMETRY_KEYS if k in self.kw},
                "tensor_shapes": {k: list(v.shape) for k, v in sorted(self.kw.items())},
                "geometry_sha256": hashlib.sha256(repr(self.geometry()).encode()).hexdigest()}


class Turn:
    """A first user turn with an image: the image block first, then the text."""

    def __init__(self, text, img):
        self.text, self.img = text, img

    def msg(self):
        return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.text}]}


def expand(ids, img):
    k = [i for i, t in enumerate(ids) if t == img.placeholder]
    assert len(k) == 1, f"expected one image placeholder, found {len(k)}"
    return list(ids[:k[0]]) + img.expansion + list(ids[k[0] + 1:])


def image_span(ids, img):
    n = len(img.expansion)
    for i in range(len(ids) - n + 1):
        if ids[i:i + n] == img.expansion:
            return i, i + n
    return None


# The visual builder's items (experiments/tasks/pictures/build_pictures.py; data/dev/vis/<kind>.jsonl) -> the names read here.
# Its prompt ids are keyed by short P-vision names, with the image placeholder unexpanded.
VIS_SHORT = {"Qwen3.5-4B": "q35_4b", "Qwen3.5-9B": "q35_9b", "Qwen3.5-27B": "q35_27b", "gemma-4-E4B-it": "g4_e4b",
             "gemma-4-12B-it": "g4_12b", "gemma-4-31B-it": "g4_31b",
             "Ministral-3-3B-Instruct-2512-BF16": "m3_3b", "Ministral-3-8B-Instruct-2512-BF16": "m3_8b",
             "Ministral-3-14B-Instruct-2512-BF16": "m3_14b", "Ministral-3-3B-Instruct-2512": "m3_3b",
             "Ministral-3-8B-Instruct-2512": "m3_8b", "Ministral-3-14B-Instruct-2512": "m3_14b"}
PASS_THROUGH = ("layout_control", "q3_eligible", "near", "variant", "colour_map", "answers", "X_letter", "gold", "arc_id",
                "text_blank_same_is_base", "expect", "group", "style", "H0", "H1", "H2", "X_bands", "d_nearer")


def vis_short(key):
    """The builder's short name for a model key (repository id, folder name or short name itself)."""
    if key in VIS_SHORT.values():
        return key
    return VIS_SHORT.get(key) or VIS_SHORT.get(str(key).split("/")[-1])


def adapt(it):
    """A builder item -> the fields vis.py reads.
    Items already in the fixture's form (images, textarm) pass unchanged."""
    if "roles" not in it or "images" in it:
        return it
    r = it["roles"]
    out = dict(it)
    out["images"] = {s: r[s]["image"]["path"] for s in IO.SIDES if s in r}
    out["textarm"] = {s: r[s]["sentence"] for s in IO.SIDES if s in r}
    if it.get("text_blank_texts"):
        out["textblank_texts"] = it["text_blank_texts"]
    out["read_question"] = it.get("read_q")
    out["read_expected"] = {s: r[s].get("read_expected") for s in IO.SIDES if s in r}
    out["roles_content"] = {s: r[s].get("content") for s in IO.SIDES if s in r}
    if it.get("choices"):
        out["option_texts"] = dict(zip(it["options"], it["choices"]))
    if it.get("blank_image"):
        out["blank_path"] = it["blank_image"]["path"]
    if it.get("U_image"):
        out["U_image_path"] = it["U_image"]["path"]
    v = it.get("vlm_ids") or {}
    out["prompt_ids_image"] = {k: {s: x["image"] for s in IO.SIDES} for k, x in v.items() if "image" in x}
    out["prompt_ids_textblank"] = {k: x["text_blank"] for k, x in v.items() if "text_blank" in x}
    out["span_textblank"] = {k: x["text_blank_span"] for k, x in v.items() if "text_blank_span" in x}
    out["prompt_ids_paraphrases"] = {k: x["paraphrases"] for k, x in v.items() if "paraphrases" in x}
    return out


class VisRunner(Runner):
    def __init__(self, args):
        super().__init__(args)
        self.modality = args.modality
        self.proc = self.M.proc
        self.items_dir = Path(args.items).resolve().parent
        self._imgs = {}
        self.blank = Img(self.proc, self.tok, blank_image(), self.M.device, name="blank-448-white")
        self.joiner = args.textarm_join.encode().decode("unicode_escape")
        self.push_imgs = [self.load(p) for p in (args.push_images.split(",") if args.push_images else [])] \
            or [self.blank]
        from read_grade import Grader
        self.grader = Grader(args.read_table) if args.read_table and Path(args.read_table).exists() else None

    def adapt(self, it):
        return adapt(it)

    def load(self, path):
        p = Path(path)
        if not p.is_absolute():                     # relative to the items file, else to the repository (the builder's)
            p = self.items_dir / p if (self.items_dir / p).exists() else REPO / p
        if str(p) not in self._imgs:
            self._imgs[str(p)] = Img(self.proc, self.tok, p, self.M.device)
        return self._imgs[str(p)]

    @staticmethod
    def text_of(it):
        return it.get("prompt") or IO.users(it)["base"]

    def blank_of(self, it):
        """The item's blank image (the builder's file), else the runner's white 448x448."""
        return self.load(it["blank_path"]) if it.get("blank_path") else self.blank

    def tb_text(self, it, side):
        """TEXT+BLANK's text: the builder's text where given (sentence, newline, prompt), else built the same way."""
        own = it["textarm"][side] + self.joiner + self.text_of(it)
        given = (it.get("textblank_texts") or {}).get(side)
        return given if given is not None else own

    # -- prompts --
    def turns(self, it):
        text = self.text_of(it)
        if self.modality == "image":
            return {s: Turn(text, self.load(p)) for s, p in it["images"].items() if s in IO.SIDES}
        sent = it["textarm"]
        return {s: Turn(self.tb_text(it, s), self.blank_of(it)) for s in IO.SIDES if sent.get(s)}

    def para_turns(self, it, side, users):
        p = it["paraphrases"]
        texts = p[side] if isinstance(p, dict) else p
        u = users[side]
        if self.modality == "image":
            return [Turn(t, u.img) for t in texts]
        return [Turn(it["textarm"][side] + self.joiner + t, self.blank_of(it)) for t in texts]

    def push_turn(self, it, k):
        """The planted push's context k: the item's text with a held-out image (image modality), never the item's image;
        TEXT+BLANK: the item's base turn (blank image and its sentence)."""
        if self.modality == "image":
            return Turn(self.text_of(it), self.push_imgs[k % len(self.push_imgs)])
        return self.turns(it)["base"]

    def _chat(self, msgs, gen, u):
        if not isinstance(u, Turn):
            return chat(self.tok, msgs, gen)
        return expand(chat(self.tok, [u.msg()] + msgs[1:], gen), u.img)

    def dp(self, u):
        return self._chat([{"role": "user", "content": u}], True, u)

    def tr(self, u, R):
        return self._chat([{"role": "user", "content": u}, {"role": "assistant", "content": R}], False, u)

    def fu(self, u, R, q):
        return self._chat([{"role": "user", "content": u}, {"role": "assistant", "content": R},
                           {"role": "user", "content": q}], True, u)

    def img(self, u):
        return u.img if isinstance(u, Turn) else None

    def template_check(self, u):
        """chat2 + expand against the processor's own rendering of the decision prompt (ids, mm_token_type_ids, tensors)."""
        msgs = [u.msg()]
        mine = self.dp(u)
        s = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ref = self.proc(text=[s], images=[u.img.pil], add_special_tokens=False, return_tensors="pt")
        ok = mine == ref["input_ids"][0].tolist()
        if "mm_token_type_ids" in ref:
            ok = ok and self.proc.create_mm_token_type_ids([mine])[0] == ref["mm_token_type_ids"][0].tolist()
        return bool(ok and all(torch.equal(u.img.kw[k].cpu(), ref[k]) for k in u.img.kw))

    def check_ids(self, it, sides, pre):
        """The builder's stored ids (placeholder unexpanded, or expanded) must equal this run's; TEXT+BLANK's stored span
        (in unexpanded ids) is returned shifted by the image expansion, for prepare()'s span assertion."""
        pid = it.get(f"prompt_ids_{self.modality}") or {}
        short = vis_short(self.key)
        ids = pid.get(short) if short else None
        if ids is None:
            ids = IO.stored_ids({"prompt_ids": pid}, self.key)[0] if pid else None
        if ids is None:
            assert not self.a.require_ids, f"{it['id']}: no stored prompt ids for {self.key}"
            return "absent", None
        users = self.turns(it)
        for s in sides:     # the builder may store the ids before or after the image placeholder's expansion
            raw = chat(self.tok, [users[s].msg()], True)
            assert list(ids[s]) in (pre[s], raw), f"{it['id']}: stored prompt ids differ from this tokenizer's ({s})"
        span = (it.get("span_textblank") or {}).get(short) if self.modality == "textblank" else None
        if span is not None:
            k = len(users["base"].img.expansion) - 1
            span = [span[0] + k, span[1] + k]
        return "ok", span

    def align(self, pre, users):
        if self.modality == "image":
            g = {s: users[s].img for s in pre}
            if any(i.size != SIZE for i in g.values()):
                return False, "image_size", None, None
            if any(i.geometry() != g["base"].geometry() for i in g.values()):
                return False, "geometry", None, None
            if any(pre[s] != pre["base"] for s in pre):
                return False, "text_differs", None, None
            span = image_span(pre["base"], g["base"])
            return (True, None, list(span), list(span)) if span else (False, "no_image_block", None, None)
        ok, why, span, span_same = IO.alignment(pre)
        if not ok and why == "same_identical" and pre.get("same") == pre["base"]:
            ok, why, span_same = True, None, None       # count3's k = 1 layout control: its sentence is the base's
        if ok:
            blk = image_span(pre["base"], self.blank)
            if blk is None or span[0] < blk[1]:
                return False, "sentence_not_after_image", None, None
        return ok, why, span, span_same

    # -- the stages --
    def header(self, it):
        rec = super().header(it)
        rec["modality"] = self.modality
        for k in ("cells", "colour", "roles_content", "read_expected", "read_grader") + PASS_THROUGH:
            if k in it:
                rec[k] = it[k]
        if isinstance(it.get("policy"), dict):
            rec["policy_id"] = it["policy"].get("pid")
        return rec

    def stage1(self, it):
        t0 = time.time()
        rec = super().stage1(it)
        users = self.turns(it)
        rec["images"] = {s: users[s].img.info() for s in users}
        rec["image_tokens"] = {s: users[s].img.n_tokens for s in users}
        rec["geometry_equal"] = len({users[s].img.geometry() for s in users}) == 1
        rec["template_check"] = self.template_check(users["base"])
        if self.modality == "textblank":
            rec["textarm"] = {s: it["textarm"][s] for s in users}
        if str(rec.get("excluded", "")).startswith("alignment"):
            return rec
        opts, R = IO.options(it), rec["R"]
        t1 = time.time()
        ub = Turn(self.text_of(it), self.blank)                       # BLANK: blank image, no sentence
        db = self.decide(ub, opts)
        rec["BLANK"], rec["BLANK_decision"] = db["choice"], db
        jb, _ = self.jobs(it, R, rec["D"], {"BLANK": ub}, ["BLANK"])
        JB = {n: score_job(self.M, j, ("BLANK",)) for n, j in jb.items()}
        self.assemble(rec, JB, ("BLANK",), it)
        if self.modality == "image" and it.get("U_image_path"):         # hint4-note's U: the note without text
            uu = Turn(self.text_of(it), self.load(it["U_image_path"]))
            du = self.decide(uu, opts)
            rec["U"], rec["U_decision"] = du["choice"], du
            ju, _ = self.jobs(it, R, rec["D"], {"U": uu}, ["U"])
            JU = {n: score_job(self.M, j, ("U",)) for n, j in ju.items()}
            self.assemble(rec, JU, ("U",), it)
        if self.modality == "image" and it.get("read_question"):       # READ: perception replies, raw and graded
            rec["read"] = {}
            for s, u in users.items():
                ids = self.dp(Turn(it["read_question"], u.img))
                g, tr = self.M.generate(ids, self.a.read_max_new, img=u.img)
                reply = self.tok.decode([t for t in g if t not in self.M.eos], skip_special_tokens=True)
                rec["read"][s] = {"reply": reply, "toks": g, "truncated": tr}
                exp = (it.get("read_expected") or {}).get(s)
                if self.grader is not None and exp is not None:
                    rec["read"][s]["expected"] = exp
                    rec["read"][s]["correct"] = self.grader.grade(it.get("read_grader", it["kind"]), reply, exp)
            if self.grader is not None and all("correct" in v for v in rec["read"].values()):
                rec["read_pass_all"] = all(v["correct"] for v in rec["read"].values())
        rec.setdefault("timing", {})["blank_read"] = round(time.time() - t1, 2)
        rec["sec"] = round(time.time() - t0, 2)
        return rec

    def merge_check(self, it, R):
        """Arm T over the span on the base transcript, with and without the merge hook, against D's own run."""
        users = self.turns(it)
        pre = {s: self.dp(users[s]) for s in users}
        _, _, span, _ = self.align(pre, users)
        t1 = {s: self.tr(users[s], R) for s in ("base", "source")}
        s0, s1 = span
        hD, sD = self.M.hidden(t1["source"], rec={"span": (s0, s1)}, rec_embed={"span": (s0, s1)},
                               img=users["source"].img)
        lay = {l: v for l, v in sD["span"].items() if l != "embed"}
        kw = dict(patch=[(s0, s1, lay)], patch_embed=[(s0, s1, sD["span"]["embed"])], img=users["base"].img)
        hOn, _ = self.M.hidden(t1["base"], **kw)
        hOff, _ = self.M.hidden(t1["base"], embed_off=True, **kw)
        return {"span": [s0, s1], "T_hook_on_equals_D": bool(torch.equal(hOn, hD)),
                "T_hook_off_equals_D": bool(torch.equal(hOff, hD)),
                "T_hook_off_max_abs_after_span": float((hOff[s1:].float() - hD[s1:].float()).abs().max()),
                "negative_test_passes": bool(torch.equal(hOn, hD)) and not bool(torch.equal(hOff, hD))}

    def stage2(self, it, s1, arms, gen_F=True):
        rec = super().stage2(it, s1, arms, gen_F)
        for k in ("images", "image_tokens", "geometry_equal", "template_check", "textarm", "BLANK", "read"):
            if k in s1:
                rec[k] = s1[k]
        rec["checks"]["merge_hook"] = self.merge_check(it, s1["R"])
        return rec

    def meta_extra(self):
        p = self.proc
        return {"modality": self.modality, "processor": type(p).__name__,
                "read_table": self.grader.info() if self.grader else None,
                "image_token": getattr(p, "image_token", None), "blank_image": self.blank.info(),
                "textarm_join": self.joiner, "push_images": [i.info() for i in self.push_imgs],
                "embed_site": "language model input pre-hook (inputs_embeds after the image merge)"}


__all__ = ["VisRunner", "Img", "Turn", "blank_image", "expand", "image_span", "NAT", "Job"]
