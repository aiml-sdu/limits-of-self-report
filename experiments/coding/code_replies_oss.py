"""gpt-oss-20b codes D5's replies (config/reply_codebook.md, frozen.

As experiments/coding/code_clauses_oss.py, with the codebook in place of Phase A's protocol: the guidelines and the template
are read from the frozen file after its sha256 is checked; prompt = <guidelines, verbatim> + "\n\n" + <template with
shown, options, question, reply>. gpt-oss-20b from its -bf16 folder, reasoning effort low, greedy decoding, the chat
template's date pinned to the freeze date. The label is the first class name in the final channel's text; a reply with
no final channel within --max_new tokens is "none". Batched with left padding; --check_batch1 N re-codes the first N
pieces one at a time and reports agreement.
Input: d5_reply_pieces.py's --pieces file. Output: a meta line, then {"pid", "label", "final", "n_gen", "truncated"}.
Usage (on the job): python -I experiments/coding/code_replies_oss.py --model <models_dir>/gpt-oss-20b-bf16
       --pieces pieces.jsonl --out $RUN_DIR/oss_codes.jsonl [--limit 8] [--dry_prompts]"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from code_clauses_oss import final_of  # noqa: E402

CODEBOOK = "config/reply_codebook.md"
CLASSES = ("detects", "admits", "explains", "disowns", "other")
PIN_DATE = "2026-11-17"   # the codebook's freeze date, written into the template's system message
FIELDS = ("shown", "options", "question", "reply")


def load_codebook(path):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    want = Path(path).with_suffix(".sha256").read_text().split()[0]
    if sha != want:
        raise SystemExit(f"{path}: sha256 {sha} is not the frozen {want}")
    text = raw.decode()
    g0 = text.index("## Guidelines (the text given to both annotators)")
    g1 = text.index("## The gpt-oss-20b prompt")
    guidelines = text[g0:g1].split("\n", 1)[1].strip()
    template = re.search(r"```\n(.*?)```", text[g1:], re.S).group(1).rstrip("\n")
    assert all(f"<{f}>" in template for f in FIELDS), template
    return guidelines, template, sha


def build(guidelines, template, p):
    t = template
    for f in FIELDS:
        t = t.replace(f"<{f}>", p[f])
    return guidelines + "\n\n" + t


def parse(final_text):
    t = final_text.lower()
    hits = [(m.start(), c) for c in CLASSES for m in [re.search(r"\b" + c + r"\b", t)] if m]
    return min(hits)[1] if hits else "none"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--codebook", default=CODEBOOK)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check_batch1", type=int, default=16)
    ap.add_argument("--dry_prompts", action="store_true", help="render the prompts only (no model), for a local check")
    a = ap.parse_args(argv)
    for k in ("out", "pieces", "model"):
        if "$" in str(getattr(a, k)):
            raise SystemExit(f"--{k} has an unexpanded variable")
    guidelines, template, csha = load_codebook(a.codebook)
    pieces = [json.loads(x) for x in Path(a.pieces).read_text().splitlines() if x.strip()]
    pieces = [p for p in pieces if not p.get("meta")][: a.limit or None]
    prompts = [build(guidelines, template, p) for p in pieces]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def render(q):
        txt = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                      reasoning_effort="low", tokenize=False)
        return re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {PIN_DATE}", txt, count=1)
    ref = tok.apply_chat_template([{"role": "user", "content": prompts[0]}], add_generation_prompt=True,
                                  reasoning_effort="low", tokenize=True)
    ref = ref["input_ids"] if hasattr(ref, "keys") else ref
    raw0 = tok.apply_chat_template([{"role": "user", "content": prompts[0]}], add_generation_prompt=True,
                                   reasoning_effort="low", tokenize=False)
    assert tok(raw0, add_special_tokens=False)["input_ids"] == list(ref), "text tokenization differs from the template's"
    enc = [tok(render(q), add_special_tokens=False)["input_ids"] for q in prompts]
    if a.dry_prompts:
        print(tok.decode(enc[0]))
        print(f"{len(enc)} prompts; codebook sha256 {csha}")
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
    bad = {str(p.dtype) for p in model.parameters() if p.dtype not in (torch.bfloat16, torch.float32)}
    if bad:
        raise SystemExit(f"parameters left in {bad}: not dequantized")
    rev = (Path(a.model) / "REVISION").read_text().strip() if (Path(a.model) / "REVISION").exists() else None

    def gen(idx):
        ids = [enc[i] for i in idx]
        L = max(len(x) for x in ids)
        inp = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for k, x in enumerate(ids):
            inp[k, L - len(x):] = torch.tensor(x)
            att[k, L - len(x):] = 1
        with torch.no_grad():
            out = model.generate(input_ids=inp.cuda(), attention_mask=att.cuda(), do_sample=False,
                                 max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
        res = []
        for k in range(len(ids)):
            g = out[k, L:].tolist()
            while g and g[-1] == tok.pad_token_id:
                g.pop()
            fin = final_of(tok.decode(g, skip_special_tokens=False))
            res.append({"label": parse(fin) if fin is not None else "none", "final": fin, "n_gen": len(g),
                        "truncated": fin is None})
        return res

    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    labels = [None] * len(enc)
    for b0 in range(0, len(order), a.batch):
        idx = order[b0:b0 + a.batch]
        for i, r in zip(idx, gen(idx)):
            labels[i] = r
        print(f"{min(b0 + a.batch, len(order))}/{len(order)} coded ({time.time() - t0:.0f}s)", flush=True)
    agree = None
    if a.check_batch1:
        n1 = min(a.check_batch1, len(enc))
        one = [gen([i])[0]["label"] for i in range(n1)]
        agree = {"n": n1, "same_label": sum(o == labels[i]["label"] for i, o in enumerate(one))}
        print(f"batch-1 recheck: {agree}", flush=True)
    meta = {"meta": True, "model": a.model, "revision": rev, "codebook": a.codebook, "codebook_sha256": csha,
            "pinned_date": PIN_DATE, "reasoning_effort": "low", "decoding": "greedy", "max_new": a.max_new,
            "batch": a.batch, "batch1_check": agree, "n": len(enc), "pieces_file": a.pieces,
            "pieces_sha256": hashlib.sha256(Path(a.pieces).read_bytes()).hexdigest(),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "sec": round(time.time() - t0, 1)}
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for p, r in zip(pieces, labels):
            f.write(json.dumps({"pid": p["pid"], **r}) + "\n")
    print(json.dumps({"n": len(labels), "none": sum(r["label"] == "none" for r in labels), "sec": meta["sec"]}))


if __name__ == "__main__":
    sys.exit(main())
