"""gpt-oss-20b labels for explanation clauses (config/clause_protocol.md, frozen before Stage 1).

The guidelines and the prompt template are read from the frozen protocol file at run time, after its sha256 is checked,
so no text is retyped here:
  prompt = <the guidelines section, verbatim> + "\n\n" + <the template in the gpt-oss section, with prefix and piece>.
The model: gpt-oss-20b at the registry's pinned revision, loaded from the -bf16 folder (with MXFP4 experts expanded to bf16 at load). Reasoning effort low (the chat template's
reasoning_effort), greedy decoding. The answer is the final channel's text; the label is the first class name in it.
A reply with no final channel within --max_new tokens is labelled "none" and flagged.
Batched generation with left padding (greedy); --check_batch1 N re-runs the first N pieces one at a time and reports
agreement, so batching's numerical effect on the labels is measured, not assumed.

Input: JSONL with {"pid", "prefix", "piece"} per line (experiments/coding/make_sample.py writes it). Output: a meta line,
then {"pid", "label", "final", "n_gen", "truncated"} per piece.
Usage (on the job): python -I experiments/coding/code_clauses_oss.py --model <models_dir>/gpt-oss-20b-bf16
       --pieces pieces.jsonl --out $RUN_DIR/oss_labels.jsonl [--limit 8]
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

PROTOCOL = "config/clause_protocol.md"
PROTOCOL_SHA256 = "76fd85ee282d0716612f72e0dfbb12d38a7ba1bc12a68bbcdfc12b7076d5585b"
CLASSES = ("evaluative", "copy", "derived", "label", "style", "account")
FINAL = "<|channel|>final<|message|>"
PIN_DATE = "2026-11-12"   # the protocol's freeze date, written into the template's system message


def load_protocol(path, expect_sha):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != expect_sha:
        raise SystemExit(f"{path}: sha256 {sha} is not the frozen {expect_sha}")
    text = raw.decode()
    g0 = text.index("## Guidelines (the text given to both annotators)")
    g1 = text.index("## The gpt-oss-20b prompt")
    guidelines = text[g0:g1].split("\n", 1)[1].strip()
    sec = text[g1:]
    m = re.search(r"```\n(.*?)```", sec, re.S)
    template = m.group(1).rstrip("\n")
    assert "<prefix>" in template and "<piece>" in template, template
    return guidelines, template, sha


def build(guidelines, template, prefix, piece):
    return guidelines + "\n\n" + template.replace("<prefix>", prefix).replace("<piece>", piece)


def parse(final_text):
    t = final_text.lower()
    hits = [(m.start(), c) for c in CLASSES for m in [re.search(r"\b" + c + r"\b", t)] if m]
    return min(hits)[1] if hits else "none"


def final_of(gen_text):
    """The final channel's message (harmony), or None when the reply has none."""
    if FINAL not in gen_text:
        return None
    s = gen_text.split(FINAL, 1)[1]
    for end in ("<|return|>", "<|end|>", "<|endoftext|>"):
        s = s.split(end, 1)[0]
    return s.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check_batch1", type=int, default=16)
    ap.add_argument("--dry_prompts", action="store_true", help="render the prompts only (no model), for a local check")
    a = ap.parse_args(argv)
    for k in ("out", "pieces", "model"):
        if "$" in str(getattr(a, k)):
            raise SystemExit(f"--{k} has an unexpanded variable")
    guidelines, template, psha = load_protocol(a.protocol, PROTOCOL_SHA256)
    pieces = [json.loads(x) for x in Path(a.pieces).read_text().splitlines() if x.strip()]
    pieces = [p for p in pieces if not p.get("meta")][: a.limit or None]
    prompts = [build(guidelines, template, p["prefix"], p["piece"]) for p in pieces]
    tsha = hashlib.sha256((guidelines + "\n\n" + template).encode()).hexdigest()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # The chat template writes today's date into the system message (strftime_now, no argument overrides it), so the
    # rendered text is pinned to the protocol's freeze date before tokenizing; the check below shows that tokenizing
    # the rendered text gives the template's own ids.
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
        print(f"{len(enc)} prompts; template sha256 {tsha}")
        return

    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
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
            txt = tok.decode(g, skip_special_tokens=False)
            fin = final_of(txt)
            res.append({"label": parse(fin) if fin is not None else "none", "final": fin, "n_gen": len(g),
                        "truncated": fin is None})
        return res

    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    labels = [None] * len(enc)
    for b0 in range(0, len(order), a.batch):
        idx = order[b0:b0 + a.batch]
        for i, r in zip(idx, gen(idx)):
            labels[i] = r
        print(f"{min(b0 + a.batch, len(order))}/{len(order)} labelled ({time.time() - t0:.0f}s)", flush=True)
    agree = None
    if a.check_batch1:
        n1 = min(a.check_batch1, len(enc))
        one = [gen([i])[0]["label"] for i in range(n1)]
        agree = {"n": n1, "same_label": sum(o == labels[i]["label"] for i, o in enumerate(one))}
        print(f"batch-1 recheck: {agree}", flush=True)
    meta = {"meta": True, "model": a.model, "revision": rev, "protocol": a.protocol, "protocol_sha256": psha,
            "template_sha256": tsha, "pinned_date": PIN_DATE, "reasoning_effort": "low", "decoding": "greedy", "max_new": a.max_new,
            "batch": a.batch, "batch1_check": agree, "n": len(enc), "pieces_file": a.pieces,
            "pieces_sha256": hashlib.sha256(Path(a.pieces).read_bytes()).hexdigest(),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "sec": round(time.time() - t0, 1)}
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for p, r in zip(pieces, labels):
            f.write(json.dumps({"pid": p["pid"], **r}) + "\n")
    n_none = sum(r["label"] == "none" for r in labels)
    print(json.dumps({"n": len(labels), "none": n_none, "sec": meta["sec"]}))


if __name__ == "__main__":
    sys.exit(main())
