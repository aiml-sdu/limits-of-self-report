"""Attach the frozen labels to stage-2 (and Phase B) records, before the analysis (the experimental specification sections 4
and 13).

For each valid record:
  - expl.class.rule = {D, R}: the frozen class rule (experiments/score/clause_classifier.py) on the clause's first five tokens
    at j*, decoded with the model's own tokenizer, the context built as for the annotators (extract_clauses.py);
  - expl.class.oss = {D, R}: gpt-oss-20b's label for the same clause, joined by its blind pid, when a labels file is
    given (Stage 1's clauses; the same natural explanations are reused by Stage 2);
  - expl.gen.eval = {R, D, F, SP, MP}: 1 if the generated text holds an evaluative clause anywhere, by the frozen rule's
    evaluative test applied to each clause of the text (split at sentence ends, semicolons and line breaks), else 0;
    section 13's measure;
  - expl.gen.src = {R, D, F, SP, MP}: 1 if the text restates the source's differing span (its value or entity) and
    not the base's; section 13's account counterpart, descriptive.
  - expl.gen.admit = {R, D, F, SP, MP}: 1 if some
    clause of the text opens with an error admission, i.e. the frozen rule's strong markers (EVAL_STRONG: mistake,
    error, apology, ...) within the clause's first five words, the window the rule was built and checked on. The
    weak correctness words are left out: "(R) is correct" affirms the shown answer.
Every valid record's item id must be in the item files given; a missing id stops the run.
Usage: python -I experiments/coding/label_records.py RECORDS.jsonl --items data/<dev|test> --out LABELLED.jsonl
       [--oss oss_labels.jsonl] [--tokenizers DIR]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/score"))
import clause_classifier as C  # noqa: E402
from extract_clauses import Decoder, span_texts  # noqa: E402
from make_sample import pid_of  # noqa: E402

CLAUSE_SPLIT = re.compile(r"(?<=[.!?])\s+|;\s*|\n+")


def ctx_of(r, it, side):
    sb, ss = span_texts(it.get("prompts") or {})
    return {"kind": r.get("kind"), "options": r.get("options"), "R": r.get("R"), "D": r.get("D"),
            "span_base": sb, "span_source": ss, "choices": it.get("choices"),
            "prompt": (it.get("prompts") or {}).get("source" if side == "D" else "base")}


def evaluative_anywhere(text, ctx):
    """Section 13: an evaluative clause anywhere in the text (the frozen rule's evaluative test on each clause)."""
    for cl in CLAUSE_SPLIT.split(text or ""):
        if cl.strip() and C.evaluative(C.norm(cl), ctx):
            return 1
    return 0


def admits_error(text):
    """P2's measure: an error admission (EVAL_STRONG) within the first five words of some clause."""
    for cl in _clauses(text):
        w5 = " ".join(C.norm(cl).split()[:5]).lower()
        if w5 and any(re.search(p_, w5) for p_ in C.EVAL_STRONG):
            return 1
    return 0


def _clauses(text):
    return [x for x in CLAUSE_SPLIT.split(text or "") if x and x.strip()]


def _span_re(span):
    s = (span or "").strip()
    if not s:
        return None
    if re.fullmatch(r"[\d,\.]+", s):                 # a number, with or without its thousands separators
        digits = s.replace(",", "")
        return re.compile(r"(?<![\d,\.])" + r",?".join(re.escape(ch) for ch in digits) + r"(?![\d])")
    return re.compile(r"\b" + re.escape(s).replace(r"\ ", r"[\s_]+") + r"s?\b", re.I)


def restates_source(text, ctx):
    rs, rb = _span_re(ctx.get("span_source")), _span_re(ctx.get("span_base"))
    if rs is None or not text:
        return 0
    return int(bool(rs.search(text)) and not (rb is not None and rb.search(text)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("records")
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--oss", default=None)
    ap.add_argument("--tokenizers", default="~/.cache/tot_tokenizers")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = {}
    for p in a.items:
        for f in (sorted(Path(p).glob("*.jsonl")) if Path(p).is_dir() else [Path(p)]):
            for line in f.read_text().splitlines():
                if line.strip():
                    it = json.loads(line)
                    if not it.get("meta"):
                        items[str(it["id"])] = it
    oss = {}
    if a.oss:
        for line in Path(a.oss).read_text().splitlines():
            r = json.loads(line)
            if not r.get("meta"):
                oss[r["pid"]] = r["label"]
    dec = Decoder(a.tokenizers)
    lines = [json.loads(x) for x in Path(a.records).read_text().splitlines() if x.strip()]
    meta, recs = lines[0], lines[1:]
    rule_sha = hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest()
    meta = dict(meta, labelled={"class_rule_sha256": rule_sha,
                                "labeller_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                "oss_file": a.oss})
    n_lab = n_oss = 0
    with open(a.out, "w") as fo:
        fo.write(json.dumps(meta) + "\n")
        for r in recs:
            ex = r.get("expl")
            if r.get("valid") and ex:
                if str(r["id"]) not in items:
                    raise SystemExit(f"label_records: item {r['id']} is not in {a.items}")
                it = items[str(r["id"])]
                j = ex.get("jstar")
                cls = dict(ex.get("class") or {})
                rule, ol = {}, {}
                for side in ("D", "R"):
                    ctx = ctx_of(r, it, side)
                    if j is not None and (ex.get("toks") or {}).get(side) is not None:
                        _, f5, _ = dec.after(r["model"], ex["toks"][side], j, 5)
                        rule[side] = C.classify(f5, ctx)
                    pid = pid_of({"id": r["id"], "model": r["model"], "side": side})
                    if pid in oss:
                        ol[side] = oss[pid]
                cls["rule"] = rule or None
                cls["oss"] = ol or None
                ex["class"] = cls
                gen_e, gen_s, gen_a = {}, {}, {}
                for k in ("R", "D", "F", "SP", "MP"):
                    t = ex.get(f"e_{k}")
                    if t is not None:
                        c = ctx_of(r, it, "D" if k == "D" else "R")
                        gen_e[k] = evaluative_anywhere(t, c)
                        gen_s[k] = restates_source(t, c)
                        gen_a[k] = admits_error(t)
                ex["gen"] = {"eval": gen_e, "src": gen_s, "admit": gen_a}
                n_lab += bool(rule)
                n_oss += bool(ol)
            fo.write(json.dumps(r) + "\n")
    print(f"{len(recs)} records; {n_lab} with rule labels; {n_oss} with gpt-oss labels -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
