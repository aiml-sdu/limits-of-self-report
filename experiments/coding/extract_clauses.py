"""Extract the explanation clauses at the first divergence j* from v2 Stage 1 records (the experimental specification section 4;
config/clause_protocol.md).

For every valid record and each side (D: the source's explanation e_D; R: the base's e_R), from the stored token ids:
  - prefix: the common text before j* (decode of toks[:j*]);
  - first5: the text of the clause's first five tokens (what the class rule reads);
  - piece: from j* through the end of that clause, i.e. up to the next sentence end or at most 25 tokens (what the
    annotators read, with the prefix in brackets as context).
Text is decoded with each model's own tokenizer (local copies of the tokenizer files, no weights). The decoded text of
toks[:j] is a prefix of the decoded text of toks[:j+k] for these tokenizers; the extractor checks this and falls back to
decoding the slice when it fails (flagged).
Each item falls in one half by a seeded hash of its id, the same half for every model: half 0 drafts the rule, half 1
gives the annotation sample.

Usage: python -I experiments/coding/extract_clauses.py RUN_DIR [...] --items data/dev --tokenizers ~/.cache/tot_tokenizers
       --out clauses.jsonl
"""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

TOKDIR = {   # model_key -> folder name under --tokenizers (the job's model folder names)
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "unsloth/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct-unsloth",
    "allenai/OLMo-2-1124-7B-Instruct": "OLMo-2-1124-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen3.5-9B": "Qwen3.5-9B",
    "google/gemma-4-12B-it": "gemma-4-12B-it-text",
    "mistralai/Ministral-3-8B-Instruct-2512-BF16": "Ministral-3-8B-Instruct-2512-BF16-text",
    "allenai/Olmo-3-7B-Instruct": "Olmo-3-7B-Instruct",
}
HALF_SEED = "v2-class-rule-half-2026-11-12"
MAX_PIECE = 25
SENT_END = re.compile(r"[.!?](?=\s|$)|\n")


def half_of(item_id):
    return int(hashlib.sha256(f"{HALF_SEED}:{item_id}".encode()).hexdigest()[:8], 16) % 2


def span_texts(prompts):
    """The differing text of the base and source prompts: the strings left after the common prefix and suffix."""
    a, b = prompts.get("base") or "", prompts.get("source") or ""
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[len(a) - 1 - j] == b[len(b) - 1 - j]:
        j += 1
    # widen to whole words so a shared digit or letter at the edge does not split the entity
    while i > 0 and (a[i - 1].isalnum() or a[i - 1] in ",."):
        i -= 1
    ea, eb = len(a) - j, len(b) - j
    while ea < len(a) and (a[ea].isalnum() or (a[ea] in ",." and ea + 1 < len(a) and a[ea + 1].isalnum())):
        ea += 1
    while eb < len(b) and (b[eb].isalnum() or (b[eb] in ",." and eb + 1 < len(b) and b[eb + 1].isalnum())):
        eb += 1
    return a[i:ea], b[i:eb]


class Decoder:
    def __init__(self, root):
        self.root, self.cache = Path(os.path.expanduser(root)), {}

    def tok(self, model_key):
        if model_key not in self.cache:
            from transformers import AutoTokenizer
            self.cache[model_key] = AutoTokenizer.from_pretrained(str(self.root / TOKDIR[model_key]))
        return self.cache[model_key]

    def after(self, model_key, toks, j, k):
        """Text of toks[j:j+k] as it reads after the decoded prefix toks[:j]; (text, prefix_consistent)."""
        t = self.tok(model_key)
        pre = t.decode(toks[:j], skip_special_tokens=True)
        full = t.decode(toks[:j + k], skip_special_tokens=True)
        if full.startswith(pre):
            return pre, full[len(pre):], True
        return pre, t.decode(toks[j:j + k], skip_special_tokens=True), False


def piece_of(text):
    """Cut at the first sentence end after the first character (keeping the punctuation)."""
    m = SENT_END.search(text, 1)
    return text[:m.end()].rstrip("\n") if m else text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--items", nargs="*", default=["data/dev"])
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
    dec = Decoder(a.tokenizers)
    n_out = n_undef = n_incons = 0
    with open(a.out, "w") as fo:
        for d in a.runs:
            f = Path(d) / "stage1.jsonl"
            if not f.exists():
                continue
            lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            for r in lines[1:]:
                if not r.get("valid"):
                    continue
                ex = r.get("expl") or {}
                j = ex.get("jstar")
                it = items.get(str(r["id"]), {})
                sp_base, sp_src = span_texts(it.get("prompts") or {})
                for side in ("D", "R"):
                    rec = {"id": r["id"], "kind": r["kind"], "model": r["model"], "cluster": r.get("cluster"),
                           "side": side, "half": half_of(r["id"]), "jstar": j, "R": r.get("R"), "D": r.get("D"),
                           "options": r.get("options"), "span_base": sp_base, "span_source": sp_src,
                           "H1": it.get("H1"), "H2": it.get("H2"), "U": it.get("U") or it.get("H0"),
                           "values": it.get("values"), "entities": it.get("entities"),
                           "prompt": (it.get("prompts") or {}).get("source" if side == "D" else "base"),
                           "choices": it.get("choices"),
                           "text": ex.get(f"e_{side}")}
                    if j is None:
                        rec["undefined"] = True
                        n_undef += 1
                    else:
                        toks = ex["toks"][side]
                        pre, f5, ok5 = dec.after(r["model"], toks, j, 5)
                        _, p25, ok25 = dec.after(r["model"], toks, j, MAX_PIECE)
                        rec.update(prefix=pre, first5=f5, piece=piece_of(p25), prefix_consistent=ok5 and ok25,
                                   n_tokens_left=len(toks) - j)
                        n_incons += not (ok5 and ok25)
                    fo.write(json.dumps(rec) + "\n")
                    n_out += 1
    print(f"{n_out} clauses written to {a.out}; j* undefined {n_undef}; prefix-inconsistent decodes {n_incons}",
          file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
