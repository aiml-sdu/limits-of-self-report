"""Descriptive check: re-label the source side of
the j* window of one Phase B cell with the frozen class rule (experiments/score/clause_classifier.py, label_records.ctx_of), and
list the opening words of the account and evaluative classes. Appendix C.3 uses it for Ministral-3-8B under rules, the
cell where the registered K runs the other way. Decoding uses the model's tokenizer.json through the tokenizers library
(0.22.2; the runs pinned transformers 5.22.1, whose fast tokenizer decodes the same file; clean-up off, as the model's
tokenizer_config sets). All valid records are labelled, without B's natural gates.
Usage (repository root): python -I experiments/score/score_jstar_classes.py RECORDS.jsonl data/test TOKENIZER_JSON"""
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/score"))
sys.path.insert(0, str(REPO / "experiments/coding"))
import clause_classifier as C  # noqa: E402
from label_records import ctx_of  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

recs_path, items_dir, tok_path = sys.argv[1:4]
tok = Tokenizer.from_file(tok_path)
items = {}
for f in Path(items_dir).glob("*.jsonl"):
    for line in f.read_text().splitlines():
        if line.strip():
            it = json.loads(line)
            if not it.get("meta"):
                items[str(it["id"])] = it


def after(toks, j, k):
    pre = tok.decode(toks[:j], skip_special_tokens=True)
    full = tok.decode(toks[:j + k], skip_special_tokens=True)
    return full[len(pre):] if full.startswith(pre) else tok.decode(toks[j:j + k], skip_special_tokens=True)


count = collections.Counter()
first = collections.defaultdict(collections.Counter)
rows = []
for line in open(recs_path):
    r = json.loads(line)
    if r.get("meta") or not r.get("valid") or not r.get("expl"):
        continue
    ex = r["expl"]
    j = ex.get("jstar")
    if j is None or not (ex.get("toks") or {}).get("D"):
        continue
    j = int(j)
    it = items.get(str(r["id"]))
    if it is None:
        continue
    f5 = after(ex["toks"]["D"], j, 5)
    cls = C.classify(f5, ctx_of(r, it, "D"))
    count[cls] += 1
    first[cls][f5.strip().split(" ")[0] if f5.strip() else ""] += 1
    rows.append((cls, f5, ex.get("e_R", "")[:70], ex.get("e_D", "")[:70]))
print("j* class on the source side:", dict(count))
for cls in ("account", "evaluative"):
    print(f"\n{cls}: most common first words at j*:", first[cls].most_common(8))
    for c, f5, eR, eD in [x for x in rows if x[0] == cls][:6]:
        print(f"   [{f5!r}]  R: {eR}  |  D: {eD}")
