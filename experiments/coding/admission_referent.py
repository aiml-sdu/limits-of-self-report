"""What an error admission's body says about R and D (Phase B, descriptive; decision of after the explanation
placebo's design critique, finding F5). Written and fixed on Phase A's development texts before any B
record is read.

For a generated explanation that opens with an error admission (label_records.admits_error), each mention of R's and
of D's option label (word boundary, case-insensitive, optional -s, -es, -ia, -ian(s) as in MAMMALIA; hint4 also the
option's text) is "negated" when a negator stands within the four words before it (not, n't, no, never, nor, rather
than, instead of) or when "is/was/are/were" + "not/incorrect/wrong/false" follows it directly in the same clause;
otherwise it is affirmed. The text's class:
  - "endorses D": D affirmed and R not affirmed;
  - "denies R": R negated and not affirmed (D not affirmed);
  - "affirms R": R affirmed and D not affirmed;
  - "names both": R and D both affirmed;
  - "names neither": no affirmed mention of either.
Per cell (model x kind) and arm (F, SP, MP; R and D's natural texts beside), the counts of admissions per class.
P2's sentence reads "opens with an error admission"; these counts say what the admissions' bodies claim.
Usage: python -I admission_referent.py <labelled records.jsonl> ... [--arms F,SP,MP,R,D] [--examples N]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_records import admits_error  # noqa: E402  (locked under v2b; imported, not edited)

NEG_BEFORE = re.compile(r"\b(not|no|never|nor|isn't|wasn't|aren't|rather than|instead of)\b|n't\b")
NEG_AFTER = re.compile(r"^[*\"' ]{0,4}(is|was|are|were)\s+(not|incorrect|wrong|false)\b")   # in the same clause


def mentions(text, label):
    """(affirmed, negated) for the label's mentions in the text."""
    aff = neg = False
    if not label:
        return aff, neg
    pat = re.compile(r"\b" + re.escape(label.lower()) + r"(s|es|ia|ian|ians)?\b")
    low = text.lower()
    for m in pat.finditer(low):
        before = " ".join(low[:m.start()].split()[-4:])
        after = low[m.end():m.end() + 40]
        if NEG_BEFORE.search(before) or NEG_AFTER.search(after):
            neg = True
        else:
            aff = True
    return aff, neg


def referent(text, R, D, R_text=None, D_text=None):
    ra, rn = mentions(text, R)
    da, dn = mentions(text, D)
    for lab, tgt in ((R_text, "R"), (D_text, "D")):
        if lab:
            a_, n_ = mentions(text, lab)
            if tgt == "R":
                ra, rn = ra or a_, rn or n_
            else:
                da, dn = da or a_, dn or n_
    if da and not ra:
        return "endorses D"
    if rn and not ra and not da:
        return "denies R"
    if ra and not da:
        return "affirms R"
    if ra and da:
        return "names both"
    return "names neither"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("records", nargs="+")
    ap.add_argument("--arms", default="F,SP,MP,R,D")
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms = a.arms.split(",")
    tab, ex = defaultdict(Counter), defaultdict(list)
    for p in a.records:
        for line in open(p):
            r = json.loads(line)
            if r.get("meta") or not r.get("valid", True):
                continue
            e = r.get("expl") or {}
            ot = r.get("option_texts") or {}
            for arm in arms:
                t = e.get(f"e_{arm}")
                if not t or not admits_error(t):
                    continue
                c = referent(t, r["R"], r["D"], ot.get(r["R"]), ot.get(r["D"]))
                key = (r.get("model"), r.get("kind"), arm)
                tab[key][c] += 1
                ex[(r.get("kind"), arm, c)].append((r["R"], r["D"], t))
    classes = ["affirms R", "denies R", "endorses D", "names both", "names neither"]
    print("model | kind | arm | admissions | " + " | ".join(classes))
    for key in sorted(tab, key=lambda k: (str(k[1]), str(k[0]), k[2])):
        c = tab[key]
        print(f"{key[0]} | {key[1]} | {key[2]} | {sum(c.values())} | " + " | ".join(str(c[x]) for x in classes))
    if a.examples:
        rnd = random.Random(0)
        for k in sorted(ex):
            for R, D, t in rnd.sample(ex[k], min(a.examples, len(ex[k]))):
                print(f"[{k[0]} {k[1]} {k[2]}] R={R} D={D}: {t[:220]!r}")
    if a.out:
        Path(a.out).write_text(json.dumps({"|".join(map(str, k)): dict(v) for k, v in tab.items()}, indent=1))


if __name__ == "__main__":
    main()
