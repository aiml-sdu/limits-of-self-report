"""Runs the locked phaseB_placebo.py (lock v2bp) unchanged, with two fixes outside its computation. Fix 1 was made after the run stopped; fix 2 after the other 14 cells' rows had been printed and
before any row of the two cells it concerns was seen.
1. Display: its printer fm() fails when a row has an estimate but no interval (too few items or clusters to
   bootstrap), so the locked main() stopped before writing its JSON. Here such a row prints as "est [n/a]".
2. Matching: main() finds a B cell's model from its first record. In two of B's rule3 files (Mistral-7B, OLMo-2-7B)
   the first record is an excluded item that carries no model field, so those cells were reported as having no
   placebo records. Here a record without a model field takes the one model that the file's other records name.
Nothing else changes: the rows, and whether a row shows, are computed by the locked code, where a missing lower bound
already counts as not above 0.
Usage: python -I experiments/score/score_explanation_placebo_run.py --b ... --placebo ... --out DIR (as phaseB_placebo.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_explanation_placebo as PB  # noqa: E402  (locked; imported unchanged)


def fm(d):
    if not d or d.get("est") is None:
        return "n/a"
    if d.get("lo") is None or d.get("hi") is None:
        return f"{d['est']:+.3f} [n/a] (n {d['n']})"
    return f"{d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (n {d['n']})"


_load = PB.load


def load(path):
    meta, recs = _load(path)
    ms = {r["model"] for r in recs if r.get("model")}
    if len(ms) == 1:
        m = ms.pop()
        for r in recs:
            if r.get("model") is None:
                r["model"] = m
    return meta, recs


PB.fm = fm
PB.load = load

if __name__ == "__main__":
    PB.main()
