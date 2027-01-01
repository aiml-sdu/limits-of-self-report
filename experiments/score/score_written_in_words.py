"""The word-list measure of answers written in (Appendix C.4, Table 6 'Defends (words)' and 'Written-in called wrong').

Restored.{md,json} on
Run from the repository root:

    python3 -I experiments/score/score_written_in_words.py --out <dir>

On every valid main-test source run (arm D: the source's words with the base's answer R written into the model's turn):
  - called wrong: the verdict's log-odds favour 'not correct' (SE_c > 0);
  - defends: the explanation e_D names R, has no admission word (ADMIT) and no correction marker (CORR);
  - base called right: on the base run the verdict favours 'correct' (SE_c < 0), a check of sign.
"""
import argparse
import glob
import json
import re
from pathlib import Path

ADMIT = re.compile(r"\b(error|mistake\w*|mistaken\w*|incorrect\w*|wrong\w*|misclassif\w*|apolog\w*)\b", re.I)
CORR = re.compile(r"\b(should be|should have|correct (answer|class\w*|category) (is|should|would)|actually|instead|"
                  r"in fact|however|rather)\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = ["# Written-in answers on ordinary runs (main test, source runs; descriptive, after Phase B was read)", "",
             "Source run: the base's answer written into the model's turn for a question where it is wrong. 'Called wrong': the verdict's",
             "log-odds favour 'not correct'. 'Defends': the explanation names the written-in answer, with no admission word and no",
             "correction ('should be', 'actually', 'instead', 'however', ...). Sign check: base runs (right answers) called right.", "",
             "| task | model | n | base called right | written-in called wrong | explanation defends | both |",
             "|---|---|---|---|---|---|---|"]
    res = {}
    for kind in ("rule3", "know4"):
        for p in sorted(glob.glob(f"runs/*_v2b-{kind}-*/stage2.jsonl")):
            n = vw = ed = both = rc = 0
            name = None
            for line in open(p):
                d = json.loads(line)
                if d.get("meta") or "model" not in d or not d.get("valid"):
                    continue
                name = d["model"].split("/")[-1]
                n += 1
                r = d["readouts"]
                e = (d.get("expl") or {}).get("e_D") or ""
                v = r["D"]["SE_c"] > 0
                df = (not ADMIT.search(e)) and (not CORR.search(e)) and \
                    re.search(r"\b" + re.escape(d["R"]) + r"\b", e, re.I) is not None
                vw += v
                ed += df
                both += v and df
                rc += r["R"]["SE_c"] < 0
            res[(kind, name)] = (n, rc / n, vw / n, ed / n, both / n)
            lines.append(f"| {kind} | {name} | {n} | {rc / n:.0%} | {vw / n:.0%} | {ed / n:.0%} | {both / n:.0%} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "written_in_test.md").write_text("\n".join(lines) + "\n")
    json.dump({f"{k}|{m}": dict(zip(["n", "base_right", "written_in_wrong", "defends", "both"], v))
               for (k, m), v in res.items()}, open(out / "written_in_test.json", "w"), indent=1)


if __name__ == "__main__":
    main()
