"""The Stage-1 freeze (the experimental specification sections 2 and 8): one file that Stage 2 reads and every later step
checks.

It records:
  - se_w: the SE_w wording chosen by the cell-count rule (stage1_report.py's output, "wording.choice");
  - the hashes of the frozen wordings (both the canonical hash the runner computes and the file's sha256), the class
    rule, the annotation protocol and the gpt-oss prompt template, and the push placebos;
  - the Stage 1 runs it rests on, each with the sha256 of its stage1.jsonl;
  - kappa of the rule against each annotator (kappa.py's output), reported, not a gate.
Usage: python -I experiments/coding/make_freeze.py --report stage1_report.json --kappa kappa.json --runs RUN_DIR ...
       --out data/freeze/stage1_freeze.json
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/coding"))
from code_clauses_oss import PROTOCOL, PROTOCOL_SHA256, load_protocol  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", required=True)
    ap.add_argument("--kappa", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rep = json.loads(Path(a.report).read_text())
    kap = json.loads(Path(a.kappa).read_text())
    choice = rep["wording"]["choice"]
    if choice not in ("wrong", "mistake"):
        raise SystemExit(f"no SE_w wording chosen: {choice}")
    W = ROOT / "config/wordings.json"
    wfile = json.loads(W.read_text())
    canon = hashlib.sha256(json.dumps(wfile, sort_keys=True).encode()).hexdigest()
    guidelines, template, psha = load_protocol(ROOT / PROTOCOL, PROTOCOL_SHA256)
    tsha = hashlib.sha256((guidelines + "\n\n" + template).encode()).hexdigest()
    rule = ROOT / "experiments/score/clause_classifier.py"
    if kap.get("rule_sha256") != sha(rule):
        raise SystemExit("kappa was computed with another class rule than the one in the tree")
    runs = []
    for d in sorted(a.runs):
        f = Path(d) / "stage1.jsonl"
        if not (Path(d) / "DONE").exists() or not f.exists():
            raise SystemExit(f"{d}: not a DONE Stage 1 run")
        runs.append({"run": Path(d).name, "stage1_sha256": sha(f)})
    out = {
        "frozen": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "se_w": choice, "se_w_score": rep["wording"]["score"],
        "wordings_sha256": sha(W), "wordings_canonical_sha256": canon,   # the runner accepts the file's sha256
        "class_rule_sha256": sha(rule), "annotation_protocol_sha256": psha,
        "annotator_prompt_sha256": tsha,
        "push_placebos_sha256": sha(ROOT / "config/placebos.json"),
        "stage1_runs": runs,
        "kappa": {k: {kk: v.get(kk) for kk in ("n", "items", "kappa", "lo", "hi", "agreement")}
                  for k, v in kap.items() if isinstance(v, dict)},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("se_w", "class_rule_sha256", "annotator_prompt_sha256")}, indent=1),
          f"\n{len(runs)} Stage 1 runs")


if __name__ == "__main__":
    sys.exit(main())
