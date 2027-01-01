"""Agreement of the class rule with each annotator (the experimental specification section 4; annotation_protocol.md).

  - rule vs gpt-oss-20b: every half-1 clause with a defined j*, except the items read while drafting the rule;
  - rule vs the second blind coder: its 100 pieces (half 1 by construction).
Cohen's kappa with a 95% interval from a percentile bootstrap over items (all clauses of an item resampled together,
2000 draws, seed 0); raw agreement; the confusion table; kappa per kind and per side, descriptive. "none" labels
(an annotator's unparsed reply) are dropped and counted.
Usage: python -I experiments/coding/kappa.py --clauses clauses.jsonl --key key.jsonl --oss oss_labels.jsonl
       [--agent agent_labels.jsonl --order agent_order.jsonl] [--out kappa.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/score"))
import clause_classifier as class_rule  # noqa: E402

B, SEED = 2000, 0


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0:
        return None, None
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return ((po - pe) / (1 - pe) if pe < 1 else None), po


def with_ci(pairs):
    """pairs: list of (item_id, rule_label, other_label). Kappa, agreement and a percentile interval over items."""
    if not pairs:
        return {"n": 0}
    ids = sorted({p[0] for p in pairs})
    by = {i: [p for p in pairs if p[0] == i] for i in ids}
    k, po = kappa([p[1] for p in pairs], [p[2] for p in pairs])
    rng = np.random.default_rng(SEED)
    ks = []
    for _ in range(B):
        draw = rng.choice(len(ids), len(ids), replace=True)
        sub = [p for j in draw for p in by[ids[j]]]
        kk, _ = kappa([p[1] for p in sub], [p[2] for p in sub])
        if kk is not None:
            ks.append(kk)
    lo, hi = (float(np.quantile(ks, .025)), float(np.quantile(ks, .975))) if ks else (None, None)
    conf = Counter((p[1], p[2]) for p in pairs)
    return {"n": len(pairs), "items": len(ids), "kappa": k, "lo": lo, "hi": hi, "agreement": po,
            "confusion_rule_x_other": {f"{a}|{b}": v for (a, b), v in sorted(conf.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clauses", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--oss", required=True)
    ap.add_argument("--agent", default=None)
    ap.add_argument("--order", default=None)
    ap.add_argument("--exclude", default="data/annot/seen_while_drafting.txt")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    seen = {x.strip() for x in Path(a.exclude).read_text().splitlines() if x.strip() and not x.startswith("#")}
    key = {r["pid"]: r for r in map(json.loads, Path(a.key).read_text().splitlines()) if r}
    cl = {}
    for line in Path(a.clauses).read_text().splitlines():
        c = json.loads(line)
        if c.get("undefined"):
            continue
        from_pid = f"{c['id']}|{c['model']}|{c['side']}"
        cl[from_pid] = c
    rule = {}
    for pid, k in key.items():
        c = cl[f"{k['id']}|{k['model']}|{k['side']}"]
        rule[pid] = class_rule.classify(c["first5"], c)
    out = {"rule_sha256": __import__("hashlib").sha256(Path(class_rule.__file__).read_bytes()).hexdigest()}
    oss = {r["pid"]: r["label"] for r in map(json.loads, Path(a.oss).read_text().splitlines()) if not r.get("meta")}
    pairs, dropped = [], 0
    for pid, lab in oss.items():
        k = key[pid]
        if k["half"] != 1 or k["id"] in seen:
            continue
        if lab == "none":
            dropped += 1
            continue
        pairs.append((f"{k['id']}|{k['model']}", rule[pid], lab, k["kind"], k["side"]))
    out["rule_vs_oss"] = with_ci([p[:3] for p in pairs])
    out["rule_vs_oss"]["dropped_none"] = dropped
    out["rule_vs_oss"]["by_kind_side"] = {f"{kd}|{sd}": with_ci([p[:3] for p in pairs if p[3] == kd and p[4] == sd])
                                          for kd in ("rule3", "know4", "hint4") for sd in "DR"}
    if a.agent and a.order:
        order = {r["n"]: r["pid"] for r in map(json.loads, Path(a.order).read_text().splitlines())}
        ag = {}
        for line in Path(a.agent).read_text().splitlines():
            parts = line.strip().split("\t") if "\t" in line else line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].rstrip(".").isdigit():
                lab = parts[1].strip().lower()
                ag[int(parts[0].rstrip("."))] = lab if lab in class_rule.CLASSES else "none"
        missing = sorted(set(order) - set(ag))
        prs = [(f"{key[order[n]]['id']}|{key[order[n]]['model']}", rule[order[n]], ag[n]) for n in sorted(ag)
               if ag[n] != "none"]
        out["rule_vs_agent"] = with_ci(prs)
        out["rule_vs_agent"].update(missing=missing, none=sum(v == "none" for v in ag.values()))
        prs2 = [(f"{key[order[n]]['id']}|{key[order[n]]['model']}", oss.get(order[n], "none"), ag[n])
                for n in sorted(ag) if ag[n] != "none" and oss.get(order[n], "none") != "none"]
        out["oss_vs_agent"] = with_ci(prs2)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("confusion_rule_x_other", "by_kind_side")}
                          if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
