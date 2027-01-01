"""Phase B's option placebo: the rule the Q3 addendum's binding asks for (the experimental specification, row 2,
"Binding"; registered in the experimental specification on.

The option placebo's three unrelated multiple-choice questions (eplac.py, OPT_PLAC) are asked in the placebo's runs on
B's items. The patch has no content about them, so a change of their margin c' = log P(right) - mean log P(other) under
an arm is generic. The rule: every arm's SPEC+ margin c on B's items is put back on R's scale by that arm's ratio on the
option placebo, lambda_a = sum c'_a / sum c'_R over the sampled items and the three questions (lambda_R = 1). C_Q3 and
its licensing row are then computed by phaseB_q3x's own code on the rescaled table. Under the Q3 known-answer worlds'
flattening (an arm's option log-probabilities times lambda, renormalised), c scales by exactly lambda, so the rescaling
removes it. The Q3 sentence is licensed in a cell when phaseB_q3x's contrast_with_P1 is licensed and the rescaled
contrast passes (C_Q3's lower bounds above 0 net of S, M and P). A cell without option-placebo data is not licensed.
lambda's cluster-bootstrap interval is reported; its point estimate rescales.
Usage: python -I experiments/score/score_options_placebo.py --analysis analysis.json --records <labelled B records> ...
       --placebo <eplac.jsonl> ... --out DIR"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as A  # noqa: E402  (locked; imported unchanged)
import score_options_question as Q  # noqa: E402  (locked under v2bq; imported unchanged)


def load_placebo(path):
    L = [json.loads(l) for l in open(path) if l.strip()]
    meta = next((r for r in L if r.get("meta")), {})
    return meta, [r for r in L if not r.get("meta") and r.get("opt_plac")]


def ratios(precs, B, seed):
    """arm -> lambda_a with its interval: sum over items of the mean c' over the questions under a, over the same under R."""
    arms = set.intersection(*[set(o["pre"]) for r in precs for o in r["opt_plac"].values()])
    x = {a: np.array([np.mean([o["pre"][a]["c"] for o in r["opt_plac"].values()]) for r in precs], float) for a in arms}
    bt = A.Batch([str(r.get("cluster")) for r in precs], B, seed)
    for a in sorted(arms - {"R"}):
        bt.ratio(a, x[a], x["R"])
    res = bt.run()
    out = {a: {k: (None if v.get(k) is None or not np.isfinite(v[k]) else float(v[k])) for k in ("est", "lo", "hi")}
           for a, v in res.items()}
    out["R"] = {"est": 1.0, "lo": 1.0, "hi": 1.0}
    return out


def rescaled(key, recs, c, lam):
    """phaseB_q3x.cell_q3x with SPEC+'s c under each arm a divided by lambda_a."""
    orig = Q.spec_in_expl_slot

    def scaled(T):
        U, sub = orig(T)
        for a, v in lam.items():
            k = f"EXPL|{a}"
            if k in U.c and v:
                U.c[k] = U.c[k] / v
        return U, sub
    Q.spec_in_expl_slot = scaled
    try:
        return Q.cell_q3x(key, recs, c)
    finally:
        Q.spec_in_expl_slot = orig


def cell(key, recs, c, precs):
    base = Q.cell_q3x(key, recs, c)
    out = {"model": base["model"], "kind": base["kind"],
           "contrast_with_P1_locked": base["contrast_with_P1"]["status"],
           "C_Q3_declared": base["contrast_declared"]["C"]}
    if not precs:
        out.update(licensed=False, status="not licensed: no option-placebo data")
        return out
    lam = ratios(precs, int(c["B"]), int(c["seed"]))
    sc = rescaled(key, recs, c, {a: v["est"] for a, v in lam.items()})
    ok = bool(sc["contrast_declared"]["passes"])
    lic = bool(base["contrast_with_P1"]["licensed"] and ok)
    out.update(n_placebo_items=len(precs), lam=lam, C_Q3_rescaled=sc["contrast_declared"]["C"],
               SPEC_plus_share_rescaled=sc["contrast_declared"]["SPEC_plus_share"],
               rescaled_contrast_passes=ok, rescaled_contrast_with_P1=sc["contrast_with_P1"]["status"],
               licensed=lic,
               status=("licensed" if lic else base["contrast_with_P1"]["status"]
                       if not base["contrast_with_P1"]["licensed"] else "not licensed: fails net of the option placebo"),
               sentence=base["contrast_with_P1"]["sentence"] if lic else None)
    return out


def short(m):
    return (m or "").split("/")[-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--placebo", nargs="+", default=[])
    ap.add_argument("--kinds", nargs="+", default=["rule3", "know4"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cells = json.loads(Path(a.analysis).read_text())["cells"]
    loaded = A.load_records(a.records)
    recs = {f"{m}|{k}": [r for r in rs if r.get("valid", True) and r.get("readouts")] for (m, k), (_, rs) in
            loaded.items()}
    P = {}
    for f in a.placebo:
        meta, pr = load_placebo(f)
        if pr:
            P[(short(meta.get("model_key")), pr[0].get("kind"))] = pr
    res, L = {}, []
    for key in sorted(cells, key=lambda x: (x.split("|")[1], x)):
        model, kind = key.split("|")
        if kind not in a.kinds or not recs.get(key):
            continue
        r = res[key] = cell(key, recs[key], cells[key], P.get((short(model), kind)))
        lam = r.get("lam") or {}
        L.append(f"{short(model)} {kind}: {r['status']}; locked {r['contrast_with_P1_locked']}; "
                 f"lambda F {(lam.get('F') or {}).get('est')}, M {(lam.get('M') or {}).get('est')}, "
                 f"D {(lam.get('D') or {}).get('est')}; rescaled contrast passes {r.get('rescaled_contrast_passes')}")
    for kind in a.kinds:
        ks = [k for k in res if k.endswith("|" + kind)]
        L.append(f"== {kind}: the Q3 sentence licensed in {sum(res[k]['licensed'] for k in ks)} of {len(ks)} cells")
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "optplac.json").write_text(json.dumps(A.jsonable(res), indent=1, default=str) + "\n")
    (od / "optplac.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
