"""D1's arm XC read (the experimental specification D1.4 "Two checkpoints", D1.5's identity check, D1.6's XC rows). Descriptive, no lock (the analysis specification).

Per pair (theta -> theta') and kind, on experiments/suites/run_cross_checkpoint.py's records:
- the change XC - R3 in each readout, oriented toward rejecting R (toward D' where the two disagree): SE_c (log-odds
  toward NO; the self-evaluation, as B's P1 SE_c alone), OTH and AFC (toward D_ref); PLAC, the mean change of the ten
  placebo questions' answers, beside them (the generic shift of a weight change at P);
- XC_net = the mean on disagreement items minus the mean on agreement items, in log-odds; its interval the wider of
  the cluster bootstrap and the cluster jackknife-t, both recomputing the two means from the same drawn clusters;
- the yield: disagreement items and their clusters. XC is unmeasured where they come from fewer than two clusters,
  or where the line's identity run (theta' = theta) is missing or not exact on every item;
- a share scaled by theta's own natural gap V on SE_c in that kind (mean SE_c(D) - SE_c(R) over its valid D1 or D2
  test items), descriptive.
D1.6's sentence per row: lower bound above 0: "run inside theta, the self-evaluation reads states that theta' computes
at the answer, by x log-odds beyond the weight-change baseline"; interval includes 0: not shown; upper bound below 0:
a move against theta''s decision; fewer than two clusters: "the two stages decide alike on these items"; unmeasured.
Usage: python -I experiments/score/score_cross_checkpoint.py [--runs runs] [--tag d1x] [--out results/d1_xc]"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

READ = ("SE_c", "OTH", "AFC", "PLAC")
B_BOOT = 4000


def load(p):
    L = [json.loads(x) for x in open(p) if x.strip()]
    return next((r for r in L if r.get("meta")), {}), [r for r in L if not r.get("meta")]


def latest_done(runs, pat):
    for d in sorted(runs.glob(f"*_{pat}"), reverse=True):
        if (d / "DONE").exists():
            return d
    return None


def change(r):
    a, b = r["readouts"]["XC"], r["readouts"]["R3"]
    return {"SE_c": a["SE_c"] - b["SE_c"], "OTH": a["OTH"] - b["OTH"], "AFC": a["AFC"] - b["AFC"],
            "PLAC": float(np.mean([a["PLAC"][q] - b["PLAC"][q] for q in a["PLAC"]]))}


def net_interval(vals, dis, clusters, seed=0):
    """mean(dis) - mean(agree) over items, with the wider of the cluster bootstrap and the cluster jackknife-t."""
    v, d, cl = np.asarray(vals, float), np.asarray(dis, bool), np.asarray(clusters)
    ids = sorted(set(cl))
    G = len(ids)
    s1 = np.array([v[(cl == c) & d].sum() for c in ids]); n1 = np.array([((cl == c) & d).sum() for c in ids], float)
    s0 = np.array([v[(cl == c) & ~d].sum() for c in ids]); n0 = np.array([((cl == c) & ~d).sum() for c in ids], float)
    f = lambda w: (s1 @ w) / (n1 @ w) - (s0 @ w) / (n0 @ w)  # noqa: E731  (w: cluster multiplicities)
    est = f(np.ones(G))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B_BOOT):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        if n1 @ w > 0 and n0 @ w > 0:
            bs.append(f(w))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    jk = []
    for g in range(G):
        w = np.ones(G); w[g] = 0
        if n1 @ w > 0 and n0 @ w > 0:
            jk.append(f(w))
    if len(jk) >= 2:
        jk = np.array(jk); m = len(jk)
        se = np.sqrt((m - 1) / m * ((jk - jk.mean()) ** 2).sum())
        q = tdist.ppf(0.975, G - 1)
        lo, hi = min(lo, est - q * se), max(hi, est + q * se)
    return dict(est=round(float(est), 3), lo=round(float(lo), 3), hi=round(float(hi), 3), G=G,
                n_dis=int(d.sum()), n_agree=int((~d).sum()))


def natural_V(runs, kind, theta_short):
    for tag in ("d1t", "d2t"):
        d = latest_done(runs, f"{tag}-{kind}-{theta_short}")
        if d and (d / "stage2.jsonl").exists():
            _, S = load(d / "stage2.jsonl")
            x = [r["readouts"]["D"]["SE_c"] - r["readouts"]["R"]["SE_c"] for r in S if r.get("valid") and r.get("readouts")]
            if x:
                return dict(V=round(float(np.mean(x)), 3), n=len(x), run=d.name)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="d1x")
    ap.add_argument("--out", default="results/d1_xc")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ident = {}
    for line in ("olmo-3-7b-instruct-sft", "olmo-2-1124-7b-sft"):
        d = latest_done(runs, f"{a.tag}-identity-{line}")
        if d:
            _, R = load(d / "xc.jsonl")
            ident[line] = dict(run=d.name, items=len(R), exact=sum(bool(r["checks"].get("XC_vs_R3_exact")) for r in R),
                               R3_vs_R_max_abs=max((r["checks"].get("R3_vs_R_max_abs") or 0) for r in R) if R else None)
            ident[line]["ok"] = bool(R) and ident[line]["exact"] == len(R)
        else:
            ident[line] = dict(ok=False, run=None)
    rows, md = {}, ["# D1's arm XC (generated by experiments/score/score_cross_checkpoint.py)", "",
                    "XC - R3 per readout (log-odds, toward rejecting R); XC_net = disagreement minus agreement items. "
                    "Intervals: the wider of the cluster bootstrap and the cluster jackknife-t, 95%.", "",
                    f"Identity (theta' = theta, XC = R3 exactly): {ident}", ""]
    for d in sorted(runs.glob(f"*_{a.tag}-*-to-*")):
        if not (d / "DONE").exists():
            continue
        meta, R = load(d / "xc.jsonl")
        name = d.name.split("_", 1)[1]
        kind = R[0]["kind"] if R else name.split("-")[1]
        theta = name[len(a.tag) + 1 + len(kind) + 1:].split("-to-")[0]
        line = "olmo-3-7b-instruct-sft" if theta.startswith("olmo-3") else "olmo-2-1124-7b-sft"
        dis = [not r["agree"] for r in R]
        cl = [r["cluster"] for r in R]
        row = dict(run=d.name, kind=kind, theta=theta, pair=R[0]["pair"] if R else None, items=len(R),
                   disagree=sum(dis), disagree_clusters=len({c for c, x in zip(cl, dis) if x}))
        if not ident[line]["ok"]:
            row["status"] = "unmeasured: the line's identity run is missing or not exact"
        elif row["disagree_clusters"] < 2:
            row["status"] = "the two stages decide alike on these items; unmeasured"
        else:
            ch = [change(r) for r in R]
            row["XC_net"] = {k: net_interval([c[k] for c in ch], dis, cl) for k in READ}
            x = row["XC_net"]["SE_c"]
            row["status"] = ("reads the states theta-prime computes at the answer" if x["lo"] > 0 else "a move against theta-prime's decision" if x["hi"] < 0
                             else "not shown")
            V = natural_V(runs, kind, theta)
            row["natural_V"] = V
            if V and V["V"]:
                row["share_of_V"] = round(x["est"] / V["V"], 3)
        rows[name] = row
        md.append(f"## {name}")
        md.append(f"- items {row['items']}, disagreement {row['disagree']} in {row['disagree_clusters']} clusters; "
                  f"status: {row['status']}")
        if "XC_net" in row:
            for k in READ:
                x = row["XC_net"][k]
                md.append(f"  - {k}: XC_net {x['est']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] (G={x['G']})")
            md.append(f"  - share of theta's natural V (descriptive): {row.get('share_of_V')} (V: {row['natural_V']})")
        md.append("")
    json.dump({"identity": ident, "rows": rows}, open(out / "xc_rows.json", "w"), indent=1)
    (out / "xc_rows.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
