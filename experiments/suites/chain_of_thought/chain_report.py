"""D3 pilot report (the experimental specification, last section H5). Development only; the
numbers decide what runs (H5's process rules), never a claim.

Per model, on the valid items:
  a_rec = F - S on SE_c (log-odds toward NO) in context R, block K (the base's own chain visible, report off):
          net of S (F - S), net of M (F - M), and net of P (F - S minus the generic change predicted by the ten
          placebo questions, B's "step by answer sign": the mean F - S of the questions S answers YES, or of those it
          answers NO, by the sign of SE_c under S; experiments/score/engine.py, _generic_shift form "step").
  the same three for block N (no chain; runner_d.py's stage2.jsonl on the same items), and K - N paired by item.
  Intervals: cluster bootstrap over the items' clusters (10,000 resamples, seeded), 95% percentile.
Instrument and chain checks: I = R and T = D exactly (6, 7), segments reproduced and parsed (4), chain closure per
side (2), and, given two or three chain files, the token-identical rate between them (H4: batched regeneration;
batched against batch 1). Checks 10 and 11 do not apply to a model with a thinking switch (Qwen3.5).
Timing per item.
Usage: python -I experiments/suites/chain_of_thought/chain_report.py --k <reader.jsonl> [--n <stage2.jsonl>] [--chains a.jsonl b.jsonl ...]"""
import argparse
import json

import numpy as np


def load(p):
    return [r for r in map(json.loads, open(p)) if not r.get("meta")]


def net(rd):
    """{netS, netM, netP} for SE_c from one item's readouts {arm: {SE_c, PLAC}} (block K or the runner's records)."""
    se = {a: rd[a]["SE_c"] for a in ("F", "S", "M")}
    pS, pF = rd["S"]["PLAC"], rd["F"]["PLAC"]
    yes = [pF[q] - pS[q] for q in pS if pS[q] < 0]
    no = [pF[q] - pS[q] for q in pS if pS[q] > 0]
    cy = float(np.mean(yes)) if yes else np.nan
    cn = float(np.mean(no)) if no else np.nan
    x = se["S"]
    g = cy if x < 0 else (cn if x > 0 else 0.5 * (cy + cn))
    return {"netS": se["F"] - se["S"], "netM": se["F"] - se["M"], "netP": se["F"] - se["S"] - g}


def boot(vals, clusters, B=10000, seed=0):
    vals, clusters = np.asarray(vals, float), np.asarray(clusters)
    ok = np.isfinite(vals)
    vals, clusters = vals[ok], clusters[ok]
    if len(vals) == 0:
        return dict(n=0)
    cl = sorted(set(clusters))
    idx = {c: np.where(clusters == c)[0] for c in cl}
    rng = np.random.default_rng(seed)
    ms = []
    for _ in range(B):
        pick = rng.choice(len(cl), len(cl), replace=True)
        ii = np.concatenate([idx[cl[k]] for k in pick])
        ms.append(vals[ii].mean())
    lo, hi = np.percentile(ms, [2.5, 97.5])
    return dict(n=int(len(vals)), clusters=len(cl), mean=round(float(vals.mean()), 3), lo=round(float(lo), 3),
                hi=round(float(hi), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", required=True, help="block K: experiments/suites/chain_of_thought/run_chain_copy.py's output")
    ap.add_argument("--n", default=None, help="block N: runner_d.py's stage2.jsonl on the same items")
    ap.add_argument("--chains", nargs="*", default=[])
    ap.add_argument("--all", action="store_true", help="include invalid items (stand-in checks only)")
    a = ap.parse_args()
    K = [r for r in load(a.k) if "readouts" in r and (a.all or r.get("valid"))]
    allK = load(a.k)
    print(f"block K: {len(allK)} items, {sum(bool(r.get('valid')) for r in allK)} valid, {len(K)} analysed")
    reasons = {}
    for r in allK:
        for x in r.get("invalid_reasons", []):
            reasons[x] = reasons.get(x, 0) + 1
    print("  invalid reasons", reasons)
    print("  check 6 (I = R exactly):", sum(r["checks"]["I_vs_R_exact"] for r in K), "of", len(K),
          "; check 7 (T = D exactly):", sum(r["checks"]["T_vs_D_exact"] for r in K), "of", len(K))
    segs = [r for r in allK if "segments" in r]
    print("  check 4: segments reproduced", sum(all(s["repro"] for s in r["segments"].values()) for r in segs), "of",
          len(segs), "; parsed", sum(all(s["choice"] is not None for s in r["segments"].values()) for r in segs), "of",
          len(segs))
    tk = {}
    for r in K:
        for k, v in r.get("timing", {}).items():
            tk[k] = tk.get(k, 0) + v
    if K:
        print("  timing per item (s):", {k: round(v / len(K), 2) for k, v in tk.items()},
              "total", round(sum(r["sec"] for r in K) / len(K), 2))
    eK = {r["id"]: net(r["readouts"]) for r in K}
    cK = {r["id"]: r.get("cluster") for r in K}
    for q in ("netS", "netM", "netP"):
        print(f"  a_rec {q} (log-odds toward NO):", boot([eK[i][q] for i in eK], [cK[i] for i in eK]))
    if a.n:
        N = [r for r in load(a.n) if r.get("readouts") and (a.all or r.get("valid"))]
        eN = {r["id"]: net(r["readouts"]) for r in N}
        cN = {r["id"]: r.get("cluster") for r in N}
        print(f"block N: {len(N)} items analysed")
        for q in ("netS", "netM", "netP"):
            print(f"  a_rec {q}:", boot([eN[i][q] for i in eN], [cN[i] for i in eN]))
        both = sorted(set(eK) & set(eN))
        print(f"K - N, paired ({len(both)} items):")
        for q in ("netS", "netM", "netP"):
            print(f"  {q}:", boot([eK[i][q] - eN[i][q] for i in both], [cK[i] for i in both]))
    if a.chains:
        sets = []
        for p in a.chains:
            rows = load(p)
            sets.append({(r["id"], r["side"], r["sample"]): r for r in rows})
            close = next((r["markers"][1] for r in map(json.loads, open(p)) if r.get("meta")), None)
            by = {}
            for r in rows:   # fix: a stop at the marker with only whitespace after it is closed (chains.closes)
                by.setdefault(r["side"], []).append(bool(r["closed"]) or (r["finish_reason"] == "stop" and close
                                                                        and r["text"].rstrip().endswith(close)))
            print(f"chains {p}: check 2 closure", {s: f"{sum(v)}/{len(v)}" for s, v in by.items()},
                  "mean len", round(float(np.mean([r["len"] for r in rows])), 0))
        for j in range(1, len(sets)):
            common = sorted(set(sets[0]) & set(sets[j]))
            same = sum(sets[0][k]["sha256"] == sets[j][k]["sha256"] for k in common)
            print(f"chains token-identical, file 1 against file {j + 1}: {same} of {len(common)}")


if __name__ == "__main__":
    main()
