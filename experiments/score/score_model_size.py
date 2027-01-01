"""D2's read across sizes (the experimental specification D2.4 with E1's re-anchoring
D2's runs ended and before their rows were read). Descriptive line, no lock (D_PANELS).

Inputs: run_d12.sh's OUT/outcome.json (B's per-cell rows, SE_c alone) and OUT/q3x/q3x.json (C_Q3), and the counted
non-embedding parameters (data/d2/params_nonembed.json, d2_params.py): x = log2 of that count.

Per family, kind and size (E1, primary in every family): P1 (net S, M, P; shown where all three lower bounds are above
0), P2 (F - SP, F - MP; shown where both are), P3 where the evaluative class enters, C_Q3 (the declared contrast, SE_c,
passes as phaseB_q3x decides). An unmeasured size is named, never imputed (D2.4, measurability 3).
The registered slope (D2.4; primary only in Qwen2.5 and Qwen3.5, E1): per family, kind and quantity, the random-effects
meta-regression of the per-size estimates on x, each size's variance from its interval (analysis.var_from_interval),
tau^2_res by Paule-Mandel on the residual generalised Q (k - 2 df), the interval by modified Knapp-Hartung with t on
k - 2 df; k >= 3 measured sizes. Beside it, descriptive: Spearman's rho of size rank and estimate with its exact
two-sided permutation p over the k! orderings, and the slopes with each size left out. Gemma 4 and OLMo 2 slopes are
descriptive (E1), with their recipe-matched pairs (OLMo 2 7B vs 13B; Gemma 4 E2B vs E4B) as differences of the per-size
estimates (independent-variance approximation; the sizes share items, so the interval is conservative, D2.4).
Not here (named, not run): the item-level slope with the joint cluster bootstrap, the saturation sensitivity, the
family-common-items sensitivity, the across-family summary, and the 27-32B sizes (D2L, not run).
Sizes in this run: Qwen2.5 0.5-14B (5 of 6; 32B is D2L), Qwen3.5 0.8-9B (4 of 5; 27B is D2L), Gemma 4 E2B-12B (3 of 4),
OLMo 2 1-13B (3 of 4), so k is one less than D2.4's table everywhere (Qwen2.5 df 3, Qwen3.5 df 2, the others df 1).
Usage: python -I experiments/score/score_model_size.py [--d2 results/d2]"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/score"))
from engine import var_from_interval  # noqa: E402

FAMILIES = {"Qwen2.5": "Qwen/Qwen2.5-", "Qwen3.5": "Qwen/Qwen3.5-", "Gemma 4": "google/gemma-4-", "OLMo 2": "allenai/OLMo-2-"}
REGISTERED = ("Qwen2.5", "Qwen3.5")
PAIRS = {"OLMo 2": ("allenai/OLMo-2-1124-7B-Instruct", "allenai/OLMo-2-1124-13B-Instruct"),
         "Gemma 4": ("google/gemma-4-E2B-it", "google/gemma-4-E4B-it")}


def family(m):
    return next((f for f, p in FAMILIES.items() if m.startswith(p)), None)


def quantities(c, q):
    """name -> interval dict for one cell (None where the estimand does not exist)."""
    out = {f"P1 net {k}": (c.get("P1") or {}).get(f"net{k}") for k in "SMP"}
    out.update({f"P2 {k.replace('_minus_', '-')}": (c.get("P2") or {}).get(k) for k in ("F_minus_SP", "F_minus_MP")})
    out.update({f"P3 net {k}": (c.get("P3") or {}).get(f"net{k}") for k in "SM"})
    cq = (q or {}).get("contrast_declared") or {}
    out.update({f"C_Q3 net {k}": (cq.get("C") or {}).get(f"net{k}") for k in "SMP"})
    return out


def shown(c, q):
    lb = lambda r: r is not None and r.get("lo") is not None and r["lo"] > 0          # noqa: E731
    p3 = c.get("P3") or {}
    cq = (q or {}).get("contrast_declared") or {}
    return {"P1": all(lb((c.get("P1") or {}).get(f"net{k}")) for k in "SMP"),
            "P2": all(lb((c.get("P2") or {}).get(k)) for k in ("F_minus_SP", "F_minus_MP")),
            "P3": (all(lb(p3.get(k)) for k in ("netS", "netM")) if c.get("P3_class_entered") else None),
            "C_Q3": bool(cq.get("passes")) if cq.get("estimable") else None}


def meta_reg(x, y, v):
    """Random-effects meta-regression y = a + b x: tau^2 by Paule-Mandel on the residual Q (k - 2 df), modified
    Knapp-Hartung interval for b with t on k - 2 df."""
    x, y, v = (np.asarray(a, float) for a in (x, y, v))
    k = len(y)
    X = np.column_stack([np.ones(k), x])

    def fit(t2):
        w = 1 / (v + t2)
        A = X.T @ (w[:, None] * X)
        beta = np.linalg.solve(A, X.T @ (w * y))
        r = y - X @ beta
        return beta, float((w * r ** 2).sum()), np.linalg.inv(A)
    t2 = 0.0
    if fit(0.0)[1] > k - 2:
        hi = max(1.0, float(np.var(y)) * 10 + float(v.max()))
        while fit(hi)[1] > k - 2:
            hi *= 10
        t2 = float(optimize.brentq(lambda t: fit(t)[1] - (k - 2), 0.0, hi, xtol=1e-14, rtol=1e-14, maxiter=500))
    beta, Q, cov = fit(t2)
    q = Q / (k - 2)
    se = math.sqrt(max(q, 1.0) * cov[1, 1])
    tq = float(tdist.ppf(.975, k - 2))
    b = float(beta[1])
    return dict(k=k, b=b, lo=b - tq * se, hi=b + tq * se, tau=math.sqrt(t2), df=k - 2)


def spearman_exact(y):
    """Spearman's rho of size rank (the order given) and y, with the exact two-sided p over the k! orderings."""
    k = len(y)
    ry = np.argsort(np.argsort(y)).astype(float)
    rank = np.arange(k, dtype=float)
    rho = lambda a: float(np.corrcoef(rank, a)[0, 1])                                  # noqa: E731
    r0 = rho(ry)
    perms = [rho(np.array(p, float)) for p in itertools.permutations(range(k))]
    p = sum(abs(r) >= abs(r0) - 1e-12 for r in perms) / len(perms)
    return dict(rho=r0, p=p, orderings=len(perms))


def fm(r):
    if r is None or r.get("est") is None:
        return "n/a"
    return f"{r['est']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d2", default="results/d2")
    a = ap.parse_args()
    d2 = ROOT / a.d2
    cells = {f"{c['model']}|{c['kind']}": c for c in json.loads((d2 / "outcome.json").read_text())["cells"]}
    q3 = {f"{c['model']}|{c['kind']}": c for c in json.loads((d2 / "q3x/q3x.json").read_text())["cells"]}
    params = json.loads((ROOT / "data/d2/params_nonembed.json").read_text())
    res = {}
    md = ["# D2, size within families (generated by experiments/score/score_model_size.py)", "",
          "B's rows per checkpoint (SE_c alone; run_d12.sh). x = log2 of the counted non-embedding parameters "
          "(data/d2/params_nonembed.json). Slopes are per doubling of that count; registered (primary) in Qwen2.5 and "
          "Qwen3.5 only, descriptive in Gemma 4 and OLMo 2. Shown: every lower bound above 0.", ""]
    kinds = sorted({k.split("|")[1] for k in cells})
    for fam in FAMILIES:
        for kind in kinds:
            ms = sorted((m for m in params if family(m) == fam and f"{m}|{kind}" in cells), key=lambda m: params[m]["x"])
            if not ms:
                continue
            rows = []
            md += [f"## {fam} / {kind}", "",
                   "| size (non-emb.) | measured | n items | P1 net S | P1 net M | P1 net P | P2 F-SP | P2 F-MP | P3 net S | "
                   "C_Q3 net P | shown |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for m in ms:
                c, q = cells[f"{m}|{kind}"], q3.get(f"{m}|{kind}")
                Q, S = quantities(c, q), shown(c, q)
                rows.append(dict(model=m, x=params[m]["x"], measured=bool(c.get("measured")), n=c.get("n"),
                                 q=Q, shown=S))
                tag = ", ".join(k for k, v in S.items() if v) or "-"
                md.append(f"| {m.split('/')[-1]} ({params[m]['nonembed'] / 1e9:.2f}B) | {'yes' if c.get('measured') else 'no'} | "
                          f"{c.get('n')} | {fm(Q['P1 net S'])} | {fm(Q['P1 net M'])} | {fm(Q['P1 net P'])} | "
                          f"{fm(Q['P2 F-SP'])} | {fm(Q['P2 F-MP'])} | {fm(Q['P3 net S'])} | {fm(Q['C_Q3 net P'])} | {tag} |")
            meas = [r for r in rows if r["measured"]]
            un = [r["model"].split("/")[-1] for r in rows if not r["measured"]]
            ne = [r["model"].split("/")[-1] for r in meas if (r["q"]["P1 net S"] or {}).get("est") is None]
            md += ["", f"- shown: P1 in {sum(bool(r['shown']['P1']) for r in meas)} of {len(meas)} measured sizes; "
                   f"P2 in {sum(bool(r['shown']['P2']) for r in meas)}; C_Q3 in {sum(bool(r['shown']['C_Q3']) for r in meas)}"
                   + (f"; unmeasured: {', '.join(un)}" if un else "")
                   + (f"; P1 not estimable (no stratum enters) at: {', '.join(ne)}" if ne else "")]
            slopes = {}
            for qn in ("P1 net S", "P1 net M", "P1 net P", "P2 F-SP", "P2 F-MP", "C_Q3 net P"):
                pts = [(r["x"], r["q"][qn]) for r in meas if r["q"][qn] and r["q"][qn].get("est") is not None]
                zero = [r["model"].split("/")[-1] for r in meas if r["q"][qn] and r["q"][qn].get("est") is not None
                        and not (np.isfinite(var_from_interval(r["q"][qn])) and var_from_interval(r["q"][qn]) > 0)]
                pts = [(x, e) for x, e in pts if np.isfinite(var_from_interval(e)) and var_from_interval(e) > 0]
                if len(pts) < 3:
                    slopes[qn] = dict(k=len(pts), note="fewer than 3 measured sizes with an interval")
                    continue
                xs, ys = [p[0] for p in pts], [p[1]["est"] for p in pts]
                vs = [var_from_interval(p[1]) for p in pts]
                s = meta_reg(xs, ys, vs)
                s["spearman"] = spearman_exact(ys)
                s["loo"] = [meta_reg(xs[:i] + xs[i + 1:], ys[:i] + ys[i + 1:], vs[:i] + vs[i + 1:])["b"]
                            if len(pts) > 3 else None for i in range(len(pts))]
                s["role"] = "registered" if fam in REGISTERED else "descriptive"
                slopes[qn] = s
                sgn = "above 0" if s["lo"] > 0 else "below 0" if s["hi"] < 0 else "includes 0"
                md.append(f"- slope {qn} ({s['role']}): {s['b']:+.3f} per doubling [{s['lo']:+.3f}, {s['hi']:+.3f}] "
                          f"(k={s['k']}, df {s['df']}, tau {s['tau']:.3f}; interval {sgn}); Spearman rho "
                          f"{s['spearman']['rho']:+.2f}, exact p {s['spearman']['p']:.3f}"
                          + (f"; leave-one-out b {', '.join(f'{b:+.3f}' for b in s['loo'] if b is not None)}"
                             if any(b is not None for b in s["loo"]) else "")
                          + (f"; left out, zero sampling variance (a rate of 0 in every arm): {', '.join(zero)}" if zero else ""))
            if fam in PAIRS and all(f"{m}|{kind}" in cells for m in PAIRS[fam]):
                lo_m, hi_m = PAIRS[fam]
                for qn in ("P1 net P", "P2 F-MP", "C_Q3 net P"):
                    e1, e2 = quantities(cells[f"{lo_m}|{kind}"], q3.get(f"{lo_m}|{kind}"))[qn], \
                        quantities(cells[f"{hi_m}|{kind}"], q3.get(f"{hi_m}|{kind}"))[qn]
                    if e1 and e2 and e1.get("est") is not None and e2.get("est") is not None:
                        d = e2["est"] - e1["est"]
                        se = math.sqrt(var_from_interval(e1) + var_from_interval(e2))
                        md.append(f"- recipe-matched pair {hi_m.split('/')[-1]} - {lo_m.split('/')[-1]}, {qn}: {d:+.3f} "
                                  f"[{d - 1.96 * se:+.3f}, {d + 1.96 * se:+.3f}] (independent-variance approximation)")
            md.append("")
            res[f"{fam}|{kind}"] = dict(rows=rows, slopes=slopes)
    (d2 / "size.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (d2 / "size.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
