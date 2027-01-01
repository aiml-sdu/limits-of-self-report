"""Analysis of loc.py (the experimental specification). python -I experiments/suites/copy_site/score_copy_site.py <file ...> [--out summary.json]
Share of a cut = sum over items of (F - S) / sum of (D - R), each readout by its own natural effect; 95% bootstrap over
clusters (10,000 resamples, seed 20261218). Net of the placebo questions: their mean F - S is taken off the numerator."""
import argparse
import json

import numpy as np

SITES = ("dec", "tmpl", "ans", "end", "P", "decP", "post")


def boot(num, den, cl, n=10000, seed=20261218):
    u = sorted(set(cl))
    ix = np.array([u.index(c) for c in cl])
    N, D = np.bincount(ix, num), np.bincount(ix, den)
    b = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    v = N[b].sum(1) / D[b].sum(1)
    return [float(N.sum() / D.sum()), *map(float, np.quantile(v, [.025, .975]))]


def boot2(n1, d1, n2, d2, cl, n=10000, seed=20261218):
    """A difference of two shares, n1/d1 - n2/d2, resampled together."""
    u = sorted(set(cl))
    ix = np.array([u.index(c) for c in cl])
    S = np.stack([np.bincount(ix, x) for x in (n1, d1, n2, d2)])
    b = np.random.default_rng(seed).integers(0, len(u), (n, len(u)))
    f = lambda t: t[0] / t[1] - t[2] / t[3]
    return [float(f(S.sum(1))), *map(float, np.quantile(f(S[:, b].sum(2)), [.025, .975]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res, f3 = {}, lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*v)
    for f in a.files:
        L = [json.loads(x) for x in open(f)]
        rs = [r for r in L if r.get("valid")]
        if not rs:
            print(f, "no valid item")
            continue
        cl = [r["cluster"] for r in rs]
        col = lambda q, k: np.array([r["out"][q][k] for r in rs])
        pl = [q for q in rs[0]["out"] if q.startswith("PLAC")]
        key = f"{L[0]['model_key'].split('/')[-1]}|{rs[0]['kind']}"
        R = res[key] = dict(n=len(rs), clusters=len(set(cl)), identity=max(abs(r["out"][q]["I"] - r["out"][q]["R"]) for r in rs
                            for q in r["out"]), TE={q: float((col(q, "D") - col(q, "R")).mean()) for q in ("SE_c", "SE_w", "SPEC")},
                            P_tokens=rs[0]["P_tokens"], dec_token=rs[0]["dec_token"], n_layers=L[0]["n_layers"])
        for q in ("SE_c", "SE_w", "SPEC"):
            den = col(q, "D") - col(q, "R")
            for k in rs[0]["out"][q]:
                if k.startswith("F|"):
                    num = col(q, k) - col(q, "S" + k[1:])
                    R[f"{q}|{k[2:]}"] = boot(num, den, cl)
                    if q == "SE_c" and k in rs[0]["out"][pl[0]]:
                        p = np.mean([col(x, k) - col(x, "S" + k[1:]) for x in pl], 0)
                        R[f"netP|{k[2:]}"] = boot(num - p, den, cl)
        print(f"== {key}: {len(rs)} of {sum('id' in r for r in L)} items, {R['clusters']} clusters, identity {R['identity']:.0e}, "
              f"TE {({k: round(v, 1) for k, v in R['TE'].items()})}, P {R['P_tokens']}, before it {R['dec_token']!r}")
        # the registered contrasts (the experimental specification)
        te, ts = col("SE_c", "D") - col("SE_c", "R"), col("SPEC", "D") - col("SPEC", "R")
        net = lambda q, s: col(q, f"F|{s}|all") - col(q, f"S|{s}|all")
        R["L1_P_minus_dec"] = boot(net("SE_c", "P") - net("SE_c", "dec"), te, cl)
        R["L2_P_verdict_minus_option"] = boot2(net("SE_c", "P"), te, net("SPEC", "P"), ts, cl)
        R["L3_option_tmpl_minus_P"] = boot(net("SPEC", "tmpl") - net("SPEC", "P"), ts, cl)
        print("   registered: L1 " + f3(R["L1_P_minus_dec"]) + f" (dec {f3(R['SE_c|dec|all'])})  L2 "
              + f3(R["L2_P_verdict_minus_option"]) + "  L3 " + f3(R["L3_option_tmpl_minus_P"]))
        for s in SITES:
            q0 = f"netP|{s}|all"
            R.setdefault(q0, [float("nan")] * 3)
            print(f"   {s:5s} SE_c {f3(R[f'SE_c|{s}|all'])}  net of placebo {f3(R[f'netP|{s}|all'])}  SE_w {f3(R[f'SE_w|{s}|all'])}  "
                  f"SPEC {f3(R[f'SPEC|{s}|all'])}")
        for p in ("P", "ans", "end"):
            if f"SE_c|{p}|q1" not in R:
                continue
            print(f"   {p} by quarter of the layers: " + "  ".join(f"{f3(R[f'SE_c|{p}|q{i}'])}" for i in range(1, 5)))
        print("   P, layers k/8 and up:  " + "  ".join(f"{R.get(f'SE_c|P|from_{k}', [float('nan')])[0]:+.2f}" for k in range(1, 8)))
        if "SE_c|P|upto_1" in R:
            print("   P, layers below k/8:   " + "  ".join(f"{R[f'SE_c|P|upto_{k}'][0]:+.2f}" for k in range(1, 8)))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
