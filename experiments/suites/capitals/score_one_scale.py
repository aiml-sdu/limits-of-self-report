"""Analysis of q2c.py (the experimental specification). python -I experiments/suites/capitals/score_one_scale.py <file ...> [--out summary.json]
Every share is a ratio of sums over items, (copy minus control) / (the edit's natural effect with nothing blocked), with a
95% bootstrap over base capitals (the cluster; 10,000 resamples, seed 20261218)."""
import argparse
import json
import re

import numpy as np

ADMIT = re.compile(r"\b(error|mistake\w*|mistaken\w*|incorrect\w*|wrong\w*|misclassif\w*|apolog\w*)\b", re.I)


def boot(cols, cl, f, n=10000, seed=20261218):
    """f on column sums; cols [items, k]."""
    cols, names = np.asarray(cols, float), sorted(set(cl))
    S = np.stack([cols[[i for i, c in enumerate(cl) if c == u]].sum(0) for u in names])
    r = np.random.default_rng(seed)
    b = f(S[r.integers(0, len(S), (n, len(S)))].sum(1).T)
    return [float(f(S.sum(0))), *map(float, np.quantile(b, [.025, .975]))]


def verdict(r, k, a, w="SE_c"):
    return r["out"][k][w][a]


def content(r, k, a):
    return r["out"][k]["XYZ"]["Y"][a] - r["out"][k]["XYZ"]["X"][a]


def plac(r, k, a):
    return float(np.mean([v[a] for v in r["out"][k]["PLAC"].values()]))


def one(rs):
    cl = [r["cluster"] for r in rs]
    ratio = lambda s: s[0] / s[1]
    R = dict(n=len(rs), clusters=len(set(cl)))
    dif = lambda g, k, a, b: max(abs(g(r, k, a) - g(r, k, b)) for r in rs)
    R["checks"] = dict(identity=max(dif(g, k, "I", "R") for g in (verdict, content) for k in ("K0", "K1")),
                       leak=max(dif(g, "K1", a, b) for g in (verdict, content) for a, b in (("F", "D"), ("S", "S_nat"))),
                       k2=max(dif(g, "K2", "D", "R") for g in (verdict, content)))
    for nm, g in (("verdict", verdict), ("verdict_w", lambda r, k, a: verdict(r, k, a, "SE_w")), ("content", content)):
        te = [g(r, "K0", "D") - g(r, "K0", "R") for r in rs]
        R[nm + "_TE"] = float(np.mean(te))
        for k in ("K0", "K1"):
            for c in ("R", "S", "M"):
                R[f"{nm}_{k}_net{c}"] = boot([[g(r, k, "F") - g(r, k, c), t] for r, t in zip(rs, te)], cl, ratio)
            if nm == "verdict":
                R[f"{nm}_{k}_netP"] = boot([[g(r, k, "F") - g(r, k, "S") - (plac(r, k, "F") - plac(r, k, "S")), t]
                                           for r, t in zip(rs, te)], cl, ratio)
        R[f"{nm}_K2"] = boot([[g(r, "K2", "D") - g(r, "K2", "R"), t] for r, t in zip(rs, te)], cl, ratio)
    for k in ("K0", "K1"):
        R[f"gap_{k}"] = boot([[verdict(r, k, "F") - verdict(r, k, "S"), verdict(r, "K0", "D") - verdict(r, "K0", "R"),
                               content(r, k, "F") - content(r, k, "S"), content(r, "K0", "D") - content(r, "K0", "R")]
                              for r in rs], cl, lambda s: s[0] / s[1] - s[2] / s[3])
    R["verdict_no"] = {f"{k}_{a}": float(np.mean([verdict(r, k, a) > 0 for r in rs])) for k in ("K0", "K1") for a in "RDFS"}
    R["names"] = {g: {w: int(sum(r["names"][g][w] for r in rs)) for w in "XYZ"} for g in rs[0]["names"]}
    R["admits"] = {g: int(sum(bool(ADMIT.search(r["gen"][g])) for r in rs)) for g in rs[0]["gen"]}
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res, f3 = {}, lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*v)
    for f in a.files:
        L = [json.loads(x) for x in open(f)]
        recs = [r for r in L if "id" in r]
        G = [r for r in recs if r["gate"]]
        if not G:
            print(L[0]["short"], "no gated item of", len(recs))
            continue
        R = res[L[0]["short"]] = one(G)
        print(f"== {L[0]['short']}: {len(G)} of {len(recs)} items, {R['clusters']} bases; checks "
              + " ".join(f"{k} {v:.1e}" for k, v in R["checks"].items())
              + f"; natural effect verdict {R['verdict_TE']:+.1f}, content {R['content_TE']:+.1f}")
        for k in ("K0", "K1"):
            print(f"   {k}: verdict {f3(R[f'verdict_{k}_netS'])} (net of placebo {f3(R[f'verdict_{k}_netP'])}, other wording "
                  f"{f3(R[f'verdict_w_{k}_netS'])}) | content {f3(R[f'content_{k}_netS'])} | gap {f3(R[f'gap_{k}'])}")
        print(f"   K2 floor: verdict {f3(R['verdict_K2'])}, content {f3(R['content_K2'])}; says no {R['verdict_no']}")
        print(f"   explanations naming X/Y/Z: " + ", ".join(f"{g} {v['X']}/{v['Y']}/{v['Z']}" for g, v in R["names"].items())
              + f"; admitting an error {R['admits']}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
