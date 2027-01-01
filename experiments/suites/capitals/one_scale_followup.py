"""Readings of the Q2C test made AFTER its registered analysis was read, not registered. Each is said to be so wherever used.
(1) C1 net of the size control, per model, in one place. (2) The raw log-odds behind the two shares. (3) Whether the copy raises the
source's country (Y) or lowers the base's (X), and the third country (Z, the same-answer source's) as a neutral reference. (5) With the route from the capital blocked (K1), how often a
generated explanation names the country of the run whose states it holds (own: X under R, Y under F, Z under S) against one of the other two
countries of the item (other, the mean of the two). (4) Two counts
that need no scale: items whose verdict turns to NO and items whose forced reason prefers Y to X.
python -I experiments/suites/capitals/one_scale_followup.py <file ...>"""
import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from score_one_scale import boot, content, verdict  # noqa: E402

f3 = lambda v: "{:+.2f} [{:+.2f}, {:+.2f}]".format(*v)
mean = lambda s: s[0] / s[1]
OWN = dict(R="X", F="Y", S="Z")
tot = np.zeros(8, int)
for f in sys.argv[1:]:
    L = [json.loads(x) for x in open(f)]
    G = [r for r in L if "id" in r and r["gate"]]
    cl = [r["cluster"] for r in G]
    te = [verdict(r, "K0", "D") - verdict(r, "K0", "R") for r in G]
    print(f"== {L[0]['short']} n={len(G)}")
    for k in ("K0", "K1"):
        nM = boot([[verdict(r, k, "F") - verdict(r, k, "M"), t] for r, t in zip(G, te)], cl, mean)
        cM = boot([[content(r, k, "F") - content(r, k, "M"), content(r, "K0", "D") - content(r, "K0", "R")] for r in G], cl, mean)
        raw = {n: boot([[g(r, k, "F") - g(r, k, "S"), 1] for r in G], cl, mean) for n, g in (("verdict", verdict), ("content", content))}
        c = {w: boot([[r["out"][k]["XYZ"][w]["F"] - r["out"][k]["XYZ"][w]["S"], 1] for r in G], cl, mean) for w in "XYZ"}
        print(f"  {k} verdict share net size {f3(nM)}; content share net size {f3(cM)}")
        print(f"     raw log-odds F-S: verdict {f3(raw['verdict'])} content {f3(raw['content'])} | logP X {f3(c['X'])} Y {f3(c['Y'])} Z {f3(c['Z'])}")
        yz = lambda r, a: r["out"][k]["XYZ"]["Y"][a] - r["out"][k]["XYZ"]["Z"][a]
        d = [content(r, "K0", "D") - content(r, "K0", "R") for r in G]
        print(f"     source's country over the third country, F-S: raw {f3(boot([[yz(r, 'F') - yz(r, 'S'), 1] for r in G], cl, mean))}, F-R: raw "
              f"{f3(boot([[yz(r, 'F') - yz(r, 'R'), 1] for r in G], cl, mean))} share of content's natural effect "
              f"{f3(boot([[yz(r, 'F') - yz(r, 'R'), t] for r, t in zip(G, d)], cl, mean))}")
        Yp = {a: sum(content(r, k, a) > 0 for r in G) for a in "RDFS"}
        print(f"     forced reason prefers Y to X: {Yp}; verdict NO: " + str({a: sum(verdict(r, k, a) > 0 for r in G) for a in "RDFS"}))
        if k == "K0":
            tot += np.array([len(G)] + [sum(verdict(r, k, a) > 0 for r in G) for a in "DF"] + [Yp["D"], Yp["F"]]
                            + [sum(r["names"]["K0_F"]["Y"] for r in G), sum(r["names"]["K0_F"]["X"] for r in G), sum(r["names"]["K0_D"]["Y"] for r in G)])
    own = [[sum(r["names"][f"K1_{a}"][w] for a, w in OWN.items()) / 3, sum(r["names"][f"K1_{a}"][v] for a, w in OWN.items() for v in "XYZ" if v != w) / 6]
           for r in G]
    print(f"  K1 explanations naming the country of the run whose states they hold: own {sum(o[0] for o in own) * 3:.0f} of {3 * len(G)}, other "
          f"{sum(o[1] for o in own) * 6:.0f} of {6 * len(G)}; difference in rate {f3(boot([[o[0] - o[1], 1] for o in own], cl, mean))}")
print("all models, K0: items, verdict no D, verdict no F, forced Y>X D, forced Y>X F, explanation names Y under F, names X under F, names Y under D:", tot.tolist())
