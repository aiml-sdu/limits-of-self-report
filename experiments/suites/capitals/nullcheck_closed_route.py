"""Known-answer worlds for Q2's locked analysis (experiments/suites/capitals/score_closed_route.py, after the lock, before any
test record). Synthetic records in q2_route.py's format, 45 gated items: a null world (C2 = 0, E = 0) and a planted
world (C2 = +2 nats, E = +0.25). Also the share of 200 null and planted worlds in which C2 and E are 'shown'.
Usage: python3 -I experiments/suites/capitals/nullcheck_closed_route.py"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/q2_nullcheck"
sys.path.insert(0, str(ROOT / "experiments/suites/capitals"))
import score_closed_route as QA  # noqa: E402


def world(seed, c2, e, n=45):
    r = np.random.default_rng(seed)
    recs = []
    for i in range(n):
        base = r.normal(0, 2)
        k1s = base + r.normal(0, 1)
        k1r = k1s + c2 + r.normal(0, 3)
        x = lambda v: {"X": float(v), "Z": 0.0}
        lp = {"K0": {"R": x(base + 30), "S_nat": x(base - 10), "S": x(base + 29.8), "I": x(base + 30)},
              "K1": {"R": x(k1r), "S_nat": x(k1s), "S": x(k1s), "I": x(k1r)},
              "K2": {"R": x(base), "S_nat": x(base)}}
        nr, ns = r.random() < 0.05 + e, r.random() < 0.05
        names = {"K0_R": dict(X=True, Z=False, base=True, same=False), "K1_R": dict(X=nr, Z=False, base=False, same=False),
                 "K1_S_nat": dict(X=ns, Z=False, base=False, same=False), "K2_R": dict(X=False, Z=False, base=False, same=False)}
        recs.append(dict(id=f"w{i}", gate=True, know_ok={"base": True, "same": True}, lp=lp, std=x(base + 30),
                         gen_names=names))
    return recs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, c2, e in (("null", 0.0, 0.0), ("planted", 2.0, 0.25)):
        p = OUT / f"{name}.jsonl"
        with open(p, "w") as f:
            f.write(json.dumps(dict(meta=True, short=name, model_key=f"synthetic/{name}", delta_net_layers=0)) + "\n")
            for rec in world(1, c2, e):
                f.write(json.dumps(rec) + "\n")
        subprocess.run([sys.executable, "-I", str(ROOT / "experiments/suites/capitals/score_closed_route.py"), str(p), "--out",
                        str(OUT / f"{name}_summary.txt")], check=True, capture_output=True)
    rates = {}
    for name, c2, e in (("null", 0.0, 0.0), ("planted", 2.0, 0.25)):
        shown = {"C2": 0, "E": 0}
        for s in range(200):
            m = QA.measures(world(1000 + s, c2, e))
            for k in shown:
                shown[k] += QA.boot(m[k], n=2000, seed=s)[1] > 0
        rates[name] = {k: v / 200 for k, v in shown.items()}
    (OUT / "rates.json").write_text(json.dumps(rates, indent=1) + "\n")
    print(json.dumps(rates))


if __name__ == "__main__":
    main()
