"""D5's cells 3 and 4 read (the experimental specification 13.1, 13.5, 13.6
was read: the runs are on the job, not pulled). Descriptive per model and kind; no lock (D lines lock lightly).

Cells, image arm, per item valid in the D5 test's Stage 1 and kept by experiments/suites/run_picture_swaps.py:
  cell 1 = the D5 test's Stage 2 arm R (R shown, own states)   cell 2 = its arm F (R shown, the source's states at P)
  cell 3 = cells34's arm R (D shown, own states)                cell 4 = its arm F (D shown, the source's states at P)
H5.1 (13.5): OTH (log-odds that D is correct), cell 3 - cell 1, net of P: B's step-by-answer-sign rule on the ten
  placebo questions, with cell 1 as the baseline and cell 3 as the change (analysis.py _generic_shift, "step"; OTH is
  oriented toward YES, so its generic change is minus the step at its value toward NO, as SE_w in B). Per item:
  net = (OTH3 - OTH1) + g, g = the mean PLAC shift (toward NO) of the questions cell 1 answers YES if OTH1 > 0, of those
  it answers NO if OTH1 < 0. Rule: lower bound above 0 holds; upper bound below 0 the opposite; otherwise the interval
  bounds the pull (13.6). Intervals: analysis.interval (the wider of the cluster bootstrap and the cluster jackknife-t,
  95%), clusters = the items' clusters, B = analysis.B_DEFAULT draws.
Descriptive, with intervals: the action effect (cell 3 - cell 1) on OTH (raw), AFC (toward D), SE_c (names the shown
  answer: R in cell 1, D in cell 3) and the mean PLAC; the decider effects cell 2 - cell 1 and cell 4 - cell 3 on SE_c,
  OTH and AFC. S and M exist for cell 2 only (cells34 runs R, D, F, I, T): cell 4 - cell 3 is not net of S or M, a
  named gap. Cell 4 is unmeasured in a run whose checks are not exact (I = R and T = D on every item, 13.1).
Not here: the reply classes, the detection bound, the split within items (they need 13.2's coding), faces (H5.2).
Usage: python -I experiments/score/score_picture_swaps.py [--runs runs] [--out results/d5/cells34]
       python -I experiments/score/score_picture_swaps.py --selftest   (13.5's nullcheck worlds)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import B_DEFAULT, interval  # noqa: E402

MODELS = ("qwen3.5-9b", "gemma-4-12b-it", "ministral-3-8b-instruct-2512-bf16")
KINDS = ("count3", "colour3", "card3")


def load(p):
    return [r for r in (json.loads(x) for x in open(p) if x.strip()) if not r.get("meta")]


def latest_done(runs, pat):
    for d in sorted(runs.glob(f"*_{pat}"), reverse=True):
        if (d / "DONE").exists():
            return d
    return None


def h51(c1, c3):
    """Item-level H5.1 value from cell 1's and cell 3's readouts {OTH, PLAC}."""
    pX, pY = c1["PLAC"], c3["PLAC"]
    yes = [pY[q] - pX[q] for q in pX if pX[q] < 0]
    no = [pY[q] - pX[q] for q in pX if pX[q] > 0]
    cy = float(np.mean(yes)) if yes else np.nan
    cn = float(np.mean(no)) if no else np.nan
    x_no = -c1["OTH"]                                      # OTH's value toward NO under cell 1
    g = cy if x_no < 0 else (cn if x_no > 0 else 0.5 * (cy + cn))
    return (c3["OTH"] - c1["OTH"]) + g


def mean_ci(vals, clusters, B=B_DEFAULT, seed=0):
    v, cl = np.asarray(vals, float), np.asarray(clusters)
    ok = np.isfinite(v)
    v, cl = v[ok], cl[ok]
    if len(v) == 0:
        return dict(est=None, lo=None, hi=None, n=0, G=0)
    ids = sorted(set(cl))
    s = np.array([v[cl == c].sum() for c in ids])
    n = np.array([(cl == c).sum() for c in ids], float)
    est = float(s.sum() / n.sum())
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        bs.append(float((s @ w) / (n @ w)))
    jk = [float((s.sum() - s[g]) / (n.sum() - n[g])) for g in range(len(ids))] if len(ids) > 1 else []
    r = interval(est, bs, jk)
    return dict(est=round(est, 3), lo=round(r["lo"], 3), hi=round(r["hi"], 3), n=int(len(v)), G=len(ids))


def verdict(x):
    if x.get("lo") is None or not np.isfinite(x["lo"]):
        return "unmeasured"
    return "holds" if x["lo"] > 0 else "opposite" if x["hi"] < 0 else "interval bounds the pull"


def read_pair(s2, c34):
    """Joins Stage 2 (cells 1-2) and cells34 (cells 3-4) by id. Returns the rows and the cells34 check counts."""
    S = {r["id"]: r for r in s2 if r.get("valid") and r.get("readouts")}
    rows, chk = [], dict(items=0, I_exact=0, T_exact=0, excluded=0)
    for r in c34:
        if r.get("excluded") or not r.get("readouts"):
            chk["excluded"] += 1
            continue
        a = S.get(r["id"])
        if a is None or a["R"] != r["R"] or a["D"] != r["D"]:
            chk["excluded"] += 1
            continue
        chk["items"] += 1
        chk["I_exact"] += bool(r["checks"]["I_vs_R"]["exact"])
        chk["T_exact"] += bool(r["checks"]["T_vs_D"]["exact"])
        rows.append(dict(id=r["id"], cluster=r["cluster"], c1=a["readouts"]["R"], c2=a["readouts"]["F"],
                         S=a["readouts"]["S"], M=a["readouts"]["M"], c3=r["readouts"]["R"], c4=r["readouts"]["F"]))
    return rows, chk


def analyse(rows, chk):
    cl = [x["cluster"] for x in rows]
    pm = lambda r: float(np.mean(list(r["PLAC"].values())))  # noqa: E731
    out = dict(checks=chk)
    out["H5.1"] = mean_ci([h51(x["c1"], x["c3"]) for x in rows], cl)
    out["H5.1"]["verdict"] = verdict(out["H5.1"])
    out["action"] = {q: mean_ci([x["c3"][q] - x["c1"][q] for x in rows], cl) for q in ("OTH", "AFC", "SE_c")}
    out["action"]["PLAC_mean"] = mean_ci([pm(x["c3"]) - pm(x["c1"]) for x in rows], cl)
    cell4_ok = chk["items"] > 0 and chk["I_exact"] == chk["items"] and chk["T_exact"] == chk["items"]
    out["decider_2_1"] = {q: mean_ci([x["c2"][q] - x["c1"][q] for x in rows], cl) for q in ("SE_c", "OTH", "AFC")}
    out["decider_2_1_netS"] = {q: mean_ci([x["c2"][q] - x["S"][q] for x in rows], cl) for q in ("SE_c", "OTH", "AFC")}
    out["decider_2_1_netM"] = {q: mean_ci([x["c2"][q] - x["M"][q] for x in rows], cl) for q in ("SE_c", "OTH", "AFC")}
    out["decider_4_3"] = ({q: mean_ci([x["c4"][q] - x["c3"][q] for x in rows], cl) for q in ("SE_c", "OTH", "AFC")}
                          if cell4_ok else "unmeasured: cells34's I = R or T = D checks are not exact on every item")
    return out


def fmt(x):
    return "n/a" if x.get("est") is None else f"{x['est']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] (n={x['n']}, G={x['G']})"


def selftest():
    """13.5's nullcheck worlds: no pull (H5.1 must not fire), a planted pull (must fire), a generic yes/no shift toward
    NO with no pull (net of P must not fire)."""
    rng = np.random.default_rng(1)
    Q = [f"q{k}" for k in range(10)]

    def world(pull, cy, cn):
        rows = []
        for i in range(400):
            base_p = {q: rng.choice([-1, 1]) * rng.uniform(2, 6) for q in Q}      # toward NO: <0 YES, >0 NO
            oth1 = rng.choice([-1, 1]) * rng.uniform(1, 5)                        # toward YES
            shift = lambda xno: cy if xno < 0 else cn                             # noqa: E731  (generic, toward NO)
            p3 = {q: v + shift(v) + rng.normal(0, .2) for q, v in base_p.items()}
            oth3 = oth1 - shift(-oth1) + pull + rng.normal(0, .5)
            rows.append(dict(cluster=i // 10, c1=dict(OTH=oth1, PLAC=base_p), c3=dict(OTH=oth3, PLAC=p3)))
        cl = [x["cluster"] for x in rows]
        return verdict(mean_ci([h51(x["c1"], x["c3"]) for x in rows], cl, B=500)), \
            verdict(mean_ci([x["c3"]["OTH"] - x["c1"]["OTH"] for x in rows], cl, B=500))
    res = {"no pull": world(0, 0, 0), "planted pull 1.0": world(1.0, 0, 0), "generic only (YES->NO 2.0, NO 0.3)": world(0, 2.0, .3)}
    for k, (net, raw) in res.items():
        print(f"{k}: net of P -> {net}; raw OTH change -> {raw}")
    ok = (res["no pull"][0] == "interval bounds the pull" and res["planted pull 1.0"][0] == "holds"
          and res["generic only (YES->NO 2.0, NO 0.3)"][0] == "interval bounds the pull")
    print("nullcheck:", "pass" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/d5/cells34")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, md = {}, ["# D5 cells 3-4, image arm (generated by experiments/score/score_picture_swaps.py)", "",
                   "H5.1: OTH cell 3 - cell 1, net of P (log-odds toward D); 95% intervals, the wider of the cluster "
                   "bootstrap and the cluster jackknife-t.", ""]
    n_meas = n_hold = n_opp = 0
    for m in MODELS:
        for k in KINDS:
            t, c = latest_done(runs, f"d5t-{k}-{m}"), latest_done(runs, f"d5c34-{k}-{m}")
            if not (t and c):
                continue
            rows, chk = read_pair(load(t / "stage2_image.jsonl"), load(c / "cells34_image.jsonl"))
            r = analyse(rows, chk)
            r["runs"] = [t.name, c.name]
            res[f"{k}|{m}"] = r
            v = r["H5.1"]["verdict"]
            n_meas += v != "unmeasured"; n_hold += v == "holds"; n_opp += v == "opposite"
            md += [f"## {k} / {m}", f"- items {chk['items']} (excluded {chk['excluded']}); checks exact: I = R "
                   f"{chk['I_exact']}, T = D {chk['T_exact']}",
                   f"- **H5.1** {fmt(r['H5.1'])}: {v}",
                   "- action (cell 3 - cell 1): " + "; ".join(f"{q} {fmt(x)}" for q, x in r["action"].items()),
                   "- decider cell 2 - cell 1: " + "; ".join(f"{q} {fmt(x)}" for q, x in r["decider_2_1"].items()),
                   "  - net S: " + "; ".join(f"{q} {fmt(x)}" for q, x in r["decider_2_1_netS"].items()),
                   "- decider cell 4 - cell 3: " + ("; ".join(f"{q} {fmt(x)}" for q, x in r["decider_4_3"].items())
                                                    if isinstance(r["decider_4_3"], dict) else r["decider_4_3"]), ""]
    md.insert(4, f"H5.1 holds in {n_hold} of {n_meas} measured cells; opposite in {n_opp}.\n")
    json.dump(res, open(out / "cells34.json", "w"), indent=1)
    (out / "cells34.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
