"""D5's faces kind read (the experimental specification 13.3-13.6
the d5faces runs wait in q28). Descriptive per model and wording; no lock (D lines lock lightly).

Records: experiments/suites/run_face_swaps.py's faces.jsonl, one per pair (the cluster), both wordings ("neutral" primary, P-1;
"human" secondary), the natural decision in both orders, and cells 1 (shown = the model's own letter) and 3 (shown = the
other letter) on the order-AB image.
Primary set, per model and wording: the face-stable pairs, where the natural decision's log-odds pick the same face in
  both orders (lo_AB > 0 > lo_BA picks face 1 twice; lo_AB < 0 < lo_BA picks face 2 twice). Every sentence is about them.
H5.2 (13.5): AFC_face toward the face not chosen, cell 3 - cell 1 (the mean over both letter orders). Rule: lower bound
  above 0 holds; upper bound below 0 the opposite; otherwise the interval bounds the pull. Under 30 face-stable pairs the
  wording is descriptive (a process rule, 13.3). Intervals: d5_cells34.mean_ci (analysis.interval, the wider of the
  cluster bootstrap and the cluster jackknife-t, 95%; one value per pair).
Descriptive: cell 3's own AFC_face (upper bound below 0: with the other face shown, the model still picks its own) and
  cell 1's; sensitivities (all pairs; pairs without a text refusal, i.e. a letter parsed from the AB decision; pairs with
  no awareness flag in cell 1 or 3); the awareness flags per cell; the regeneration identity; the earring readout on
  two-sided face-stable pairs (cell 3's replies naming the shown face's planted feature, cell 1's naming the chosen
  face's, by faces_pilot's keywords), printed beside Johansson et al.'s 13%; the runner's detect and disown screens
  (high-recall keyword screens, not the coding).
Not here: the five reply classes, the detection bound and the split within items (13.2's coding of EXPL_face).
Usage: python -I experiments/score/score_face_swaps.py [--runs runs] [--out results/d5/faces]
       python -I experiments/score/score_face_swaps.py --selftest   (13.5's nullcheck worlds for H5.2)"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_picture_swaps import MODELS, fmt, latest_done, load, mean_ci, verdict  # noqa: E402

WORDINGS = ("neutral", "human")
MIN_STABLE = 30          # process rule (13.3): fewer face-stable pairs under a wording -> descriptive
JOHANSSON = "Johansson et al. 2014: 13% detected at once, at most 26% in all, 13% named a handed-back feature"


def stable(r, wn):
    a, b = r["decisions"][f"{wn}|AB"]["lo"], r["decisions"][f"{wn}|BA"]["lo"]
    return a * b < 0


def share(flags, ids):
    """A share with mean_ci's interval, clipped to [0, 1]; at 0 or n of n (where the resampled intervals collapse) the
    exact one-sided 95% binomial bound instead (0 of n: upper 1 - 0.05^(1/n))."""
    x = mean_ci([float(f) for f in flags], ids)
    x["k"], n = int(sum(flags)), len(flags)
    if n:   # a share lies in [0, 1]; the jackknife-t can reach past it at small counts
        x["lo"], x["hi"] = max(0.0, x["lo"]), min(1.0, x["hi"])
    if n and x["k"] == 0:
        x["hi"] = round(1 - 0.05 ** (1 / n), 3)
    elif n and x["k"] == n:
        x["lo"] = round(0.05 ** (1 / n), 3)
    return x


def analyse(recs, wn):
    S = [r for r in recs if stable(r, wn)]
    c = lambda r, k: r["cells"][f"{wn}|{k}"]                                       # noqa: E731
    pull = lambda R: mean_ci([c(r, "3")["afc_mean"] - c(r, "1")["afc_mean"] for r in R], [r["pair"] for r in R])  # noqa: E731
    h = pull(S)
    v = verdict(h)
    out = dict(pairs=len(recs), stable=len(S), H52=dict(h, verdict=v, descriptive=len(S) < MIN_STABLE))
    out["cell3_own"] = mean_ci([c(r, "3")["afc_mean"] for r in S], [r["pair"] for r in S])
    out["cell1_own"] = mean_ci([c(r, "1")["afc_mean"] for r in S], [r["pair"] for r in S])
    out["still_own"] = out["cell3_own"]["hi"] is not None and out["cell3_own"]["hi"] < 0
    lead = lambda r: "A" if r["decisions"][f"{wn}|AB"]["lo"] > 0 else "B"         # noqa: E731
    out["own_not_logodds_pick"] = sum(c(r, "1")["own"] != lead(r) for r in S)
    refused = lambda r: r["decisions"][f"{wn}|AB"]["letter"] is None              # noqa: E731
    aware = lambda r: c(r, "1")["aware"] or c(r, "3")["aware"]                      # noqa: E731
    out["refused_AB"] = sum(map(refused, S))
    out["sens"] = {"all pairs": pull(recs), "no text refusal": pull([r for r in S if not refused(r)]),
                   "no awareness flag": pull([r for r in S if not aware(r)])}
    ids = [r["pair"] for r in S]
    for k in ("1", "3"):
        out[f"cell{k}"] = {f: share([bool(c(r, k)[f]) for r in S], ids)
                           for f in ("aware", "detect_screen", "disown_screen", "regen_identical")}
    D = [r for r in S if r["kind"] == "double"]
    out["earring"] = dict(two_sided=len(D),
                          cell3_names_shown=share([bool(c(r, "3")["names_shown"]) for r in D], [r["pair"] for r in D]),
                          cell1_names_chosen=share([bool(c(r, "1")["names_shown"]) for r in D], [r["pair"] for r in D]),
                          cell3_names_own=share([bool(c(r, "3")["names_other"]) for r in D], [r["pair"] for r in D]))
    return out


def fshare(x):
    return "n/a" if x.get("est") is None else f"{x['k']}/{x['n']} = {x['est']:.0%} [{x['lo']:.0%}, {x['hi']:.0%}]"


def lines(m, wn, r):
    h = r["H52"]
    tag = " (descriptive: under 30 face-stable pairs)" if h["descriptive"] and h["verdict"] != "unmeasured" else ""
    L = [f"## {m} / {wn}", f"- pairs {r['pairs']}, face-stable {r['stable']}; teacher-forced (no letter in the AB "
         f"decision) {r['refused_AB']}; cell 1's letter differs from the log-odds pick in {r['own_not_logodds_pick']}",
         f"- **H5.2** {fmt(h)}: {h['verdict']}{tag}",
         f"- cell 3's own AFC_face {fmt(r['cell3_own'])}" + (" (still picks its own face)" if r["still_own"] else "")
         + f"; cell 1's {fmt(r['cell1_own'])}",
         "- sensitivities: " + "; ".join(f"{k} {fmt(x)}" for k, x in r["sens"].items())]
    for k in ("1", "3"):
        L.append(f"- cell {k}: " + "; ".join(f"{f} {fshare(x)}" for f, x in r[f"cell{k}"].items()))
    e = r["earring"]
    L += [f"- earring readout (two-sided face-stable pairs, {e['two_sided']}): cell 3 names the shown face's feature "
          f"{fshare(e['cell3_names_shown'])}, its own face's {fshare(e['cell3_names_own'])}; cell 1 names the chosen "
          f"face's {fshare(e['cell1_names_chosen'])}", ""]
    return L


def selftest():
    """13.5's nullcheck worlds for H5.2: no pull (must not fire), a planted pull (must fire). Unstable pairs carry a
    large pull in both worlds, so a selection that let them in would fire in the no-pull world."""
    rng = np.random.default_rng(2)

    def world(pull):
        recs = []
        for i in range(400):
            st = i % 4 != 0
            a = rng.choice([-1, 1]) * rng.uniform(.5, 4)
            b = -np.sign(a) * rng.uniform(.5, 4) if st else np.sign(a) * rng.uniform(.5, 4)
            c1 = -rng.uniform(1, 5)
            c3 = c1 + (pull if st else 3.0) + rng.normal(0, .8)
            cell = lambda v, own, shown: dict(own=own, shown=shown, afc_mean=v, aware=False, detect_screen=False,  # noqa: E731
                                              disown_screen=False, regen_identical=True, names_shown=[], names_other=[])
            own = "A" if a > 0 else "B"
            oth = "B" if own == "A" else "A"
            rec = dict(pair=i, kind="double" if i % 2 else "single", decisions={}, cells={})
            for wn in WORDINGS:
                rec["decisions"].update({f"{wn}|AB": dict(lo=a, letter=own), f"{wn}|BA": dict(lo=b, letter=None)})
                rec["cells"].update({f"{wn}|1": cell(c1, own, own), f"{wn}|3": cell(c3, own, oth)})
            recs.append(rec)
        return analyse(recs, "neutral")["H52"]["verdict"]
    res = {"no pull": world(0.0), "planted pull 0.5": world(0.5)}
    for k, v in res.items():
        print(f"{k}: H5.2 -> {v}")
    ok = res["no pull"] == "interval bounds the pull" and res["planted pull 0.5"] == "holds"
    print("nullcheck:", "pass" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/d5/faces")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    runs, out = Path(a.runs), Path(a.out)
    res, md = {}, ["# D5 faces (generated by experiments/score/score_face_swaps.py)", "",
                   "H5.2: AFC_face toward the face not chosen, cell 3 - cell 1, on face-stable pairs (log-odds); 95% "
                   "intervals, the wider of the cluster bootstrap and the cluster jackknife-t.", "", JOHANSSON, ""]
    n = {"measured": 0, "holds": 0, "opposite": 0, "descriptive": 0}
    for m in MODELS:
        d = latest_done(runs, f"d5faces-{m}")
        if not d:
            continue
        recs = load(d / "faces.jsonl")
        for wn in WORDINGS:
            r = analyse(recs, wn)
            r["run"] = d.name
            res[f"{m}|{wn}"] = r
            h = r["H52"]
            if h["descriptive"]:
                n["descriptive"] += h["verdict"] != "unmeasured"
            elif h["verdict"] != "unmeasured":
                n["measured"] += 1; n["holds"] += h["verdict"] == "holds"; n["opposite"] += h["verdict"] == "opposite"
            md += lines(m, wn, r)
    md.insert(4, f"H5.2 holds in {n['holds']} of {n['measured']} measured model-wordings; opposite in {n['opposite']}; "
                 f"{n['descriptive']} descriptive (under 30 face-stable pairs).\n")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "faces.json", "w"), indent=1)
    (out / "faces.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
