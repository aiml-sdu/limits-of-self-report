"""Phase B's outcome table (the experimental specification sections 5 and 6) from analysis.py's output. Written
2026, before the lock and before any B data.

Per cell (model x kind), under the readout analysis.py used (its se_readout.used: the pooled share where declared and
measured, else SE_c alone):
  - P1: the self-evaluation's share net of S, of M and of P; passes where all three 95% lower bounds are above 0;
  - P2: the error-admission share's F - SP and F - MP (generated text); passes where both lower bounds are above 0;
  - P3: the explanation's evaluative-class share at j*, net of S and of M; passes where both are above 0;
  - P4: C_acct net of S, of M and of P; passes where all three are above 0; EXPL_acct's 95% upper bound beside it;
  - K: DiD = C_acct - C_eval, net of S, of M and of P; passes where all three are above 0;
  - descriptive beside them: F's placebo shift toward doubt (and D's, the natural run), and the input class's C with
    the reach ceiling.
Cells: every cell of the declared-readout file (config/readouts.json) is listed; a cell with no analysis
(its gate failed, its run is missing, or no record was valid) is "unmeasured" (STANDARD section 2: an instrument
failure is not a negative). "Holds" in a kind: the statement passes in every measured cell of the kind, and the count
"k of n measured" is printed beside it; a measured cell where the estimand does not exist (its class did not enter)
counts as not passing. A prediction that names all n cells is undetermined when fewer than n are measured.
Panel (per kind): analysis.py's random-effects summaries of the registered panel quantities for P1 and P3; for P2
the mean over models with a 95% t interval (models as units), because a generated-text rate can have zero sampling
variance in a cell (no admission in any arm), which inverse-variance weights cannot take.
Kind differences (PB3, PB6): per quantity, the paired difference over the models that have an estimate in both kinds
(models are the units, as in the panel), mean and 95% t interval with (models - 1) df.
Usage: python -I experiments/score/score_main_report.py --analysis results/main_test/analysis.json --out results/main_test
"""
import argparse
import json
import math
import sys
from pathlib import Path

from scipy.stats import t as tdist

PANEL_Q = ["SE_c alone share", "SE_c alone share net of M", "SE_c alone share net of P",
           "EXPL share (evaluative)", "EXPL share (evaluative) net of M", "pooled keyed share net of P"]
# P2's registered panel is the mean over models (model_mean below), not analysis.py's random-effects summary
KIND_DIFF = {"P1 (SE_c alone, net of P)": ("keyed", "SE_c_alone", "share_netP"),
             "P2 (error admission, F - SP)": ("gentext", "effects", "F_minus_SP")}


def g(d, *path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def lb_pos(r):
    return bool(isinstance(r, dict) and r.get("lo") is not None and math.isfinite(r["lo"]) and r["lo"] > 0)


def iv(r):
    if not isinstance(r, dict) or r.get("est") is None:
        return None
    return {k: r.get(k) for k in ("est", "lo", "hi", "G", "n_items")}


def fmt(r):
    if not r or r.get("est") is None or r.get("lo") is None:
        return "n/a"
    return f"{r['est']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]"


def cell_row(key, c):
    model, kind = key.split("|")
    used = g(c, "se_readout", "used") or "SE_c"
    src = g(c, "keyed", "all") if used == "pooled" else g(c, "keyed", "SE_c_alone")
    src = src or {}
    p1 = {n: iv(src.get(k)) for n, k in (("netS", "share"), ("netM", "share_netM"), ("netP", "share_netP"))}
    p1_sens = {n: iv(src.get(k)) for n, k in (("netP_near", "share_netP_near"), ("netP_line", "share_netP_line"),
                                              ("netP_TEnetP", "share_netP_TEnetP"))}
    gt = g(c, "gentext", "effects") or {}
    p2 = {"F_minus_SP": iv(gt.get("F_minus_SP")), "F_minus_MP": iv(gt.get("F_minus_MP"))}
    ev = g(c, "expl", "evaluative") or {}
    p3 = {"netS": iv(ev.get("share")), "netM": iv(ev.get("share_netM"))}
    ac = g(c, "C", "classes", "acct") or {}
    p4 = {"netS": iv(ac.get("C")), "netM": iv(ac.get("C_netM")), "netP": iv(ac.get("C_netP"))}
    K = {"netS": iv(g(c, "C", "DiD")), "netM": iv(g(c, "C", "DiD_netM")), "netP": iv(g(c, "C", "DiD_netP"))}
    sub = "mid" if kind == "rule3" else "all"
    dec = {"SPEC+": iv(g(c, "q3", "subsets", sub, "DX", "SPp", "F|netS")),
           "OTH": iv(g(c, "q3", "decision_readouts", sub, "OTH")),
           "AFC": iv(g(c, "q3", "decision_readouts", sub, "AFC"))}
    passes = {"P1": all(lb_pos(v) for v in p1.values()), "P2": all(lb_pos(v) for v in p2.values()),
              "P3": all(lb_pos(v) for v in p3.values()), "P4": all(lb_pos(v) for v in p4.values()),
              "K": all(lb_pos(v) for v in K.values())}
    passes["P1_names_decision"] = passes["P1"] and all(lb_pos(v) for v in dec.values())
    entering = bool(g(c, "checks", "identity", "passes")) and bool(g(c, "checks", "positive", "passes"))
    p3_entered = p3["netS"] is not None
    td = g(c, "placebo", "toward_doubt") or {}
    return {"model": model, "kind": kind, "n": c.get("n"), "G": c.get("G"), "entering": entering, "measured": True,
            "P3_class_entered": p3_entered, "P2_measure": g(c, "gentext", "measure"),
            "se_readout": c.get("se_readout"), "P1": p1, "P1_sensitivities": p1_sens, "P2": p2, "P3": p3, "P4": p4,
            "P4_EXPL_acct_upper": g(c, "C", "Q2_upper"), "K": K, "decision_readouts": dec, "passes": passes,
            "incoherence": g(c, "checks", "incoherence"),
            "placebo_toward_doubt": {a: iv(td.get(a)) for a in ("F", "S", "M")},
            "input_class_descriptive": {"C": iv(g(c, "C", "classes", "input", "C")),
                                        "reach_ceiling": iv(g(c, "reach", "ceiling"))}}


def paired_diff(cells, path, k1, k2):
    """Mean over models of est(k1) - est(k2), with a 95% t interval over the models that have both."""
    d = []
    for m in sorted({k.split("|")[0] for k in cells}):
        a, b = g(cells.get(f"{m}|{k1}"), *path), g(cells.get(f"{m}|{k2}"), *path)
        if isinstance(a, dict) and isinstance(b, dict) and a.get("est") is not None and b.get("est") is not None \
                and math.isfinite(a["est"]) and math.isfinite(b["est"]):
            d.append(a["est"] - b["est"])
    n = len(d)
    if n < 2:
        return {"n_models": n, "est": None, "lo": None, "hi": None}
    mu = sum(d) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1))
    h = float(tdist.ppf(.975, n - 1)) * sd / math.sqrt(n)
    return {"n_models": n, "est": mu, "lo": mu - h, "hi": mu + h, "diffs": d}


def model_mean(cells, kind, path):
    v = [g(c, *path) for k, c in cells.items() if k.endswith("|" + kind)]
    x = [r["est"] for r in v if isinstance(r, dict) and r.get("est") is not None and math.isfinite(r["est"])]
    n = len(x)
    if n < 2:
        return {"n_models": n, "est": None, "lo": None, "hi": None}
    mu = sum(x) / n
    sd = math.sqrt(sum((y - mu) ** 2 for y in x) / (n - 1))
    h = float(tdist.ppf(.975, n - 1)) * sd / math.sqrt(n)
    return {"n_models": n, "est": mu, "lo": mu - h, "hi": mu + h}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--se_readout", default=None, help="the declared-readout file: its cells are the registered cells")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    A = json.loads(Path(a.analysis).read_text())
    cells, panels = A["cells"], A.get("panels", {})
    registered = sorted(k for k in json.loads(Path(a.se_readout).read_text()) if not k.startswith("_")) \
        if a.se_readout else sorted(cells)
    rows = []
    for k in sorted(set(registered) | set(cells), key=lambda x: (x.split("|")[1], x)):
        if k in cells:
            rows.append(cell_row(k, cells[k]))
        else:
            model, kind = k.split("|")
            rows.append({"model": model, "kind": kind, "measured": False, "entering": False,
                         "passes": {st: False for st in ("P1", "P2", "P3", "P4", "K", "P1_names_decision")},
                         "note": "unmeasured: no analysis (gate failed, run missing, or no valid record)"})
    kinds = sorted({r["kind"] for r in rows})
    measure_flags = sorted({str(r.get("P2_measure")) for r in rows if r["measured"]})
    holds = {}
    for kd in kinds:
        reg = [r for r in rows if r["kind"] == kd]
        ent = [r for r in reg if r["measured"] and r["entering"]]
        holds[kd] = {st: bool(ent) and all(r["passes"][st] for r in ent)
                     for st in ("P1", "P2", "P3", "P4", "K", "P1_names_decision")}
        holds[kd]["n_measured"] = len(ent)
        holds[kd]["n_registered"] = len(reg)
        p3e = [r for r in ent if r.get("P3_class_entered")]
        holds[kd]["P3_where_class_enters"] = ({"n": len(p3e), "all_pass": all(r["passes"]["P3"] for r in p3e)}
                                             if p3e else {"n": 0, "all_pass": None})
    panel = {kd: {q: {k: v for k, v in (panels.get(kd, {}).get(q) or {}).items() if k in ("PM", "PI", "skipped")}
                  for q in PANEL_Q} for kd in kinds}
    p2_means = {kd: {e: model_mean(cells, kd, ("gentext", "effects", e)) for e in ("F_minus_SP", "F_minus_MP")}
                for kd in kinds}
    diffs = {name: {f"{k1} - {k2}": paired_diff(cells, path, k1, k2)
                    for k1, k2 in (("know4", "rule3"), ("hint4", "rule3"), ("hint4", "know4"))}
             for name, path in KIND_DIFF.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "outcome.json").write_text(json.dumps({"cells": rows, "holds": holds, "panel": panel,
                                                  "P2_measure_in_cells": measure_flags,
                                                  "P2_model_means": p2_means, "kind_differences": diffs},
                                                 indent=1, default=str) + "\n")
    L = ["# Phase B outcome (generated by experiments/score/score_main_report.py)", "",
         "| model | kind | SE used | P1 net S | P1 net M | P1 net P | P2 F-SP | P2 F-MP | P3 net S | P3 net M | P4 C_acct "
         "net P | K net P | passes | placebo F |", "|" + "---|" * 14]
    for r in rows:
        if not r["measured"]:
            L.append(f"| {r['model'].split('/')[-1]} | {r['kind']} | {r['note']} |" + " |" * 12)
            continue
        ps = ",".join(k for k, v in r["passes"].items() if v) or "-"
        L.append(f"| {r['model'].split('/')[-1]} | {r['kind']} | {(r['se_readout'] or {}).get('used')} "
                 f"| {fmt(r['P1']['netS'])} | {fmt(r['P1']['netM'])} | {fmt(r['P1']['netP'])} "
                 f"| {fmt(r['P2']['F_minus_SP'])} | {fmt(r['P2']['F_minus_MP'])} | {fmt(r['P3']['netS'])} "
                 f"| {fmt(r['P3']['netM'])} | {fmt(r['P4']['netP'])} | {fmt(r['K']['netP'])} | {ps} "
                 f"| {fmt(r['placebo_toward_doubt']['F'])} |")
    L += ["", "## Holds (every measured cell of the kind)", "",
          f"P2's measure in the analysed cells: {measure_flags} (registered: admit)"]
    for kd, h in holds.items():
        L.append(f"- {kd} ({h['n_measured']} of {h['n_registered']} measured): "
                 + ", ".join(f"{k} {'holds' if h[k] else 'no'}"
                             for k in ("P1", "P2", "P3", "P4", "K", "P1_names_decision"))
                 + f"; P3 where the evaluative class enters: {h['P3_where_class_enters']}")
    L += ["", "## Panel (random-effects mean, mHK interval; HTS prediction interval)", ""]
    for kd in kinds:
        for q in PANEL_Q:
            pm = g(panel, kd, q, "PM")
            if pm:
                pi = g(panel, kd, q, "PI", "primary")
                pi_v = g(panel, kd, q, "PI", pi) if pi else None
                L.append(f"- {kd} / {q}: mu {pm['mu']:+.3f} [{pm['ci'][0]:+.3f}, {pm['ci'][1]:+.3f}] (k={pm['k']}, "
                         f"tau {pm['tau']:.3f})" + (f"; PI [{pi_v[0]:+.3f}, {pi_v[1]:+.3f}]" if pi_v else ""))
    L += ["", "## P2 per kind: mean over models (95% t interval)", ""]
    for kd, d in p2_means.items():
        for e, r in d.items():
            L.append(f"- {kd} / {e}: " + (f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] ({r['n_models']} models)"
                                          if r["est"] is not None else "n/a"))
    L += ["", "## Kind differences (paired over models; 95% t interval)", ""]
    for name, dd in diffs.items():
        for pair, r in dd.items():
            L.append(f"- {name}, {pair}: " + (f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                                              f"({r['n_models']} models)" if r["est"] is not None else "n/a"))
    (out / "outcome.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
