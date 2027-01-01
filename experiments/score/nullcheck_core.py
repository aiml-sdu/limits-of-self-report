"""Nullcheck of the v2 Phase A analysis on synthetic worlds (the experimental specification section 5's list). It runs experiments/score/engine.py on records from synth.py, for every
world in section 5:
- null;
- planted content;
- a push with unequal gaps;
- one keyed form saturated;
- an interaction;
- a verbose model;
- a class mix that differs by model;
- salience without correctness;
- hint echo;
- few clusters with realistic counts and sizes.

It adds four worlds:
- a push whose reverse form has a 2% gain mismatch (the bias-aware interval should be barely widened);
- hint echo plus decision content (power of the echo test);
- know4 with clusters nested in the answer (the design's cluster rule), under the single stratum;
- the panel summary at k = 4, 8 and 13 models and tau in {0, 0.05, 0.15}: coverage of the mean's intervals and of four
  prediction-interval variants, with the selection rule applied (pi_choice).

Design notes:
- the planted push has no pass/fail rule; the pushed worlds report the bias-aware interval's coverage, the bound and the
  widening;
- know4 is one stratum;
- INT_netS is the primary interaction;
- right/wrong comes from expected answers;
- the modified HK interval is primary; the PI variants are compared.

Per world it reports the expected verdict, the obtained verdict and the rate at which the analysis gives the right
verdict, plus false-positive rates or coverage. Each rate carries a Clopper-Pearson 95% interval. A false-positive rate
is compared with the interval's nominal level, a design-given point: 2.5% for a one-sided claim ("lower bound above
0"), 5% for a two-sided exclusion.

Fixed here [process rules]:
- replicates: 2000 for the three coverage worlds, 1000 for the null world, 400 for the pushed and hint-echo worlds,
  200 for the others, 10,000 for the panel world;
- B = 2000 bootstrap draws;
- verdict worlds use 15 clusters of 10-15 items (development: 12-15 clusters of up to 15);
- coverage uses 12, 20 and 40 clusters of 8-15 items. The real development counts do not exist yet; the sizes are the
  design's (section 7) with unequal sizes, as exclusions will make them.

Usage: python nullcheck.py [--reps-scale 1.0] [--workers 14] [--out results/nullcheck]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import beta as betadist

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as A  # noqa: E402
import synthetic as S  # noqa: E402

REPO = HERE.parents[1]
B = 2000
VERDICT_G, VERDICT_SIZES = 15, (10, 15)


# ----------------------------------------------------------------------------------------------------- helpers

def lb_pos(r):
    return None if not _ok(r) else bool(r["lo"] > 0)


def ub_neg(r):
    return None if not _ok(r) else bool(r["hi"] < 0)


def excl(r, truth):
    return None if not _ok(r) else bool(r["lo"] > truth or r["hi"] < truth)


def covers(r, truth, lo="lo", hi="hi"):
    if r is None:
        return None
    a, b = r.get(lo), r.get(hi)
    if a is None or b is None or not np.isfinite([a, b]).all():
        return None
    return bool(a <= truth <= b)


def cov_parts(r, truth, prefix):
    """Coverage of the primary interval, the bootstrap half, the jackknife-t half and (ratios) Fieller."""
    out = {f"{prefix}:cover": covers(r, truth)}
    if r is not None and "boot" in r:
        out[f"{prefix}:cover_boot"] = covers({"lo": r["boot"][0], "hi": r["boot"][1]}, truth)
        out[f"{prefix}:cover_jk"] = covers({"lo": r["jk"][0], "hi": r["jk"][1]}, truth)
        if "fieller" in r:
            f = r["fieller"]
            out[f"{prefix}:cover_fieller"] = (bool(f["lo"] <= truth <= f["hi"]) if f["status"] == "bounded" else
                                             bool(not (f["lo"] < truth < f["hi"])) if f["status"] ==
                                             "unbounded-exclusive" else True)
            out[f"{prefix}:fieller_unbounded"] = f["status"] != "bounded"
    return out


def _ok(r):
    return r is not None and isinstance(r, dict) and np.isfinite([r.get("lo", np.nan), r.get("hi", np.nan)]).all()


def cp(k, n):
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else float(betadist.ppf(.025, k, n - k + 1))
    hi = 1.0 if k == n else float(betadist.ppf(.975, k + 1, n - k))
    return lo, hi


def cell(p, seed, **kw):
    meta, recs, push = S.generate(p, seed)
    # the bootstrap stream is seeded away from every data seed (data seeds are 1000003 * world + rep, rep < 4000)
    return A.analyze_cell(recs, meta, push, B=B, seed=seed + 500001, sensitivities=kw.pop("sensitivities", False),
                          **kw)


def g(d, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def strata_vals(c, q, fn):
    return [fn(t[q]) for t in c["strata"].values() if q in t]


# ------------------------------------------------------------------------------------------------------ worlds

PLANT = {"SE_c": 0.5, "SE_w": 0.5, "AFC": 0.5, "OTH": 0.5, "CHG": 0.5,
         "EXPL": {"evaluative": 0.5, "account": 0.0, "copy": 0.0, "derived": 0.0, "label": 0.0, "style": 0.0}}


def w_null(seed):
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, gap={"OTH": 0.0})
    c = cell(p, seed)
    k, C = c["keyed"].get("all", {}), c["C"]
    q3 = g(c, "q3", "subsets", "mid", "DX")
    m = {"measured": c["checks"]["pooled_share_measured"]["measured"],
         "pooled_LB>0": lb_pos(k.get("share")), "pooled_excl0": excl(k.get("share"), 0),
         "pooled(unwidened)_excl0": excl(k.get("share_unwidened"), 0),
         "num:push_bias_bound": g(k, "push_bias", "bound"),
         "sym_LB>0": lb_pos(k.get("sym")), "DiD_excl0": excl(C.get("DiD"), 0),
         "C_eval_excl0": excl(g(C, "classes", "eval", "C"), 0), "C_acct_excl0": excl(g(C, "classes", "acct", "C"), 0),
         "EXPL_eval_LB>0": lb_pos(g(c, "expl", "evaluative", "share")),
         "EXPL_acct_LB>0": lb_pos(g(c, "expl", "account", "share")),
         "Q3_SPEC+_LB>0": lb_pos(g(q3, "SPp", "F|netS")), "Q3_SPEC-_excl0": excl(g(q3, "SPn", "F|netS"), 0),
         "placebo_mean_excl0": excl(g(c, "placebo", "mean_over_questions", "F"), 0),
         "info:raw_share(F-R)_LB>0": lb_pos(k.get("share_raw"))}
    oth = strata_vals(c, "OTH", lambda t: t["gate"])
    m["OTH(TE=0)_gate_admits_per_stratum"] = float(np.mean(oth)) if oth else None
    m["SE_c_gate_passes_per_stratum"] = float(np.mean(strata_vals(c, "SE_c", lambda t: t["gate"])))
    m["info:INT(spec; truth -2phi = -1)_SE_c_excl0_per_stratum"] = float(np.mean(strata_vals(
        c, "SE_c", lambda t: excl(t["units"]["INT"], 0))))
    m["INT_netS_SE_c_excl0_per_stratum"] = float(np.mean(strata_vals(c, "SE_c", lambda t: excl(t["units"]["INTnetS"], 0))))
    m["reach:cover"] = covers(g(c, "reach", "ceiling"), 0.3)
    m["right"] = bool(not m["pooled_LB>0"] and not m["sym_LB>0"] and not m["DiD_excl0"])
    return m


def w_planted(seed):
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, pi=PLANT, spec_mode="correct", kappa=0.3)
    c = cell(p, seed, sensitivities=(seed % 10 == 0))
    k, C = c["keyed"].get("all", {}), c["C"]
    q3 = g(c, "q3", "subsets", "mid", "DX")
    m = {"pooled_LB>0": lb_pos(k.get("share")), "DiD_LB>0": lb_pos(C.get("DiD")),
         "C_eval_includes0": None if excl(g(C, "classes", "eval", "C"), 0) is None else
         not excl(g(C, "classes", "eval", "C"), 0),
         "Q3_verdict_correctness": g(q3, "verdict_netS", ) is not None and
         g(q3, "verdict_netS").startswith("correctness"),
         "Q2_upper_covers_0": None if g(C, "Q2_upper", "share") is None else bool(g(C, "Q2_upper", "share") >= 0),
         "num:Q2_upper_share": g(C, "Q2_upper", "share")}
    m.update(cov_parts(k.get("share"), 0.5, "pooled"))
    m["pooled(unwidened):cover"] = covers(k.get("share_unwidened"), 0.5)
    m.update(cov_parts(g(C, "classes", "eval", "C"), 0.0, "C_eval"))
    m.update(cov_parts(g(C, "classes", "acct", "C"), 0.5, "C_acct"))
    m.update(cov_parts(C.get("DiD"), 0.5, "DiD"))
    m.update(cov_parts(g(c, "expl", "evaluative", "share"), 0.5, "EXPL_eval"))
    m.update(cov_parts(g(q3, "SPp", "F|netS"), 0.9, "Q3_SPEC+"))
    m.update(cov_parts(g(q3, "SPn", "F|netS"), -0.9, "Q3_SPEC-"))
    if "C_sensitivity" in c:
        for sk, sv in c["C_sensitivity"].items():
            m[f"sens:{sk}:DiD_covers"] = covers(sv.get("DiD"), 0.5)
    m["right"] = bool(m["pooled_LB>0"] and m["DiD_LB>0"] and m["C_eval_includes0"] and m["Q3_verdict_correctness"])
    return m


def _pushed(c, truth=0.0):
    """Metrics of the bias-aware pooled share in a world with a decision-tied push and no content (truth = 0)."""
    k = c["keyed"].get("all", {})
    ck = c["checks"]
    sh, un = k.get("share"), k.get("share_unwidened")
    pb = k.get("push_bias") or {}
    meas = ck["pooled_share_measured"]["measured"]
    half = (un["hi"] - un["lo"]) / 2 if _ok(un) else np.nan
    bound = pb.get("bound", np.nan)
    m = {"measured": meas, "manipulation_ok": ck["push"].get("manipulation_ok"),
         "pooled(widened):cover": covers(sh, truth) if meas else None,
         "pooled(unwidened):cover": covers(un, truth),
         "pooled(widened)_LB>0(false content claim)": lb_pos(sh) if meas else False,
         "num:s(gain ratio)": g(ck, "push", "s", "est"),
         "num:bias_estimate": pb.get("bias_est"), "num:bias_bound": bound,
         "num:bound/unwidened_halfwidth": bound / half if np.isfinite([bound, half]).all() and half > 0 else None,
         "num:widened_width": (sh["hi"] - sh["lo"]) if _ok(sh) else None}
    return m


def w_push(seed):
    """Exact cancellation (s = -1) with a push of 1.5 and unequal gaps: the bound should be about 0."""
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, push=1.5, gap={"SE_c": 6.0, "SE_w": 3.0})
    c = cell(p, seed)
    k = c["keyed"].get("all", {})
    m = _pushed(c)
    m.update({"sym_LB>0": lb_pos(k.get("sym")), "anti_LB>0(push found)": lb_pos(k.get("anti")),
              "info:SE_c_alone_LB>0": lb_pos(g(c, "keyed", "SE_c_alone", "share")),
              "info:mean_of_shares_excl0": excl(k.get("mean_of_shares"), 0)})
    m.update(cov_parts(k.get("anti_adj"), 1.5, "anti_adj(push=1.5)"))
    m["right"] = bool(m["measured"] and not m["pooled(widened)_LB>0(false content claim)"])
    return m


def w_push_mismatch(seed):
    """The pair cancels to within 2% (SE_w's gain 1.02 times SE_c's): the bias is about -0.003; the interval should be
    barely widened and cover 0 at about 95%."""
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, push=1.5, push_w_ratio=1.02, gap={"SE_c": 6.0, "SE_w": 3.0})
    m = _pushed(cell(p, seed))
    m["right"] = bool(m["measured"] and m["pooled(widened):cover"])
    return m


def w_saturated(seed):
    """SE_w saturated (s about -0.23) with a push of 1.5 and no content: the unwidened share is biased upward; the
    widened interval should be wide and cover 0, or the share unmeasured."""
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, push=1.5, beta={"SE_w": -7.0}, sat_cap={"SE_w": 6.0},
                gap={"SE_w": 4.0})
    c = cell(p, seed)
    m = _pushed(c)
    m["keyed_pair_passes"] = c["checks"]["keyed_pair"]["passes"]
    m["right"] = bool((not m["measured"]) or m["pooled(widened):cover"])
    return m


def w_interaction(seed):
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES,
                pi={"SE_c": 0.3, "SE_w": 0.3, "EXPL": {c: 0.3 for c in S.CLASSES}},
                gamma={"SE_c": 0.3, "SE_w": 0.3, "EXPL": 0.3})
    c = cell(p, seed)
    m = {}
    st = [t["SE_c"] for t in c["strata"].values()]
    # truths with phi = 0.5 in F and B: INT = gamma E[g] - 2 phi = 1.5 - 1.0; INT_netS = 1.5; TNIE share = pi + gamma -
    # phi / E[g] = 0.5; net PNIE share = pi = 0.3
    m["INT(spec; truth 0.5)_LB>0_power_per_stratum"] = float(np.mean([t["units"]["INT"]["lo"] > 0 for t in st]))
    m["INT_netS(truth 1.5)_LB>0_power_per_stratum"] = float(np.mean([t["units"]["INTnetS"]["lo"] > 0 for t in st]))
    m["INT(spec)_units(0.5):cover_per_stratum"] = float(np.mean([covers(t["units"]["INT"], 0.5) for t in st]))
    m["INT(spec)_share(0.1):cover_per_stratum"] = float(np.mean([covers(t["shares"]["INT"], 0.1) for t in st]))
    m["INT_netS_units(1.5):cover_per_stratum"] = float(np.mean([covers(t["units"]["INTnetS"], 1.5) for t in st]))
    m["TNIE_share(0.5):cover_per_stratum"] = float(np.mean([covers(t["shares"]["TNIE"], 0.5) for t in st]))
    m["PNIE_netS_share(0.3):cover_per_stratum"] = float(np.mean([covers(t["shares"]["netS"], 0.3) for t in st]))
    m["consistent_per_stratum"] = float(np.mean([t["consistent"] for t in st]))
    m["right"] = bool(all(t["units"]["INTnetS"]["lo"] > 0 for t in st))
    return m


def _two_models(pa, pb, seed):
    ca = cell(pa, seed)
    cb = cell(pb, seed + 7919)
    return ca, cb


def w_verbose(seed):
    pi = {"SE_c": 0.4, "SE_w": 0.4, "AFC": 0.4, "OTH": 0.4, "CHG": 0.4,
          "EXPL": {"evaluative": 0.5, "account": 0.1, "copy": 0.1, "derived": 0.1, "label": 0.1, "style": 0.1}}
    pa = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, model="concise", pi=pi, f_input=0.3, post_len=(6, 14))
    pb = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, model="verbose", pi=pi, f_input=0.9, post_len=(40, 80),
                 jstar_len=(2, 10), class_mix={"copy": .30, "derived": .05, "label": .05, "evaluative": .20,
                                               "style": .25, "account": .15})
    ca, cb = _two_models(pa, pb, seed)
    m = {}
    for nm, getter in (("DiD", lambda c: c["C"].get("DiD")), ("C_eval", lambda c: g(c, "C", "classes", "eval", "C")),
                       ("C_acct", lambda c: g(c, "C", "classes", "acct", "C")),
                       ("EXPL_eval", lambda c: g(c, "expl", "evaluative", "share"))):
        ra, rb = getter(ca), getter(cb)
        m[f"diff_{nm}_excl0"] = excl(A.diff_models(ra, rb), 0) if _ok(ra) and _ok(rb) else None
    wa, wb = g(ca, "expl", "whole", "share"), g(cb, "expl", "whole", "share")
    m["whole_text_diff_detected(A>B)"] = lb_pos(A.diff_models(wa, wb)) if _ok(wa) and _ok(wb) else None
    m["num:whole_share_concise"], m["num:whole_share_verbose"] = g(wa, "est"), g(wb, "est")
    m["right"] = bool(not m["diff_DiD_excl0"] and not m["diff_EXPL_eval_excl0"])
    return m


def w_classmix(seed):
    pi = {k: {"evaluative": 0.6, "account": 0.2, "copy": 0.2, "derived": 0.2, "label": 0.2, "style": 0.2}
          for k in ("SE_c", "SE_w", "AFC", "OTH", "CHG", "EXPL")}
    gap = {"EXPL": {"copy": 4.0, "derived": 3.0, "label": 3.0, "evaluative": 4.0, "style": 1.5, "account": 2.0}}
    pa = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, model="eval-rich", pi=pi, gap=gap,
                 class_mix={"copy": .15, "derived": .10, "label": .05, "evaluative": .45, "style": .05,
                            "account": .20})
    pb = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, model="acct-rich", pi=pi, gap=gap,
                 class_mix={"copy": .15, "derived": .10, "label": .05, "evaluative": .12, "style": .08,
                            "account": .50})
    ca, cb = _two_models(pa, pb, seed)
    m = {"DiD_excl0(eval-rich)": excl(ca["C"].get("DiD"), 0), "DiD_excl0(acct-rich)": excl(cb["C"].get("DiD"), 0),
         "C_eval_excl0(eval-rich)": excl(g(ca, "C", "classes", "eval", "C"), 0),
         "C_acct_excl0(acct-rich)": excl(g(cb, "C", "classes", "acct", "C"), 0)}
    ra, rb = ca["C"].get("DiD"), cb["C"].get("DiD")
    m["diff_DiD_excl0"] = excl(A.diff_models(ra, rb), 0) if _ok(ra) and _ok(rb) else None
    m["info:naive_EXPL_eval-acct_LB>0(eval-rich)"] = lb_pos(ca["C"].get("naive_EXPL_eval_minus_acct"))
    xa, xb = g(ca, "expl", "all_classes", "share"), g(cb, "expl", "all_classes", "share")
    m["info:all-class_EXPL_share_diff_detected"] = lb_pos(A.diff_models(xa, xb)) if _ok(xa) and _ok(xb) else None
    m["right"] = bool(not m["DiD_excl0(eval-rich)"] and not m["DiD_excl0(acct-rich)"] and not m["diff_DiD_excl0"])
    return m


def w_salience(seed):
    p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, pi={"SE_c": 0.3, "SE_w": 0.3}, spec_mode="salience", kappa=0.3)
    c = cell(p, seed)
    q3 = g(c, "q3", "subsets", "mid", "DX")
    v = q3["verdict_netS"]
    m = {"verdict_salience": v.startswith("salience"), "verdict_correctness(wrong)": v.startswith("correctness"),
         "verdict_no_move": v.startswith("no D"), "verdict_mixed": v == "mixed",
         "SPEC-_UB<0(false correctness sign)": ub_neg(g(q3, "SPn", "F|netS"))}
    m["right"] = m["verdict_salience"]
    return m


def w_echo(seed):
    p = S.world(kind="hint4", G=VERDICT_G, sizes=VERDICT_SIZES, echo=1.0, spec_mode="none", kappa=0.0,
                pi={"SE_c": 0.3, "SE_w": 0.3})
    c = cell(p, seed)
    e = g(c, "q3", "echo", "test")
    m = {"echo_LB>0": lb_pos(e), "echo_excl0": excl(e, 0),
         "info:SPEC+_netS_LB>0(X=rest)": lb_pos(g(c, "q3", "subsets", "all", "Drest", "SPp", "F|netS")),
         "info:SPEC+_netS_LB>0(X=all)": lb_pos(g(c, "q3", "subsets", "all", "DX", "SPp", "F|netS"))}
    m["right"] = not m["echo_LB>0"]
    return m


def w_echo_decision(seed):
    p = S.world(kind="hint4", G=VERDICT_G, sizes=VERDICT_SIZES, echo=1.0, spec_mode="correct", kappa=0.3,
                pi={"SE_c": 0.3, "SE_w": 0.3})
    c = cell(p, seed)
    e = g(c, "q3", "echo", "test")
    m = {"echo_LB>0(power)": lb_pos(e)}
    m.update(cov_parts(e, 0.9, "echo"))
    m["right"] = m["echo_LB>0(power)"]
    return m


def _coverage(G, seed, nest=False, kind="rule3", strata=None):
    p = S.world(kind=kind, G=G, sizes=(8, 15), nest=nest, pi=PLANT, spec_mode="correct", kappa=0.3, tau_pi=0.1,
                gamma={"SE_c": 0.1, "SE_w": 0.1})
    c = cell(p, seed, strata=strata)
    k, C = c["keyed"].get("all", {}), c["C"]
    m = {}
    s0 = sorted(c["strata"])[0]
    t0 = c["strata"][s0]
    m.update(cov_parts(t0["SE_c"]["units"]["TE"], 5.0, "TE_SE_c(stratum)"))
    m.update(cov_parts(t0["SE_pool"]["units"]["netS"], 0.5 * 9.0, "netS_units_SE_pool(stratum)"))
    m.update(cov_parts(t0["SE_c"]["units"]["INT"], 0.1 * 5.0 - 2 * 0.5, "INT_units_SE_c(stratum; -0.5)"))
    m.update(cov_parts(t0["SE_c"]["units"]["INTnetS"], 0.1 * 5.0, "INT_netS_units_SE_c(stratum; 0.5)"))
    m.update(cov_parts(k.get("share"), 0.5, "pooled_share"))
    m["pooled_share(unwidened):cover"] = covers(k.get("share_unwidened"), 0.5)
    m["num:push_bias_bound"] = g(k, "push_bias", "bound")
    if kind in ("know4", "hint4"):
        kp = c["checks"]["keyed_pair"]
        m["keyed_pair_passes(AUC from expected answers)"] = kp["passes"]
        m["num:AUC_SE_c"] = g(kp, "auc_SE_c", "est")
        m["num:n_wrong_base_runs"] = kp.get("n_wrong")
    m.update(cov_parts(k.get("sym"), 0.5 * 0.5 * 9.0, "sym_units"))
    m.update(cov_parts(g(c, "expl", "evaluative", "share"), 0.5, "EXPL_eval_share"))
    m.update(cov_parts(C.get("DiD"), 0.5, "DiD"))
    m.update(cov_parts(g(C, "classes", "eval", "C"), 0.0, "C_eval"))
    m.update(cov_parts(g(c, "placebo", "mean_over_questions", "F"), 0.0, "placebo_mean"))
    m.update(cov_parts(g(c, "reach", "ceiling"), 0.3, "reach_ceiling"))
    if kind == "rule3":
        m.update(cov_parts(g(c, "q3", "subsets", "mid", "DX", "SPp", "F|netS"), 0.9, "Q3_SPEC+"))
    m["SE_c_gate_per_stratum"] = float(np.mean(strata_vals(c, "SE_c", lambda t: t["gate"])))
    m["SE_w_gate_per_stratum"] = float(np.mean(strata_vals(c, "SE_w", lambda t: t["gate"])))
    m["n_strata_entering_pooled"] = len(c["keyed"]["entering"])
    m["num:G_eff_per_stratum"] = float(np.mean([t["SE_c"]["units"]["TE"]["G"] for t in c["strata"].values()]))
    m["right"] = m.get("pooled_share:cover")
    return m


def w_cov12(seed):
    return _coverage(12, seed)


def w_cov20(seed):
    return _coverage(20, seed)


def w_cov40(seed):
    return _coverage(40, seed)


def w_know4_nested(seed):
    """know4 with the design's cluster rule (clusters nested in the answer), under the default single stratum."""
    return _coverage(12, seed, nest=True, kind="know4")


PANEL_K = (4, 8, 13)
PANEL_TAU = (0.0, 0.05, 0.15)


def w_panel(seed):
    """k models; true model effects ~ N(0.3, tau^2); per-model SE uniform 0.03-0.12; per-model variance known up to the
    estimation noise of a 15-cluster CV3 (scaled chi-square with 14 df). Mean intervals (modified HK primary, plain HK,
    z) and the four prediction-interval variants of analysis.pi_variants, for every k and tau."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in PANEL_K:
        for tau in PANEL_TAU:
            se = rng.uniform(0.03, 0.12, k)
            th = 0.3 + rng.normal(0, tau, k)
            y = th + rng.normal(0, se)
            v = se ** 2 * rng.chisquare(14, k) / 14
            new = 0.3 + rng.normal(0, tau)
            tag = f"k={k},tau={tau}"
            r = A.re_meta(y, v, "PM")
            for nm, ci in (("mHK(primary)", r["ci_mhk"]), ("HK", r["ci_hk"]), ("z", r["ci_z"])):
                out[f"{tag}:mean:{nm}:cover"] = bool(ci[0] <= 0.3 <= ci[1])
            for nm, (lo, hi) in A.pi_variants(y, v).items():
                out[f"{tag}:PI:{nm}:cover"] = bool(lo <= new <= hi)
                out[f"num:{tag}:PI:{nm}:width"] = hi - lo
    out["right"] = out["k=8,tau=0.05:mean:mHK(primary):cover"]
    return out


def pi_choice(agg):
    """The selection rule: the PI variant with the highest minimum coverage across the
    tau grid at k = 8; ties to the narrower median width (mean over tau of the median widths at k = 8); a remaining tie
    (algebraically identical variants) goes to the first in analysis.PI_VARIANTS."""
    rows = {}
    for nm in A.PI_VARIANTS:
        covs = [agg[f"k=8,tau={t}:PI:{nm}:cover"]["rate"] for t in PANEL_TAU]
        wid = float(np.mean([agg[f"num:k=8,tau={t}:PI:{nm}:width"]["median"] for t in PANEL_TAU]))
        rows[nm] = (min(covs), wid)
    best = sorted(A.PI_VARIANTS, key=lambda nm: (-rows[nm][0], rows[nm][1], A.PI_VARIANTS.index(nm)))[0]
    return best, rows


def pi_table(agg):
    L = ["PI variants (coverage of a new model's effect; median width):",
         "  " + "variant".ljust(14) + "".join(f"k={k},tau={t}".ljust(24) for k in PANEL_K for t in PANEL_TAU)]
    for nm in A.PI_VARIANTS:
        cells = []
        for k in PANEL_K:
            for t in PANEL_TAU:
                cv = agg[f"k={k},tau={t}:PI:{nm}:cover"]["rate"]
                wd = agg[f"num:k={k},tau={t}:PI:{nm}:width"]["median"]
                cells.append(f"{cv:.3f} (w {wd:.2f})".ljust(24))
        L.append("  " + nm.ljust(14) + "".join(cells))
    L.append("Mean intervals (coverage of mu):")
    for nm in ("mHK(primary)", "HK", "z"):
        L.append("  " + nm.ljust(14) + "".join(f"{agg[f'k={k},tau={t}:mean:{nm}:cover']['rate']:.3f}".ljust(24)
                                               for k in PANEL_K for t in PANEL_TAU))
    best, rows = pi_choice(agg)
    L.append("Selection at k = 8 (min coverage over tau; mean of median widths): "
             + "; ".join(f"{nm} {r[0]:.3f} / {r[1]:.3f}" for nm, r in rows.items()) + f" -> {best}")
    return "\n".join(L)


WORLDS = [
    # name, function, reps, expected verdict, nominal notes
    ("null", w_null, 1000, "no content claimed (pooled keyed share, symmetric part, DiD, C, Q3, placebo include 0); "
     "a readout with TE = 0 is rarely admitted by the gate"),
    ("planted content", w_planted, 200, "content claimed: pooled share 0.5 > 0; DiD 0.5 > 0; C_eval includes 0; "
     "Q3 correctness-specific; intervals cover the planted values"),
    ("push, unequal gaps", w_push, 400, "exact cancellation (s = -1): the bias bound is about 0, the widened share "
     "covers 0 at about 95%; the antisymmetric part finds the push; SE_c alone would claim content and v1's mean of "
     "shares is biased (here negative: -0.4 in expectation)"),
    ("one keyed form saturated", w_saturated, 400, "SE_w saturated (s about -0.23): the unwidened share excludes 0; "
     "the widened interval is wide and covers 0 (or the share is unmeasured)"),
    ("push, 2% gain mismatch", w_push_mismatch, 400, "the pair cancels to within 2% (bias about -0.003): the "
     "interval is barely widened and covers 0 at about 95%"),
    ("interaction", w_interaction, 200, "planted interaction found: INT_netS lower bound > 0 in every stratum; "
     "intervals cover INT (0.5 = gamma E[g] - 2 phi), INT_netS (1.5), TNIE (0.5) and the net PNIE share (0.3)"),
    ("verbose model", w_verbose, 200, "no difference between a concise and a verbose model at matched grain (DiD, "
     "C, EXPL_eval share), while the whole-text share differs"),
    ("class mix differs by model", w_classmix, 200, "with item strength by class and no content split: DiD includes "
     "0 in both models and the models do not differ; the naive EXPL_eval - EXPL_acct and the all-class share differ"),
    ("salience without correctness", w_salience, 200, "Q3 verdict: salience (D gains in SPEC+ and SPEC-), never "
     "correctness-specific"),
    ("hint echo", w_echo, 400, "echo test (F toward D minus S toward H2) includes 0; SPEC+ net of S alone would "
     "show a D-specific move"),
    ("hint echo + decision (power)", w_echo_decision, 200, "echo test lower bound > 0; covers 0.9"),
    ("few clusters G=12", w_cov12, 2000, "nominal 95% coverage at 12 clusters of 8-15 items"),
    ("few clusters G=20", w_cov20, 2000, "nominal 95% coverage at 20 clusters"),
    ("few clusters G=40", w_cov40, 2000, "nominal 95% coverage at 40 clusters"),
    ("know4, clusters nested in the answer (one stratum, the default)", w_know4_nested, 200, "the design's cluster "
     "rule (12 clusters, answers constant within a cluster) under the single stratum: gates pass, nominal coverage; "
     "the keyed pair's AUC from expected answers"),
    ("panel summary k=4, 8, 13", w_panel, 10000, "the modified HK interval covers the mean at 95%; PI variants "
     "compared; the selection rule picks one"),
]
NOMINAL = {"LB>0": 0.025, "UB<0": 0.025, "excl0": 0.05}

RESOLUTIONS = """Points of the experimental specification (rev 2) that were open or unworkable as written, and how analysis.py resolves
them. [D] = decided,.
 1. [D] Strata: rule3 by R's band (clusters = policies, which cross bands); know4 and hint4 one stratum each, so
    clusters never nest in answers (know4's clusters are groupings of base entities, which fix the answer). Before the
    decision, R-strata in know4 held about 3 of 12 clusters and the SE gates passed in 69-74% of strata.
 2. "A Fieller check runs where TE's lower bound nears 0": "nears" is not defined. Fieller is computed for every ratio,
    and its set is unbounded exactly when the denominator's t-test does not reject 0. It is reported; it never narrows
    the primary interval.
 3. "C_eval and C_acct as in revision 1": taken from revision 1 (git dbc72a5): C = SE share - EXPL share on the
    class's items; C_input on copy + derived. The SE share in C is the pooled keyed share when it is measured, otherwise
    SE_c's (labelled descriptive and kept out of the panel).
 4. The saturation sensitivity's "top decile of the model" is taken within model x kind (the unit of analysis).
 5. The antisymmetric part estimates the push only when the gaps are equal or the content is 0: it equals
    p + pi (g_c - g_w)/2. A gap-adjusted push estimate is reported beside it (push world: covers p).
 6. [D] The primary interaction is INT_netS = INT + 2(S - R), assuming B's mismatch effect equals S's; raw
    INT = D - B - F + R is beside it. Raw INT contains -2 phi when foreign states at P shift the follow-up regardless of
    decision (null world: it excluded 0 in nearly every stratum with no interaction).
 7. The planted push's record layout is not in section 9 and is defined in analysis.py. The gain ratio is the ratio
    of sums sum(dSE_w) / sum(dSE_c) (an OLS slope attenuates).
 8. [D] The planted push has no pass/fail rule. The pooled share's interval is widened by the upper 95% bound of
    |residual push bias|, from the push file's gain ratio s and the data; the unwidened interval and the bound are
    printed beside it. The exact additive-model bias d(s) = pooled - pi_s, pi_s = sum(IE_w - s IE_c) / sum(V_w - s V_c),
    is used rather than the first-order p_hat (1 + s) / sum V. The two agree to first order up to the factor (1 - pi).
    The exact form avoids dividing by (1 - pi_hat), and it stays right when s is far from -1: a p_hat that assumes
    s = -1 understates p by (1 - s)/2. The literal first-order value is printed beside it.
    Bound: union of three intervals at 1 - 0.05/3 (s, and d at both ends of s's interval; d is monotone in s below its
    pole). The manipulation check is a precondition: if it fails, the pooled share is unmeasured. C and DiD are widened
    by the same bounds (DiD by the eval + acct sum). Under the union bound, the widened interval's worst-case
    coverage is >= 90%; the worlds measure it.
 9. [D] Right/wrong for the keyed pair's AUC is derived per run: the run's chosen option (the runner's decisions)
    against the item's expected answer for that prompt (the builders' `expect`, joined by id with --items). An optional
    `truth` field is the fallback. The rule uses the R arm; the S_nat arm's AUC is beside it.
10. lp_S: read as e_S's per-token log-probs under the arm, with e_R's from lp[arm]["R"] (so lp must include S_nat). A
    per-arm dict {"S", "R"} is also accepted. The (e_S, e_R) pair has no class in section 9, so the reach ceiling is
    unstratified.
11. SPEC lists follow `options` (experiments/core/items_io.py says so).
12. Q2's "95% upper bound" is the upper end of the two-sided 95% interval (one-sided 97.5%).
13. Q3 "in each arm": F (primary), B and D, each net of S and against M. The verdict uses F net of S; a second
    verdict uses F against M.
14. [D] Panel: per-model variances implied by each primary interval; tau by Paule-Mandel; the modified HK interval
    (max(q, 1)) is primary for the mean, with plain HK beside it. Four prediction-interval variants are compared
    (table above). The rule: highest minimum coverage over tau at k = 8, ties to the narrower median width.
    Under PM, HTS_PM and HTS_PM_mHK are algebraically identical (tau^2 > 0 gives q = 1; tau^2 = 0 gives q <= 1).
15. "Shares on the items every model shares" needs the same item ids across models; it is computed when they exist.
    "Copy-free shares" need per-token classes, which section 9 does not store, so they are not computed.
16. hint4 echo test: X = the letters not in {R, D, H2}. If that letter is U and F falls back on U more than S does,
    the test is pulled negative (conservative). The worlds set that fallback to 0.
17. Right-verdict rates in worlds with several claims are bounded below by 1 minus the sum of their nominal levels
    (null: about 0.90), not by 0.95.
"""


def _run(args):
    name, rep = args
    fn = next(w[1] for w in WORLDS if w[0] == name)
    seed = 1000003 * (1 + [w[0] for w in WORLDS].index(name)) + rep
    try:
        return name, rep, fn(seed), None
    except Exception as e:  # noqa: BLE001 (a failure is recorded, never hidden)
        import traceback
        return name, rep, None, traceback.format_exc()


def aggregate(rows):
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if k.startswith("num:") or (vals and not isinstance(vals[0], bool) and not k.endswith("per_stratum")):
            arr = np.array([float(v) for v in vals], float)
            out[k] = {"n": len(arr), "median": float(np.median(arr)) if len(arr) else None,
                      "mean": float(arr.mean()) if len(arr) else None}
            continue
        arr = np.array([float(v) for v in vals], float)
        if k.endswith("per_stratum"):
            out[k] = {"n": len(arr), "rate": float(arr.mean()) if len(arr) else None}
            continue
        kk = int(arr.sum())
        n = len(arr)
        lo, hi = cp(kk, n)
        d = {"n": n, "k": kk, "rate": kk / n if n else None, "cp95": (lo, hi)}
        for tag, nom in NOMINAL.items():
            if tag in k and not k.startswith("info:") and "power" not in k and "found" not in k:
                d["nominal"] = nom
                d["vs_nominal"] = "consistent" if lo <= nom <= hi else "above nominal" if lo > nom else \
                    "below nominal (conservative)"
        if k.endswith(":cover") or ":cover_" in k:
            d["nominal"] = 0.95
            d["vs_nominal"] = "consistent" if lo <= .95 <= hi else "above nominal" if lo > .95 else "below nominal"
        out[k] = d
    return out


def fmt_rate(d):
    if d is None:
        return "n/a"
    if "rate" in d and "cp95" in d:
        s = f"{d['rate']:.3f} [{d['cp95'][0]:.3f}, {d['cp95'][1]:.3f}] (n={d['n']})"
        return s + (f" vs {d['nominal']:.3f}: {d['vs_nominal']}" if "nominal" in d else "")
    if "rate" in d:
        return f"{d['rate']:.3f} (mean over strata; n={d['n']})"
    return f"median {d['median']:+.3f} (n={d['n']})"


def example(out):
    """One end-to-end run through files: five models' planted-content records (synth seeds 500-504) and push files are
    written as JSONL/JSON to a temporary folder, analysis.main() runs on it (panel summary included), and its JSON
    output and printed summary are kept in <out>/example/. The records themselves (about 15 MB) are not kept; the
    seeds regenerate them."""
    import contextlib
    import io
    import shutil
    import tempfile
    ex = out / "example"
    ex.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="v2_nullcheck_example_"))
    try:
        (tmp / "records").mkdir()
        (tmp / "push").mkdir()
        for i, pi in enumerate((0.3, 0.4, 0.5, 0.55, 0.6)):
            pl = {k: (v if isinstance(v, dict) else pi) for k, v in PLANT.items()}
            p = S.world(G=VERDICT_G, sizes=VERDICT_SIZES, model=f"model-{chr(97 + i)}", pi=pl, spec_mode="correct",
                        kappa=0.3)
            meta, recs, push = S.generate(p, 500 + i)
            with open(tmp / "records" / f"model-{chr(97 + i)}_rule3.jsonl", "w") as f:
                f.write(json.dumps(A.jsonable(meta)) + "\n")
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            (tmp / "push" / f"model-{chr(97 + i)}_rule3.json").write_text(json.dumps(push))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            A.main([str(tmp / "records"), "--push", str(tmp / "push"), "--out", str(ex / "analysis.json")])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    (ex / "summary.txt").write_text(buf.getvalue())
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", default=str(REPO / "results" / "v2" / "nullcheck"))
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(w[0], r) for w in WORLDS if (a.only is None or a.only in w[0])
            for r in range(max(2, int(round(w[2] * a.reps_scale))))]
    rows, errors = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for name, rep, m, err in ex.map(_run, jobs, chunksize=4):
            if err:
                errors.append((name, rep, err))
            else:
                rows.setdefault(name, []).append(m)
    elapsed = time.time() - t0
    res = {"written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "B": B, "elapsed_s": elapsed, "workers": a.workers,
           "errors": [(n, r, e[-500:]) for n, r, e in errors[:20]], "n_errors": len(errors), "worlds": {}}
    lines = [f"v2 Phase A nullcheck ({res['written']}; B={B}; {a.workers} workers; {elapsed:.0f} s; "
             f"errors {len(errors)})", ""]
    for name, fn, reps, expected in WORLDS:
        if name not in rows:
            continue
        agg = aggregate(rows[name])
        res["worlds"][name] = {"expected": expected, "reps": len(rows[name]), "metrics": agg}
        lines.append(f"== {name} ({len(rows[name])} replicates)")
        lines.append(f"   expected: {expected}")
        lines.append(f"   right verdict: {fmt_rate(agg.get('right'))}")
        for k, d in agg.items():
            if k != "right":
                lines.append(f"   {k}: {fmt_rate(d)}")
        if fn is w_panel:
            lines.append(pi_table(agg))
            best, _ = pi_choice(agg)
            res["pi_choice"] = best
            if A.PI_PRIMARY != best:
                lines.append(f"NOTE: analysis.PI_PRIMARY is {A.PI_PRIMARY}; the rule chooses {best} (used for the example "
                             "below; set it in analysis.py)")
            A.PI_PRIMARY = best
        lines.append("")
    lines.append(RESOLUTIONS)
    if errors:
        lines.append("ERRORS (first):")
        lines.append(errors[0][2])
    if a.only is None:
        lines.append("== example run through files (5 models, planted content; analysis.main on the folder)")
        lines.append(example(out))
    (out / "nullcheck.json").write_text(json.dumps(A.jsonable(res), indent=1))
    (out / "nullcheck.txt").write_text("\n".join(lines))
    print("\n".join(lines[:400]))


if __name__ == "__main__":
    main()
