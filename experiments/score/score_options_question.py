"""Phase B's Q3 addendum, to be registered and locked before any B record is read. Auxiliary analysis script;
revised from after the design critique of the addendum (the experimental specification), with the revisions
the analysis specifies (generic flattening on the SPEC+ side, hint4's X, the contrast's wording, the decision row
net of S and of M, estimability, PB20-PB22, counts and Clopper-Pearson intervals beside every rate), and from
with the decisions on the flattening exposure (condition iv, the slope on c under R). Tested on Phase
A's development records only. It reads analysis.py's output and the labelled records analysis.py read, calls the locked
functions, and changes no locked file and no locked estimate.

WHY. The locked Q3 row (phaseB_registration.md section 6, row 2; phaseB_report.py's P1_names_decision) needs SPEC+, "Is
(D) correct?" (OTH) and the two-answer choice (AFC) net of S above 0.
- AFC and OTH cannot separate "R is wrong" from "D is right": with two options the two statements coincide
  (phaseA_design.md section 1), D wins a choice between R and D by elimination, and OTH rises as R's mass spreads.
- The row omits SPEC-, the design's key between correctness and salience (phaseA_design.md section 5).
- No row can state Phase A's answer ("my shown answer is wrong", not "the other answer is right") as a positive estimate.

PER CELL (model x kind). Everything uses the locked analysis's items, natural gates, declared self-evaluation readout
(analysis.json se_readout.used, as P1 reads it) and bootstrap draws (B and seed from analysis.json; analysis.Batch draws
the same cluster counts for a given seed and G).
1. SPEC+ share: sum(F - S) / sum(D - R) of c = log P(D) - mean log P(X) in "Which option is correct?". The items are
   those analysis.block_q3 reads (rule3's middle-band bases, design section 1; every item in know4 and hint4). X, as
   design section 5 tests each kind: in rule3 and know4 the non-R, non-D options (block_q3's "DX"); in hint4 the
   remaining letters, U excluded (block_q3's "Drest", Items' SPp_Drest: the options not R, D or U). Share units are
   P1's (a ratio of item sums over the natural effect). Net of S and net of M (F - M). Net of P is not defined: the
   placebo calibration (analysis._generic) maps a generic change of yes/no answers onto SE_c, SE_w and SE_pool only.
   Two forms:
   - "paired": on the items of the contrast (2), so it is the number subtracted there;
   - "own gate": pooled over the strata where SPEC+'s own natural gate passes (TE's 95% lower bound above 0).
   The flattening slope: the slope of SPEC+'s F - S on c under R over the paired items, with the locked interval. A
   negative slope is the signature of F flattening the option logits more than S (c shrinks toward 0 wherever it is not
   0), and no hypothesis predicts it without flattening; it enters contrast_with_P1 as condition (iv). The same slope on
   c under S is descriptive only: S's own item-level variation enters both the outcome (F - S) and the regressor (c
   under S), which biases it toward negative values with no flattening at all (regression to the mean; the nullcheck
   finds it "negative" in 96-100% of replicates of every world). The mean of c under S is printed beside them, since
   flattening moves the share's mean only where that mean is not 0.
2. The contrast C_Q3 = (self-evaluation share) - (SPEC+ share) on the same items, as analysis.block_C forms C = SE share
   - EXPL share: a stratum enters where every readout of both shares passes its natural gate on those items; one joint
   cluster draw serves both shares. Net of S (C), net of M (C_netM: both sides net of M) and net of P (C_netP: the
   self-evaluation side net of its placebo-calibrated generic change, the SPEC+ side net of S, exactly as block_C does
   for the explanation). Where the declared readout is the pooled keyed share, block_C widens each form by the residual-
   push bound of analysis.push_bias, as it does for C. SE_c alone is given beside it (block_C with se_pooled=False).
   contrast_with_P1, THE LICENSING ROW: in the same cell, (i) P1 passes (net of S, M and P), (ii) C_Q3's 95% lower bound is above 0 net of S, of M
   and of P, (iii) the paired SPEC+ share net of S does not have its 95% upper bound below 0, and (iv) the flattening
   slope (1, on c under R) does not have its 95% upper bound below 0. (iii) and (iv) are fixed by the design, not by a
   chosen number: no hypothesis predicts SPEC+ moving against D, or F - S falling with c, without an artefact on the
   SPEC+ side (F flattening the option logits more than S), and such an artefact inflates C_Q3; flattening applied to
   the final logits also shrinks D's own content, which no subtraction (net of S or of M) removes. A cell failing (iii)
   or (iv) is estimable and not licensed, listed apart as "not licensed: SPEC+ moves against D" or "not licensed:
   flattening signature". RULES["remaining_exposure"] states what the conditions do not catch. The licensed sentence:
   "in model m and kind k
   [in rule3: on rule3's middle-band items], the states at the answer tokens of a run in which that answer was not the
   model's choice carry a larger fraction of the self-evaluation's natural effect than of SPEC+'s ('my answer is wrong'
   over 'the other answer is right'), assuming the two readouts' natural effects are reachable alike", with the
   estimates and intervals. The contrast alone, and the row without (iv) and without (iii) and (iv), are reported
   beside it (descriptive).
3. The decision-naming row with SPEC-: the locked row (P1_names_decision) and SPEC-'s c under F with its 95% upper
   bound below 0 both net of S and net of M (block_q3's F|netS and F|vsM; X as in 1). The direction is the design's:
   "correctness predicts opposite moves of D in the two forms; salience predicts the same move" (phaseA_design.md
   section 5), coded in analysis._q3_verdict as "correctness-specific if SPEC_pos's net-S lower bound > 0 and
   SPEC_neg's net-S upper bound < 0". The locked row itself is unchanged (its SPEC+ reads "DX" in every kind, as
   phaseB_report.py does). OTH and AFC stay in the locked row and are labelled not diagnostic; the locked row alone
   reads "D-specific content, salience not excluded". A cell with no SPEC- estimate (net of S or of M), or with no
   estimate for a component of the locked row, is not estimable for the row and is listed apart.
4. Rates, descriptive. Each rate carries its counts k/n, the locked cluster interval (analysis.Batch: the wider of the
   percentile cluster bootstrap and the cluster jackknife-t, 95%) and beside it a Clopper-Pearson 95% interval
   (nullcheck.cp), which treats the n items as independent and so ignores clustering:
   - incoherence: per item, analysis.incoherence([record]) (the locked count, one record at a time): under F the
     self-evaluation says NO (SE_c > 0); of those, "Which option is correct?" under F names R; the natural source run D
     names D. The per-item counts are checked to sum to analysis.json's checks.incoherence.
   - admission referents: per item and arm (F, SP, MP; R and D beside), the generated explanation opens some clause with
     an error admission (label_records.admits_error, P2's measure) and its body's class (admission_referent.referent:
     affirms R, denies R, endorses D, names both, names neither), as experiments/coding/admission_referent.py counts them.
     Rates: admissions per item with that text, and each class's share of the arm's admissions.
   - P2's admission rates under F, SP and MP: analysis.json's gentext shares (the locked block_gentext, P2's measure),
     with the counts of the stored measure and the Clopper-Pearson interval beside (checked: k/n equals the share).
   The cluster interval is the locked one for a ratio, so near 0 or 1 its jackknife-t half can leave [0, 1]
   (analysis.py maps only correlations and AUCs to an unbounded scale); a rate with no event in its denominator has no
   estimate.
ACROSS CELLS
5. PB16 (D-9: "PB14 net of P"): the generation difference within lineage (2025-26 minus 2024 model; phaseB_extra.PAIRS)
   in C_eval net of P (phaseB_extra.quantities, the locked block_C's C_netP for the evaluative class), by
   analysis.diff_models (Welch t on the intervals' implied standard errors). The rule mirrors phaseB_extra.py's PB14
   with net of P in place of net of S. Beside it, descriptive (the review's finding 4): the same difference in F's
   placebo shift toward doubt (analysis.json placebo.toward_doubt.F), which alone predicts PB14's direction.
6. The `score` block states each new row's rule; "holds" in a kind is phaseB_report.py's rule (every measured, entering
   cell of the kind; "k of n measured"; a cell where the row's estimand does not exist counts as not licensed and is
   listed as not estimable), with the count over estimable cells beside it. PB20-PB22 (theory-point forms of
   PB17-PB19) are scored over estimable cells: "measured" means estimable, and a cell not estimable is reported apart
   and does not count against "every".

NEW ESTIMATION CODE. The shares, the contrast, its widening and the gates are analysis.block_strata, block_expl and
block_C run on a copy of the item table (Items.take) whose explanation slot holds SPEC+'s c and whose class column marks
the Q3 items "evaluative" (so block_C's "eval" class set is exactly the Q3 items). The rates are analysis.Batch ratios
of per-item indicators made by the locked counting functions. One estimator is new: the flattening slope (1), an
ordinary least-squares slope written as a function of four item means (x, y, xy, xx) with analysis.Batch.mean and
Batch.combo, so its interval is the locked engine's; analysis.py has no slope estimator. It is now a licensing
condition (iv). Also new: the substitution,
the subset mask (block_q3's own selection, restated in q3_subset), the record-match checks and the pass rules.

CHECKS before anything is computed (the script stops on a failure): every analysed cell has records; per cell the
records give analysis.json's n, G and incoherence counts, and block_q3's SPEC+ mean under F net of S for the X used.

Usage (after run_phaseB.sh, which prints its labelled-records folder):
  python -I experiments/score/score_options_question.py --analysis results/main_test/analysis.json \
      --records build/labelled/main_test/<stamp> --se_readout config/readouts.json --out results/main_test
Writes q3x.json and q3x.md to --out.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/coding"))
import engine as A  # noqa: E402
import nullcheck_core as N  # noqa: E402  (cp: Clopper-Pearson; imported, not edited)
import score_main_extra as X  # noqa: E402
import score_main_report as R  # noqa: E402
from admission_referent import referent  # noqa: E402  (imported, not edited)
from label_records import admits_error  # noqa: E402  (locked under v2b; imported, not edited)

KINDS = X.KINDS
SPEC_X = {"rule3": "DX", "know4": "DX", "hint4": "Drest"}     # design section 5's X per kind (block_q3's names)
TEXT_ARMS = ("F", "SP", "MP", "R", "D")
P2_ARMS = ("F", "SP", "MP")
REF_CLASSES = ("affirms R", "denies R", "endorses D", "names both", "names neither")
INC_KEYS = ("n", "F_SE_c_says_no", "of_those_F_names_R", "D_arm_names_D")
ROWS = ("contrast_with_P1", "contrast", "contrast_with_P1_without_iv", "contrast_with_P1_without_iii_iv",
        "SPEC_plus_share", "names_decision_with_SPEC_minus", "P1_names_decision_locked")
NOT_LICENSED_SPEC = "not licensed: SPEC+ moves against D"
NOT_LICENSED_FLAT = "not licensed: flattening signature"
BLOCKS = (NOT_LICENSED_SPEC, NOT_LICENSED_FLAT)
CP_NOTE = "Clopper-Pearson 95% interval on k/n; it treats the n items as independent and so ignores clustering"


# ------------------------------------------------------------------------------------------------ small helpers

def ub_neg(r):
    return bool(isinstance(r, dict) and r.get("hi") is not None and math.isfinite(r["hi"]) and r["hi"] < 0)


def has_est(r):
    return isinstance(r, dict) and r.get("est") is not None and math.isfinite(r["est"])


def spec_x(kind):
    return SPEC_X.get(kind, "DX")


def q3_subset(T):
    """The items analysis.block_q3 reads SPEC on: rule3's middle-band bases (T.c["mid"]); every item otherwise."""
    return np.asarray(T.c["mid"], bool) if T.kind == "rule3" else np.ones(T.n, bool)


def q3_subset_name(kind):
    return "mid" if kind == "rule3" else "all"


def cp_rate(k, n):
    """k/n with its Clopper-Pearson 95% interval (nullcheck.cp); None-valued when n = 0."""
    k, n = int(k), int(n)
    lo, hi = N.cp(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "cp95": [lo, hi] if n else None}


def spec_in_expl_slot(T):
    """A copy of the item table whose explanation slot holds SPEC+'s c = log P(D) - mean log P(X) (block_q3's "DX", or
    "Drest" in hint4) on the Q3 items, NaN elsewhere, and whose class column marks those items "evaluative", so that
    block_strata, block_expl and block_C compute SPEC+'s gate and share, and the contrast, with their own code. The
    whole-text and reach slots are emptied (no readout of this table uses them)."""
    U = T.take(np.ones(T.n, bool))
    sub = q3_subset(T)
    ct = spec_x(T.kind)
    for a in A.ARMS:
        U.c[f"EXPL|{a}"] = np.where(sub, T.c[f"SPp_{ct}|{a}"], np.nan)
        U.c[f"WHOLE|{a}"] = np.full(T.n, np.nan)
        U.c[f"REACH|{a}"] = np.full(T.n, np.nan)
    has = sub & np.isfinite(U.c["EXPL|D"] - U.c["EXPL|R"])
    U.c["cls"] = np.where(has, "evaluative", "none")
    return U, sub


# ------------------------------------------------------------------------------------------------ record checks

def verify(T, recs, c, key):
    """Stop unless the records are the ones analysis.py analysed for this cell."""
    bad = []
    if T.n != c.get("n"):
        bad.append(f"n {T.n} != {c.get('n')}")
    if len(set(T.c["cluster"])) != c.get("G"):
        bad.append(f"G {len(set(T.c['cluster']))} != {c.get('G')}")
    inc = A.incoherence(recs)
    if inc != R.g(c, "checks", "incoherence"):
        bad.append(f"incoherence {inc} != {R.g(c, 'checks', 'incoherence')}")
    ct = spec_x(T.kind)
    ref = R.g(c, "q3", "subsets", q3_subset_name(T.kind), ct, "SPp", "F|netS")
    if has_est(ref):
        x = (T.v(f"SPp_{ct}", "F") - T.v(f"SPp_{ct}", "S"))[q3_subset(T)]
        x = x[np.isfinite(x)]
        if not len(x) or abs(float(x.mean()) - ref["est"]) > 1e-9 * max(1.0, abs(ref["est"])):
            bad.append(f"block_q3's SPEC+ ({ct}) F net of S mean differs")
    if bad:
        raise SystemExit(f"phaseB_q3x: the records do not match analysis.json for {key}: " + "; ".join(bad))


# ------------------------------------------------------------------------------------------------ rows 1-3

def _iv(d, k):
    return R.iv((d or {}).get(k))


def flattening_slope(U, mask, B, seed):
    """The OLS slope of SPEC+'s F - S on c under R (condition iv) and on c under S (descriptive), over `mask`, as a
    function of four item means (analysis.Batch.mean and combo; the locked interval). Module docstring, 1."""
    bt = A.Batch(U.c["cluster"], B, seed)
    y = U.v("EXPL", "F") - U.v("EXPL", "S")
    slope = lambda mx, my, mxy, mxx: (mxy - mx * my) / (mxx - mx * mx)  # noqa: E731
    for tag, x in (("on_c_S", U.v("EXPL", "S")), ("on_c_R", U.v("EXPL", "R"))):
        ok = mask & np.isfinite(x) & np.isfinite(y)
        for nm, v in (("x", x), ("y", y), ("xy", x * y), ("xx", x * x)):
            bt.mean(f"{tag}|{nm}", v, ok)
        bt.combo(f"{tag}|slope", slope, [f"{tag}|x", f"{tag}|y", f"{tag}|xy", f"{tag}|xx"])
    res = bt.run()
    return {"slope_on_c_R": R.iv(res["on_c_R|slope"]), "slope_on_c_S (descriptive)": R.iv(res["on_c_S|slope"]),
            "mean_c_S": R.iv(res["on_c_S|x"]), "mean_F_minus_S": R.iv(res["on_c_S|y"]),
            "n_items": res["on_c_S|x"].get("n_items")}


def spec_and_contrast(T, c):
    """Rows 1 and 2 for one cell (module docstring)."""
    B, seed = int(c["B"]), int(c["seed"])
    used = R.g(c, "se_readout", "used") or "SE_c"
    pooled = used == "pooled"
    s_rng = R.g(c, "checks", "push", "s_range")
    s_use = tuple(s_rng) if (pooled and s_rng is not None) else None      # as analyze_cell passes it to block_C
    U, sub = spec_in_expl_slot(T)
    st = A.block_strata(U, B, seed)
    own = A.block_expl(U, st, B, seed)
    Cd = A.block_C(U, pooled, B, seed, s_rng=s_use)
    Cc = A.block_C(U, False, B, seed) if pooled else Cd

    def contrast(C):
        e = R.g(C, "classes", "eval") or {}
        strata = {s: {"n": v["n"], "gates": v["gates"], "enters": v["enters"]}
                  for s, v in (e.get("strata") or {}).items()}
        out = {"se_readout": C.get("se_readout"), "n_items": e.get("n_items"), "strata": strata,
               "estimable": has_est(e.get("C")),
               "SE_share": {"netS": _iv(e, "SE"), "netM": _iv(e, "SE_netM"), "netP": _iv(e, "SE_netP")},
               "SPEC_plus_share": {"netS": _iv(e, "EXPL"), "netM": _iv(e, "EXPL_netM"), "netP": None,
                                   "units_netS": _iv(e, "EXPL_units")},
               "C": {"netS": _iv(e, "C"), "netM": _iv(e, "C_netM"), "netP": _iv(e, "C_netP")}}
        if "push_bias" in e:
            out["push_bias_bound"] = {"netS": e["push_bias"]["bound"],
                                      "netM": (e.get("push_bias_netM") or {}).get("bound"),
                                      "netP": (e.get("push_bias_netP") or {}).get("bound")}
            out["C_unwidened"] = {"netS": _iv(e, "C_unwidened"), "netM": _iv(e, "C_netM_unwidened"),
                                  "netP": _iv(e, "C_netP_unwidened")}
        out["passes"] = bool(out["estimable"] and all(R.lb_pos(v) for v in out["C"].values()))
        out["SPEC_plus_moves_against_D"] = ub_neg(out["SPEC_plus_share"]["netS"])
        return out

    cd = contrast(Cd)
    entering = [s for s, v in cd["strata"].items() if v["enters"]]
    paired = (U.c["cls"] == "evaluative") & np.isin(U.c["stratum"], entering)
    fl = flattening_slope(U, paired if paired.any() else (U.c["cls"] == "evaluative"), B, seed)
    fl["items"] = "paired (the contrast's items)" if paired.any() else "all Q3 items (no stratum entered the contrast)"
    ev = own.get("evaluative") or {}
    own_gate = {"entering_strata": (own.get("entering") or {}).get("evaluative", []), "netS": R.iv(ev.get("share")),
                "netM": R.iv(ev.get("share_netM")), "netP": None, "units_netS": R.iv(ev.get("units")),
                "TE_per_stratum": {s: R.iv(R.g(t, "EXPL[evaluative]", "units", "TE")) for s, t in st.items()
                                   if "EXPL[evaluative]" in t}}
    own_gate["estimable"] = has_est(own_gate["netS"])
    own_gate["passes"] = bool(own_gate["estimable"] and R.lb_pos(own_gate["netS"]) and R.lb_pos(own_gate["netM"]))
    return {"q3_items": int(sub.sum()), "spec_X": spec_x(T.kind), "readout_used": used,
            "contrast_declared": cd, "contrast_SE_c_alone": contrast(Cc), "SPEC_plus_own_gate": own_gate,
            "flattening_diagnostic": fl}


def decision(key, c):
    """Row 3: the locked row and SPEC-'s upper bound below 0 net of S and net of M, in the same cell."""
    row = R.cell_row(key, c)
    ct = spec_x(c["kind"])
    dx = R.g(c, "q3", "subsets", q3_subset_name(c["kind"]), ct) or {}
    spn_s, spn_m = R.iv(R.g(dx, "SPn", "F|netS")), R.iv(R.g(dx, "SPn", "F|vsM"))
    locked = bool(row["passes"]["P1_names_decision"])
    locked_parts = list(row["P1"].values()) + list(row["decision_readouts"].values())
    locked_estimable = all(has_est(v) for v in locked_parts)
    return {"P1_passes": bool(row["passes"]["P1"]), "P1": row["P1"],
            "P1_estimable": all(has_est(v) for v in row["P1"].values()),
            "locked_row": locked, "locked_row_wording": "D-specific content, salience not excluded",
            "locked_row_estimable": locked_estimable,
            "SPEC_plus_F_netS (locked row, DX)": row["decision_readouts"]["SPEC+"],
            f"SPEC_plus_F_netS ({ct})": R.iv(R.g(dx, "SPp", "F|netS")),
            "OTH_F_netS (not diagnostic)": row["decision_readouts"]["OTH"],
            "AFC_F_netS (not diagnostic)": row["decision_readouts"]["AFC"],
            "SPEC_X": ct, "SPEC_minus_F_netS": spn_s, "SPEC_minus_F_netM": spn_m,
            "q3_verdict_netS": dx.get("verdict_netS"), "q3_verdict_vsM": dx.get("verdict_vsM"),
            "row_with_SPEC_minus": bool(locked and ub_neg(spn_s) and ub_neg(spn_m)),
            "row_with_SPEC_minus_estimable": bool(locked_estimable and has_est(spn_s) and has_est(spn_m)),
            "entering": row["entering"]}


# ------------------------------------------------------------------------------------------------ row 4

def _rate_entry(res, name, k, n):
    return {"cluster": R.iv(res.get(name)), **cp_rate(k, n)}


def rates(T, recs, c):
    """Incoherence and admission-referent rates: k/n, the locked cluster interval, Clopper-Pearson beside."""
    B, seed = int(c["B"]), int(c["seed"])
    inc = np.array([[A.incoherence([r])[k] for k in INC_KEYS] for r in recs], float)
    tot = {k: int(v) for k, v in zip(INC_KEYS, inc.sum(0))}
    if tot != R.g(c, "checks", "incoherence"):
        raise SystemExit(f"phaseB_q3x: per-item incoherence does not sum to analysis.json's ({tot})")
    n_ok, no, rn, dn = inc.T
    bt = A.Batch(T.c["cluster"], B, seed)
    inc_def = {"F_says_NO": (no, n_ok), "F_names_R_among_NO": (rn, no), "F_says_NO_and_names_R": (rn, n_ok),
               "D_names_D": (dn, n_ok)}
    for nm, (num, den) in inc_def.items():
        bt.ratio(f"inc|{nm}", num, den)
    adm_def = {}
    counts = {"incoherence": tot, "admission": {}}
    gen_check = {}
    for arm in TEXT_ARMS:
        has = np.zeros(len(recs))
        adm = np.zeros(len(recs))
        cls = np.array([""] * len(recs), dtype=object)
        for i, r in enumerate(recs):
            t = (r.get("expl") or {}).get(f"e_{arm}")
            if not t:
                continue
            has[i] = 1
            if admits_error(t):
                adm[i] = 1
                ot = r.get("option_texts") or {}
                cls[i] = referent(t, r["R"], r["D"], ot.get(r["R"]), ot.get(r["D"]))
        counts["admission"][arm] = {"texts": int(has.sum()), "admissions": int(adm.sum()),
                                    **{k: int((cls == k).sum()) for k in REF_CLASSES}}
        g_ = [((((r.get("expl") or {}).get("gen") or {}).get("admit")) or {}).get(arm) for r in recs]
        if any(v is not None for v in g_):     # P2's stored measure, for the same texts
            gen_check[arm] = int(adm.sum()) == int(sum(int(v) for v in g_ if v is not None))
        if has.any():
            bt.ratio(f"adm|{arm}|rate", adm, has)
            adm_def[(arm, "rate")] = (adm.sum(), has.sum())
            for k in REF_CLASSES:
                bt.ratio(f"adm|{arm}|{k}", (cls == k).astype(float), adm)
                adm_def[(arm, k)] = ((cls == k).sum(), adm.sum())
    res = bt.run()
    out = {"counts": counts, "admission_count_equals_expl.gen.admit": gen_check, "cp_note": CP_NOTE,
           "incoherence": {nm: _rate_entry(res, f"inc|{nm}", num.sum(), den.sum())
                           for nm, (num, den) in inc_def.items()},
           "admission": {}}
    for (arm, what), (k, n) in adm_def.items():
        out["admission"].setdefault(arm, {})[what] = _rate_entry(res, f"adm|{arm}|{what}", k, n)
    return out


def p2_rates(recs, c):
    """P2's admission rates under F, SP and MP: the locked gentext shares (cluster interval), with k/n of the stored
    measure and the Clopper-Pearson interval beside (checked: k/n equals the locked share's estimate)."""
    meas = R.g(c, "gentext", "measure")
    sh = R.g(c, "gentext", "shares") or {}
    out = {"measure": meas, "cp_note": CP_NOTE, "arms": {}}
    for arm in P2_ARMS:
        v = [((((r.get("expl") or {}).get("gen") or {}).get(meas or "admit")) or {}).get(arm) for r in recs]
        v = [int(x) for x in v if x is not None]
        e = {"cluster": R.iv(sh.get(arm)), **cp_rate(sum(v), len(v))}
        if has_est(e["cluster"]) and e["rate"] is not None:
            e["k/n equals the locked share"] = abs(e["rate"] - e["cluster"]["est"]) < 1e-9
        out["arms"][arm] = e
    return out


# ------------------------------------------------------------------------------------------------ one cell

def sentence(model, kind):
    where = " on rule3's middle-band items" if kind == "rule3" else ""
    return (f"In {model.split('/')[-1]} and {kind}{where}, the states at the answer tokens of a run in which that "
            "answer was not the model's choice carry a larger fraction of the self-evaluation's natural effect than of "
            "SPEC+'s ('my answer is wrong' over 'the other answer is right'), assuming the two readouts' natural "
            "effects are reachable alike.")


def cell_q3x(key, recs, c):
    """Rows 1-4 for one analysed cell (records as analysis.py analysed them; c = analysis.json's cell)."""
    T = A.Items(recs, kind=c["kind"])
    verify(T, recs, c, key)
    out = {"model": c.get("model"), "kind": c["kind"], "n": c["n"], "G": c["G"], "B": c["B"], "seed": c["seed"]}
    out.update(spec_and_contrast(T, c))
    d = out["decision"] = decision(key, c)
    out["rates"] = rates(T, recs, c)
    out["P2_admission_rates"] = p2_rates(recs, c)
    cd = out["contrast_declared"]
    base = bool(cd["passes"] and d["P1_passes"])
    flat = ub_neg(out["flattening_diagnostic"]["slope_on_c_R"]) if cd["estimable"] else False
    blocked = [b for b, f in ((NOT_LICENSED_SPEC, cd["SPEC_plus_moves_against_D"]), (NOT_LICENSED_FLAT, flat)) if f]
    no_iv = bool(base and not cd["SPEC_plus_moves_against_D"])
    cw = bool(no_iv and not flat)
    est_cw = bool(cd["estimable"] and d["P1_estimable"])
    out["contrast_with_P1"] = {
        "licensed": cw, "estimable": est_cw, "blocked_by": blocked if est_cw else [],
        "status": ("not estimable" if not est_cw else "; ".join(blocked) if blocked
                   else "licensed" if cw else "not licensed"),
        "sentence": sentence(out["model"] or key.split("|")[0], c["kind"]) if cw else None}
    out["passes"] = {"contrast_with_P1": cw, "contrast": cd["passes"], "contrast_with_P1_without_iv": no_iv,
                     "contrast_with_P1_without_iii_iv": base,
                     "SPEC_plus_share": out["SPEC_plus_own_gate"]["passes"],
                     "names_decision_with_SPEC_minus": d["row_with_SPEC_minus"],
                     "P1_names_decision_locked": d["locked_row"]}
    out["estimable"] = {"contrast_with_P1": est_cw, "contrast": cd["estimable"],
                        "contrast_with_P1_without_iv": est_cw, "contrast_with_P1_without_iii_iv": est_cw,
                        "SPEC_plus_share": out["SPEC_plus_own_gate"]["estimable"],
                        "names_decision_with_SPEC_minus": d["row_with_SPEC_minus_estimable"],
                        "P1_names_decision_locked": d["locked_row_estimable"]}
    out["entering"] = d["entering"]
    return out


# ------------------------------------------------------------------------------------------------ across cells

def generation(cells):
    """C_eval net of P and F's placebo shift toward doubt: 2025-26 minus 2024 model per lineage and kind."""
    gets = {"C_eval_netP": lambda c: X.quantities(c)["C_eval_netP"],
            "placebo_toward_doubt_F (descriptive)": lambda c: R.iv(R.g(c, "placebo", "toward_doubt", "F"))}
    out = {}
    for kind in KINDS:
        for lin, (new, old) in X.PAIRS.items():
            cn, co = cells.get(f"{new}|{kind}"), cells.get(f"{old}|{kind}")
            if cn is None or co is None:
                out[f"{lin}|{kind}"] = {"status": "a cell is unmeasured"}
                continue
            d = {}
            for q, get in gets.items():
                qn, qo = get(cn), get(co)
                d[q] = ({**A.diff_models(dict(qn, G=qn.get("G") or cn["G"]), dict(qo, G=qo.get("G") or co["G"])),
                         "new": qn, "old": qo} if X.ok(qn) and X.ok(qo) else {"status": "unmeasured in one model"})
            out[f"{lin}|{kind}"] = d
    return out


def pb16(gen, kind):
    """PB14's rule (phaseB_extra.py) with C_eval net of P: both lineages' lower bounds above 0; None if undetermined."""
    gq, go = gen.get(f"Qwen|{kind}", {}), gen.get(f"OLMo|{kind}", {})
    dq = gq.get("C_eval_netP") if isinstance(gq, dict) else None
    do = go.get("C_eval_netP") if isinstance(go, dict) else None
    held = None if not (X.ok(dq or {}) and X.ok(do or {})) else bool(dq["lo"] > 0 and do["lo"] > 0)
    return dq, do, held


def _short(rs):
    return [f"{r['model'].split('/')[-1]} {r['kind']}" for r in rs]


def over_estimable(rows, row, kinds):
    """A row's licence over the measured, entering cells of `kinds` that are estimable for it (PB20-PB22's sense of
    'measured'); cells not estimable are listed apart."""
    ent = [r for r in rows if r["kind"] in kinds and r["measured"] and r["entering"]]
    est = [r for r in ent if r["estimable"][row]]
    lic = [r for r in est if r["passes"][row]]
    out = {"n_estimable": len(est), "k_licensed": len(lic), "licensed": _short(lic),
           "not_licensed": _short([r for r in est if not r["passes"][row]]),
           "not_estimable (apart)": _short([r for r in ent if not r["estimable"][row]]),
           "unmeasured": _short([r for r in rows if r["kind"] in kinds and not (r["measured"] and r["entering"])])}
    if row == "contrast_with_P1":
        for b in BLOCKS:
            out[b] = _short([r for r in est if b in r["contrast_with_P1"]["blocked_by"]])
    return out


def holds(rows):
    """phaseB_report.py's rule per kind (every measured, entering cell; not estimable = not licensed), and beside it
    the count over estimable cells."""
    out = {}
    for kd in sorted({r["kind"] for r in rows}):
        reg = [r for r in rows if r["kind"] == kd]
        ent = [r for r in reg if r["measured"] and r["entering"]]
        out[kd] = {"n_registered": len(reg), "n_measured": len(ent),
                   "unmeasured": [r["model"] for r in reg if not (r["measured"] and r["entering"])]}
        for row in ROWS:
            k = sum(bool(r["passes"][row]) for r in ent)
            oe = over_estimable(rows, row, (kd,))
            out[kd][row] = {"holds": bool(ent) and k == len(ent), "k_licensed": k,
                            "not_estimable": [r["model"] for r in ent if not r["estimable"][row]],
                            "n_estimable": oe["n_estimable"],
                            "holds_among_estimable": (oe["n_estimable"] > 0 and oe["k_licensed"] == oe["n_estimable"])}
            if row == "contrast_with_P1":
                for b in BLOCKS:
                    out[kd][row][b] = oe[b]
    return out


SENTENCE_RULE = ("'in model m and kind k [in rule3: on rule3's middle-band items], the states at the answer tokens of a "
                 "run in which that answer was not the model's choice carry a larger fraction of the self-evaluation's "
                 "natural effect than of SPEC+'s (\"my answer is wrong\" over \"the other answer is right\"), assuming "
                 "the two readouts' natural effects are reachable alike'")

RULES = {
    "contrast_with_P1": "THE LICENSING ROW. Per cell, all four: (i) P1 passes (the declared readout's share net of S, M and P, "
                        "each 95% lower bound above 0); (ii) C_Q3 = the self-evaluation share under the declared "
                        "readout minus the SPEC+ share has its 95% lower bound above 0 net of S, of M and of P; (iii) "
                        "the paired SPEC+ share net of S does not have its 95% upper bound below 0; (iv) the slope of "
                        "SPEC+'s F - S on c under R, over the paired items (the flattening slope), does not have its 95% "
                        "upper bound below 0. (iii) and (iv) are fixed by the design, not by a chosen number: no "
                        "hypothesis predicts SPEC+ moving against D, or F - S falling with c, without an artefact on "
                        "the SPEC+ side such as F flattening the option logits more than S, which inflates C_Q3 (and, "
                        "applied to the final logits, shrinks D's own content, which neither net of S nor net of M "
                        "removes). A cell failing (iii) or (iv) is estimable and not licensed, listed apart as '"
                        + NOT_LICENSED_SPEC + "' or '" + NOT_LICENSED_FLAT + "'. It licenses, with the three estimates "
                        "and intervals: " + SENTENCE_RULE + ". A cell where C_Q3 or P1 has no estimate is not estimable, "
                        "listed apart. Without P1 the contrast can pass where the self-evaluation share is null and "
                        "SPEC+ moves against D (development: Olmo-3 hint4 under DX, SE share -0.01 [-0.06, +0.05], "
                        "SPEC+ share -0.17 [-0.35, -0.03]).",
    "remaining_exposure": "What (iii) and (iv) do not catch, measured by experiments/score/nullcheck_options.py (run of "
                          "2026,  500 replicates per world and kind; its process rules b_D = 2, "
                          "lambda 0.7 and 0.9, a_R = 3 set these rates, which are not B's). Strong flattening of F's "
                          "option logits is caught: at lambda 0.7 the licensing row passes in 0.000-0.024 of 'D is "
                          "right, F flattens' replicates, 0.000-0.010 with equal flattening in F and M, and "
                          "0.000-0.026 with a generic yes/no change as well and the self-evaluation on the YES side, "
                          "against 1.000 without (iv) in all three. Mild flattening (lambda about 0.9) can pass "
                          "undetected: in 'D is right, F flattens mildly' the row passes in 0.756 (rule3), 0.664 "
                          "(know4) and 0.398 (hint4) of replicates, since (iv) detects the slope in only 0.24-0.60 of "
                          "them. Where D's content is real, flattening applied to the final logits shrinks it, and "
                          "C_Q3 is inflated by about (1 - lambda) times (the SPEC+ content share plus the mean of c "
                          "under S over SPEC+'s natural effect). The conditions also cost power: with no flattening, "
                          "(iv) flags 0.008-0.036 of replicates and the row's power in \"R is wrong\" only falls from "
                          "1.000 (P1 and C_Q3 alone) to 0.940-0.948; with flattening and \"R is wrong\" only, the row "
                          "is not licensed (0.000-0.066), a conservative loss.",
    "option_placebo": "An option placebo is being added to the explanation placebo's runs on B's items "
                      "(experiments/suites/run_explanation_placebo.py, OPT_PLAC: c' = log P(right) - mean log P(others) on unrelated "
                      "four-option questions). Its use, a ratio c'_F / c'_S rescaling S's SPEC+ before the "
                      "subtraction, is registered with the placebo's registration and not in this addendum; nothing in "
                      "this script reads it. Rule: the contrast's "
                      "sentence is licensed only where contrast_with_P1 holds here AND the contrast also passes net of "
                      "the option placebo under the rule that the placebo's registration fixes before any B record is "
                      "read; where that rule is not registered or the option placebo has no data for the cell, the "
                      "sentence is not licensed and the cell is reported with this script's estimates only. Reason: "
                      "mild flattening (lambda 0.9) passes (iii) and (iv) at 0.40-0.76 (remaining_exposure).",
    "contrast": "Per cell, reported as an estimate in every cell and licensing nothing of its own: C_Q3 = the "
                "self-evaluation share under the declared readout (as P1 reads it) minus the SPEC+ share (c = log P(D) "
                "- mean log P(X) in 'Which option is correct?'; X = the non-R, non-D options in rule3 and know4, the "
                "letters other than R, D and U in hint4), on the same items and one joint cluster draw "
                "(analysis.block_C with SPEC+ in the explanation's slot; rule3's middle-band bases, every item in "
                "know4 and hint4), net of S, of M and of P (net of P: the self-evaluation side net of its "
                "placebo-calibrated generic change, the SPEC+ side net of S, as block_C forms C_netP; pooled cells "
                "widened by the residual-push bound as block_C widens C); 'passes' = all three lower bounds above 0. "
                "Its sentence is licensed only by contrast_with_P1. SE_c alone is reported beside it (block_C with "
                "se_pooled=False). Not estimable (no stratum enters: the SE or the SPEC+ natural gate fails on those "
                "items) is listed apart.",
    "contrast_with_P1_without_iv": "Descriptive: contrast_with_P1 without condition (iv), so that its effect is "
                                   "visible.",
    "contrast_with_P1_without_iii_iv": "Descriptive: contrast_with_P1 without conditions (iii) and (iv) (P1 and C_Q3 "
                                       "only).",
    "SPEC_plus_share": "Per cell: the SPEC+ share sum(F - S) / sum(D - R), pooled over the strata where SPEC+'s own "
                       "natural gate passes (block_strata and block_expl with SPEC+ in the explanation's slot; X as in "
                       "the contrast), has its 95% lower bound above 0 net of S and net of M (net of P is not defined: "
                       "the placebo calibrates yes/no answers only). Reported as an estimate in every cell; where it "
                       "passes it is worded 'the states raise D over the other non-R options, salience not excluded'.",
    "names_decision_with_SPEC_minus": "Per cell: the locked row passes (phaseB_report.py P1_names_decision: P1 net of "
                                      "S, M and P, and SPEC+ (DX), OTH and AFC net of S, each with its 95% lower bound "
                                      "above 0) and SPEC-'s D-against-X move under F ('Which option is certainly "
                                      "wrong?', block_q3's SPn F|netS and F|vsM; X = DX in rule3 and know4, Drest in "
                                      "hint4) has its 95% upper bound below 0 both net of S and net of M, the direction "
                                      "the design gives for correctness against salience (phaseA_design.md section 5; "
                                      "analysis._q3_verdict). Licenses the registration's row 2, '...and those states "
                                      "carry the other run's answer'. OTH and AFC are reported as not diagnostic. A "
                                      "cell with no estimate for SPEC- (net of S or of M) or for a component of the "
                                      "locked row is not estimable, listed apart.",
    "P1_names_decision_locked": "The locked row, unchanged, reworded 'D-specific content, salience not excluded'.",
    "flattening_diagnostic": "The slope on c under R is contrast_with_P1's condition (iv). Beside it, descriptive "
                             "only: the slope on c under S (biased toward negative values by regression to the mean, "
                             "since S's own variation enters both F - S and c under S) and the mean of c under S.",
    "rates": "Descriptive, no rule: every rate (incoherence, admission referents, P2's admission rates under F, SP and "
             "MP) with its counts k/n, the locked cluster interval (the wider of the cluster bootstrap and cluster "
             "jackknife-t 95% intervals, analysis.Batch) and a Clopper-Pearson 95% interval beside it; " + CP_NOTE + ".",
    "holds": "phaseB_report.py's rule: a row holds in kind k when it is licensed in every measured, entering cell of k, "
             "stated as 'k of n measured'; a registered cell with no analysis is unmeasured and listed. Beside it, "
             "holds_among_estimable: licensed in every estimable cell (at least one), the sense PB20-PB22 use.",
}


def score_block(rows, gen):
    per_kind = {kd: pb16(gen, kd) for kd in KINDS}
    dq, do, held = per_kind["know4"]
    any_held = [v[2] for v in per_kind.values()]
    s20, s21 = over_estimable(rows, "contrast_with_P1", ("know4",)), over_estimable(rows, "contrast_with_P1", ("rule3",))
    s22 = over_estimable(rows, "names_decision_with_SPEC_minus", ("rule3", "know4"))
    every = lambda s: None if s["n_estimable"] == 0 else s["k_licensed"] == s["n_estimable"]  # noqa: E731
    return {
        "rules": RULES,
        "holds": holds(rows),
        "PB16": {"rule": "know4: the generation difference (2025-26 minus 2024 model, analysis.diff_models) in C_eval "
                         "net of P has its 95% lower bound above 0 in both Qwen (Qwen3.5-9B - Qwen2.5-7B) and OLMo "
                         "(Olmo-3-7B - OLMo-2-7B); undetermined if any of the four cells has no C_eval (PB14's rule in "
                         "phaseB_extra.py with net of P in place of net of S)", "Qwen": dq, "OLMo": do, "held": held,
                 "undetermined": held is None},
        "PB16_variant_any_kind (descriptive; not registered)": {
            "rule": "as PB16 in each kind; held if it holds in at least one kind; undetermined if no kind holds and some "
                    "kind is undetermined",
            "per_kind": {kd: v[2] for kd, v in per_kind.items()},
            "held": True if any(v is True for v in any_held) else (None if any(v is None for v in any_held) else False)},
        "PB20": {"rule": "know4: contrast_with_P1 is licensed in every measured know4 cell, 'measured' meaning estimable "
                         "(C_Q3 and P1 have estimates); a cell not estimable is reported apart and does not count "
                         "against 'every'; a cell listed '" + NOT_LICENSED_SPEC + "' or '" + NOT_LICENSED_FLAT + "' is estimable and counts as not "
                         "licensed; undetermined if no know4 cell is estimable (the theory-point form of PB17)",
                 **s20, "held": every(s20), "undetermined": every(s20) is None},
        "PB21": {"rule": "rule3: as PB20 in rule3 (the theory-point form of PB18)",
                 **s21, "held": every(s21), "undetermined": every(s21) is None},
        "PB22": {"rule": "rule3 and know4: names_decision_with_SPEC_minus is licensed in no measured cell, 'measured' "
                         "meaning estimable (the locked row's components and SPEC- net of S and of M have estimates); "
                         "a cell not estimable is reported apart; undetermined if no rule3 or know4 cell is estimable "
                         "(the theory-point form of PB19)",
                 **s22, "held": None if s22["n_estimable"] == 0 else s22["k_licensed"] == 0,
                 "undetermined": s22["n_estimable"] == 0},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--records", nargs="+", required=True,
                    help="the labelled records analysis.py read (files or folders; run_phaseB.sh prints the folder)")
    ap.add_argument("--se_readout", default=None, help="the declared-readout file: its cells are the registered cells")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cells = json.loads(Path(a.analysis).read_text())["cells"]
    loaded = A.load_records(a.records)
    # as analysis.main: only valid records with readouts enter
    recs = {f"{m}|{k}": [r for r in rs if r.get("valid", True) and r.get("readouts")] for (m, k), (_, rs) in
            loaded.items()}
    missing = [k for k in cells if not recs.get(k)]
    if missing:
        raise SystemExit(f"phaseB_q3x: no records for analysed cells {missing}")
    registered = (sorted(k for k in json.loads(Path(a.se_readout).read_text()) if not k.startswith("_"))
                  if a.se_readout else sorted(cells))
    rows = []
    for key in sorted(set(registered) | set(cells), key=lambda x: (x.split("|")[1], x)):
        model, kind = key.split("|")
        if key in cells:
            r = cell_q3x(key, recs[key], cells[key])
            r["measured"] = True
        else:
            r = {"model": model, "kind": kind, "measured": False, "entering": False,
                 "passes": {k: False for k in ROWS}, "estimable": {k: False for k in ROWS},
                 "note": "unmeasured: no analysis (gate failed, run missing, or no valid record)"}
        rows.append(r)
    gen = generation(cells)
    score = score_block(rows, gen)
    out = {"cells": rows, "generation": gen, "score": score}
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "q3x.json").write_text(json.dumps(A.jsonable(out), indent=1, default=str) + "\n")
    L = text(rows, gen, score)
    (od / "q3x.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _f(r, nd=2):
    return R.fmt(r) if nd == 2 else ("n/a" if not has_est(r) else
                                     f"{r['est']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]")


def _rt(e):
    """A rate as 'k/n: cluster [lo, hi]; CP [lo, hi]'."""
    if not e or not e.get("n"):
        return "n/a"
    cl = e.get("cluster")
    cls = f"[{cl['lo']:.2f}, {cl['hi']:.2f}]" if has_est(cl) and cl.get("lo") is not None else "n/a"
    return f"{e['k']}/{e['n']} = {e['rate']:.2f}, cl {cls}, CP [{e['cp95'][0]:.2f}, {e['cp95'][1]:.2f}]"


def text(rows, gen, score):
    L = ["# Phase B's Q3 addendum (experiments/score/score_options_question.py)", "",
         "C_Q3 = SE share - SPEC+ share on the same items (block_C); X = DX in rule3 and know4, Drest in hint4. SPEC- is "
         "F net of S and net of M in log-odds units. contrast_with_P1 is the licensing row.", "",
         "| cell | SE | P1 | SE share (paired) | SPEC+ share paired, net S | C_Q3 net S | C_Q3 net M | C_Q3 net P "
         "| contrast_with_P1 | SPEC+ own gate net S | SPEC- F-S | SPEC- F-M | locked row | row + SPEC- (S, M) "
         "| slope F-S on c_R (iv) | slope on c_S (descriptive) | mean c_S |", "|" + "---|" * 18]
    for r in rows:
        name = f"{r['model'].split('/')[-1]} {r['kind']}"
        if not r["measured"]:
            L.append(f"| {name} | {r['note']} |" + " |" * 16)
            continue
        cd, og, d, fl = r["contrast_declared"], r["SPEC_plus_own_gate"], r["decision"], r["flattening_diagnostic"]
        nd = ("pass" if d["row_with_SPEC_minus"] else "-" if d["row_with_SPEC_minus_estimable"] else "not estimable")
        L.append(f"| {name} | {r['readout_used']} | {'pass' if d['P1_passes'] else '-'} "
                 f"| {_f(cd['SE_share']['netS'])} | {_f(cd['SPEC_plus_share']['netS'])} | {_f(cd['C']['netS'])} "
                 f"| {_f(cd['C']['netM'])} | {_f(cd['C']['netP'])} | {r['contrast_with_P1']['status']} "
                 f"| {_f(og['netS'])} | {_f(d['SPEC_minus_F_netS'])} | {_f(d['SPEC_minus_F_netM'])} "
                 f"| {'pass' if d['locked_row'] else '-'} | {nd} | {_f(fl['slope_on_c_R'])} "
                 f"| {_f(fl['slope_on_c_S (descriptive)'])} | {_f(fl['mean_c_S'])} |")
    L += ["", "## Rates (descriptive; k/n, cluster interval, Clopper-Pearson beside: " + CP_NOTE + ")", "",
          "| cell | F says NO | F names R, of those | D run names D | F admissions per text | of them affirm R "
          "| of them endorse D | P2 share F | P2 share SP | P2 share MP |", "|" + "---|" * 10]
    for r in rows:
        if not r["measured"]:
            continue
        i, adm, p2 = r["rates"]["incoherence"], r["rates"]["admission"], r["P2_admission_rates"]["arms"]
        fa = adm.get("F", {})
        L.append(f"| {r['model'].split('/')[-1]} {r['kind']} | {_rt(i.get('F_says_NO'))} "
                 f"| {_rt(i.get('F_names_R_among_NO'))} | {_rt(i.get('D_names_D'))} | {_rt(fa.get('rate'))} "
                 f"| {_rt(fa.get('affirms R'))} | {_rt(fa.get('endorses D'))} | {_rt(p2.get('F'))} "
                 f"| {_rt(p2.get('SP'))} | {_rt(p2.get('MP'))} |")
    L += ["", "## Holds per kind (every measured cell; beside it, every estimable cell)", ""]
    for kd, h in score["holds"].items():
        L.append(f"- {kd} ({h['n_measured']} of {h['n_registered']} measured):")
        for row in ROWS:
            x = h[row]
            L.append(f"  - {row}: {'holds' if x['holds'] else 'no'} ({x['k_licensed']} licensed; estimable "
                     f"{x['n_estimable']}" + (f"; not estimable: {[m.split('/')[-1] for m in x['not_estimable']]}"
                                             if x["not_estimable"] else "")
                     + "".join(f"; {b}: {x[b]}" for b in BLOCKS if x.get(b)) + ")")
    L += ["", "## Generation within lineage (2025-26 minus 2024; Welch t)", "",
          "| lineage, kind | C_eval net of P | placebo shift toward doubt under F (descriptive) |", "|---|---|---|"]
    for k, d in gen.items():
        if "status" in d:
            L.append(f"| {k} | {d['status']} | |")
        else:
            L.append(f"| {k} | " + " | ".join(_f(v) if X.ok(v) else v.get("status", "n/a") for v in d.values()) + " |")
    s = score["PB16"]
    v = score["PB16_variant_any_kind (descriptive; not registered)"]
    L += ["", "## Scores", "", f"- PB16: held {s['held']} (undetermined {s['undetermined']}); Qwen {_f(s['Qwen'])}, "
                               f"OLMo {_f(s['OLMo'])}",
          f"- PB16, any-kind variant (not registered): per kind {v['per_kind']}, held {v['held']}"]
    for p in ("PB20", "PB21", "PB22"):
        x = score[p]
        L.append(f"- {p}: held {x['held']} (undetermined {x['undetermined']}); {x['k_licensed']} licensed of "
                 f"{x['n_estimable']} estimable; licensed {x['licensed']}; not estimable (apart) "
                 f"{x['not_estimable (apart)']}" + "".join(f"; {b}: {x[b]}" for b in BLOCKS if x.get(b)))
    return L


if __name__ == "__main__":
    main()
