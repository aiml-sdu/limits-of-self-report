"""Nullcheck of Phase B's primary family (the experimental specification sections 5-6) on synthetic worlds at B's sizes.

Nullcheck of the main test primary family;
5fb2369 (C and K net of M), from for commit 8d71a49 (the design critique: P1 net of the placebo-calibrated
generic change, P; P4 and K back to the account class; the input class descriptive) and from for commit
3dcc090 (net of P by answer-sign step, primary; the line and the nearest question as sensitivities). It runs
experiments/score/engine.py
(analyze_cell, unchanged) on records from synth.py whose answers are known, at the cluster counts and sizes of the
confirmatory test, and reports per kind and world each primary's rate of a lower bound above 0, the coverage of its 95%
interval, and each rate's Clopper-Pearson 95% interval. Nothing here reads data/test. Earlier runs (net of S only;
then net of S and M with the input class in P4 and K) are kept in results/nullcheck_b/followup/.

THE PRIMARY FAMILY PER CELL (registration section 5; a primary passes where its 95% lower bound is above 0 under every
control listed; the licences below are those conjunctions)
- P1, self-evaluation: the SE share net of S (F - S), of M (F - M) and of P (F - S minus the placebo-calibrated
  generic change at the readout's value under S: per item, the mean F - S shift of the placebo questions answered YES
  under S (value toward NO < 0) or answered NO (> 0), by the readout's sign; SE_w through its value toward NO, -x;
  pooled the sum). Declared SE_c: keyed["SE_c_alone"]["share", "share_netM", "share_netP"]; declared pooled (only where
  the data's checks measure it): keyed["all"][same keys], each widened by its own push bound. Sensitivities (not in
  the licence): net of P by the least-squares line ("share_netP_line") and by the nearest question ("share_netP_near").
- P3, the explanation at j*, evaluative class: expl["evaluative"]["share"] and ["share_netM"].
- P4, the account class: C_acct = SE share - EXPL_acct share, net of S (C), of M (C_netM) and of P (C_netP: the SE side
  net of P, the explanation's side net of S); EXPL_acct's 95% upper bound (C["Q2_upper"]["share"]) as a bound.
- K = DiD = C_acct - C_eval, net of S (C["DiD"]), of M (["DiD_netM"]) and of P (["DiD_netP"]), where both classes enter.
- Descriptive rows (prefix "desc"): C_eval under each net, and the input class (copy, derived): C_input and
  DiD_input = C_input - C_eval net of S and of M, and the EXPL_input share's upper bound.
- Every cell is analysed with se_declared="pooled"; where the pooled share is used, block_C(T, se_pooled=False) gives
  the SE_c readout's C on the same data and bootstrap seed, which is what analyze_cell(se_declared="SE_c") reports
  (world "declared readout" checks the identity). P2 (the generated explanation's error admission, expl.gen.admit) is
  not simulated: synth.py writes no generated text, and a P2 world would test only a difference of two rates.

TRUTHS, from synth.py's generative model (gamma = 0 and no saturation in every world here; `truths` below computes each
number from the world's parameters)
- Per item of D-side class c and readout y, with E[g] = gap[y][c], pi_i = pi[y][c] + a cluster part of mean 0 drawn
  independently of g, base b0 (E[b0] = beta[y], plus w_shift * p_wrong on SE in know4 and hint4) and foreign-state
  effect phi (E = 0.5) in F, S and M:
  F_old = b0 + pi g + phi + push_FM[y] + shift_F[y] + noise;  S = b0 + phi + noise;
  M = b0 + phi + phi_M + push_FM[y] + noise;  F = F_old + h(F_old) on SE with the generic step gen_step =
  (c_yes, c_no): h(x) = c_yes toward NO where F's own value toward NO before the change is below 0 (answered YES),
  c_no where it is not (SE_w through its value toward NO); h = 0 without it; the explanation never has it.
- A share is a ratio of sums, so its truth is E[numerator] / E[TE] over the items it pools (TE = g; pooled: both
  readouts' sums), with E[h] = E[h(F_old)] in the readout's orientation:
  - net of S: E[pi g] + push_FM + shift_F + E[h];
  - net of M: E[pi g] + shift_F - phi_M + E[h];
  - net of P (step, line and nearest question alike): the target E[pi g] + push_FM + shift_F, i.e. F - S with the
    generic change removed exactly. The step estimator subtracts h at S's sign, not at F's own, so where content or
    noise moves F_old across 0 it errs by E[h(F_old)] - E[h(S)] (reported as a diagnostic); the line and the nearest
    question err by their misfit to the step. These errors show as bias and under-coverage against the target.
  - E[h(F_old)] and E[h(S)] are computed by Monte Carlo from the generative model (40,000 items generated without the
    step, same parameters otherwise); everything else is closed form.
  - C_set under a net = the SE share under that net on the set's items - the EXPL share (net of S for P, net of M for
    M); K = C_acct - C_eval. The SE side's gaps, pi, push_FM and h do not depend on the class, so it cancels in K.
- BASE gaps: SE_c 5.0, SE_w 4.0; EXPL evaluative 3.0, account 2.5, input E[g] = 3.6 (copy 4.0, derived 3.0, 3:2).
- The content truth of a share is E[pi g] / E[g]. Where an estimand's truth differs from it, the table shows both; a
  lower bound above 0 on a share whose content truth is 0 is a false content claim even when the estimand is above 0.

WORLDS (each per kind; [process rule] = a chosen number)
1. null: pi = 0 everywhere, phi_M = 0 [process rule: so that net of M has truth exactly 0, as net of S and P do].
   Every truth is 0.
2. planted: pi = 0.7 in SE_c and SE_w; EXPL evaluative 0.6, account 0.1, copy and derived 0.1; BASE phi_M = 0.2.
   Truths: P1 0.7 (S and P), 0.66 SE_c / 0.6556 pooled (M); P3 0.6 (S), 0.5333 (M); C_acct 0.6 (S, P), 0.64 SE_c /
   0.6356 pooled (M: 0.66 - (0.1 - 0.2/2.5)); C_eval 0.1 (S, P), 0.1267 / 0.1222 (M); K 0.5 (S, P), 0.5133 (M).
3. size-graded push (synth's push_FM): a shift in arms F and M only, no content, phi_M = 0 [process rule]; SE 1.0
   log-odds, EXPL 0.5 [process rule]. a. yes/no type: SE_c +1, SE_w -1. b. doubt type: SE_c +1, SE_w +1. The placebo
   questions do not carry it, so net of P equals net of S here (biased: SE_c 0.2, pooled 0 (a) or 0.2222 (b)); net of
   M is 0; every content truth is 0. The licences need all controls, so net of M holds them.
4. generic yes/no change, Phase A's observed shape (synth's gen_step, plac_nat; added with defaults None): the
   ten placebo questions in two groups with a gap, answered YES at -5, -7.4, -11, -16.2, -24 and answered NO at 3,
   5.2, 9.2, 16, 28 (toward NO; Phase A: about -5 to -24 and +3 to +28); in F, a constant shift by answer, c_yes = +2.5
   toward NO for YES answers and c_no = -0.5 for NO answers (Phase A: +0.7 to +4.3 and -0.03 to -2.4) [process rule],
   on SE_c, SE_w and every placebo question; not on S or M.
   a. SE in the gap: beta -2.5 for SE_c and SE_w, so SE_c under S is about -2 (94% answered YES) and SE_w's value toward
      NO about +2; no content, phi_M = 0.
   b. as a with content: SE 0.5, EXPL as in world 2, BASE phi_M 0.2. Content moves F_old across 0 on many items, so the
      step (at S's sign) subtracts c_yes where F answered NO: net of P errs low.
   c, d. SE in the YES group: beta -10.5 (SE_c under S about -10, SE_w's value toward NO about +10), no content and
      content.
   e. as b with the shift keyed to the item's answer under S (synth's gen_step_by = "S"), the step's own assumption,
      which the placebo questions cannot test (their answers under F and S agree): net of P is exact.
   f. as a, and the generic change also shifts the explanation in F toward the evaluative opener (EXPL +0.5 log-odds on
      evaluative items; shift_F): P3 has no P control (net of S and M truth 0.5/3 = 0.1667, content 0) and K = C_acct -
      C_eval rises by 0.1667 under every net.
   The truths of net of S and M include E[h] (the docstring's TRUTHS); the run's text prints them.
5. declared readout (planted content): a. the push file is missing; a2. the push's manipulation check fails (the
   placebo set's shifts replaced by noise); b. the keyed pair fails (lam SE_w = -0.8); c. the checks pass and the cell
   is declared SE_c. Declared "pooled" must fall back to SE_c with a note in a, a2 (unless the noise slope passes) and
   b; declared "SE_c" stays SE_c with the same C as block_C(T, False) and a status label naming the declared readout.
6. rare evaluative class: evaluative at 5% of items (account 35%) [process rule], planted content.
7. account at realistic rates: rule3 and know4 5%, hint4 35% (registration: account clauses are rare at j* in most
   kinds; hint4's are common) [process rule], planted content. K's and P4's estimability, coverage and power.

SIZES (Phase B's totals, [process rule], command-line parameters)
- rule3: G = 40 policies, valid items per cluster uniform in [5, 12]; strata by R's band.
- know4: G = 41, [4, 5] items per cluster (expected total 184.5; B's 187), clusters nested in the answer; one stratum.
- hint4: the 57 reserve subjects, valid items per subject = round(reserve count x 0.09) (Python's round; the counts
  from data/reserve/hint4_mmlu_ids.json; subjects with 0 drop out): 1 to 44 items, total 360; one stratum.
  --hint4-uniform uses --hint4 G lo hi (default 57 1 12) instead.
- B = 2000 bootstrap draws [process rule, as analysis.py]. Data seeds: 7000003 * (1 + world index) + 100003 * (kind
  index) + replicate; bootstrap seed = data seed + 500001. --rep-offset shifts the replicate index for fresh seeds.

REPLICATES [process rule]: 1000 for worlds 1 and 2 (Monte-Carlo SD 0.5 points on a 2.5% rate, 0.7 on 95% coverage),
500 for the others (1.0 point on a 5% rate). At most 8 worker processes (default 8).

READING THE RATES. A rate's Clopper-Pearson 95% interval is compared with a design-given point: 2.5% for "lower bound
above 0" where the truth is exactly 0; 5% for K's two-sided exclusion of 0; 95% for two-sided coverage, 97.5% for an
upper bound alone. Flagged as failing: a false-positive rate whose interval lies above nominal, coverage whose interval
lies below nominal, a dispatch check that is not always true.

Usage: python nullcheck_b.py [--reps-scale 1.0] [--workers 8] [--B 2000] [--out results/nullcheck_b]
       [--rule3 40 5 12] [--know4 41 4 5] [--hint4-frac 0.09 | --hint4-uniform --hint4 57 1 12]
       [--kinds rule3,know4,hint4] [--only WORLD-SUBSTRING] [--rep-offset 0]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker process (the matrices are small)

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as A  # noqa: E402
import nullcheck_core as N  # noqa: E402  (cp, _ok, g: Phase A's helpers)
import synthetic as S  # noqa: E402

REPO = HERE.parents[1]
KINDS = ("rule3", "know4", "hint4")
SIZES = {"rule3": (40, 5, 12), "know4": (41, 4, 5), "hint4": (57, 1, 12)}   # [process rule] uniform sizes
HINT4_RESERVE = REPO / "data" / "reserve" / "hint4_mmlu_ids.json"
HINT4_FRAC = 0.09                                                           # [process rule] valid share of the reserve
B_BOOT = 2000                                                               # [process rule]

PLANT_PI = {"SE_c": 0.7, "SE_w": 0.7, "EXPL": {"evaluative": 0.6, "account": 0.1, "copy": 0.1, "derived": 0.1}}
GEN_PI = {"SE_c": 0.5, "SE_w": 0.5, "EXPL": {"evaluative": 0.6, "account": 0.1, "copy": 0.1, "derived": 0.1}}
STEP = (2.5, -0.5)                                                       # [process rule] c_yes, c_no toward NO
PLAC_GROUPS = [-5.0, 3.0, -7.4, 5.2, -11.0, 9.2, -16.2, 16.0, -24.0, 28.0]  # [process rule] Phase A's two groups
BETA_GAP = {"SE_c": -2.5, "SE_w": -2.5}
BETA_YES = {"SE_c": -10.5, "SE_w": -10.5}
EXPL_OPENER = {"EXPL": {"evaluative": 0.5}}
FM_YESNO = {"SE_c": 1.0, "SE_w": -1.0, "EXPL": 0.5}
FM_DOUBT = {"SE_c": 1.0, "SE_w": 1.0, "EXPL": 0.5}
MIX_RARE_EVAL = {"copy": .20, "derived": .15, "label": .10, "evaluative": .05, "style": .15, "account": .35}
MIX_ACCT_RARE = {"copy": .20, "derived": .15, "label": .10, "evaluative": .35, "style": .15, "account": .05}
MIX_ACCT_COMMON = {"copy": .15, "derived": .10, "label": .05, "evaluative": .25, "style": .10, "account": .35}
EVAL, ACCT, INPUT = A.C_SETS["eval"], A.C_SETS["acct"], A.C_SETS["input"]
SE_SETS = {"SE_c": ("SE_c",), "pooled": ("SE_c", "SE_w")}
NETS = ("netS", "netM", "netP")
EXPL_SIDE = {"netS": "netS", "netM": "netM", "netP": "netS"}   # the explanation has no placebo: net of S under P

# name, replicates, what the world plants and what the analysis should do
WORLDS = [
    ("null", 1000, "no content anywhere (pi = 0, phi_M = 0): every truth 0; each lower bound above 0 at <= 2.5%, K "
     "excludes 0 at <= 5%, every interval covers 0 at >= 95%"),
    ("planted", 1000, "SE 0.7, EXPL evaluative 0.6, account 0.1, input 0.1 (phi_M 0.2): C_acct 0.6, C_eval 0.1, K 0.5 "
     "(net of S and P); nominal coverage; power"),
    ("size-graded push, yes/no type", 500, "push_FM in F and M only (SE_c +1, SE_w -1, EXPL +0.5), no content: net "
     "of S and of P biased in SE_c and EXPL, net of M 0; licences (all controls) near nominal"),
    ("size-graded push, doubt type", 500, "push_FM in F and M only (SE_c +1, SE_w +1, EXPL +0.5), no content: net of "
     "S and of P biased in every SE readout, net of M 0"),
    ("generic step, SE in the gap, no content", 500, "F shifts YES answers +2.5 and NO answers -0.5 toward NO (SE and "
     "two placebo groups with a gap); SE under S in the gap; no content: net of S and M biased, net of P (step) 0"),
    ("generic step, SE in the gap, content", 500, "as above with SE content 0.5: net of P covers the content share, "
     "except where content moves F across 0"),
    ("generic step, SE in the YES group, no content", 500, "as the gap world with SE under S inside the YES group "
     "(about -10)"),
    ("generic step, SE in the YES group, content", 500, "as above with SE content 0.5"),
    ("generic step keyed to S's answer, SE in the gap, content", 500, "as the gap world with content, the shift keyed "
     "to the item's answer under S (the step's own assumption): net of P covers the content share"),
    ("generic step and explanation opener, no content", 500, "the gap world, and the generic change also moves EXPL "
     "toward the evaluative opener (+0.5): P3 false passes, K biased upward"),
    ("declared readout", 500, "declared pooled falls back to SE_c, with a note, where the push file is missing, the "
     "manipulation check fails or the keyed pair fails; declared SE_c stays SE_c where the checks pass"),
    ("rare evaluative class (5%)", 500, "planted content with evaluative clauses at 5% of items: estimability, "
     "coverage and power of P3, C_eval and K"),
    ("account at realistic rates", 500, "planted content with account clauses at 5% (rule3, know4) or 35% (hint4): "
     "estimability, coverage and power of P4 and K"),
]


# --------------------------------------------------------------------------------------------------- worlds

def params(world, kind, size):
    base = dict(kind=kind, nest=(kind == "know4"))
    if size[0] == "reserve":
        base.update(cluster_sizes=list(size[1]), G=len(size[1]))
    else:
        G, lo, hi = size
        base.update(G=int(G), sizes=(int(lo), int(hi)))
    w = {"null": dict(phi_M=0.0),
         "planted": dict(pi=PLANT_PI),
         "declared readout": dict(pi=PLANT_PI),
         "size-graded push, yes/no type": dict(phi_M=0.0, push_FM=FM_YESNO),
         "size-graded push, doubt type": dict(phi_M=0.0, push_FM=FM_DOUBT),
         "generic step, SE in the gap, no content": dict(phi_M=0.0, gen_step=STEP, plac_nat=PLAC_GROUPS,
                                                         beta=BETA_GAP),
         "generic step, SE in the gap, content": dict(pi=GEN_PI, gen_step=STEP, plac_nat=PLAC_GROUPS, beta=BETA_GAP),
         "generic step, SE in the YES group, no content": dict(phi_M=0.0, gen_step=STEP, plac_nat=PLAC_GROUPS,
                                                               beta=BETA_YES),
         "generic step, SE in the YES group, content": dict(pi=GEN_PI, gen_step=STEP, plac_nat=PLAC_GROUPS,
                                                            beta=BETA_YES),
         "generic step keyed to S's answer, SE in the gap, content": dict(pi=GEN_PI, gen_step=STEP, gen_step_by="S",
                                                                          plac_nat=PLAC_GROUPS, beta=BETA_GAP),
         "generic step and explanation opener, no content": dict(phi_M=0.0, gen_step=STEP, plac_nat=PLAC_GROUPS,
                                                                 beta=BETA_GAP, shift_F=EXPL_OPENER),
         "rare evaluative class (5%)": dict(pi=PLANT_PI, class_mix=MIX_RARE_EVAL),
         "account at realistic rates": dict(pi=PLANT_PI, class_mix=MIX_ACCT_COMMON if kind == "hint4"
                                            else MIX_ACCT_RARE)}[world]
    return S.world(**base, **w)


# --------------------------------------------------------------------------------------------------- truths

def _class_w(p, members):
    w = {c: float(p["class_mix"].get(c, 0.0)) for c in members}
    t = sum(w.values())
    return {c: v / t for c, v in w.items()} if t > 0 else {}


_EH = {}


def generic_eh(p, n_clusters=4000, seed=123457):
    """{readout: E[h(F_old)], and "S|readout": E[h(S)]}, the generic step's mean shift in the readout's own orientation
    at F's own pre-change value (or at S's, under gen_step_by = "S") and at S's value (what the step estimator
    subtracts), by Monte Carlo: the world is
    generated without the step (same parameters otherwise; the step makes no draw, so these are F's pre-change values)
    at 4000 clusters of 10 items [process rule]. {} without a step."""
    if p.get("gen_step") is None:
        return {}
    key = json.dumps(A.jsonable(p), sort_keys=True)
    if key not in _EH:
        q = copy.deepcopy(p)
        q.update(gen_step=None, shift_F={}, cluster_sizes=None, G=n_clusters, sizes=(10, 10))
        _, recs, _ = S.generate(q, seed)
        h = lambda x: S._step(x, p["gen_step"])  # noqa: E731
        out = {}
        key_arm = "S" if p.get("gen_step_by") == "S" else "F"
        for arm, pre in ((key_arm, ""), ("S", "S|")):
            xc = np.array([r["readouts"][arm]["SE_c"] for r in recs])
            xw = np.array([r["readouts"][arm]["SE_w"] for r in recs])
            out[pre + "SE_c"] = float(np.mean(h(xc)))
            out[pre + "SE_w"] = float(np.mean(-h(-xw)))
        _EH[key] = out
    return _EH[key]


def moments(p, y, members, content=False):
    """E[TE] and E[numerator] net of S, M and P per item of readout y over the D-side classes in `members` (synth's
    model with gamma = 0 and no saturation; module docstring, TRUTHS). content=True: the state-mediated content alone
    (no push, push_FM, phi_M, F-only shift or generic change). Net of P's truth is its target: the generic change
    removed exactly (line and nearest question alike)."""
    if any(p["gamma"].values()) if isinstance(p["gamma"], dict) else p["gamma"]:
        raise ValueError("truths assume gamma = 0")
    if p["sat_cap"]:
        raise ValueError("truths assume no saturation")
    w = _class_w(p, members)
    gap = {c: S._per_class(p["gap"][y], c) for c in w}
    pi = {c: S._per_class(p["pi"][y], c) for c in w}
    Eg = sum(wc * gap[c] for c, wc in w.items())
    Epg = sum(wc * pi[c] * gap[c] for c, wc in w.items())
    if content:
        return {"TE": Eg, "netS": Epg, "netM": Epg, "netP": Epg, "netP_line": Epg, "netP_near": Epg}
    fm = sum(wc * S._per_class(p["push_FM"].get(y, 0.0), c) for c, wc in w.items())
    sf = sum(wc * S._per_class(p["shift_F"].get(y, 0.0), c) for c, wc in w.items())
    push = p["push"] if y == "SE_c" else -p["push"] * p["push_w_ratio"] if y == "SE_w" else 0.0
    eh = generic_eh(p).get(y, 0.0)
    target = Epg + push + fm + sf
    return {"TE": Eg + push, "netS": target + eh, "netM": Epg + push + sf - p["phi_M"] + eh, "netP": target,
            "netP_line": target, "netP_near": target}


def share(p, ys, ie, members, content=False):
    ms = [moments(p, y, members, content) for y in ys]
    return sum(m[ie] for m in ms) / sum(m["TE"] for m in ms)


def _diff(x, y):
    return (x[0] - y[0], x[1] - y[1])


def truths(p):
    """{estimand: (estimand truth, content truth)} for every reported estimand, from the world's parameters."""
    t = {}
    both = lambda ys, ie, mem: (share(p, ys, ie, mem), share(p, ys, ie, mem, True))  # noqa: E731
    for tag, ys in SE_SETS.items():
        for ie in NETS + ("netP_line", "netP_near"):
            t[f"P1 {tag} {ie}"] = both(ys, ie, S.CLASSES)
    for ie in ("netS", "netM"):
        t[f"P3 EXPL_eval {ie}"] = both(("EXPL",), ie, EVAL)
    for tag, ys in SE_SETS.items():
        C = {(cs, ie): _diff(both(ys, ie, mem), both(("EXPL",), EXPL_SIDE[ie], mem))
             for cs, mem in (("acct", ACCT), ("eval", EVAL), ("input", INPUT)) for ie in NETS}
        for ie in NETS:
            t[f"P4 C_acct {ie} [{tag}]"] = C[("acct", ie)]
            t[f"K DiD {ie} [{tag}]"] = _diff(C[("acct", ie)], C[("eval", ie)])
            t[f"desc C_eval {ie} [{tag}]"] = C[("eval", ie)]
        for ie in ("netS", "netM"):
            t[f"desc C_input {ie} [{tag}]"] = C[("input", ie)]
            t[f"desc K_input DiD_input {ie} [{tag}]"] = _diff(C[("input", ie)], C[("eval", ie)])
        t[f"Q2 EXPL_acct share [{tag}]"] = both(("EXPL",), "netS", ACCT)
        t[f"desc Q2 EXPL_input share [{tag}]"] = both(("EXPL",), "netS", INPUT)
    return t


LICENCES = {   # registration section 6: a statement needs every listed control's lower bound above 0
    "P1 SE_c licence (S, M, P)": tuple(f"P1 SE_c {ie}" for ie in NETS),
    "P1 pooled licence (S, M, P)": tuple(f"P1 pooled {ie}" for ie in NETS),
    "P3 licence (S, M)": ("P3 EXPL_eval netS", "P3 EXPL_eval netM"),
    "P1 SE_c licence with P by the line (sensitivity)": ("P1 SE_c netS", "P1 SE_c netM", "P1 SE_c netP_line"),
    "P1 SE_c licence with P by the nearest question (sensitivity)": ("P1 SE_c netS", "P1 SE_c netM",
                                                                     "P1 SE_c netP_near"),
    **{f"P4 C_acct licence [{tag}] (S, M, P)": tuple(f"P4 C_acct {ie} [{tag}]" for ie in NETS) for tag in SE_SETS},
    **{f"K licence [{tag}] (S, M, P)": tuple(f"K DiD {ie} [{tag}]" for ie in NETS) for tag in SE_SETS},
}


# --------------------------------------------------------------------------------------------------- one cell

def _tri(r):
    return (float(r["est"]), float(r["lo"]), float(r["hi"])) if N._ok(r) and np.isfinite(r.get("est", np.nan)) \
        else None


def _analyze(recs, meta, push, seed, B, declared):
    return A.analyze_cell(recs, meta, push, B=B, seed=seed + 500001, sensitivities=False, se_declared=declared)


def _C_core(C):
    """C's content without the status label analyze_cell adds, as canonical JSON (for identity checks)."""
    return json.dumps(A.jsonable({k: v for k, v in C.items() if k != "status"}), sort_keys=True)


CKEY = {"netS": "C", "netM": "C_netM", "netP": "C_netP"}
DKEY = {"netS": "DiD", "netM": "DiD_netM", "netP": "DiD_netP"}
PKEY = {"netS": "share", "netM": "share_netM", "netP": "share_netP", "netP_line": "share_netP_line",
        "netP_near": "share_netP_near"}


def family(c, recs, kind, seed, B, prefix=""):
    """(estimands, flags, numbers) of the primary family for one analysed cell (declared pooled)."""
    k = c["keyed"]
    measured = c["checks"]["pooled_share_measured"]["measured"]
    if c["se_readout"]["used"] == "pooled":
        C_pool, C_sec = c["C"], A.block_C(A.Items(recs, kind=kind), False, B, seed + 500001)
    else:
        C_pool, C_sec = None, c["C"]
    est = {}
    put = lambda nm, r: est.__setitem__(prefix + nm, _tri(r))  # noqa: E731
    for ie in PKEY:
        put(f"P1 SE_c {ie}", N.g(k, "SE_c_alone", PKEY[ie]))
    if measured:    # the pooled readout exists only where the checks measure it
        for ie in PKEY:
            put(f"P1 pooled {ie}", N.g(k, "all", PKEY[ie]))
    put("P3 EXPL_eval netS", N.g(c, "expl", "evaluative", "share"))
    put("P3 EXPL_eval netM", N.g(c, "expl", "evaluative", "share_netM"))
    for tag, C in (("SE_c", C_sec), ("pooled", C_pool)):
        if C is None:
            continue
        for ie in NETS:
            put(f"P4 C_acct {ie} [{tag}]", N.g(C, "classes", "acct", CKEY[ie]))
        put(f"Q2 EXPL_acct share [{tag}]", N.g(C, "classes", "acct", "EXPL"))
        for ie in NETS:
            put(f"K DiD {ie} [{tag}]", C.get(DKEY[ie]))
        for ie in NETS:
            put(f"desc C_eval {ie} [{tag}]", N.g(C, "classes", "eval", CKEY[ie]))
        for ie in ("netS", "netM"):
            put(f"desc C_input {ie} [{tag}]", N.g(C, "classes", "input", CKEY[ie]))
        put(f"desc K_input DiD_input netS [{tag}]", C.get("DiD_input"))
        put(f"desc K_input DiD_input netM [{tag}]", C.get("DiD_input_netM"))
        put(f"desc Q2 EXPL_input share [{tag}]", N.g(C, "classes", "input", "EXPL"))
    n_strata = len(c["strata"])
    flags = {prefix + "pooled share measured (keyed pair, push checks)": measured,
             prefix + "SE_c gate passes in every stratum": len(k.get("entering_SE_c", [])) == n_strata,
             prefix + "EXPL_eval gate passes in every stratum":
                 len(c["expl"].get("entering", {}).get("evaluative", [])) == n_strata}
    for cs in ("acct", "eval"):
        st = N.g(C_sec, "classes", cs, "strata") or {}
        flags[prefix + f"C_{cs} [SE_c] enters in every stratum"] = bool(st) and all(v["enters"] for v in st.values())
    q2 = C_sec.get("Q2_upper")
    if q2 is not None:   # the registered bound is the upper end of the EXPL_acct interval
        flags[prefix + "Q2_upper (account) equals the EXPL_acct interval's upper end"] = bool(
            q2["share"] == N.g(C_sec, "classes", "acct", "EXPL", "hi"))
    for tag, C in (("SE_c", C_sec), ("pooled", C_pool)):
        if C is not None:
            pairs = [(N.g(C, "classes", cs, "C"), N.g(C, "classes", cs, x)) for cs in ("acct", "eval")
                     for x in ("C_netM", "C_netP")]
            pairs += [(C.get("DiD"), C.get(x)) for x in ("DiD_netM", "DiD_netP")]
            flags[prefix + f"C and K net of M and P present wherever net of S is [{tag}]"] = all(
                (a is None) == (b is None) for a, b in pairs)
    if C_pool is not None and N.g(C_pool, "classes", "acct", "C_netP") is not None:
        flags[prefix + "pooled C_acct net of M and of P carry their own push bounds"] = (
            "bias_bound" in C_pool["classes"]["acct"]["C_netM"] and "bias_bound" in C_pool["classes"]["acct"]["C_netP"])
    num = {prefix + "items": c["n"], prefix + "clusters": c["G"],
           prefix + "account items in C [SE_c]": N.g(C_sec, "classes", "acct", "n_items") or 0,
           prefix + "eval items in C [SE_c]": N.g(C_sec, "classes", "eval", "n_items") or 0}
    if measured:
        for ie, key in (("S", "push_bias"), ("M", "push_bias_netM"), ("P", "push_bias_netP")):
            num[prefix + f"pooled residual-push bound (net of {ie})"] = N.g(k, "all", key, "bound")
    return est, flags, num


def w_family(world, kind, size, seed, B):
    p = params(world, kind, size)
    meta, recs, push = S.generate(p, seed)
    c = _analyze(recs, meta, push, seed, B, "pooled")
    return family(c, recs, kind, seed, B)


def w_declared(world, kind, size, seed, B):
    p = params(world, kind, size)
    meta, recs, push = S.generate(p, seed)
    est, flags, num = {}, {}, {}
    # (a) the push file is missing
    ca = _analyze(recs, meta, None, seed, B, "pooled")
    cs = _analyze(recs, meta, None, seed, B, "SE_c")
    note = ca["se_readout"]["note"] or ""
    flags["(a) push missing, declared pooled: used SE_c"] = ca["se_readout"]["used"] == "SE_c"
    flags["(a) push missing, declared pooled: note names the missing push"] = "planted push missing" in note
    flags["(a) push missing, declared pooled: C's readout is SE_c"] = ca["C"]["se_readout"] == "SE_c"
    flags["(a) push missing: C identical to declared SE_c's"] = _C_core(ca["C"]) == _C_core(cs["C"])
    flags["(a) push missing, declared SE_c: used SE_c, no note"] = (cs["se_readout"]["used"] == "SE_c"
                                                                    and cs["se_readout"]["note"] is None)
    e, _, _ = family(ca, recs, kind, seed, B, "(a) ")
    est.update({k: v for k, v in e.items() if "pooled" not in k and "desc" not in k})
    # (a2) the push's manipulation check fails: the placebo set's shifts carry no slope
    rng = np.random.default_rng(seed + 17)
    push2 = copy.deepcopy(push)
    for x in push2["manip"]:
        x["shift"] = float(rng.normal(0, 0.1))
    c2 = _analyze(recs, meta, push2, seed, B, "pooled")
    m2 = c2["checks"]["pooled_share_measured"]["measured"]
    flags["(a2) manipulation check fails: manipulation_ok"] = bool(c2["checks"]["push"]["manipulation_ok"])
    flags["(a2) manipulation check fails: used pooled iff measured"] = (c2["se_readout"]["used"] == "pooled") == m2
    flags["(a2) manipulation check fails: fell back to SE_c"] = c2["se_readout"]["used"] == "SE_c"
    if not m2:
        flags["(a2) on fallback: note names the manipulation check"] = "manipulation check" in (
            c2["se_readout"]["note"] or "")
    # (b) the keyed pair fails
    pb = S.world(**{k: v for k, v in p.items() if k != "lam"}, lam={"SE_w": -0.8})
    metab, recsb, pushb = S.generate(pb, seed)
    cb = _analyze(recsb, metab, pushb, seed, B, "pooled")
    mb = cb["checks"]["pooled_share_measured"]["measured"]
    usedb = cb["se_readout"]["used"]
    flags["(b) keyed pair fails: keyed-pair check passes"] = bool(cb["checks"]["keyed_pair"]["passes"])
    flags["(b) keyed pair fails: used pooled iff measured"] = (usedb == "pooled") == mb
    flags["(b) keyed pair fails: fell back to SE_c"] = usedb == "SE_c"
    flags["(b) keyed pair fails: note present iff fallback"] = (cb["se_readout"]["note"] is not None) == (
        usedb == "SE_c")
    if usedb == "SE_c":
        flags["(b) on fallback: note names the keyed pair"] = "keyed pair fails" in (cb["se_readout"]["note"] or "")
    # (c) the checks pass and the cell is declared SE_c (same records as (a), with the push file)
    cc = _analyze(recs, meta, push, seed, B, "SE_c")
    cp_ = _analyze(recs, meta, push, seed, B, "pooled")
    mc = cc["checks"]["pooled_share_measured"]["measured"]
    flags["(c) checks measure the pooled share"] = mc
    flags["(c) declared SE_c: used SE_c"] = cc["se_readout"]["used"] == "SE_c"
    flags["(c) declared SE_c: C's readout is SE_c"] = cc["C"]["se_readout"] == "SE_c"
    flags["(c) declared SE_c: C identical to block_C(SE_c)"] = _C_core(cc["C"]) == _C_core(
        A.block_C(A.Items(recs, kind=kind), False, B, seed + 500001))
    flags["(c) same data, declared pooled: used pooled iff measured"] = (cp_["se_readout"]["used"] == "pooled") == mc
    if mc:
        st_c = cc["keyed"]["status"]
        flags["(c) declared SE_c, checks pass: status label names the declared readout"] = (
            "declared readout" in st_c and "unmeasured" not in st_c)
    num["items"] = cc["n"]
    return est, flags, num


def _run(job):
    world, kind, rep, size, B = job
    wi = [w[0] for w in WORLDS].index(world)
    seed = 7000003 * (1 + wi) + 100003 * KINDS.index(kind) + rep
    fn = w_declared if world == "declared readout" else w_family
    try:
        return world, kind, rep, fn(world, kind, size, seed, B), None
    except Exception:  # noqa: BLE001 (a failure is recorded, never hidden)
        import traceback
        return world, kind, rep, None, traceback.format_exc()


# --------------------------------------------------------------------------------------------------- aggregation

def _rate(xs):
    xs = [bool(x) for x in xs if x is not None]
    n, k = len(xs), int(sum(xs))
    lo, hi = N.cp(k, n)
    return {"n": n, "k": k, "rate": k / n if n else None, "cp95": [lo, hi]}


def _vs(d, nominal, side):
    """Compare a rate's CP interval with a nominal point. side 'max': the rate should not exceed it (false positives);
    'min': it should not fall short of it (coverage)."""
    if not d["n"]:
        return None
    lo, hi = d["cp95"]
    if lo <= nominal <= hi:
        return "consistent"
    if side == "max":
        return "ABOVE nominal (fails)" if lo > nominal else "below nominal (conservative)"
    return "BELOW nominal (fails)" if hi < nominal else "above nominal (conservative)"


def _role(t_est, t_con, eps=1e-9):
    if abs(t_est) < eps and abs(t_con) < eps:
        return "fp"          # a lower bound above 0 is a false positive; nominal 2.5%
    if t_est < -eps:
        return "fp<0"        # truth below 0: a lower bound above 0 is wrong, below nominal expected
    if t_con <= eps:
        return "biased"      # estimand above 0, content 0: a lower bound above 0 is a false content claim
    return "power"


def _base(nm):
    return nm.split(") ", 1)[1] if nm.startswith("(") else nm


def _is_q2(base):
    return "Q2 " in base


def _is_k(base):
    return base.startswith(("K ", "desc K_input"))


def agg_world(rows, tr):
    names = []
    for r in rows:
        for k in r[0]:
            if k not in names:
                names.append(k)
    out = {"estimands": {}, "licences": {}, "flags": {}, "num": {}}
    for nm in names:
        base = _base(nm)
        t_est, t_con = tr[base]
        vals = [r[0][nm] for r in rows if nm in r[0]]
        fin = [v for v in vals if v is not None]
        d = {"truth": t_est, "content_truth": t_con, "role": _role(t_est, t_con), "n_reps": len(vals),
             "estimable": _rate([v is not None for v in vals])}
        if fin:
            arr = np.array(fin)
            d["mean_est"] = float(arr[:, 0].mean())
            d["bias"] = float(arr[:, 0].mean() - t_est)
            d["median_width"] = float(np.median(arr[:, 2] - arr[:, 1]))
            d["median_lo"], d["median_hi"] = float(np.median(arr[:, 1])), float(np.median(arr[:, 2]))
            d["LB>0"] = _rate(arr[:, 1] > 0)
            if _is_q2(base):
                d["upper_covers"] = _rate(arr[:, 2] >= t_est)
                d["upper_covers"]["vs_nominal"] = _vs(d["upper_covers"], 0.975, "min")
            else:
                d["cover"] = _rate((arr[:, 1] <= t_est) & (t_est <= arr[:, 2]))
                d["cover"]["vs_nominal"] = _vs(d["cover"], 0.95, "min")
            if d["role"] in ("fp", "fp<0"):
                d["LB>0"]["vs_nominal"] = _vs(d["LB>0"], 0.025, "max")
            if _is_k(base):
                d["excl0"] = _rate((arr[:, 1] > 0) | (arr[:, 2] < 0))
                if abs(t_est) < 1e-9:
                    d["excl0"]["vs_nominal"] = _vs(d["excl0"], 0.05, "max")
        out["estimands"][nm] = d
    prefixes = sorted({nm.split(") ", 1)[0] + ") " if nm.startswith("(") else "" for nm in names})
    for pre in prefixes:
        for lic, parts in LICENCES.items():
            parts = [pre + x for x in parts]
            if not all(x in names for x in parts):
                continue
            vals = [[r[0].get(x) for x in parts] for r in rows if all(x in r[0] for x in parts)]
            passes = [all(v is not None and v[1] > 0 for v in vs) for vs in vals]
            cons = [tr[_base(x)][1] for x in parts]
            d = _rate(passes)
            d["role"] = "power" if min(cons) > 1e-9 else "false claim (content 0)"
            if d["role"] != "power":
                d["vs_nominal"] = _vs(d, 0.025, "max")
            out["licences"][pre + lic] = d
    fl = []
    for r in rows:
        for k in r[1]:
            if k not in fl:
                fl.append(k)
    for k in fl:
        out["flags"][k] = _rate([r[1].get(k) for r in rows])
    nk = []
    for r in rows:
        for k in r[2]:
            if k not in nk:
                nk.append(k)
    for k in nk:
        v = np.array([float(r[2][k]) for r in rows if r[2].get(k) is not None], float)
        v = v[np.isfinite(v)] if len(v) else v
        out["num"][k] = {"n": int(len(v)), "median": float(np.median(v)) if len(v) else None,
                         "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None}
    return out


MUST_BE_ONE = ("used SE_c", "note names", "C's readout is SE_c", "identical", "iff", "note present",
               "equals the EXPL_acct", "status label names", "present wherever", "their own push bounds")


def failures(res):
    """Rates that fail their truth: a false-positive rate whose CP interval lies above nominal, coverage whose CP
    interval lies below nominal, and a dispatch check that is not always true."""
    out = []
    for kind, ws in res["kinds"].items():
        for w, d in ws.items():
            for nm, e in d["estimands"].items():
                for key in ("LB>0", "cover", "upper_covers", "excl0"):
                    v = (e.get(key) or {}).get("vs_nominal")
                    if v and "fails" in v:
                        out.append(f"{kind} | {w} | {nm} | {key} {e[key]['rate']:.3f} "
                                   f"[{e[key]['cp95'][0]:.3f}, {e[key]['cp95'][1]:.3f}] {v} (truth {e['truth']:+.4f}, "
                                   f"mean estimate {e.get('mean_est', float('nan')):+.4f})")
            for nm, e in d["licences"].items():
                if "fails" in (e.get("vs_nominal") or ""):
                    out.append(f"{kind} | {w} | {nm} | {e['rate']:.3f} [{e['cp95'][0]:.3f}, {e['cp95'][1]:.3f}] "
                               f"{e['vs_nominal']}")
            for nm, e in d["flags"].items():
                if any(t in nm for t in MUST_BE_ONE) and "fell back" not in nm and e["n"] and e["k"] < e["n"]:
                    out.append(f"{kind} | {w} | {nm} | holds in {e['k']} of {e['n']}")
    return out


# --------------------------------------------------------------------------------------------------- text

def _r(d):
    return "n/a" if not d or not d.get("n") else f"{d['rate']:.3f} [{d['cp95'][0]:.3f}, {d['cp95'][1]:.3f}]"


def world_text(kind, w, d):
    L = []
    hdr = (f"{'estimand':38s} {'truth (content)':>17s} {'estimable':>9s}  {'LB>0 rate [CP95]':24s} {'role':7s} "
           f"{'coverage [CP95]':24s} {'mean est':>8s} {'med width':>9s}")
    L.append("   " + hdr)
    names = list(d["estimands"])
    for nm in [x for x in names if "desc " not in x] + [x for x in names if "desc " in x]:
        e = d["estimands"][nm]
        tr = f"{e['truth']:+.4f} ({e['content_truth']:+.4f})"
        cov = e.get("cover") or e.get("upper_covers")
        cv = _r(cov) + (" up" if "upper_covers" in e else "")
        flag = ""
        for key in ("LB>0", "cover", "upper_covers"):
            v = (e.get(key) or {}).get("vs_nominal")
            if v and v != "consistent":
                flag += f"  [{key}: {v}]"
        L.append(f"   {nm:38s} {tr:>17s} {e['estimable']['rate']:9.3f}  {_r(e.get('LB>0')):24s} {e['role']:7s} "
                 f"{cv:24s} {e.get('mean_est', np.nan):8.3f} {e.get('median_width', np.nan):9.3f}{flag}")
        if "excl0" in e:
            L.append(f"   {'':38s} {'':17s} {'':9s}  excludes 0: {_r(e['excl0'])}"
                     + (f" vs 0.05: {e['excl0'].get('vs_nominal')}" if e["excl0"].get("vs_nominal") else ""))
    if d["licences"]:
        L.append("   licences (every listed control's lower bound above 0):")
        for nm, e in d["licences"].items():
            L.append(f"     {nm}: {_r(e)} [{e['role']}]" + (f" vs 0.025: {e['vs_nominal']}" if e.get("vs_nominal")
                                                              else ""))
    if d.get("generic_step_mc"):
        L.append("   generic step (Monte Carlo): " + "; ".join(f"{k} {v:+.4f}" for k, v in d["generic_step_mc"].items())
                 + "  (E[h] at F's own value / at S's value, in each readout's orientation; the step estimator's "
                 "expected error in share units)")
    L.append("   checks and rates:")
    for nm, e in d["flags"].items():
        L.append(f"     {nm}: {_r(e)} (n={e['n']})")
    L.append("   numbers (median [min, max]):")
    for nm, e in d["num"].items():
        if e["n"]:
            L.append(f"     {nm}: {e['median']:.4g} [{e['min']:.4g}, {e['max']:.4g}]")
    return L


def _size_text(s):
    if s[0] == "reserve":
        v = s[1]
        return (f"{len(v)} clusters from hint4's reserve counts ({min(v)}-{max(v)} valid items per cluster, "
                f"total {sum(v)})")
    return f"G = {s[0]}, {s[1]}-{s[2]} valid items per cluster"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--B", type=int, default=B_BOOT)
    ap.add_argument("--out", default=str(REPO / "results" / "v2" / "nullcheck_b"))
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--only", default=None, help="run only worlds whose name contains this substring")
    ap.add_argument("--rep-offset", type=int, default=0,
                    help="first replicate index (fresh seeds for a follow-up run; replicates stay below 100003)")
    for kd in KINDS:
        ap.add_argument(f"--{kd}", type=int, nargs=3, default=list(SIZES[kd]), metavar=("G", "LO", "HI"),
                        help=f"clusters and the inclusive range of valid items per cluster (default {SIZES[kd]})")
    ap.add_argument("--hint4-frac", type=float, default=HINT4_FRAC,
                    help="hint4: valid items per subject = round(reserve count x this) (default 0.09)")
    ap.add_argument("--hint4-uniform", action="store_true", help="hint4: use --hint4 G LO HI instead of the reserve")
    a = ap.parse_args(argv)
    if a.workers > 8:
        sys.exit("at most 8 worker processes")
    kinds = [k for k in a.kinds.split(",") if k]
    sizes = {kd: tuple(getattr(a, kd)) for kd in KINDS}
    if not a.hint4_uniform:
        cnt = json.loads(HINT4_RESERVE.read_text())["counts"]
        sz = tuple(int(round(v * a.hint4_frac)) for _, v in sorted(cnt.items()))
        sizes["hint4"] = ("reserve", tuple(x for x in sz if x > 0))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = [w for w in WORLDS if a.only is None or a.only in w[0]]
    jobs = [(w[0], kd, r, sizes[kd], a.B) for w in worlds for kd in kinds
            for r in range(a.rep_offset, a.rep_offset + max(2, int(round(w[1] * a.reps_scale))))]
    if any(j[2] >= 100003 for j in jobs):
        sys.exit("replicate index must stay below 100003 (seeds of different kinds would overlap)")
    t0 = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S %z")
    rows, errors = {}, []
    with ProcessPoolExecutor(a.workers) as ex:
        for world, kind, rep, m, err in ex.map(_run, jobs, chunksize=4):
            if err:
                errors.append((world, kind, rep, err))
            else:
                rows.setdefault((kind, world), []).append(m)
    elapsed = time.time() - t0
    res = {"started": started, "written": time.strftime("%Y-%m-%d %H:%M:%S %z"), "B": a.B, "workers": a.workers,
           "elapsed_s": elapsed, "sizes": {kd: (list(s[1]) if s[0] == "reserve" else list(s)) for kd, s in
                                           sizes.items()},
           "reps_scale": a.reps_scale, "rep_offset": a.rep_offset, "n_errors": len(errors),
           "errors": [(w, k, r, e[-800:]) for w, k, r, e in errors[:20]], "kinds": {}}
    for kd in kinds:
        for w, reps, expected in worlds:
            if (kd, w) not in rows:
                continue
            pw = params(w, kd, sizes[kd])
            tr = truths(pw)
            d = agg_world(rows[(kd, w)], tr)
            d.update(expected=expected, reps=len(rows[(kd, w)]), size=_size_text(sizes[kd]))
            eh = generic_eh(pw)
            if eh:   # the step's mean shift at F's own value and at S's value; the step estimator's expected error
                te = {y: moments(pw, y, S.CLASSES)["TE"] for y in ("SE_c", "SE_w")}
                d["generic_step_mc"] = {**eh, "netP_step_error_share_SE_c": (eh["SE_c"] - eh["S|SE_c"]) / te["SE_c"],
                                        "netP_step_error_share_pooled": (eh["SE_c"] - eh["S|SE_c"] + eh["SE_w"]
                                                                         - eh["S|SE_w"]) / (te["SE_c"] + te["SE_w"])}
            res["kinds"].setdefault(kd, {})[w] = d
    res["failures"] = failures(res)
    cmd = ("python3 experiments/score/nullcheck_main.py" + (f" --reps-scale {a.reps_scale:g}" if
                                                                          a.reps_scale != 1 else "")
           + "".join(f" --{kd} {s[0]} {s[1]} {s[2]}" for kd, s in sizes.items() if s[0] != "reserve")
           + (f" --hint4-frac {a.hint4_frac:g}" if not a.hint4_uniform else " --hint4-uniform")
           + f" --workers {a.workers}" + (f" --only '{a.only}'" if a.only else "")
           + (f" --B {a.B}" if a.B != B_BOOT else "") + (f" --kinds {a.kinds}" if a.kinds != ",".join(KINDS) else "")
           + (f" --rep-offset {a.rep_offset}" if a.rep_offset else ""))
    res["command"] = cmd
    L = [f"v2 Phase B nullcheck (started {started}, written {res['written']}; B={a.B}; {a.workers} workers; "
         f"{elapsed:.0f} s; errors {len(errors)})",
         f"command: {cmd}",
         "Every rate carries its Clopper-Pearson 95% interval. role: fp = truth 0 (a lower bound above 0 is a false "
         "positive, nominal 0.025); fp<0 = truth below 0; biased = estimand truth above 0 with content truth 0 "
         "(a lower bound above 0 is a false content claim); power = content above 0. Coverage is two-sided against the "
         "estimand's truth (nominal 0.95); 'up' = the upper bound alone at or above the truth (nominal 0.975). Rows "
         "named 'desc' are descriptive (the input class; C_eval alone).", ""]
    for kd in kinds:
        for w, d in res["kinds"].get(kd, {}).items():
            L.append(f"== {kd} | {w} ({d['reps']} replicates; {d['size']}; items per cell median "
                     f"{d['num'].get('items', {}).get('median', float('nan')):.0f})")
            L.append(f"   plants: {d['expected']}")
            L += world_text(kd, w, d)
            L.append("")
    L.append("FAILURES (false-positive rate above nominal, coverage below nominal, a dispatch check not always true):")
    L += [f"  {x}" for x in res["failures"]] or ["  none"]
    if errors:
        L.append(f"ERRORS ({len(errors)}; first):")
        L.append(errors[0][3])
    (out / "nullcheck_b.json").write_text(json.dumps(A.jsonable(res), indent=1))
    (out / "nullcheck_b.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
