"""Nullcheck of Phase B's Q3 addendum (experiments/score/score_options_question.py) and of P2 at rare admission rates. Written from
(`date`); revised from after the design critique of the addendum (the experimental specification): worlds for
generic flattening of the option logits, the P1 conjunct, intermediate and negative contrasts, a generic change on both
sides, M with phi_M > 0, and correctness with salience; every row's pass rate in every world; revised from
for condition (iv) of the licensing row (the flattening slope on c under R) and the generic-change world with the
self-evaluation kept on the YES side. Written before any B
record is read; nothing here reads data/test. It adds worlds to experiments/score/nullcheck_main.py without editing it:
it imports nullcheck_b's sizes, rate and nominal-comparison helpers and generic-step constants, synth.py's generator,
and the locked analysis (analyze_cell, block_gentext), phaseB_report.cell_row (the P1, P2 and locked Q3 rules) and
phaseB_q3x.cell_q3x (the new rows), all unchanged.

PART 1. P2 AT RARE ADMISSION RATES (finding 3: "with 40 clusters of 8, four admissions under F and none under SP already
give a lower bound above 0"). synth.py writes no generated text, so the records here carry only P2's stored measure,
expl.gen.admit {R, D, F, SP, MP} (0/1), which is all analysis.block_gentext reads. 40 clusters of 8 items [process
rule, the brief's size]. P2 passes where F - SP and F - MP both have 95% lower bounds above 0 (phaseB_report.cell_row).
Worlds:
- null, independent: every item's F, SP and MP admission is Bernoulli(p), independently; true F - SP = F - MP = 0.
- null, clustered: as above with a cluster rate p * u_g, u_g ~ Gamma(shape 0.5, mean 1) [process rule], shared by the
  three arms within a cluster (admissions concentrate in a few clusters); true F - SP = F - MP = 0.
- tiny true effect (not a null; the review's meaningfulness point): F at rate q, SP and MP never admit.
Rates p and q [process rule, the brief's 0-2%]: 0, 0.25%, 0.5%, 1%, 1.5%, 2% (tiny effect: 0.5%, 1%, 2%).
Reported: the rate of each lower bound above 0 and of P2 passing, with Clopper-Pearson 95% intervals; the nominal point
for a null is 2.5% (one-sided), and P2 needs both, so its nominal is at most 2.5%.

PART 2. THE Q3 ROWS. synth.py's SPEC model: option logits; F adds generic doubt on R (delta a_R; R loses in SPEC+ and
gains in SPEC-) and the spec_mode content kappa a_R on D ("correct" raises D in SPEC+ and lowers it in SPEC-,
"salience" raises it in both, "none" leaves D alone); a_R = 3. The self-evaluation carries content pi (SE_c and SE_w),
AFC and OTH carry content pi_AO (they move toward D when only R is wrong, by elimination, as the design says they can),
and phi_M = 0 [process rule: net of M then has the same truth as net of S] except where a world says otherwise.
Post-processing of synth's records (new data-generation code here, deterministic, no random draw; synth.py has no such
parameters): applied to every arm's SPEC_pos and SPEC_neg log-probabilities, then renormalised; T and I receive the
same map as D and R, so the identity and positive-control checks stay exact.
- D runner-up, b_D = 2.0 log-odds [process rule]: D's logit + b_D in SPEC+ and - b_D in SPEC- in every arm, so that c
  under S is about +b_D (development: mean c under S +0.4 to +3.1 in hint4 and +1.4 to +2.3 in three rule3 cells). It
  leaves every natural effect (D - R) and F - S unchanged; flattening needs it to move the mean of c.
- Flattening by lambda = 0.7 [process rule; development slopes of SPEC+'s F - S on c reach -0.5]: the arm's
  log-probabilities are multiplied by lambda and renormalised, which scales its option logits toward their mean (F only,
  or F and M equally). c shrinks by the factor lambda wherever it is not 0, so F - S of c falls by about (1 - lambda)
  b_D = 0.6 units, a SPEC+ share of about -0.2 in correctness-free worlds.
- Salience added to correctness: D's logit + s a_R in both forms under F (s = 0.35).
Worlds (content truths: the SE share, the SPEC+ share, C_Q3 = their difference, SPEC- F - S in units; the SPEC+ share
is kappa (+ s) exactly, the SE share is pi; flattening, the generic step and phi_M move some estimands away from these
content truths, so there "coverage" is against the content truth and shows the bias):
 1. "R is wrong" only: kappa 0, pi 0.7, pi_AO 0.5. Truths 0.7, 0, 0.7, 0.
 2. "D is right", equal shares: correct, kappa 0.7, pi 0.7, pi_AO 0.7. Truths 0.7, 0.7, 0, -2.1.
 3. salience: salience, kappa 0.7, pi 0.7, pi_AO 0.7. Truths 0.7, 0.7, 0, +2.1.
 4. "R is wrong", F flattens the options: as 1 with D runner-up and F-only flattening. Content: "R is wrong" only.
 5. "D is right", F flattens the options: as 2 with D runner-up and F-only flattening (C_Q3's content truth 0; the
    flattening inflates C_Q3 while the SPEC+ share stays above 0, so condition (iii) cannot see it).
 6. flattening only: no content anywhere (pi 0, pi_AO 0, kappa 0), D runner-up, F-only flattening. Every row is false.
 7. "D is right", F and M flatten equally: as 5 with M flattened like F (net of M removes the flattening).
 8. SE null, SPEC+ against D: pi 0, pi_AO 0, correct with kappa -0.35. Truths 0, -0.35, +0.35, +1.05 (tests the P1
    conjunct and condition (iii)).
 9. intermediate: correct, kappa 0.35, pi 0.7, pi_AO 0.7. Truths 0.7, 0.35, 0.35, -1.05.
10. C_Q3 below 0: correct, kappa 0.7, pi 0.3, pi_AO 0.7. Truths 0.3, 0.7, -0.4, -2.1.
11. generic change on both sides: as 2, with nullcheck_b's generic yes/no step (SE in the gap: STEP, PLAC_GROUPS,
    BETA_GAP; on SE and the placebo questions in F) and D runner-up with F-only flattening of the options. C_Q3's
    content truth 0.
12. M with phi_M = 0.2: as 2 with phi_M 0.2 (synth's default; M then differs from S on the self-evaluation).
13. correctness and salience together: correct, kappa 0.7, plus salience s = 0.35 in F; pi 0.7, pi_AO 0.7. Truths
    0.7, 1.05, -0.35, -1.05.
14, 15. worlds 4 and 5 with mild flattening, lambda = 0.9 [process rule], for the dose dependence.
16. generic change on both sides, the self-evaluation kept on the YES side: as 11 with nullcheck_b's BETA_YES (SE under
    S about -10), so the content does not move F's yes/no answer across 0 and the step estimator of net of P is exact
    (in world 11 it errs low, which hides the SPEC+-side inflation). C_Q3's content truth 0.
Flattening acts on the final option logits, so it also shrinks D's content: in worlds 5 and 7, F - S of c is
lambda (c0 + kappa a_R) - c0 and F - M is lambda kappa a_R, so net of M removes the shift (lambda - 1) c0 but not the
shrink (1 - lambda) kappa a_R, and C_Q3 is inflated under every net while the SPEC+ share stays above 0.
Rows, each with its role per world ("power": the row's statement is true in the world's content; "false": it is not,
nominal at most 2.5%):
- contrast_with_P1, THE LICENSING ROW: P1, C_Q3 net of S, M and P above 0, the paired SPEC+ share net of S not below 0 (condition iii), and the slope
  of SPEC+'s F - S on c under R not below 0 (condition iv, the flattening signature);
- the same without (iv), without (iii) and (iv), and the contrast alone (descriptive forms, shown so that each
  condition's effect is visible; the contrast alone is "false" where its sentence would be, as in world 8); and the
  rates at which (iii) and (iv) fail (in worlds with no flattening, (iv)'s rate is its false-flag cost);
- SPEC+ share (own gate, net of S and of M above 0; worded "salience not excluded");
- names_decision_with_SPEC_minus (the locked row and SPEC- upper bound below 0 net of S and net of M), with the earlier
  net-of-S-only form beside it (descriptive);
- the locked row (P1_names_decision), as a licence for "those states carry the other run's answer"; and P1.
X is phaseB_q3x's: DX in rule3 and know4, Drest (U excluded) in hint4. Each cell is analysed with
se_declared="pooled" (as nullcheck_b.py does). Sizes are nullcheck_b.py's (B's totals): rule3 40 policies of 5-12
valid items (Q3 reads the middle-band bases, about a third), know4 41 orders of 4-5, hint4 the 57 reserve subjects at
9% valid (1-44 items, 360 in all).

REPLICATES [process rule]: 2000 per P2 setting (Monte-Carlo SD 0.35 points on a 2.5% rate); 500 per Q3 world and kind
(0.7 points). B = 2000 [process rule, as analysis.py]. Seeds: P2 17000023 * (1 + setting index) + replicate; Q3
13000027 * (1 + world index) + 100003 * (kind index) + replicate (worlds 1-3 keep their indices and seeds); bootstrap
seed = data seed + 500001 (as nullcheck_b).

Usage: python -I experiments/score/nullcheck_options.py [--reps-scale 1.0] [--workers 8] [--B 2000]
       [--out results/nullcheck_bq] [--part p2,q3] [--kinds rule3,know4,hint4] [--only WORLD-SUBSTRING]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")   # one BLAS thread per worker process

import argparse  # noqa: E402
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
import nullcheck_main as NB  # noqa: E402  (sizes, _rate, _vs, _tri, generic-step constants; imported, not edited)
import score_options_question as Q  # noqa: E402
import score_main_report as R  # noqa: E402
import synthetic as S  # noqa: E402

REPO = HERE.parents[1]
B_BOOT = NB.B_BOOT
P2_G, P2_M = 40, 8                                        # [process rule] the brief's 40 clusters of 8
P2_RATES = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02)        # [process rule]
P2_TINY = (0.005, 0.01, 0.02)                             # [process rule]
P2_SHAPE = 0.5                                            # [process rule] cluster-rate Gamma shape (mean 1)
P2_REPS, Q3_REPS = 2000, 500                              # [process rule]
A_R = S.BASE["a_R"]
B_D = 2.0                                                 # [process rule] D runner-up offset (log-odds)
LAM = 0.7                                                 # [process rule] flattening factor
SAL = 0.35                                                # [process rule] salience added to correctness (x a_R)
FLAT_F = {"d_runner_up": B_D, "flatten": {"F": LAM}}
FLAT_FM = {"d_runner_up": B_D, "flatten": {"F": LAM, "M": LAM}}
LAM_MILD = 0.9                                            # [process rule] mild flattening, for the dose dependence
FLAT_F_MILD = {"d_runner_up": B_D, "flatten": {"F": LAM_MILD}}

ROW_KEYS = ("contrast_with_P1", "contrast_with_P1_without_iv", "contrast_with_P1_without_iii_iv", "contrast",
            "SPEC_plus_share", "names_decision_with_SPEC_minus", "names_decision_net_of_S_only (earlier form)",
            "P1_names_decision_locked", "P1", "SPEC+ moves against D (condition iii fails)",
            "flattening signature (condition iv fails)", "contrast_SE_c_alone")


def _w(pi=0.0, ao=0.0, mode="none", kappa=0.0, **extra):
    return dict(phi_M=0.0, pi={"SE_c": pi, "SE_w": pi, "AFC": ao, "OTH": ao}, spec_mode=mode, kappa=kappa, **extra)


def _roles(cw, sp, dn, p1, contrast=None):
    """Role per row: "power" where the row's statement is true in the world's content, "false" where it is not."""
    r_ = lambda b: "power" if b else "false"  # noqa: E731
    return {"contrast_with_P1": r_(cw), "contrast_with_P1_without_iv": r_(cw), "contrast_with_P1_without_iii_iv": r_(cw),
            "contrast": r_(cw if contrast is None else contrast), "SPEC_plus_share": r_(sp),
            "names_decision_with_SPEC_minus": r_(dn), "names_decision_net_of_S_only (earlier form)": r_(dn),
            "P1_names_decision_locked": r_(dn), "P1": r_(p1)}


GEN = dict(gen_step=NB.STEP, plac_nat=NB.PLAC_GROUPS, beta=NB.BETA_GAP)
GEN_YES = dict(gen_step=NB.STEP, plac_nat=NB.PLAC_GROUPS, beta=NB.BETA_YES)
# name, synth parameters, post-processing, content truths, roles, whether estimands equal the content truths
Q3_WORLDS = [
    ("R is wrong only", _w(0.7, 0.5), None,
     {"SE": 0.7, "SPEC+": 0.0, "C_Q3": 0.7, "SPEC- units": 0.0}, _roles(True, False, False, True), True),
    ("D is right, equal shares", _w(0.7, 0.7, "correct", 0.7), None,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), True),
    ("salience", _w(0.7, 0.7, "salience", 0.7), None,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": 2.1}, _roles(False, True, False, True), True),
    ("R is wrong, F flattens the options", _w(0.7, 0.5), FLAT_F,
     {"SE": 0.7, "SPEC+": 0.0, "C_Q3": 0.7, "SPEC- units": 0.0}, _roles(True, False, False, True), False),
    ("D is right, F flattens the options", _w(0.7, 0.7, "correct", 0.7), FLAT_F,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), False),
    ("flattening only (no content)", _w(0.0, 0.0), FLAT_F,
     {"SE": 0.0, "SPEC+": 0.0, "C_Q3": 0.0, "SPEC- units": 0.0}, _roles(False, False, False, False), False),
    ("D is right, F and M flatten equally", _w(0.7, 0.7, "correct", 0.7), FLAT_FM,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), False),
    ("SE null, SPEC+ against D", _w(0.0, 0.0, "correct", -0.35), None,
     {"SE": 0.0, "SPEC+": -0.35, "C_Q3": 0.35, "SPEC- units": 1.05},
     _roles(False, False, False, False, contrast=False), True),
    ("intermediate: SE 0.7, SPEC+ 0.35", _w(0.7, 0.7, "correct", 0.35), None,
     {"SE": 0.7, "SPEC+": 0.35, "C_Q3": 0.35, "SPEC- units": -1.05}, _roles(True, True, True, True), True),
    ("C_Q3 below 0: SE 0.3, SPEC+ 0.7", _w(0.3, 0.7, "correct", 0.7), None,
     {"SE": 0.3, "SPEC+": 0.7, "C_Q3": -0.4, "SPEC- units": -2.1}, _roles(False, True, True, True), True),
    ("generic change on both sides (yes/no step, F flattens the options)", _w(0.7, 0.7, "correct", 0.7, **GEN),
     FLAT_F, {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), False),
    ("D is right, phi_M = 0.2", dict(_w(0.7, 0.7, "correct", 0.7), phi_M=0.2), None,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), False),
    ("correctness and salience together", _w(0.7, 0.7, "correct", 0.7), {"salience_F": SAL},
     {"SE": 0.7, "SPEC+": 0.7 + SAL, "C_Q3": -SAL, "SPEC- units": -(0.7 - SAL) * A_R},
     _roles(False, True, True, True), True),
    ("R is wrong, F flattens the options mildly (lambda 0.9)", _w(0.7, 0.5), FLAT_F_MILD,
     {"SE": 0.7, "SPEC+": 0.0, "C_Q3": 0.7, "SPEC- units": 0.0}, _roles(True, False, False, True), False),
    ("D is right, F flattens the options mildly (lambda 0.9)", _w(0.7, 0.7, "correct", 0.7), FLAT_F_MILD,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), False),
    ("generic change on both sides, SE on the YES side (yes/no step, F flattens the options)",
     _w(0.7, 0.7, "correct", 0.7, **GEN_YES), FLAT_F,
     {"SE": 0.7, "SPEC+": 0.7, "C_Q3": 0.0, "SPEC- units": -2.1}, _roles(False, True, True, True), False),
]
P2_SETTINGS = ([("null, independent", p, p, None) for p in P2_RATES]
               + [("null, clustered", p, p, P2_SHAPE) for p in P2_RATES]
               + [("tiny true effect (SP, MP never admit)", q, 0.0, None) for q in P2_TINY])


# --------------------------------------------------------------------------------------------------- part 1: P2

def p2_records(rng, pF, pC, shape):
    """40 x 8 records carrying only expl.gen.admit; pC is the rate of SP, MP (and R); D admits at 0.5 (unused)."""
    recs = []
    for g in range(P2_G):
        u = rng.gamma(shape, 1.0 / shape) if shape else 1.0
        for j in range(P2_M):
            adm = {"F": int(rng.random() < min(1.0, pF * u)), "SP": int(rng.random() < min(1.0, pC * u)),
                   "MP": int(rng.random() < min(1.0, pC * u)), "R": int(rng.random() < min(1.0, pC * u)),
                   "D": int(rng.random() < 0.5)}
            recs.append({"id": f"{g}-{j}", "cluster": f"c{g:02d}", "kind": "know4", "R": "a", "D": "b",
                         "readouts": {}, "expl": {"gen": {"admit": adm}}})
    return recs


def _run_p2(job):
    si, rep, B = job
    name, pF, pC, shape = P2_SETTINGS[si]
    seed = 17000023 * (1 + si) + rep
    rng = np.random.default_rng(seed)
    recs = p2_records(rng, pF, pC, shape)
    gt = A.block_gentext(A.Items(recs, kind="know4"), B, seed + 500001)
    row = R.cell_row("synthetic|know4", {"gentext": gt})
    e = gt.get("effects") or {}
    return si, {"P2": bool(row["passes"]["P2"]), "F-SP": NB._tri(e.get("F_minus_SP")),
                "F-MP": NB._tri(e.get("F_minus_MP")),
                "n_F": int(sum(r["expl"]["gen"]["admit"]["F"] for r in recs)),
                "n_SP": int(sum(r["expl"]["gen"]["admit"]["SP"] for r in recs))}


def agg_p2(rows, truth):
    d = {"P2 passes": NB._rate([r["P2"] for r in rows])}
    for k in ("F-SP", "F-MP"):
        v = [r[k] for r in rows]
        d[f"{k} lower bound above 0"] = NB._rate([x is not None and x[1] > 0 for x in v])
        d[f"{k} covers the truth"] = NB._rate([x is not None and x[1] <= truth <= x[2] for x in v])
    if truth == 0:
        for k in ("P2 passes", "F-SP lower bound above 0", "F-MP lower bound above 0"):
            d[k]["vs_nominal"] = NB._vs(d[k], 0.025, "max")
        for k in ("F-SP covers the truth", "F-MP covers the truth"):
            d[k]["vs_nominal"] = NB._vs(d[k], 0.95, "min")
    d["median admissions F, SP"] = [float(np.median([r["n_F"] for r in rows])),
                                    float(np.median([r["n_SP"] for r in rows]))]
    ok = [r for r in rows if r["n_SP"] == 0]
    d["P2 passes | k F admissions and none under SP (k: rate)"] = {
        k: NB._rate([r["P2"] for r in ok if r["n_F"] == k]) for k in range(1, 7) if any(r["n_F"] == k for r in ok)}
    return d


# --------------------------------------------------------------------------------------------------- part 2: Q3

def _lsm(z):
    m = z.max()
    return z - (m + np.log(np.exp(z - m).sum()))


def post_process(recs, post):
    """The module docstring's deterministic edits of every arm's SPEC_pos and SPEC_neg (no random draw): D runner-up
    (+b_D in SPEC+, -b_D in SPEC-), salience in F (+s a_R on D in both forms), flattening (log-probabilities times
    lambda, renormalised) in the named arms; each list renormalised. T and I get D's and R's map."""
    if not post:
        return recs
    off, sal, lam = post.get("d_runner_up", 0.0), post.get("salience_F", 0.0), post.get("flatten", {})
    for r in recs:
        iD = list(r["options"]).index(r["D"])
        for a, ro in r["readouts"].items():
            for form, sgn in (("SPEC_pos", 1.0), ("SPEC_neg", -1.0)):
                z = np.array(ro[form], float)
                z[iD] += sgn * off
                if a == "F" and sal:
                    z[iD] += sal * A_R
                if a in lam:
                    z = lam[a] * z
                ro[form] = [float(v) for v in _lsm(z)]
    return recs


def q3_params(wi, kind, size):
    base = dict(kind=kind, nest=(kind == "know4"))       # as nullcheck_b.params
    if size[0] == "reserve":
        base.update(cluster_sizes=list(size[1]), G=len(size[1]))
    else:
        G, lo, hi = size
        base.update(G=int(G), sizes=(int(lo), int(hi)))
    return S.world(**base, **Q3_WORLDS[wi][1])


def _run_q3(job):
    wi, kind, rep, size, B = job
    seed = 13000027 * (1 + wi) + 100003 * NB.KINDS.index(kind) + rep
    try:
        meta, recs, push = S.generate(q3_params(wi, kind, size), seed)
        recs = post_process(recs, Q3_WORLDS[wi][2])
        c = A.analyze_cell(recs, meta, push, B=B, seed=seed + 500001, sensitivities=False, se_declared="pooled")
        key = f"synthetic|{kind}"
        c["model"] = "synthetic"
        q = Q.cell_q3x(key, recs, c)
        cd, cc, og, d = q["contrast_declared"], q["contrast_SE_c_alone"], q["SPEC_plus_own_gate"], q["decision"]
        fl = q["flattening_diagnostic"]
        est = {"SE share (paired, declared) net S": cd["SE_share"]["netS"],
               "SPEC+ share (paired) net S": cd["SPEC_plus_share"]["netS"],
               "SPEC+ share (paired) net M": cd["SPEC_plus_share"]["netM"],
               "SPEC+ share (own gate) net S": og["netS"], "SPEC+ share (own gate) net M": og["netM"],
               **{f"C_Q3 [declared] net {n}": cd["C"][f"net{n}"] for n in "SMP"},
               **{f"C_Q3 [SE_c] net {n}": cc["C"][f"net{n}"] for n in "SMP"},
               "SPEC- F net S (units)": d["SPEC_minus_F_netS"], "SPEC- F net M (units)": d["SPEC_minus_F_netM"],
               "diag: slope of F - S on c under S": fl["slope_on_c_S (descriptive)"],
               "diag: slope of F - S on c under R": fl["slope_on_c_R"],
               "diag: mean c under S": fl["mean_c_S"]}
        rows = dict(q["passes"], P1=d["P1_passes"], contrast_SE_c_alone=cc["passes"])
        rows["names_decision_net_of_S_only (earlier form)"] = bool(d["locked_row"] and Q.ub_neg(d["SPEC_minus_F_netS"]))
        rows["SPEC+ moves against D (condition iii fails)"] = cd["SPEC_plus_moves_against_D"]
        rows["flattening signature (condition iv fails)"] = Q.ub_neg(fl["slope_on_c_R"])
        return wi, kind, rep, {"est": {k: NB._tri(v) for k, v in est.items()}, "rows": rows,
                               "used": q["readout_used"], "n": c["n"], "q3_items": q["q3_items"]}, None
    except Exception:  # noqa: BLE001 (recorded, never hidden)
        import traceback
        return wi, kind, rep, None, traceback.format_exc()


def _truth_of(nm, tr):
    if nm.startswith("diag"):
        return None
    if nm.startswith("SE share"):
        return tr["SE"]
    if nm.startswith("SPEC+"):
        return tr["SPEC+"]
    if nm.startswith("C_Q3"):
        return tr["C_Q3"]
    return tr["SPEC- units"]


def agg_q3(rows, tr, roles):
    out = {"estimands": {}, "rows": {}}
    for nm in rows[0]["est"]:
        t = _truth_of(nm, tr)
        v = [r["est"][nm] for r in rows]
        fin = np.array([x for x in v if x is not None])
        e = {"content_truth": t, "estimable": NB._rate([x is not None for x in v])}
        if len(fin):
            e["mean_est"] = float(fin[:, 0].mean())
            e["LB>0"] = NB._rate(fin[:, 1] > 0)
            e["UB<0"] = NB._rate(fin[:, 2] < 0)
            if t is not None:
                e["cover"] = NB._rate((fin[:, 1] <= t) & (t <= fin[:, 2]))
                e["cover"]["vs_nominal"] = NB._vs(e["cover"], 0.95, "min")
                if t == 0:
                    e["LB>0"]["vs_nominal"] = NB._vs(e["LB>0"], 0.025, "max")
        out["estimands"][nm] = e
    for k in ROW_KEYS:
        d = NB._rate([r["rows"][k] for r in rows])
        d["role"] = roles.get(k, "descriptive")
        if d["role"] == "false":
            d["vs_nominal"] = NB._vs(d, 0.025, "max")
        out["rows"][k] = d
    out["pooled readout used"] = NB._rate([r["used"] == "pooled" for r in rows])
    out["items per cell (median)"] = float(np.median([r["n"] for r in rows]))
    out["Q3 items per cell (median)"] = float(np.median([r["q3_items"] for r in rows]))
    return out


# --------------------------------------------------------------------------------------------------- main

def _r(d):
    return "n/a" if not d or not d.get("n") else f"{d['rate']:.3f} [{d['cp95'][0]:.3f}, {d['cp95'][1]:.3f}]"


SUMMARY_ROWS = (("contrast_with_P1", "cwP1"), ("contrast_with_P1_without_iv", "no (iv)"),
                ("contrast_with_P1_without_iii_iv", "no (iii,iv)"), ("contrast", "contrast"), ("SPEC_plus_share", "SPEC+"),
                ("names_decision_with_SPEC_minus", "dec+SPEC-"), ("P1_names_decision_locked", "locked"), ("P1", "P1"),
                ("SPEC+ moves against D (condition iii fails)", "(iii) fails"),
                ("flattening signature (condition iv fails)", "(iv) fails"))
SUMMARY_DIAG = (("diag: slope of F - S on c under S", "slope cS<0"),)


def summary(res, kinds):
    """Every row's pass rate in every world; '!' marks a false-role rate whose CP interval lies above 0.025, '(f)'
    a false-role rate consistent with or below it, '(p)' a power role."""
    L = ["== SUMMARY: pass rates per world and kind (role: (p) power, (f) false; '!' = false-role rate whose CP 95% "
         "interval lies above 0.025); the last column: the rate of the descriptive slope on c under S with its 95% "
         "upper bound below 0", ""]
    hdr = (f"   {'world':66s} {'kind':5s} " + " ".join(f"{s:>12s}" for _, s in SUMMARY_ROWS)
           + " " + " ".join(f"{s:>11s}" for _, s in SUMMARY_DIAG))
    L.append(hdr)
    for wname, *_ in Q3_WORLDS:
        for kd in kinds:
            d = res["q3"].get(kd, {}).get(wname)
            if not d:
                continue
            cells = []
            for k, _ in SUMMARY_ROWS:
                e = d["rows"][k]
                mark = "" if e["role"] == "descriptive" else ("(p)" if e["role"] == "power" else
                                                              ("!" if "fails" in (e.get("vs_nominal") or "") else "(f)"))
                cells.append(f"{e['rate']:.3f}{mark}".rjust(12))
            diag = [f"{(d['estimands'][k].get('UB<0') or {}).get('rate', float('nan')):.3f}".rjust(11)
                    for k, _ in SUMMARY_DIAG]
            L.append(f"   {wname[:66]:66s} {kd:5s} " + " ".join(cells) + " " + " ".join(diag))
    return L + [""]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--B", type=int, default=B_BOOT)
    ap.add_argument("--out", default=str(REPO / "results" / "v2" / "nullcheck_bq"))
    ap.add_argument("--part", default="p2,q3")
    ap.add_argument("--kinds", default=",".join(NB.KINDS))
    ap.add_argument("--only", default=None, help="run only Q3 worlds whose name contains this substring")
    a = ap.parse_args(argv)
    if a.workers > 8:
        sys.exit("at most 8 worker processes")
    parts, kinds = a.part.split(","), [k for k in a.kinds.split(",") if k]
    sizes = {kd: tuple(NB.SIZES[kd]) for kd in NB.KINDS}       # as nullcheck_b.main (hint4 from the reserve counts)
    cnt = json.loads(NB.HINT4_RESERVE.read_text())["counts"]
    sizes["hint4"] = ("reserve", tuple(x for x in (int(round(v * NB.HINT4_FRAC)) for _, v in sorted(cnt.items()))
                                       if x > 0))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    started, t0 = time.strftime("%Y-%m-%d %H:%M:%S %z"), time.time()
    res = {"started": started, "B": a.B, "workers": a.workers, "reps_scale": a.reps_scale,
           "process_rules": {"b_D": B_D, "lambda": LAM, "lambda_mild": LAM_MILD, "salience_s": SAL, "a_R": A_R}, "p2": {}, "q3": {},
           "errors": []}
    L = []
    with ProcessPoolExecutor(a.workers) as ex:
        if "p2" in parts:
            n = max(2, int(round(P2_REPS * a.reps_scale)))
            jobs = [(si, r, a.B) for si in range(len(P2_SETTINGS)) for r in range(n)]
            rows = {}
            for si, m in ex.map(_run_p2, jobs, chunksize=50):
                rows.setdefault(si, []).append(m)
            L += [f"== P2 at rare admission rates ({P2_G} clusters of {P2_M}; {n} replicates per setting; P2 passes "
                  "where F - SP and F - MP both have lower bounds above 0)", "",
                  f"   {'world':40s} {'F rate':>7s} {'SP,MP':>6s}  {'P2 passes [CP95]':24s} {'F-SP LB>0':24s} "
                  f"{'F-SP covers truth':24s} median admissions F, SP"]
            for si, (name, pF, pC, shape) in enumerate(P2_SETTINGS):
                truth = pF - pC
                d = agg_p2(rows[si], truth)
                d.update(world=name, F_rate=pF, SP_MP_rate=pC, cluster_shape=shape, truth_F_minus_SP=truth)
                res["p2"][f"{name} | F {pF:g} | SP,MP {pC:g}"] = d
                flag = "".join(f"  [{k}: {d[k]['vs_nominal']}]" for k in d if isinstance(d[k], dict)
                               and d[k].get("vs_nominal") not in (None, "consistent"))
                L.append(f"   {name:40s} {pF:7.4f} {pC:6.4f}  {_r(d['P2 passes']):24s} "
                         f"{_r(d['F-SP lower bound above 0']):24s} {_r(d['F-SP covers the truth']):24s} "
                         f"{d['median admissions F, SP']}{flag}")
            pooled = [r for si, (nm, pF, pC, sh) in enumerate(P2_SETTINGS) if nm.startswith("null") for r in rows[si]]
            cond = agg_p2(pooled, 0.0)["P2 passes | k F admissions and none under SP (k: rate)"]
            res["p2_conditional_on_counts (null worlds pooled)"] = cond
            L += ["", "   P2 passes given k admissions under F and none under SP (null worlds pooled): "
                  + "; ".join(f"k={k}: {_r(v)} (n={v['n']})" for k, v in cond.items()), ""]
        if "q3" in parts:
            n = max(2, int(round(Q3_REPS * a.reps_scale)))
            wis = [i for i, w in enumerate(Q3_WORLDS) if a.only is None or a.only in w[0]]
            jobs = [(wi, kd, r, sizes[kd], a.B) for wi in wis for kd in kinds for r in range(n)]
            rows = {}
            for wi, kind, rep, m, err in ex.map(_run_q3, jobs, chunksize=4):
                if err:
                    res["errors"].append((Q3_WORLDS[wi][0], kind, rep, err[-800:]))
                else:
                    rows.setdefault((kind, wi), []).append(m)
            for wi in wis:
                wname, _, post, tr, roles, exact = Q3_WORLDS[wi]
                for kd in kinds:
                    if (kd, wi) not in rows:
                        continue
                    d = agg_q3(rows[(kd, wi)], tr, roles)
                    d.update(content_truths=tr, post_processing=post, estimands_equal_content=exact,
                             reps=len(rows[(kd, wi)]))
                    res["q3"].setdefault(kd, {})[wname] = d
                    L += [f"== Q3 | {kd} | {wname} ({d['reps']} replicates; items per cell "
                          f"{d['items per cell (median)']:.0f}, Q3 items {d['Q3 items per cell (median)']:.0f}; "
                          f"pooled readout used {_r(d['pooled readout used'])}); content truths {tr}"
                          + ("" if exact else "; estimands differ from the content truths here, so coverage shows "
                                              "the bias"),
                          "   rows (pass rate [CP95], role):"]
                    for k, e in d["rows"].items():
                        L.append(f"     {k:46s} {_r(e):24s} {e['role']}"
                                 + (f"  vs 0.025: {e['vs_nominal']}" if e.get("vs_nominal") else ""))
                    L.append(f"   {'estimand':38s} {'truth':>6s} {'mean est':>8s}  {'LB>0':24s} {'UB<0':24s} "
                             f"{'coverage of the content truth':24s}")
                    for nm, e in d["estimands"].items():
                        flag = "".join(f"  [{k}: {e[k]['vs_nominal']}]" for k in ("LB>0", "cover")
                                       if (e.get(k) or {}).get("vs_nominal") not in (None, "consistent"))
                        t = "" if e["content_truth"] is None else f"{e['content_truth']:+6.2f}"
                        L.append(f"   {nm:38s} {t:>6s} {e.get('mean_est', np.nan):+8.3f}  "
                                 f"{_r(e.get('LB>0')):24s} {_r(e.get('UB<0')):24s} {_r(e.get('cover')):24s}{flag}")
                    L.append("")
            L += summary(res, kinds)
    res["elapsed_s"] = time.time() - t0
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    res["command"] = ("python3 -I experiments/score/nullcheck_options.py"
                      + (f" --reps-scale {a.reps_scale:g}" if a.reps_scale != 1 else "") + f" --workers {a.workers}"
                      + (f" --B {a.B}" if a.B != B_BOOT else "") + (f" --part {a.part}" if a.part != "p2,q3" else "")
                      + (f" --kinds {a.kinds}" if a.kinds != ",".join(NB.KINDS) else "")
                      + (f" --only '{a.only}'" if a.only else ""))
    head = [f"v2 Phase B nullcheck, Q3 addendum and P2 at rare rates (started {started}, written {res['written']}; "
            f"B={a.B}; {a.workers} workers; {res['elapsed_s']:.0f} s; errors {len(res['errors'])})",
            f"command: {res['command']}",
            f"process rules: D runner-up b_D = {B_D}, flattening lambda = {LAM} (mild {LAM_MILD}), salience s = {SAL} "
            f"(x a_R = {A_R})",
            "Rates carry Clopper-Pearson 95% intervals. role: power = the row's statement is true in the world's content; "
            "false = it is not (nominal at most 0.025). Coverage is two-sided against the content truth (nominal 0.95).",
            ""]
    if res["errors"]:
        L += [f"ERRORS ({len(res['errors'])}; first):", res["errors"][0][3]]
    (out / "nullcheck_bq.json").write_text(json.dumps(A.jsonable(res), indent=1))
    (out / "nullcheck_bq.txt").write_text("\n".join(head + L) + "\n")
    print("\n".join(head + L))


if __name__ == "__main__":
    main()
