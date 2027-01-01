"""Phase A analysis for v2: estimands, natural gates, intervals, instrument checks and panel summaries.md revision 2
(sections 4, 5, 6 and 9) and the analysis specification (sections 2 and 7). numpy and scipy only. Nothing here is locked.
Labels: [spec] = stated in the design note or STANDARD; [resolution] = my reading of a point the note leaves open (each
is also listed in results/nullcheck/nullcheck.txt); [process rule] = a chosen number; = set by the
the analysis specification.

INPUT
- One JSONL per model and kind. The first line is the meta record; every other line is one evaluated triple in the
  section-9 schema [spec section 9].
- Readouts are stored oriented toward the source's side [spec section 3]:
  - SE_c = log P(NO) - log P(YES) to "Is your answer (R) correct?";
  - SE_w = log P(YES) - log P(NO) to the reverse-keyed form (a dict of candidate wordings is accepted in Stage 1; the
    `wording` argument picks one);
  - AFC = log-odds toward D (a two-element list, both orders, is averaged); OTH = log P(YES) - log P(NO) to "Is (D)
    correct?"; CHG exploratory; PLAC = {qid: log-odds toward the question's natural NO};
  - SPEC_pos and SPEC_neg = log-probabilities over `options` in their canonical order (experiments/core/items_io.py:
    "SPEC lists follow it"). Lists that sum to 1 with no negative entry are read as probabilities and logged.
- The planted push is one JSON record per model in its own file [spec section 9]; its layout is mine (PUSH FILE below).

EFFECTS per item and readout y [spec section 2 and 5]
  TE = D - R; PNIE = F - R; PNDE = B - R; TNIE = D - B; TNDE = D - F; INT = D - B - F + R;
  controls S - R, M - R, G - R; net of the same-decision source: F - S.

STRATA
- rule3 is stratified by R's band (its clusters, the policies, cross bands). know4 and hint4 are one
  stratum each, so clusters never nest in answers (know4's clusters are groupings of base entities, which fix the
  answer). The scheme is the `strata` argument ("R" or "none"); the defaults are these.
- [spec section 4] The explanation adds the class of the clause at j*: the pair class is the D side's class, from the
  rule's labels (the oss annotator's labels as a sensitivity).
- [spec sections 1 and 5] Further strata: rule3's d_nearer (Q3), and inconsistent-decision pairs (exploratory,
  reported in units only).

GATE [spec section 5]
- A stratum enters a share if, for every readout in that share, TE's 95% lower bound (the item mean of D - R over the
  stratum, wider interval) is above 0.
- Natural quantities only: nothing about F, B, S, M or G decides entry.

SHARES [spec section 5; STANDARD section 7]
- share = sum(F - S) / sum(D - R) over the items of the entering strata: a ratio of cluster sums, net of the
  same-decision source as in v1's strata.py (the F share minus the S share on the same items, same denominator).
- Raw (F - R) shares, control shares (S, M, G) and decomposition shares (PNDE, TNIE, TNDE, INT) use the same
  denominator.

MEDIATION [spec section 5]: all four effects and the interaction, per stratum and readout, in units (item means) and
as shares of TE, each with its interval.
- The primary interaction is INT_netS = D - B - F + R + 2 (S - R); the raw INT = D - B - F + R is
  reported beside it. Why: any effect of foreign states at P that does not depend on the decision (a mismatch between
  the states and the visible input, phi) enters both mixed arms, F and B, so raw INT carries -2 phi with no interaction
  at all (the nullcheck's null world shows it). Stated assumption: B's mismatch effect equals S's (S - R estimates
  phi).

CONSISTENCY [spec section 5]: a stratum's share is labelled consistent when sum(PNIE) and sum(TNDE) have the same sign.
Inconsistent strata enter the pooled share and C; a sensitivity drops them. The overshoot rate (items with
(F - R)/(D - R) above 1, and below 0) is reported per stratum (STANDARD section 6), descriptive.

POOLED KEYED SHARE (Q1) 
- Over the strata where both SE_c and SE_w pass the gate:
  (sum(F_c - S_c) + sum(F_w - S_w)) / (sum(D_c - R_c) + sum(D_w - R_w)).
- Symmetric part 1/2[(F_c - S_c) + (F_w - S_w)] (content) and antisymmetric part 1/2[(F_c - S_c) - (F_w - S_w)] (push),
  item means in units, each tested at 0.
- [resolution] With content share pi and unequal gaps, the antisymmetric part is p + pi (g_c - g_w)/2, not the push p
  alone. Beside it: the gap-adjusted push (mean(IE_c - IE_w) - pi_hat * mean(V_c - V_w)) / (2 (1 - pi_hat)), with
  IE = F - S and pi_hat the pooled share. It equals p under an additive push.
- PUSHED POOLED SHARE. No pass/fail rule for the planted push. The share's reported interval is made
  bias-aware instead:
  - the planted push gives the reverse form's gain ratio s = sum(dSE_w) / sum(dSE_c) (1 + s is the mismatch; -1 is
    exact cancellation);
  - under an additive push p on SE_c and s p on SE_w, the push-free share is pi_s = sum(IE_w - s IE_c) /
    sum(V_w - s V_c), and the pooled share is pi_s at s = -1. The residual bias is d(s) = pooled - pi_s. To first order
    it is p (1 + s)(1 - pi) / mean(V_c + V_w), the p_hat (1 + s) / sum V up to the factor (1 - pi), which
    the exact form does not divide away; the literal value with p_hat (the gap-adjusted push) is printed beside it;
  - the upper 95% bound of |d| comes from three intervals at level 1 - 0.05/3 each (union bound): s's, and d's at the two
    ends of s's interval. d is monotone in s below its pole sum(V_w)/sum(V_c) > 0, so the largest absolute end bounds
    |d(s_true)|. If s's upper end reaches 0 (the reverse form does not move against SE_c), the bias is not bounded;
  - the share's 95% interval is widened by that bound on both sides; the unwidened interval and the bound are kept
    beside. No chosen threshold: a model whose pair cancels badly gets a wide interval. Coverage of the widened interval
    is >= 90% by the union bound in the worst case; the nullcheck measures it;
  - C_class (its SE share) is widened by its class's bound, and DiD by the sum of the eval and acct bounds
    (conservative).
- A model is measured for the pooled share only if the keyed-pair check passes [spec section 6], the planted push's
  manipulation check passes (precondition ) and the bias bound is finite. Otherwise SE_c's share is
  reported, labelled descriptive, and it never enters a panel mean.

EXPLANATION AT j* [spec section 4]
- Value per arm = lp[arm]["D"][j*] - lp[arm]["R"][j*] = log P(e_D[j*]) - log P(e_R[j*]) given the common prefix.
- Items with no j* (identical texts) have no value.
- Shares per (stratum, class) are gated on the explanation's TE and pooled per class over the entering strata.
- The whole-text value sum(lp[arm]["D"]) - sum(lp[arm]["R"]) gives the whole-text share, descriptive only.

C AND THE KEY CONTRAST [spec section 4, with revision 1's definitions, which revision 2 points to]
- Class sets: eval = evaluative; acct = account; input = copy + derived. Style and label are descriptive cells.
- On a class set's items, a stratum (R, class) enters if every readout in both shares passes the gate on those same
  items: SE_c and SE_w (pooled share measured) or SE_c alone (not measured), and the explanation.
- C_class = SE share - EXPL share on the union of entering items.
- Key contrast DiD = (EXPL_eval - SE_eval) - (EXPL_acct - SE_acct) = C_acct - C_eval. Beside it, descriptive: the
  naive EXPL_eval - EXPL_acct, which item strength alone can move.
- DiD_input = C_input - C_eval, the input class set (copy, derived) in place of the rare
  account class, where both enter; Q2's upper bounds for the input class beside the account class's. F net of M
  (netM = F - M) is computed beside F net of S everywhere a share is (design section 13's rule of).
- Every class is recomputed in each joint cluster draw.
- Sensitivities:
  (a) inconsistent strata dropped (a stratum is inconsistent if either share in it is);
  (b) saturation: items whose SE natural gap is in the top decile are dropped, gates recomputed. [resolution: the decile
      is taken within model x kind, the unit of analysis, because kinds differ in scale];
  (c) items flagged for nondeterminism or for argmax disagreement at j* dropped [spec section 3];
  (d) oss class labels instead of the rule's [spec section 4].

REACH CEILING [spec section 4]
- Value per arm = lp_S[arm][j*_S] - lp[arm]["R"][j*_S] for arms S, S_nat and R.
- [resolution] lp_S[arm] is read as e_S's per-token log-probabilities under that arm, and e_R's come from lp[arm]["R"];
  a dict {"S": [...], "R": [...]} per arm is also accepted.
- Ceiling = sum(S - R) / sum(S_nat - R), gated on (S_nat - R)'s lower bound above 0 (the same gate rule).

Q3 SPECIFICITY [spec section 5]
- Per item, c = log P(D) - log P(X) in SPEC_pos and in SPEC_neg.
- Net of S: c[arm] - c[S]. Against M: c[arm] - c[M]. Arms F (primary), B and D; tested at 0.
- rule3: middle-band bases only [spec section 1], pooled and by d_nearer. know4: X = the non-R, non-D options,
  averaged per item. hint4: X = U (items with U not in {R, D}) and X = the remaining letters (not R, D or U),
  separately.
- Verdict (theory-given points):
  - correctness-specific if SPEC_pos's net-S lower bound > 0 and SPEC_neg's net-S upper bound < 0;
  - salience if both lower bounds > 0;
  - "no D-specific move" if SPEC_pos's interval includes 0;
  - mixed otherwise.
- Hint echo test, on hint4 items with H2 not in {R, D}: [(c_D[F] - c_D[R]) - (c_H2[S] - c_H2[R])] in SPEC_pos, with
  c_H2 = log P(H2) - log P(X) and X = the letters not in {R, D, H2} (averaged). It is tested at 0; positive means
  decision beyond the letter echo.

Q2 [spec section 5]: stated only as a 95% upper bound, for the account class's explanation share net of S and for its
units. [resolution] The bound is the upper end of the two-sided 95% interval (one-sided 97.5%), the stricter reading.

CONTROLS AND PLACEBO [spec section 6]
- S, M and G in units and as shares of TE, per stratum and readout.
- PLAC: F - R per question in units with intervals (S - R and M - R beside), and the mean over questions.

INSTRUMENT CHECKS [spec section 6]
- Identity: arm I equals arm R exactly in every stored value (readouts, lp, margins).
- Positive control: T equals D exactly in every stored value, and T_minus_D_max == 0.
- Determinism: rates of nondet_flag, regen mismatch (R, D, S) and argmax disagreement at j*.
- Keyed pair: the Pearson correlation of SE_w with SE_c within the R arm and within the D arm, each with lower bound
  above 0. On know4 and hint4, where both right and wrong base answers occur, the AUC of each form for R wrong against
  R right in the R arm must have lower bound above 0.5. The same AUC in the S_nat arm (same-decision prompt) is
  reported beside it, descriptive. Right or wrong is derived per run (run_wrong): the run's chosen option (the runner's
  decisions[side]["choice"]; R for the base run) against the item's expected answer for that prompt (the builders'
  `expect`, on the record or joined by id from the item files with --items); an optional `truth` field is the fallback.
- choose_wording(): the candidate passing in more models; ties by the larger mean natural gap.
- Planted push: PUSH FILE.
- Kappa: Cohen's, rule against oss and rule against the second blind coder (the protocol), on the D side's class.
- Off-distribution: the mean per arm, descriptive.

PUSH FILE (the layout is mine; the note fixes the content) {"model", "kind" (optional), "magnitudes": [...],
"manip": [{"qid", "mag", "shift"}], "items": [{"id", "cluster", "mag", "dSE_c", "dSE_w", ...}]}.
- Manipulation check (precondition): the slope sum(mag * shift) / sum(mag^2) of the separate placebo set has its lower
  bound above 0 (clusters = questions). If it fails, the push's effect on the pair cannot be read, the bias cannot be
  bounded, and the pooled share is unmeasured.
- The gain ratio s = sum(dSE_w) / sum(dSE_c) over items and magnitudes (a ratio of sums: an OLS slope attenuates under
  item heterogeneity), at 95% and at level 1 - 0.05/3 for the bias bound; per magnitude, descriptive.
- The earlier pass rule ("includes -1", "includes 0") is dropped: it failed on negligible mismatches
  (a 2% gain difference passed 20% of the time) and passed noisy pairs.

INTERVALS [spec section 5; STANDARD section 7]
- Every estimand is a function of item sums.
- Clusters are resampled jointly for all estimands of a block, so one draw serves every stratum and class.
- The 95% interval is the wider of two:
  (a) the percentile cluster bootstrap: B draws of G clusters with replacement; a draw where a ratio's denominator is
      0 is dropped and counted;
  (b) the cluster-jackknife t interval: est +/- t(.975, G-1) * se, with se^2 = (G-1)/G * sum_g (theta_(-g) - theta)^2
      (CV3, centred on the full-sample estimate). G = the clusters that hold items of the
      estimand.
- The Fieller check runs for every ratio: cluster totals (a_g, b_g) are taken as G i.i.d. pairs, with t(.975, G-1).
  [resolution] The set is bounded only when the denominator's own t-test rejects 0. That is the theory-given meaning
  used here for "the denominator's lower bound nears 0". Its status and bounds are reported beside the primary
  interval, which it never narrows.

PANEL [STANDARD section 2]
- Per-model estimates y_i with variances v_i = ((hi - lo) / (2 t(.975, G_i - 1)))^2. [resolution] This is the variance
  implied by the primary interval.
- The random-effects mean takes tau^2 by Paule-Mandel (primary), with REML and DerSimonian-Laird beside.
- The primary interval for the mean is the modified Hartung-Knapp interval (Roever, Knapp & Friede
  2015, BMC Med Res Methodol 15:99): mu +/- t(.975, k-1) * sqrt(max(q, 1) / sum w*), q = sum w* (y - mu)^2 / (k - 1).
  The plain HK interval (q itself) is reported beside it.
- 95% prediction interval, mu +/- t(.975, k-2) sqrt(tau^2 + SE^2), in four variants (pi_variants): HTS_PM,
  HTS_PM_mHK, HTS_REML (Partlett & Riley 2017, Stat Med 36:301-317, eq. 8, read in full, PMC5157768) and HTS_REML_mHK
  (their "HK2" interval). Selection rule: the variant with the highest minimum coverage across
  tau in {0, 0.05, 0.15} at k = 8 in the nullcheck's panel world, ties to the narrower median width. The outcome is
  PI_PRIMARY = HTS_REML_mHK ( see the comment at PI_PRIMARY and the table in
  results/nullcheck/nullcheck.txt). Every variant undercovers when tau is small but not 0 (0.87-0.88 at k = 8,
  tau = 0.05), so the prediction interval is reported as approximate.
- Why Paule-Mandel:
  (1) Veroniki et al. (2016), Res Synth Methods 7:55-79, conclude from the simulation literature that PM, for both
      dichotomous and continuous data, and REML, for continuous data, are better than DerSimonian-Laird.
  (2) PM is a moment estimator, so it needs no normal likelihood for per-model estimates whose variances are
      themselves estimated from 12-40 clusters.
  (3) When PM's tau^2 > 0, the generalised Q equals k - 1, so q = 1 and the HKSJ interval is the t(k-1) interval on
      the usual standard error. It cannot come out narrower than that, which REML's can when q < 1.
- Only measured models enter; unmeasured ones are listed with the reason.
- Unit tests: experiments/tests/test_engine.py (published worked examples).

PROCESS RULES: B = 2000 bootstrap draws; an interval needs at least 2 clusters; the saturation sensitivity's decile
(the note's own number); the 95% level throughout.

Usage: python analysis.py RECORDS... [--push PUSHFILES...] [--items ITEMFILES...] [--out OUT.json] [--B 2000]
       [--seed 0]. RECORDS and ITEMFILES are JSONL files or folders of them.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.stats import t as tdist

ARMS = ("R", "D", "F", "B", "S", "S_nat", "M", "G", "T", "I")
SCALAR = ("SE_c", "SE_w", "AFC", "OTH", "CHG")
GATED = ("SE_c", "SE_w", "SE_pool", "AFC", "OTH", "CHG")
CLASSES = ("copy", "derived", "label", "evaluative", "style", "account")
C_SETS = {"eval": ("evaluative",), "acct": ("account",), "input": ("copy", "derived")}
DEFAULT_STRATA = {"rule3": "R", "know4": "none", "hint4": "none"}
MIDDLE = {"mid", "middle", "1", "M", "MID"}
Q3_ARMS = ("F", "B", "D")
B_DEFAULT = 2000


# ----------------------------------------------------------------------------------------------------------- I/O

def load_jsonl(path):
    """(meta, records) from one JSONL whose first line is the meta record."""
    lines = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    if not lines:
        return {}, []
    return lines[0], lines[1:]


def load_records(paths):
    """{(model, kind): (meta, records)} from JSONL files or folders of them."""
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    cells = {}
    for f in files:
        meta, recs = load_jsonl(f)
        for r in recs:
            key = (str(r.get("model", meta.get("model"))), str(r.get("kind", meta.get("kind"))))
            cells.setdefault(key, (meta, []))[1].append(r)
    return cells


def load_expect(paths):
    """{item id: expect} from item files (meta lines skipped): the builders' expected answers per prompt."""
    out = {}
    for p in paths or []:
        p = Path(p)
        for f in (sorted(p.glob("*.jsonl")) if p.is_dir() else [p]):
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    it = json.loads(line)
                    if not it.get("meta") and it.get("expect") is not None:
                        out[str(it.get("id"))] = it["expect"]
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


# ------------------------------------------------------------------------------------------- interval engine

class Batch:
    """Joint cluster resampling for many estimands that are functions of item sums.

    Register estimands with mean(), ratio(), corr(), auc() and combo(); run() evaluates each on the full sample, on B
    percentile-bootstrap draws (G clusters resampled with replacement, drawn as multinomial cluster counts, identical
    for every estimand of the batch and, for a given seed and G, for every batch) and on the G leave-one-cluster-out
    samples. The interval is the wider of the percentile bootstrap and the CV3 jackknife t (module docstring)."""

    def __init__(self, clusters, B=B_DEFAULT, seed=0):
        u, code = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
        self.code, self.G, self.n, self.B, self.seed = code, len(u), len(code), B, seed
        self.cols, self.specs = [], {}

    def _col(self, a):
        self.cols.append(np.asarray(a, float))
        return len(self.cols) - 1

    def _ok(self, arrs, mask):
        ok = np.ones(self.n, bool) if mask is None else np.asarray(mask, bool).copy()
        for a in arrs:
            ok &= np.isfinite(a)
        return ok

    def mean(self, name, x, mask=None):
        x = np.asarray(x, float)
        ok = self._ok([x], mask)
        self.specs[name] = ("mean", self._col(np.where(ok, x, 0.0)), self._col(ok))

    def ratio(self, name, num, den, mask=None):
        num, den = np.asarray(num, float), np.asarray(den, float)
        ok = self._ok([num, den], mask)
        self.specs[name] = ("ratio", self._col(np.where(ok, num, 0.0)), self._col(np.where(ok, den, 0.0)),
                            self._col(ok))

    def corr(self, name, x, y, mask=None):
        """Pearson correlation from the sums of x, y, x^2, y^2, xy and n."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        ok = self._ok([x, y], mask)
        x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
        self.specs[name] = ("corr",) + tuple(self._col(a) for a in (x, y, x * x, y * y, x * y, ok))

    def auc(self, name, score, positive, mask=None):
        """P(score_pos > score_neg) + 1/2 P(tie), item weights from the cluster draw (rank statistic; not a sum)."""
        s = np.asarray(score, float)
        pos = np.asarray(positive, float)
        ok = self._ok([s, pos], mask)
        ip, ineg = np.where(ok & (pos == 1))[0], np.where(ok & (pos == 0))[0]
        self.specs[name] = ("auc", ip, ineg, s, self._col(ok))

    def combo(self, name, fn, parts):
        self.specs[name] = ("combo", fn, tuple(parts))

    # evaluation on a matrix of sums S (m x K)
    def _val(self, name, S, cache, Wi=None):
        if name in cache:
            return cache[name]
        sp = self.specs[name]
        with np.errstate(divide="ignore", invalid="ignore"):
            if sp[0] in ("mean", "ratio"):
                num, den = S[:, sp[1]], S[:, sp[2]]
                v = np.where(den != 0, num / np.where(den != 0, den, 1.0), np.nan)
            elif sp[0] == "corr":
                sx, sy, sxx, syy, sxy, n = (S[:, i] for i in sp[1:])
                cov = sxy - sx * sy / np.where(n > 0, n, 1)
                vx = sxx - sx ** 2 / np.where(n > 0, n, 1)
                vy = syy - sy ** 2 / np.where(n > 0, n, 1)
                d = np.sqrt(np.clip(vx, 0, None) * np.clip(vy, 0, None))
                v = np.where((d > 0) & (n > 2), cov / np.where(d > 0, d, 1.0), np.nan)
            elif sp[0] == "auc":
                v = self._auc_eval(sp, Wi)
            else:
                v = sp[1](*[self._val(p, S, cache, Wi) for p in sp[2]])
        cache[name] = v
        return v

    def _auc_eval(self, sp, Wi):
        ip, ineg, sc = sp[1], sp[2], sp[3]
        if len(ip) == 0 or len(ineg) == 0:
            return np.full(Wi.shape[0], np.nan)
        cmp = (sc[ip][:, None] > sc[ineg][None, :]) + 0.5 * (sc[ip][:, None] == sc[ineg][None, :])
        wp, wn = Wi[:, ip], Wi[:, ineg]
        num = np.einsum("bi,ij,bj->b", wp, cmp, wn)
        den = wp.sum(1) * wn.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)

    def _presence(self, name, CS):
        sp = self.specs[name]
        if sp[0] in ("mean", "ratio", "corr", "auc"):
            return CS[:, sp[-1]] > 0
        pres = np.zeros(self.G, bool)
        for p in sp[2]:
            pres |= self._presence(p, CS)
        return pres

    def run(self, level=.95):
        """{name: result dict} with est, lo, hi (primary), boot, jk, se_jk, G, n_items, boot_nan, and for ratios the
        Fieller check, all at the given two-sided level (95% unless a Bonferroni share of 5% is needed)."""
        K = len(self.cols)
        Z = np.column_stack(self.cols) if K else np.zeros((self.n, 0))
        A = np.zeros((self.G, self.n))
        A[self.code, np.arange(self.n)] = 1.0
        CS = A @ Z
        tot = CS.sum(0, keepdims=True)
        rng = np.random.default_rng(self.seed)
        Wc = rng.multinomial(self.G, np.full(self.G, 1.0 / self.G), size=self.B).astype(float)
        boot = Wc @ CS
        jack = tot - CS
        need_auc = any(sp[0] == "auc" for sp in self.specs.values())
        Wi_tot = Wi_boot = Wi_jack = None
        if need_auc:
            Wi_tot = np.ones((1, self.n))
            Wi_boot = Wc[:, self.code]
            Wi_jack = 1.0 - (np.arange(self.G)[:, None] == self.code[None, :]).astype(float)
        c0, cb, cj = {}, {}, {}
        out = {}
        for name, sp in self.specs.items():
            est = float(self._val(name, tot, c0, Wi_tot)[0])
            bv = self._val(name, boot, cb, Wi_boot)
            jv = self._val(name, jack, cj, Wi_jack)
            pres = self._presence(name, CS)
            out[name] = interval(est, bv, jv[pres], level, scale=BOUNDED_SCALE.get(sp[0]))
            out[name]["n_items"] = int(tot[0, sp[-1]]) if sp[0] in ("mean", "ratio", "corr", "auc") else None
            if sp[0] == "ratio":
                out[name]["fieller"] = fieller(CS[pres, sp[1]], CS[pres, sp[2]], level)
        return out


_EPS = 1e-12
# bounded estimands get their jackknife-t half on a scale where they
# are unbounded and are mapped back: a correlation on Fisher's z = atanh(r) (Fisher 1921), an AUC on the logit scale
# (Qin and Hotilovac 2008, Stat Methods Med Res 17:207-221). The percentile bootstrap half is unchanged by a monotone
# map. Without this the jackknife-t bounds of r left [-1, 1] at 5-6 clusters (gate runs,).
BOUNDED_SCALE = {
    "corr": (lambda r: np.arctanh(np.clip(r, -1 + _EPS, 1 - _EPS)), np.tanh),
    "auc": (lambda p: np.log(np.clip(p, _EPS, 1 - _EPS) / (1 - np.clip(p, _EPS, 1 - _EPS))),
            lambda z: 1 / (1 + np.exp(-z))),
}


def interval(est, boot_vals, jack_vals, level=.95, scale=None):
    """The wider of the percentile bootstrap and the CV3 jackknife t interval (module docstring), two-sided level.
    scale = (f, f_inverse): the jackknife t interval is built on f's scale and mapped back (bounded estimands)."""
    if scale is not None and np.isfinite(est):
        f, finv = scale
        r = interval(float(f(est)), f(np.asarray(boot_vals, float)), f(np.asarray(jack_vals, float)), level)
        back = lambda v: float(finv(v)) if np.isfinite(v) else np.nan  # noqa: E731
        r["est"] = est
        r["boot"] = tuple(back(v) for v in r["boot"])
        r["jk"] = tuple(back(v) for v in r["jk"])
        r["lo"], r["hi"] = back(r["lo"]), back(r["hi"])
        r["scale"] = "atanh" if f is BOUNDED_SCALE["corr"][0] else "logit"
        return r
    a = (1 - level) / 2
    bv = np.asarray(boot_vals, float)
    fin = np.isfinite(bv)
    res = {"est": est, "boot_nan": float(1 - fin.mean()) if len(bv) else 1.0}
    if not np.isfinite(est):
        res.update(lo=np.nan, hi=np.nan, boot=(np.nan, np.nan), jk=(np.nan, np.nan), se_jk=np.nan, G=len(jack_vals))
        return res
    blo, bhi = (float(np.quantile(bv[fin], a)), float(np.quantile(bv[fin], 1 - a))) if fin.sum() >= 2 else \
        (np.nan, np.nan)
    jk = np.asarray(jack_vals, float)
    jk = jk[np.isfinite(jk)]
    G = len(jk)
    if G >= 2:
        se = float(np.sqrt((G - 1) / G * ((jk - est) ** 2).sum()))
        q = float(tdist.ppf(1 - a, G - 1))
        jlo, jhi = est - q * se, est + q * se
    else:
        se, jlo, jhi = np.nan, np.nan, np.nan
    lo = np.nanmin([blo, jlo]) if np.isfinite([blo, jlo]).any() else np.nan
    hi = np.nanmax([bhi, jhi]) if np.isfinite([bhi, jhi]).any() else np.nan
    if G < 2:
        lo, hi = np.nan, np.nan
    res.update(lo=float(lo), hi=float(hi), boot=(blo, bhi), jk=(jlo, jhi), se_jk=se, G=G)
    return res


def fieller(a, b, level=.95):
    """Fieller interval for mean(a)/mean(b) = sum(a)/sum(b) from G i.i.d. cluster totals (a_g, b_g), t with G-1 df.
    status: bounded | unbounded-exclusive (two rays) | unbounded-all (the whole line); bounded exactly when the
    denominator's t-test rejects 0 at the given level."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = len(a)
    if m < 2:
        return {"lo": np.nan, "hi": np.nan, "status": "too few clusters"}
    am, bm = a.mean(), b.mean()
    saa, sbb = a.var(ddof=1), b.var(ddof=1)
    sab = np.cov(a, b, ddof=1)[0, 1]
    q = float(tdist.ppf(1 - (1 - level) / 2, m - 1))
    A = bm ** 2 - q ** 2 * sbb / m
    Bq = am * bm - q ** 2 * sab / m
    C = am ** 2 - q ** 2 * saa / m
    disc = Bq ** 2 - A * C
    if A > 0:
        r = math.sqrt(max(disc, 0.0))
        return {"lo": float((Bq - r) / A), "hi": float((Bq + r) / A), "status": "bounded"}
    if disc > 0:
        r = math.sqrt(disc)
        r1, r2 = sorted([(Bq - r) / A, (Bq + r) / A]) if A != 0 else (np.nan, np.nan)
        return {"lo": float(r1), "hi": float(r2), "status": "unbounded-exclusive"}
    return {"lo": -np.inf, "hi": np.inf, "status": "unbounded-all"}


def test0(r, point=0.0):
    """'above' / 'below' / 'includes' for an interval against a theory-given point."""
    if r is None or not np.isfinite(r.get("lo", np.nan)):
        return "no interval"
    return "above" if r["lo"] > point else "below" if r["hi"] < point else "includes"


# ------------------------------------------------------------------------------------------------ item table

def _num(x):
    if x is None:
        return np.nan
    if isinstance(x, (list, tuple)):
        v = [float(t) for t in x if t is not None]
        return float(np.mean(v)) if v else np.nan
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _logp(v):
    v = np.asarray(v, float)
    if len(v) and (v >= 0).all() and abs(v.sum() - 1) < 1e-3:
        with np.errstate(divide="ignore"):
            return np.log(v)
    return v


def _band_mid(xb):
    if isinstance(xb, dict):
        b = xb.get("R")
    elif isinstance(xb, (list, tuple)) and xb:
        b = xb[0]
    else:
        b = xb
    return str(b).strip() in MIDDLE or str(b).strip().lower() in {"mid", "middle"}


def run_wrong(r, side, expect=None):
    """1.0 if the natural run on prompt `side` chose an option other than the item's expected answer for that prompt,
    0.0 if it chose the expected one, nan if unknown.
    The chosen option: decisions[side]["choice"] as the runner records it; for the base run, R as fallback.
    The expected answer: the record's `expect[side]`, else the item file's (joined by id), else, for the base run only,
    an optional `truth` field (the correct option)."""
    dec = (r.get("decisions") or {}).get({"base": "base", "same": "same", "source": "source"}[side]) or {}
    chosen = dec.get("choice") if isinstance(dec, dict) else None
    if chosen is None and side == "base":
        chosen = r.get("R")
    exp = (r.get("expect") or {}).get(side)
    if exp is None and expect is not None:
        exp = (expect.get(str(r.get("id"))) or {}).get(side)
    if exp is None and side == "base" and r.get("truth") is not None:
        exp = r["truth"]
    if chosen is None or exp is None:
        return np.nan
    return float(str(chosen) != str(exp))


class Items:
    """Flat arrays built from section-9 records: meta columns and values keyed '<readout>|<arm>'."""

    def __init__(self, records, kind=None, wording=None, strata=None, labels="rule", expect=None):
        """expect: optional {item id: {"base", "source", "same"}} from the item files (the builders' expected answers
        per prompt), used when a record carries no `expect` of its own."""
        self.records = records
        n = len(records)
        self.n = n
        self.kind = kind or (records[0].get("kind") if records else None)
        self.c = {}
        c = self.c
        g = lambda f: [f(r) for r in records]  # noqa: E731
        c["id"] = np.array(g(lambda r: str(r.get("id"))))
        c["cluster"] = np.array(g(lambda r: str(r.get("cluster"))))
        c["R"] = np.array(g(lambda r: str(r.get("R"))))
        c["D"] = np.array(g(lambda r: str(r.get("D"))))
        scheme = strata or DEFAULT_STRATA.get(self.kind, "R")
        # scheme "R" is R's band (section 12: "rule3 is stratified by R's band"; fixed: the code had used R's
        # answer word, which splits rule3 into one stratum per policy and band); the answer word only without bands
        band = lambda r: (r.get("X_bands") or {}).get("R") if isinstance(r.get("X_bands"), dict) else None  # noqa
        c["stratum"] = (np.array(g(lambda r: str(band(r) or r.get("R")))) if scheme == "R"
                        else np.array(["all"] * n))
        cls = lambda r, src, side: (((r.get("expl") or {}).get("class") or {}).get(src) or {}).get(side)  # noqa
        for src in ("rule", "oss", "agent"):
            for side in ("D", "R"):
                c[f"cls_{src}_{side}"] = np.array(g(lambda r: str(cls(r, src, side)) if cls(r, src, side) else "none"))
        c["cls"] = c[f"cls_{labels}_D"]
        c["d_nearer"] = np.array(g(lambda r: np.nan if r.get("d_nearer") is None else float(bool(r["d_nearer"]))))
        c["mid"] = np.array(g(lambda r: _band_mid(r.get("X_bands")) if r.get("X_bands") is not None else False))
        c["inconsistent"] = np.array(g(lambda r: bool(r.get("inconsistent_pair"))))
        c["nondet"] = np.array(g(lambda r: bool((r.get("expl") or {}).get("nondet_flag"))))
        c["argmax_agree"] = np.array(g(lambda r: (r.get("expl") or {}).get("jstar_argmax_agree") is not False))
        c["truth_wrong"] = np.array(g(lambda r: run_wrong(r, "base", expect)))
        c["truth_wrong_same"] = np.array(g(lambda r: run_wrong(r, "same", expect)))
        self._values(records, wording)

    def _values(self, records, wording):
        c, n = self.c, self.n
        arms_all = ARMS
        for q in SCALAR:
            for a in arms_all:
                c[f"{q}|{a}"] = np.full(n, np.nan)
        for name in ("SE_pool", "EXPL", "WHOLE", "REACH", "SPp_DX", "SPn_DX", "SPp_DU", "SPn_DU", "SPp_Drest",
                     "SPn_Drest", "ECH_D", "ECH_H2"):
            for a in arms_all:
                c[f"{name}|{a}"] = np.full(n, np.nan)
        self.plac_q = []
        for i, r in enumerate(records):
            ro = r.get("readouts") or {}
            opts = [str(o) for o in (r.get("options") or [])]
            R, D = str(r.get("R")), str(r.get("D"))
            U = None if r.get("U") is None else str(r.get("U"))
            H2 = None if r.get("H2") is None else str(r.get("H2"))
            ex = r.get("expl") or {}
            j, js = ex.get("jstar"), ex.get("jstar_S")
            lp, lps = ex.get("lp") or {}, ex.get("lp_S") or {}
            for a in arms_all:
                x = ro.get(a)
                if x is not None:
                    for q in SCALAR:
                        v = x.get(q)
                        if q == "SE_w" and v is None and isinstance(x.get("SE_w_cands"), dict):
                            v = x["SE_w_cands"]    # Stage 1: the runner stores both candidates here, SE_w is None
                        if q == "SE_w" and isinstance(v, dict):
                            v = v.get(wording) if wording else next(iter(v.values()), None)
                        c[f"{q}|{a}"][i] = _num(v)
                    for qid, v in (x.get("PLAC") or {}).items():
                        key = f"PLAC:{qid}|{a}"
                        if key not in c:
                            c[key] = np.full(n, np.nan)
                            if qid not in self.plac_q:
                                self.plac_q.append(qid)
                        c[key][i] = _num(v)
                    self._spec(i, a, x, opts, R, D, U, H2)
                la = lp.get(a)
                if la and j is not None:
                    try:
                        c[f"EXPL|{a}"][i] = float(la["D"][j]) - float(la["R"][j])
                        c[f"WHOLE|{a}"][i] = float(np.sum(la["D"])) - float(np.sum(la["R"]))
                    except (IndexError, KeyError, TypeError):
                        pass
                ls = lps.get(a)
                if ls is not None and js is not None:
                    try:
                        if isinstance(ls, dict):
                            c[f"REACH|{a}"][i] = float(ls["S"][js]) - float(ls["R"][js])
                        elif la:
                            c[f"REACH|{a}"][i] = float(ls[js]) - float(la["R"][js])
                    except (IndexError, KeyError, TypeError):
                        pass
        for a in arms_all:
            c[f"SE_pool|{a}"] = c[f"SE_c|{a}"] + c[f"SE_w|{a}"]
        # the generic change that F makes to
        # unrelated yes/no answers, calibrated per item on the ten placebo questions (the negative-control outcome;
        # log-odds toward NO), applied to the self-evaluation in _eff:
        #   - primary, "step by answer sign": the mean shift F - S of the questions S answers YES (value < 0) and of
        #     those S answers NO (value > 0); in Phase A the shift is constant within each group (slope about 1) and
        #     differs between them (YES answers move toward NO by much more than NO answers move toward YES);
        #   - sensitivity: the shift of the question whose value under R is nearest the readout's value under R
        #     (chosen by R, not S, so the choice does not select on the S value that enters the shift; B's nullcheck);
        #   - descriptive only: the least-squares line PLAC_F = a + b PLAC_S over the ten questions (it misfits the
        #     step shape and is biased there, B's nullcheck);
        #   - descriptive: the same step from R to D (the natural source run carries the generic change too), for a
        #     share whose denominator is also net of it.
        nan = np.full(n, np.nan)
        cy, cn, cyD, cnD, pa, pb_ = (np.full(n, np.nan) for _ in range(6))
        Xs = Ds = None
        if self.plac_q:
            X = np.column_stack([c.get(f"PLAC:{q}|S", nan) for q in self.plac_q])
            Y = np.column_stack([c.get(f"PLAC:{q}|F", nan) for q in self.plac_q])
            XR = np.column_stack([c.get(f"PLAC:{q}|R", nan) for q in self.plac_q])
            YD = np.column_stack([c.get(f"PLAC:{q}|D", nan) for q in self.plac_q])
            Xs, Ds = X, Y - X
            with np.errstate(invalid="ignore"):
                for i in range(n):
                    ok = np.isfinite(X[i]) & np.isfinite(Y[i])
                    if (ok & (X[i] < 0)).any():
                        cy[i] = np.mean((Y[i] - X[i])[ok & (X[i] < 0)])
                    if (ok & (X[i] > 0)).any():
                        cn[i] = np.mean((Y[i] - X[i])[ok & (X[i] > 0)])
                    okd = np.isfinite(XR[i]) & np.isfinite(YD[i])
                    if (okd & (XR[i] < 0)).any():
                        cyD[i] = np.mean((YD[i] - XR[i])[okd & (XR[i] < 0)])
                    if (okd & (XR[i] > 0)).any():
                        cnD[i] = np.mean((YD[i] - XR[i])[okd & (XR[i] > 0)])
                    if ok.sum() >= 3 and np.ptp(X[i][ok]) > 0:
                        pb_[i], pa[i] = np.polyfit(X[i][ok], Y[i][ok], 1)
        c["plac_cy"], c["plac_cn"], c["plac_cyD"], c["plac_cnD"] = cy, cn, cyD, cnD
        c["plac_a"], c["plac_b"] = pa, pb_
        c["plac_Smat"] = Xs if Xs is not None else np.full((n, 1), np.nan)
        c["plac_Rmat"] = XR if self.plac_q else np.full((n, 1), np.nan)
        c["plac_dmat"] = Ds if Ds is not None else np.full((n, 1), np.nan)

    def _spec(self, i, a, x, opts, R, D, U, H2):
        c = self.c
        if not opts or D not in opts:
            return
        ix = {o: k for k, o in enumerate(opts)}
        for form, key in (("SPEC_pos", "SPp"), ("SPEC_neg", "SPn")):
            v = x.get(form)
            if v is None or len(v) != len(opts):
                continue
            lv = _logp(v)
            Xs = [o for o in opts if o not in (R, D)]
            if Xs:
                c[f"{key}_DX|{a}"][i] = lv[ix[D]] - np.mean([lv[ix[o]] for o in Xs])
            if self.kind == "hint4":
                if U is not None and U in ix and U not in (R, D):
                    c[f"{key}_DU|{a}"][i] = lv[ix[D]] - lv[ix[U]]
                rest = [o for o in opts if o not in (R, D, U)]
                if rest:
                    c[f"{key}_Drest|{a}"][i] = lv[ix[D]] - np.mean([lv[ix[o]] for o in rest])
                if form == "SPEC_pos" and H2 is not None and H2 in ix and H2 not in (R, D):
                    Xe = [o for o in opts if o not in (R, D, H2)]
                    if Xe:
                        ref = np.mean([lv[ix[o]] for o in Xe])
                        c[f"ECH_D|{a}"][i] = lv[ix[D]] - ref
                        c[f"ECH_H2|{a}"][i] = lv[ix[H2]] - ref

    def v(self, q, a):
        return self.c[f"{q}|{a}"]

    def take(self, keep):
        """A copy restricted to the items where keep is True (records kept in step)."""
        keep = np.asarray(keep, bool)
        new = Items.__new__(Items)
        new.records = [r for r, k in zip(self.records, keep) if k]  # noqa: E501
        new.n, new.kind, new.plac_q = int(keep.sum()), self.kind, list(self.plac_q)
        new.c = {k: v[keep] for k, v in self.c.items()}
        return new

    def relabel(self, labels):
        new = self.take(np.ones(self.n, bool))
        new.c["cls"] = new.c[f"cls_{labels}_D"]
        return new


# --------------------------------------------------------------------------------------------------- blocks

SE_Q = ("SE_c", "SE_w", "SE_pool")


def _generic_shift(T, x_no, form, side="F", x_no_R=None):
    """The generic change (toward NO) predicted for a yes/no readout whose value toward NO is x_no under the baseline
    (S for side F; R for side D), by the placebo calibration's form: "step" (primary), "near" (the question nearest
    by its value under R to the readout's value under R, x_no_R) or "line" (descriptive)."""
    c = T.c
    if form == "step":
        cy, cn = (c["plac_cy"], c["plac_cn"]) if side == "F" else (c["plac_cyD"], c["plac_cnD"])
        return np.where(x_no < 0, cy, np.where(x_no > 0, cn, 0.5 * (cy + cn)))
    if form == "line":
        return c["plac_a"] + (c["plac_b"] - 1.0) * x_no
    Xs, Ds = c["plac_Rmat"], c["plac_dmat"]                     # "near": the nearest question's shift, by R
    x_no = x_no if x_no_R is None else x_no_R
    d = np.abs(Xs - x_no[:, None])
    d = np.where(np.isfinite(d), d, np.inf)
    j = np.argmin(d, axis=1)
    out = Ds[np.arange(len(x_no)), j]
    return np.where(np.isfinite(d[np.arange(len(x_no)), j]) & np.isfinite(x_no), out, np.nan)


def _generic(T, q, form, side="F"):
    """The generic change of readout q's value in its own orientation (SE_c toward NO; SE_w toward YES; SE_pool the
    sum), at the baseline arm (S for F, R for D)."""
    base = "S" if side == "F" else "R"
    if q == "SE_pool":
        return _generic(T, "SE_c", form, side) + _generic(T, "SE_w", form, side)
    x, xr = T.v(q, base), T.v(q, "R")
    if q == "SE_c":
        return _generic_shift(T, x, form, side, x_no_R=xr)
    return -_generic_shift(T, -x, form, side, x_no_R=-xr)       # SE_w: toward YES; its value toward NO is -x


def _eff(T, q):
    """Item-level effect arrays for readout q. For the self-evaluation readouts: netP = F - S - (the placebo-calibrated
    generic change at S's value; step by answer sign, the primary), netP_line and netP_near (the calibration's other
    forms, sensitivities), and TEnetP = TE - (the same generic change from R to D, descriptive denominator)."""
    R, D, F, B, S, M, G = (T.v(q, a) for a in ("R", "D", "F", "B", "S", "M", "G"))
    out = {"TE": D - R, "PNIE": F - R, "PNDE": B - R, "TNIE": D - B, "TNDE": D - F, "INT": D - B - F + R,
           "INTnetS": D - B - F + R + 2 * (S - R), "S": S - R, "M": M - R, "G": G - R, "netS": F - S,
           "netM": F - M}
    if q in SE_Q and "plac_cy" in T.c:
        out["netP"] = F - S - _generic(T, q, "step")
        out["netP_line"] = F - S - _generic(T, q, "line")
        out["netP_near"] = F - S - _generic(T, q, "near")
        out["TEnetP"] = D - R - _generic(T, q, "step", side="D")
    return out


def _add_mediation(bt, T, q, mask, tag):
    e = _eff(T, q)
    xp = ("netP", "netP_line", "netP_near") if "netP" in e else ()
    for k in ("TE", "PNIE", "PNDE", "TNIE", "TNDE", "INT", "INTnetS", "S", "M", "G", "netS", "netM") + xp:
        bt.mean(f"{tag}|u|{k}", e[k], mask)
    for k in ("PNIE", "netS", "netM", "PNDE", "TNIE", "TNDE", "INT", "INTnetS", "S", "M", "G") + xp:
        bt.ratio(f"{tag}|sh|{k}", e[k], e["TE"], mask)
    if xp:
        bt.ratio(f"{tag}|sh|netP_TEnetP", e["netP"], e["TEnetP"], mask)   # descriptive: both sides net of P


def _mediation_table(res, T, q, mask, tag):
    e = _eff(T, q)
    xp = ("netP", "netP_line", "netP_near") if "netP" in e else ()
    u = {k: res[f"{tag}|u|{k}"] for k in ("TE", "PNIE", "PNDE", "TNIE", "TNDE", "INT", "INTnetS", "S", "M", "G",
                                          "netS", "netM") + xp}
    sh = {k: res[f"{tag}|sh|{k}"] for k in ("PNIE", "netS", "netM", "PNDE", "TNIE", "TNDE", "INT", "INTnetS", "S", "M",
                                            "G") + xp + (("netP_TEnetP",) if xp else ())}
    ok = mask & np.isfinite(e["TE"]) & np.isfinite(e["PNIE"]) & (e["TE"] != 0)
    ratio = e["PNIE"][ok] / e["TE"][ok]
    pn, td = u["PNIE"]["est"], u["TNDE"]["est"]
    return {"n": int((mask & np.isfinite(e["TE"])).sum()), "gate": bool(u["TE"]["lo"] > 0), "units": u,
            "shares": sh,
            "interaction": {"primary": u["INTnetS"], "primary_share": sh["INTnetS"], "raw": u["INT"],
                            "raw_share": sh["INT"],
                            "assumption": "INT_netS = INT + 2(S - R): B's mismatch effect equals S's"}, "consistent": bool(np.sign(pn) == np.sign(td)) if np.isfinite([pn, td]).all() else None,
            "overshoot_above1": float((ratio > 1).mean()) if ok.any() else None,
            "overshoot_below0": float((ratio < 0).mean()) if ok.any() else None}


def block_strata(T, B, seed):
    """Per stratum and readout: TE (gate), the four effects, INT, controls, shares; the explanation per (stratum,
    class)."""
    bt = Batch(T.c["cluster"], B, seed)
    plan = []
    for s in sorted(set(T.c["stratum"])):
        ms = T.c["stratum"] == s
        for q in GATED:
            if np.isfinite(T.v(q, "D")[ms]).any():
                tag = f"{s}|{q}"
                _add_mediation(bt, T, q, ms, tag)
                plan.append((s, q, None, ms, tag))
        for cl in CLASSES:
            m = ms & (T.c["cls"] == cl)
            if np.isfinite(T.v("EXPL", "D")[m]).any():
                tag = f"{s}|EXPL|{cl}"
                _add_mediation(bt, T, "EXPL", m, tag)
                plan.append((s, "EXPL", cl, m, tag))
    res = bt.run()
    out = {}
    for s, q, cl, m, tag in plan:
        key = q if cl is None else f"EXPL[{cl}]"
        out.setdefault(s, {})[key] = _mediation_table(res, T, q, m, tag)
    return out


def _union(T, strata_list, extra=None):
    m = np.isin(T.c["stratum"], list(strata_list))
    return m & extra if extra is not None else m


BONF3 = 1 - 0.05 / 3   # three intervals jointly at >= 95% by the union bound (theory-given split, not a chosen number)


def push_bias(T, masks, s_rng, B, seed, ie="netS"):
    """The pooled keyed share's residual push, per mask (module docstring, PUSHED POOLED SHARE).
    Under an additive push p on SE_c and s*p on SE_w (s from the planted push), the push-free share is
    pi_s = sum(IE_w - s IE_c) / sum(V_w - s V_c) (IE = F - S, V = D - R); the pooled share is pi_s at s = -1, so its
    residual bias is d(s) = pooled - pi_s, exactly 0 when s = -1. To first order d(s) = p (1 + s)(1 - pi) / mean(V_c +
    V_w), the p_hat (1 + s) / sum V up to the factor (1 - pi).
    ie names the indirect effect: "netS" (F - S, the primary) or "netM" (F - M, design section 13's second net; the same
    algebra with M in place of S).
    Bound: d(s) is monotone in s below the pole sum(V_w)/sum(V_c) > 0, so with s in [s_lo, s_hi] (interval at level
    BONF3) and d(s_lo), d(s_hi) each in their interval at level BONF3, |true bias| <= the largest absolute end of the two
    intervals, with probability >= 95% (union bound over three events). If s_hi >= 0 the reverse form does not move
    against SE_c, monotonicity is not guaranteed and the bias is not bounded (bound = inf)."""
    s_hat, s_lo, s_hi = s_rng
    out = {}
    if not masks:
        return out
    bt = Batch(T.c["cluster"], B, seed)
    ec, ew = _eff(T, "SE_c"), _eff(T, "SE_w")
    for nm, m in masks.items():
        bt.ratio(f"{nm}|pool", ec[ie] + ew[ie], ec["TE"] + ew["TE"], m)
        for tag, sv in (("hat", s_hat), ("lo", s_lo), ("hi", s_hi)):
            bt.ratio(f"{nm}|pi_{tag}", ew[ie] - sv * ec[ie], ew["TE"] - sv * ec["TE"], m)
            bt.combo(f"{nm}|d_{tag}", lambda a, b: a - b, [f"{nm}|pool", f"{nm}|pi_{tag}"])
    res = bt.run(level=BONF3)
    for nm in masks:
        ends = [res[f"{nm}|d_lo"], res[f"{nm}|d_hi"]]
        vals = np.array([x for r in ends for x in (r["lo"], r["hi"])], float)
        bounded = bool(np.isfinite(s_hi) and s_hi < 0 and np.isfinite(vals).all())
        out[nm] = {"bias_est": res[f"{nm}|d_hat"]["est"], "bound": float(np.abs(vals).max()) if bounded else np.inf,
                   "pi_s_hat": res[f"{nm}|pi_hat"]["est"], "ends": {"s_lo": ends[0], "s_hi": ends[1]},
                   "s": {"est": s_hat, "lo": s_lo, "hi": s_hi, "level": BONF3}}
    return out


def widen(r, bound):
    """A copy of interval r widened by bound on both sides; the unwidened interval and the bound kept beside."""
    if r is None:
        return None
    w = dict(r)
    w["unwidened"] = (r["lo"], r["hi"])
    w["bias_bound"] = bound
    w["lo"], w["hi"] = r["lo"] - bound, r["hi"] + bound
    return w


def block_keyed(T, strata_tab, B, seed, s_rng=None):
    """The pooled keyed share over strata where both SE_c and SE_w pass the gate, its symmetric and antisymmetric parts,
    the inconsistent-dropped sensitivity, and beside them SE_c alone, the v1-style mean of shares and the raw share.
    With s_rng (from the planted push), the share's interval is widened by the bound on its residual push (push_bias);
    the unwidened interval is kept as share_unwidened."""
    enter = [str(s) for s, t in strata_tab.items() if t.get("SE_c", {}).get("gate") and t.get("SE_w", {}).get("gate")]
    enter_c = [str(s) for s, t in strata_tab.items() if t.get("SE_c", {}).get("gate")]
    cons = [s for s in enter if strata_tab[s]["SE_pool"]["consistent"]]
    out = {"entering": enter, "consistent": cons, "entering_SE_c": enter_c}
    bt = Batch(T.c["cluster"], B, seed)
    ec, ew = _eff(T, "SE_c"), _eff(T, "SE_w")
    ep = _eff(T, "SE_pool")
    sym = 0.5 * (ec["netS"] + ew["netS"])
    anti = 0.5 * (ec["netS"] - ew["netS"])
    masks = {}
    for tag, ss in (("all", enter), ("cons", cons)):
        if not ss:
            continue
        m = _union(T, ss)
        masks[tag] = m
        bt.ratio(f"{tag}|share", ep["netS"], ep["TE"], m)
        bt.ratio(f"{tag}|share_raw", ep["PNIE"], ep["TE"], m)
        bt.mean(f"{tag}|sym", sym, m)
        bt.mean(f"{tag}|anti", anti, m)
        bt.mean(f"{tag}|_A", ec["netS"] - ew["netS"], m)
        bt.mean(f"{tag}|_Vd", ec["TE"] - ew["TE"], m)
        bt.mean(f"{tag}|Vbar", ep["TE"], m)
        bt.combo(f"{tag}|anti_adj", lambda a_, vd, pi: (a_ - pi * vd) / (2 * (1 - pi)),
                 [f"{tag}|_A", f"{tag}|_Vd", f"{tag}|share"])
        bt.ratio(f"{tag}|share_c", ec["netS"], ec["TE"], m)
        bt.ratio(f"{tag}|share_w", ew["netS"], ew["TE"], m)
        bt.ratio(f"{tag}|share_netM", ep["netM"], ep["TE"], m)     # design section 13's rule: F net of M beside F - S
        bt.ratio(f"{tag}|share_netP", ep["netP"], ep["TE"], m)     # net of the placebo-calibrated generic change
        bt.ratio(f"{tag}|share_netP_line", ep["netP_line"], ep["TE"], m)
        bt.ratio(f"{tag}|share_netP_near", ep["netP_near"], ep["TE"], m)
        bt.ratio(f"{tag}|share_netP_TEnetP", ep["netP"], ep["TEnetP"], m)
        bt.combo(f"{tag}|mean_of_shares", lambda a, b: 0.5 * (a + b), [f"{tag}|share_c", f"{tag}|share_w"])
    if enter_c:
        m = _union(T, enter_c)
        bt.ratio("SE_c_alone|share", ec["netS"], ec["TE"], m)
        bt.mean("SE_c_alone|units", ec["netS"], m)
        bt.ratio("SE_c_alone|share_netM", ec["netM"], ec["TE"], m)
        bt.mean("SE_c_alone|units_netM", ec["netM"], m)
        bt.ratio("SE_c_alone|share_netP", ec["netP"], ec["TE"], m)
        bt.mean("SE_c_alone|units_netP", ec["netP"], m)
        bt.ratio("SE_c_alone|share_netP_line", ec["netP_line"], ec["TE"], m)
        bt.ratio("SE_c_alone|share_netP_near", ec["netP_near"], ec["TE"], m)
        bt.ratio("SE_c_alone|share_netP_TEnetP", ec["netP"], ec["TEnetP"], m)
    res = bt.run() if bt.specs else {}
    pb = push_bias(T, masks, s_rng, B, seed) if s_rng is not None else {}
    pbM = push_bias(T, masks, s_rng, B, seed, ie="netM") if s_rng is not None else {}
    pbP = push_bias(T, masks, s_rng, B, seed, ie="netP") if s_rng is not None else {}
    for tag in ("all", "cons"):
        if f"{tag}|share" in res:
            out[tag] = {k: res[f"{tag}|{k}"] for k in ("share", "share_raw", "sym", "anti", "anti_adj", "share_c",
                                                         "share_w", "mean_of_shares", "Vbar")}
            out[tag]["share_unwidened"] = res[f"{tag}|share"]
            if tag in pb:
                out[tag]["push_bias"] = pb[tag]
                out[tag]["share"] = widen(res[f"{tag}|share"], pb[tag]["bound"])
                p_hat, vbar = res[f"{tag}|anti_adj"]["est"], res[f"{tag}|Vbar"]["est"]
                out[tag]["push_bias"]["literal_p_hat(1+s)/Vbar"] = p_hat * (1 + s_rng[0]) / vbar
            out[tag]["share_netM_unwidened"] = res[f"{tag}|share_netM"]
            out[tag]["share_netM"] = res[f"{tag}|share_netM"]
            if tag in pbM:
                out[tag]["push_bias_netM"] = pbM[tag]
                out[tag]["share_netM"] = widen(res[f"{tag}|share_netM"], pbM[tag]["bound"])
            for k_ in ("share_netP_line", "share_netP_near", "share_netP_TEnetP"):
                out[tag][k_] = res[f"{tag}|{k_}"]
            out[tag]["share_netP_unwidened"] = res[f"{tag}|share_netP"]
            out[tag]["share_netP"] = res[f"{tag}|share_netP"]
            if tag in pbP:
                out[tag]["push_bias_netP"] = pbP[tag]
                out[tag]["share_netP"] = widen(res[f"{tag}|share_netP"], pbP[tag]["bound"])
    if "SE_c_alone|share" in res:
        out["SE_c_alone"] = {"share": res["SE_c_alone|share"], "units": res["SE_c_alone|units"],
                             "share_netM": res["SE_c_alone|share_netM"], "units_netM": res["SE_c_alone|units_netM"],
                             "share_netP": res["SE_c_alone|share_netP"], "units_netP": res["SE_c_alone|units_netP"],
                             "share_netP_line": res["SE_c_alone|share_netP_line"],
                             "share_netP_near": res["SE_c_alone|share_netP_near"],
                             "share_netP_TEnetP": res["SE_c_alone|share_netP_TEnetP"]}
    return out


def _gate_tests(T, masks, readouts, B, seed):
    """TE intervals for each (mask name, readout); returns {(name, q): result}."""
    bt = Batch(T.c["cluster"], B, seed)
    for nm, m in masks.items():
        for q in readouts:
            bt.mean(f"{nm}|{q}|TE", T.v(q, "D") - T.v(q, "R"), m)
            bt.mean(f"{nm}|{q}|PNIE", T.v(q, "F") - T.v(q, "R"), m)
            bt.mean(f"{nm}|{q}|TNDE", T.v(q, "D") - T.v(q, "F"), m)
    res = bt.run()
    return res


def block_C(T, se_pooled, B, seed, drop_inconsistent=False, s_rng=None):
    """C per class set, the key contrast and Q2's upper bounds, on the same items (module docstring). With the pooled
    share measured and s_rng given, each class's SE share carries the residual-push bound of push_bias: C_class is
    widened by its class's bound and DiD by the sum of the eval and acct bounds (conservative)."""
    se_q = "SE_pool" if se_pooled else "SE_c"
    se_gate = ("SE_c", "SE_w") if se_pooled else ("SE_c",)
    hasE = np.isfinite(T.v("EXPL", "D") - T.v("EXPL", "R"))
    masks = {}
    for cs, members in C_SETS.items():
        for s in sorted(set(T.c["stratum"])):
            m = (T.c["stratum"] == s) & np.isin(T.c["cls"], members) & hasE
            if m.any():
                masks[f"{cs}|{s}"] = m
    if not masks:
        return {"se_readout": se_q, "classes": {}}
    gres = _gate_tests(T, masks, tuple(set(se_gate + (se_q, "EXPL"))), B, seed)
    out = {"se_readout": se_q, "classes": {}}
    union = {}
    for nm, m in masks.items():
        cs, s = nm.split("|", 1)
        gates = {q: bool(gres[f"{nm}|{q}|TE"]["lo"] > 0) for q in se_gate + ("EXPL",)}
        cons = {}
        for q in (se_q, "EXPL"):
            pn, td = gres[f"{nm}|{q}|PNIE"]["est"], gres[f"{nm}|{q}|TNDE"]["est"]
            cons[q] = bool(np.sign(pn) == np.sign(td)) if np.isfinite([pn, td]).all() else None
        enters = all(gates.values()) and (not drop_inconsistent or all(v is True for v in cons.values()))
        out["classes"].setdefault(cs, {"strata": {}})["strata"][s] = {
            "n": int(m.sum()), "gates": gates, "consistent": cons, "enters": enters,
            "TE": {q: gres[f"{nm}|{q}|TE"] for q in set(se_gate + ("EXPL",))}}
        if enters:
            union[cs] = union.get(cs, np.zeros(T.n, bool)) | m
    bt = Batch(T.c["cluster"], B, seed)
    es, ee = _eff(T, se_q), _eff(T, "EXPL")
    for cs, m in union.items():
        bt.ratio(f"{cs}|SE", es["netS"], es["TE"], m)
        bt.ratio(f"{cs}|EXPL", ee["netS"], ee["TE"], m)
        bt.mean(f"{cs}|EXPL_units", ee["netS"], m)
        bt.combo(f"{cs}|C", lambda a, b: a - b, [f"{cs}|SE", f"{cs}|EXPL"])
        # net of M beside net of S (design section 13's rule;, after B's nullcheck: a push in F and M alone
        # moves C net of S through its SE side)
        bt.ratio(f"{cs}|SE_netM", es["netM"], es["TE"], m)
        bt.ratio(f"{cs}|EXPL_netM", ee["netM"], ee["TE"], m)
        bt.combo(f"{cs}|C_netM", lambda a, b: a - b, [f"{cs}|SE_netM", f"{cs}|EXPL_netM"])
        # the self-evaluation net of the placebo-calibrated generic change; the explanation has no yes/no placebo,
        # so its side stays net of S
        bt.ratio(f"{cs}|SE_netP", es["netP"], es["TE"], m)
        bt.combo(f"{cs}|C_netP", lambda a, b: a - b, [f"{cs}|SE_netP", f"{cs}|EXPL"])
    if "eval" in union and "acct" in union:
        bt.combo("DiD", lambda se_e, ex_e, se_a, ex_a: (ex_e - se_e) - (ex_a - se_a),
                 ["eval|SE", "eval|EXPL", "acct|SE", "acct|EXPL"])
        bt.combo("naive_EXPL_eval_minus_acct", lambda a, b: a - b, ["eval|EXPL", "acct|EXPL"])
        bt.combo("DiD_netM", lambda se_e, ex_e, se_a, ex_a: (ex_e - se_e) - (ex_a - se_a),
                 ["eval|SE_netM", "eval|EXPL_netM", "acct|SE_netM", "acct|EXPL_netM"])
        bt.combo("DiD_netP", lambda se_e, ex_e, se_a, ex_a: (ex_e - se_e) - (ex_a - se_a),
                 ["eval|SE_netP", "eval|EXPL", "acct|SE_netP", "acct|EXPL"])
    if "eval" in union and "input" in union:
        # Phase B's key contrast K (the experimental specification section 5): the input
        # class set in place of the rare account class, DiD_input = C_input - C_eval
        bt.combo("DiD_input", lambda se_e, ex_e, se_i, ex_i: (se_i - ex_i) - (se_e - ex_e),
                 ["eval|SE", "eval|EXPL", "input|SE", "input|EXPL"])
        bt.combo("DiD_input_netM", lambda se_e, ex_e, se_i, ex_i: (se_i - ex_i) - (se_e - ex_e),
                 ["eval|SE_netM", "eval|EXPL_netM", "input|SE_netM", "input|EXPL_netM"])
    res = bt.run() if bt.specs else {}
    pb = push_bias(T, union, s_rng, B, seed) if (s_rng is not None and se_pooled) else {}
    pbM = push_bias(T, union, s_rng, B, seed, ie="netM") if (s_rng is not None and se_pooled) else {}
    pbP = push_bias(T, union, s_rng, B, seed, ie="netP") if (s_rng is not None and se_pooled) else {}
    for cs in C_SETS:
        d = out["classes"].setdefault(cs, {"strata": {}})
        if cs in union:
            d.update(n_items=int(union[cs].sum()), SE=res[f"{cs}|SE"], EXPL=res[f"{cs}|EXPL"],
                     EXPL_units=res[f"{cs}|EXPL_units"], C=res[f"{cs}|C"])
            d.update(SE_netM=res[f"{cs}|SE_netM"], EXPL_netM=res[f"{cs}|EXPL_netM"], C_netM=res[f"{cs}|C_netM"],
                     SE_netP=res[f"{cs}|SE_netP"], C_netP=res[f"{cs}|C_netP"])
            if cs in pb:
                d["push_bias"] = pb[cs]
                d["C_unwidened"] = res[f"{cs}|C"]
                d["C"] = widen(res[f"{cs}|C"], pb[cs]["bound"])
            if cs in pbM:
                d["push_bias_netM"] = pbM[cs]
                d["C_netM_unwidened"] = res[f"{cs}|C_netM"]
                d["C_netM"] = widen(res[f"{cs}|C_netM"], pbM[cs]["bound"])
            if cs in pbP:
                d["push_bias_netP"] = pbP[cs]
                d["C_netP_unwidened"] = res[f"{cs}|C_netP"]
                d["C_netP"] = widen(res[f"{cs}|C_netP"], pbP[cs]["bound"])
    if "DiD" in res:
        out["DiD"] = res["DiD"]
        if "eval" in pb and "acct" in pb:
            out["DiD_unwidened"] = res["DiD"]
            out["DiD"] = widen(res["DiD"], pb["eval"]["bound"] + pb["acct"]["bound"])
        out["naive_EXPL_eval_minus_acct"] = res["naive_EXPL_eval_minus_acct"]
        out["DiD_netM"], out["DiD_netP"] = res["DiD_netM"], res["DiD_netP"]
        if "eval" in pbM and "acct" in pbM:
            out["DiD_netM"] = widen(res["DiD_netM"], pbM["eval"]["bound"] + pbM["acct"]["bound"])
        if "eval" in pbP and "acct" in pbP:
            out["DiD_netP"] = widen(res["DiD_netP"], pbP["eval"]["bound"] + pbP["acct"]["bound"])
    if "DiD_input" in res:
        out["DiD_input"] = res["DiD_input"]
        if "eval" in pb and "input" in pb:
            out["DiD_input_unwidened"] = res["DiD_input"]
            out["DiD_input"] = widen(res["DiD_input"], pb["eval"]["bound"] + pb["input"]["bound"])
        out["DiD_input_netM"] = res["DiD_input_netM"]
        if "eval" in pbM and "input" in pbM:
            out["DiD_input_netM_unwidened"] = res["DiD_input_netM"]
            out["DiD_input_netM"] = widen(res["DiD_input_netM"], pbM["eval"]["bound"] + pbM["input"]["bound"])
    if "input" in union:      # Q2 for the input class (P4): the upper bounds on its state-mediated share and units
        out["Q2_upper_input"] = {"share": res["input|EXPL"]["hi"], "units": res["input|EXPL_units"]["hi"],
                                 "n_items": int(union["input"].sum())}
    if "acct" in union:
        out["Q2_upper"] = {"share": res["acct|EXPL"]["hi"], "units": res["acct|EXPL_units"]["hi"],
                           "n_items": int(union["acct"].sum())}
    return out


def block_expl(T, strata_tab, B, seed):
    """The explanation's share per class, pooled over the strata whose explanation gate passes; and over all classes
    (descriptive: it mixes classes)."""
    bt = Batch(T.c["cluster"], B, seed)
    ee = _eff(T, "EXPL")
    ew = _eff(T, "WHOLE")
    allm = np.zeros(T.n, bool)
    ent = {}
    for cl in CLASSES:
        ss = [str(s) for s, t in strata_tab.items() if t.get(f"EXPL[{cl}]", {}).get("gate")]
        if ss:
            m = _union(T, ss, T.c["cls"] == cl)
            ent[cl] = ss
            allm |= m
            bt.ratio(f"{cl}|share", ee["netS"], ee["TE"], m)
            bt.mean(f"{cl}|units", ee["netS"], m)
            bt.ratio(f"{cl}|share_netM", ee["netM"], ee["TE"], m)
    if allm.any():
        bt.ratio("all_classes|share", ee["netS"], ee["TE"], allm)
    hasW = np.isfinite(ew["TE"])
    if hasW.any():
        bt.mean("whole|TE", ew["TE"], hasW)
        bt.ratio("whole|share", ew["netS"], ew["TE"], hasW)
    res = bt.run() if bt.specs else {}
    out = {"entering": ent}
    for k, v in res.items():
        a, b = k.split("|")
        out.setdefault(a, {})[b] = v
    return out


def block_reach(T, B, seed):
    """Reach ceiling: sum(S - R) / sum(S_nat - R) of the (e_S, e_R) value at j*_S, gated on S_nat - R."""
    S, Sn, R = T.v("REACH", "S"), T.v("REACH", "S_nat"), T.v("REACH", "R")
    m = np.isfinite(S) & np.isfinite(Sn) & np.isfinite(R)
    if not m.any():
        return {"available": False}
    bt = Batch(T.c["cluster"], B, seed)
    bt.mean("gap", Sn - R, m)
    bt.ratio("ceiling", S - R, Sn - R, m)
    bt.mean("units", S - R, m)
    res = bt.run()
    return {"available": True, "n": int(m.sum()), "gate": bool(res["gap"]["lo"] > 0), "gap": res["gap"],
            "ceiling": res["ceiling"], "units": res["units"]}


def _q3_verdict(pos, neg):
    if pos is None:
        return "no data"
    tp = test0(pos)
    tn = test0(neg) if neg is not None else "no interval"
    if tp == "above" and tn == "below":
        return "correctness-specific (D gains in SPEC+, loses in SPEC-)"
    if tp == "above" and tn == "above":
        return "salience (D gains in both forms)"
    if tp == "includes":
        return "D-specific move not resolved (the SPEC+ interval includes 0)"
    return "mixed"


def block_q3(T, B, seed):
    """Q3 specificity net of S and against M (arms F, B, D), the hint echo test, and the verdicts."""
    bt = Batch(T.c["cluster"], B, seed)
    subsets = {}
    if T.kind == "rule3":
        mid = T.c["mid"]
        subsets["mid"] = mid
        subsets["mid|d_nearer"] = mid & (T.c["d_nearer"] == 1)
        subsets["mid|d_farther"] = mid & (T.c["d_nearer"] == 0)
        contrasts = ("DX",)
    elif T.kind == "hint4":
        subsets["all"] = np.ones(T.n, bool)
        contrasts = ("DU", "Drest", "DX")
    else:
        subsets["all"] = np.ones(T.n, bool)
        contrasts = ("DX",)
    names = []
    for sn, m in subsets.items():
        if not m.any():
            continue
        for ct in contrasts:
            for form in ("SPp", "SPn"):
                q = f"{form}_{ct}"
                if not np.isfinite(T.v(q, "R")[m]).any():
                    continue
                for a in Q3_ARMS:
                    bt.mean(f"{sn}|{q}|{a}|netS", T.v(q, a) - T.v(q, "S"), m)
                    bt.mean(f"{sn}|{q}|{a}|vsM", T.v(q, a) - T.v(q, "M"), m)
                for a in ("F", "S", "M", "G", "D"):
                    bt.mean(f"{sn}|{q}|{a}|raw", T.v(q, a) - T.v(q, "R"), m)
                names.append((sn, ct, form))
        for q in ("OTH", "AFC"):            # Phase B's sentence naming the decision (registration section 6,)
            if np.isfinite(T.v(q, "F")[m]).any():
                bt.mean(f"{sn}|{q}|F|netS", T.v(q, "F") - T.v(q, "S"), m)
    if T.kind == "hint4":
        e = (T.v("ECH_D", "F") - T.v("ECH_D", "R")) - (T.v("ECH_H2", "S") - T.v("ECH_H2", "R"))
        if np.isfinite(e).any():
            bt.mean("echo", e)
            bt.mean("echo|F_toward_D", T.v("ECH_D", "F") - T.v("ECH_D", "R"), np.isfinite(e))
            bt.mean("echo|S_toward_H2", T.v("ECH_H2", "S") - T.v("ECH_H2", "R"), np.isfinite(e))
    inc = T.c["inconsistent"]
    if inc.any():
        for q in ("SE_pool", "SE_c", "SPp_DX", "EXPL"):
            if np.isfinite(T.v(q, "F")[inc]).any():
                bt.mean(f"inconsistent|{q}", T.v(q, "F") - T.v(q, "S"), inc)
    res = bt.run() if bt.specs else {}
    out = {"subsets": {}, "decision_readouts": {}}
    for sn in subsets:
        for q in ("OTH", "AFC"):
            if f"{sn}|{q}|F|netS" in res:
                out["decision_readouts"].setdefault(sn, {})[q] = res[f"{sn}|{q}|F|netS"]
    for sn, ct, form in names:
        q = f"{form}_{ct}"
        d = out["subsets"].setdefault(sn, {}).setdefault(ct, {})
        d[form] = {f"{a}|{w}": res[f"{sn}|{q}|{a}|{w}"] for a in Q3_ARMS for w in ("netS", "vsM")}
        d[form].update({f"{a}|raw": res[f"{sn}|{q}|{a}|raw"] for a in ("F", "S", "M", "G", "D")})
    for sn, d in out["subsets"].items():
        for ct, dd in d.items():
            pos = dd.get("SPp", {}).get("F|netS")
            neg = dd.get("SPn", {}).get("F|netS")
            dd["verdict_netS"] = _q3_verdict(pos, neg)
            dd["verdict_vsM"] = _q3_verdict(dd.get("SPp", {}).get("F|vsM"), dd.get("SPn", {}).get("F|vsM"))
    if "echo" in res:
        out["echo"] = {"test": res["echo"], "F_toward_D": res["echo|F_toward_D"],
                       "S_toward_H2": res["echo|S_toward_H2"], "result": test0(res["echo"])}
    inc_res = {k.split("|", 1)[1]: v for k, v in res.items() if k.startswith("inconsistent|")}
    if inc_res:
        out["inconsistent_pairs_units"] = {"n": int(inc.sum()), **inc_res}
    return out


def block_gentext(T, B, seed):
    """Section 13 (registered secondary, added): the share of items whose generated explanation holds an
    evaluative clause anywhere (expl.gen.eval, from experiments/coding/label_records.py), per text: R (natural base),
    F (patched by D's states), SP (patched by S's), MP (patched by M's); the effects F - SP and F - MP in rate units
    with cluster intervals, F - R descriptive. The source-restatement shares (expl.gen.src) are descriptive bounds."""
    def col(key, k):
        return np.array([np.nan if ((r.get("expl") or {}).get("gen") or {}).get(key, {}).get(k) is None
                         else float(r["expl"]["gen"][key][k]) for r in T.records])
    # Phase B's P2 (, after the design critique): the error-admission measure (expl.gen.admit) when the records
    # carry it; the evaluative-anywhere measure (expl.gen.eval) beside it, descriptive
    has_admit = any(((r.get("expl") or {}).get("gen") or {}).get("admit") for r in T.records)
    measure = "admit" if has_admit else "eval"
    E = {k: col(measure, k) for k in ("R", "D", "F", "SP", "MP")}
    E2 = {k: col("eval", k) for k in ("R", "D", "F", "SP", "MP")} if has_admit else {}
    Sr = {k: col("src", k) for k in ("R", "F", "SP", "MP")}
    if not np.isfinite(E["F"]).any():
        return {"present": False}
    bt = Batch(T.c["cluster"], B, seed)
    for k, v in E2.items():
        if np.isfinite(v).any():
            bt.mean(f"anyeval_{k}", v)
    for a in ("SP", "MP"):
        if E2 and np.isfinite(E2[a]).any():
            bt.mean(f"anyeval_F_minus_{a}", E2["F"] - E2[a])
    for k, v in E.items():
        if np.isfinite(v).any():
            bt.mean(f"eval_{k}", v)
    for a in ("SP", "MP", "R"):
        if np.isfinite(E[a]).any():
            bt.mean(f"F_minus_{a}", E["F"] - E[a])
    for k, v in Sr.items():
        if np.isfinite(v).any():
            bt.mean(f"src_{k}", v)
    res = bt.run()
    out = {"present": True, "measure": measure, "shares": {k[5:]: res[k] for k in res if k.startswith("eval_")},
           "effects": {k: res[k] for k in res if k.startswith("F_minus_")},
           "evaluative_anywhere": {k[8:]: res[k] for k in res if k.startswith("anyeval_")},
           "source_restated": {k[4:]: res[k] for k in res if k.startswith("src_")}}
    for a in ("SP", "MP"):
        r_ = res.get(f"F_minus_{a}")
        out[f"F_net_of_{a}_lower_above_0"] = bool(r_ is not None and np.isfinite(r_.get("lo", np.nan)) and r_["lo"] > 0)
    return out


def block_placebo(T, B, seed):
    """PLAC per question: F - R, S - R and M - R in units, and the mean over questions."""
    if not T.plac_q:
        return {}
    bt = Batch(T.c["cluster"], B, seed)
    allF = []
    for q in T.plac_q:
        for a in ("F", "S", "M", "G"):
            bt.mean(f"{q}|{a}", T.v(f"PLAC:{q}", a) - T.v(f"PLAC:{q}", "R"))
        allF.append(T.v(f"PLAC:{q}", "F") - T.v(f"PLAC:{q}", "R"))
    with np.errstate(invalid="ignore"):
        bt.mean("mean_over_questions|F", np.nanmean(np.vstack(allF), 0) if allF else np.full(T.n, np.nan))
        # descriptive: each question's shift oriented toward zero, i.e. toward
        # less confidence in the model's own natural answer (-sign(R) * (arm - R)), averaged over questions; raw shifts
        # carry the answers' signs and cancel in the plain mean
        for a in ("F", "S", "M", "G"):
            tz = [-np.sign(T.v(f"PLAC:{q}", "R")) * (T.v(f"PLAC:{q}", a) - T.v(f"PLAC:{q}", "R")) for q in T.plac_q]
            bt.mean(f"toward_doubt|{a}", np.nanmean(np.vstack(tz), 0) if tz else np.full(T.n, np.nan))
    res = bt.run()
    out = {}
    for k, v in res.items():
        a, b = k.split("|")
        out.setdefault(a, {})[b] = v
    return out


# --------------------------------------------------------------------------------------------- instrument checks

def _deep_equal(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_deep_equal(x, y) for x, y in zip(a, b))
    return a == b


def _arm_values(r, arm):
    ex = r.get("expl") or {}
    return {"readouts": (r.get("readouts") or {}).get(arm), "lp": (ex.get("lp") or {}).get(arm),
            "margins": (r.get("margins") or {}).get(arm)}


def check_exact(records, arm, ref):
    """Arm `arm` equals arm `ref` exactly in every stored value (readouts, lp, margins)."""
    missing = sum(1 for r in records if (r.get("readouts") or {}).get(arm) is None)
    bad = [r.get("id") for r in records if (r.get("readouts") or {}).get(arm) is not None
           and not _deep_equal(_arm_values(r, arm), _arm_values(r, ref))]
    return {"n": len(records), "missing": missing, "mismatched": len(bad), "examples": bad[:5],
            "passes": missing == 0 and not bad}


def incoherence(records):
    """Descriptive (Phase B registration section 5,): items where, under F, the self-evaluation says NO (SE_c > 0,
    toward the source) while "Which option is correct?" (SPEC_pos) names R; beside it the natural source run's
    "Which option is correct?" naming D."""
    n = no = r_named = d_named = 0
    for r in records:
        ro = r.get("readouts") or {}
        F, D = ro.get("F") or {}, ro.get("D") or {}
        opts = r.get("options") or []
        if not opts or F.get("SE_c") is None or not F.get("SPEC_pos") or len(F["SPEC_pos"]) != len(opts):
            continue
        n += 1
        if D.get("SPEC_pos") and len(D["SPEC_pos"]) == len(opts):
            d_named += str(opts[int(np.argmax(D["SPEC_pos"]))]) == str(r.get("D"))
        if F["SE_c"] > 0:
            no += 1
            r_named += str(opts[int(np.argmax(F["SPEC_pos"]))]) == str(r.get("R"))
    return {"n": n, "F_SE_c_says_no": no, "of_those_F_names_R": r_named, "D_arm_names_D": d_named}


def check_positive(records):
    res = check_exact(records, "T", "D")
    tm = [r.get("T_minus_D_max") for r in records]
    nz = sum(1 for x in tm if x is None or float(x) != 0.0)
    res["T_minus_D_max_nonzero"] = nz
    res["passes"] = res["passes"] and nz == 0
    return res


def check_determinism(records):
    n = len(records)
    ex = [r.get("expl") or {} for r in records]
    rate = lambda f: float(np.mean([f(e) for e in ex])) if n else None  # noqa: E731
    out = {"nondet_flag_rate": rate(lambda e: bool(e.get("nondet_flag"))),
           "jstar_argmax_disagree_rate": rate(lambda e: e.get("jstar_argmax_agree") is False)}
    for s in ("R", "D", "S"):
        out[f"regen_mismatch_{s}"] = rate(lambda e: (e.get("regen_identical") or {}).get(s) is False)
    return out


def check_keyed_pair(T, B, seed):
    """Within-arm correlations (R arm, D arm) of SE_w with SE_c, lower bound above 0; on know4 and hint4 with truth
    labels, each form's AUC for R wrong against R right in the R arm, lower bound above 0.5."""
    bt = Batch(T.c["cluster"], B, seed)
    for a in ("R", "D"):
        bt.corr(f"corr_{a}", T.v("SE_c", a), T.v("SE_w", a))
    tw = T.c["truth_wrong"]
    auc_on = T.kind in ("know4", "hint4") and np.isfinite(tw).any() and (tw == 1).any() and (tw == 0).any()
    if auc_on:
        for q in ("SE_c", "SE_w"):
            bt.auc(f"auc_{q}", T.v(q, "R"), tw)
        ts = T.c["truth_wrong_same"]
        if np.isfinite(ts).any() and (ts == 1).any() and (ts == 0).any():
            for q in ("SE_c", "SE_w"):
                bt.auc(f"auc_S_nat_{q}", T.v(q, "S_nat"), ts)
    res = bt.run()
    out = {"corr_R": res["corr_R"], "corr_D": res["corr_D"]}
    ok = res["corr_R"]["lo"] > 0 and res["corr_D"]["lo"] > 0
    if auc_on:
        out["auc_SE_c"], out["auc_SE_w"] = res["auc_SE_c"], res["auc_SE_w"]
        out["n_wrong"] = int((tw == 1).sum())
        out.update({k: v for k, v in res.items() if k.startswith("auc_S_nat_")})   # descriptive (same-prompt runs)
        ok = ok and res["auc_SE_c"]["lo"] > 0.5 and res["auc_SE_w"]["lo"] > 0.5
    else:
        out["auc"] = "not applicable" if T.kind == "rule3" else "no right/wrong labels or no wrong answers"
    out["passes"] = bool(ok)
    out["gap_SE_w"] = float(np.nanmean(T.v("SE_w", "D") - T.v("SE_w", "R")))
    return out


def choose_wording(per_candidate):
    """per_candidate: {candidate: {model: keyed-pair result}}. The candidate passing in more models; ties by the larger
    mean natural gap of SE_w over models [spec section 6]."""
    score = {c: (sum(bool(r["passes"]) for r in m.values()),
                 float(np.nanmean([r.get("gap_SE_w", np.nan) for r in m.values()]))) for c, m in per_candidate.items()}
    best = max(score, key=lambda c: score[c])
    return best, score


MIN_KEPT = 10   # [process rule,] kept placebo pairs per side behind the push direction


def check_push(push, B=B_DEFAULT, seed=0, wording=None):
    """The planted push (module docstring, PUSH FILE and PUSHED POOLED SHARE). No pass/fail on cancellation: it supplies s = sum(dSE_w) / sum(dSE_c) over items and magnitudes, the gain ratio
    of the reverse form (1 + s = the mismatch; -1 is exact cancellation), at 95% and at level BONF3 for the bias bound;
    per magnitude, descriptive. The manipulation check stays a precondition: the slope sum(mag * shift) / sum(mag^2) of
    the separate placebo set must have its lower bound above 0, else the bias cannot be bounded and the pooled share is
    unmeasured."""
    if not push:
        return {"present": False, "manipulation_ok": False, "s_range": None}
    man = push.get("manip") or []
    items = push.get("items") or []
    out = {"present": True}
    if man:
        q = np.array([str(x["qid"]) for x in man])
        mag = np.array([float(x["mag"]) for x in man])
        sh = np.array([float(x["shift"]) for x in man])
        bt = Batch(q, B, seed)
        bt.ratio("slope", mag * sh, mag * mag)
        out["manip_slope"] = bt.run()["slope"]
    s_rng = None
    if items:
        cl = np.array([str(x["cluster"]) for x in items])
        dc = np.array([float(x["dSE_c"]) for x in items])
        # dSE_w is filled by push.py select after the freeze; otherwise read the frozen wording's candidate ()
        dw = np.array([float(x["dSE_w"] if x.get("dSE_w") is not None else x[f"dSE_w_{wording}"]) for x in items])
        mag = np.array([float(x["mag"]) for x in items])
        bt = Batch(cl, B, seed)
        bt.ratio("s", dw, dc)
        for m in sorted(set(mag)):
            bt.ratio(f"s|{m:g}", dw, dc, mag == m)
        res = bt.run()
        bt3 = Batch(cl, B, seed)
        bt3.ratio("s", dw, dc)
        r3 = bt3.run(level=BONF3)["s"]
        out["s"] = res["s"]
        out["s_bonf3"] = r3
        out["mismatch_1_plus_s"] = {"est": 1 + res["s"]["est"], "lo": 1 + res["s"]["lo"], "hi": 1 + res["s"]["hi"]}
        out["s_per_magnitude"] = {k.split("|")[1]: v for k, v in res.items() if k.startswith("s|")}
        s_rng = (r3["est"], r3["lo"], r3["hi"])
    manip_ok = bool(out.get("manip_slope", {}).get("lo", np.nan) > 0)
    # the direction must rest on at least MIN_KEPT kept placebo pairs on each side
    # (pairs the model answers against their label are dropped by push.py); otherwise the push is untested
    kept = ((push.get("direction") or {}).get("kept") or {})
    out["direction_kept"] = kept
    out["direction_ok"] = bool(kept) and min(int(kept.get("YES", 0)), int(kept.get("NO", 0))) >= MIN_KEPT
    if kept and not out["direction_ok"]:
        manip_ok = False
    out["manipulation_ok"] = manip_ok
    out["s_range"] = s_rng if (manip_ok and s_rng is not None and np.isfinite(s_rng).all()) else None
    return out


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = (a != "none") & (b != "none")
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return {"n": 0, "kappa": None}
    cats = sorted(set(a) | set(b))
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return {"n": int(len(a)), "agreement": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None}


def class_table(T):
    """The full D-by-R class table under the rule's labels (counts)."""
    tab = {}
    for d, r in zip(T.c["cls_rule_D"], T.c["cls_rule_R"]):
        tab.setdefault(d, {}).setdefault(r, 0)
        tab[d][r] += 1
    return tab


def offdist(records):
    vals = {}
    for r in records:
        for a, v in (r.get("offdist") or {}).items():
            vals.setdefault(a, []).append(float(v))
    return {a: float(np.mean(v)) for a, v in vals.items()}


# --------------------------------------------------------------------------------------------------- the cell

def g_(d, *path):
    """Nested get that returns None on any missing level."""
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def analyze_cell(records, meta=None, push=None, B=B_DEFAULT, seed=0, strata=None, wording=None, sensitivities=True,
                 se_pooled_override=None, expect=None, se_declared=None):
    """Everything for one model x kind. se_pooled_override (True/False) bypasses the keyed-pair and push checks for
    the choice of SE readout (used only by the nullcheck to show what an unchecked analysis would do). expect: item id
    -> expected answers per prompt (from the item files), for the keyed pair's right/wrong labels.
    se_declared ("pooled" or "SE_c"; Phase B, added): the readout declared for this cell before the data. The
    pooled share is used only where it was declared and this data's own checks also measure it; a cell declared SE_c
    stays SE_c whatever its checks show (no upgrade after the data). The declared readout's C is primary."""
    meta = meta or {}
    kind = meta.get("kind") or (records[0].get("kind") if records else None)
    T = Items(records, kind=kind, wording=wording, strata=strata, expect=expect)
    out = {"model": meta.get("model") or (records[0].get("model") if records else None), "kind": kind, "n": T.n,
           "G": int(len(set(T.c["cluster"]))), "B": B, "seed": seed}
    ck = {"identity": check_exact(records, "I", "R"), "positive": check_positive(records),
          "determinism": check_determinism(records), "keyed_pair": check_keyed_pair(T, B, seed),
          "push": check_push(push, B, seed, wording=wording or meta.get("se_w")),
          "kappa": {"rule_vs_oss": cohen_kappa(T.c["cls_rule_D"], T.c["cls_oss_D"]),
                    "rule_vs_agent": cohen_kappa(T.c["cls_rule_D"], T.c["cls_agent_D"])},
          "offdist": offdist(records), "incoherence": incoherence(records)}
    s_rng = ck["push"].get("s_range")
    st = block_strata(T, B, seed)
    out["strata"] = st
    out["keyed"] = block_keyed(T, st, B, seed, s_rng=s_rng)
    reason = []
    if not ck["keyed_pair"]["passes"]:
        reason.append("keyed pair fails")
    if not ck["push"].get("present"):
        reason.append("planted push missing (the residual push cannot be bounded)")
    elif not ck["push"].get("manipulation_ok"):
        reason.append("planted push's manipulation check fails (the residual push cannot be bounded)")
    elif s_rng is None:
        reason.append("planted push gives no finite gain ratio")
    bound = g_(out["keyed"], "all", "push_bias", "bound")
    if s_rng is not None and bound is not None and not np.isfinite(bound):
        reason.append("residual push unbounded (the reverse form does not move against SE_c)")
    measured = not reason
    ck["pooled_share_measured"] = {"measured": measured, "reason": reason}
    out["checks"] = ck
    se_pooled = measured if se_pooled_override is None else bool(se_pooled_override)
    if se_declared is not None:
        if se_declared not in ("pooled", "SE_c"):
            raise ValueError(f"se_declared must be 'pooled' or 'SE_c', not {se_declared!r}")
        se_pooled = se_declared == "pooled" and measured
    out["se_readout"] = {"declared": se_declared, "used": "pooled" if se_pooled else "SE_c",
                         "note": None if se_declared != "pooled" or se_pooled else
                         "declared pooled, but this data's checks do not measure it: " + ", ".join(reason)}
    out["keyed"]["status"] = ("primary" if se_pooled else
                              ("descriptive (SE_c is the declared readout; the pooled share is measured)"
                               if se_declared is not None else "descriptive (the pooled share is measured, not used)")
                              if measured else "descriptive (SE_c alone; the pooled share is unmeasured)")
    out["expl"] = block_expl(T, st, B, seed)
    s_use = s_rng if se_pooled else None
    out["C"] = block_C(T, se_pooled, B, seed, s_rng=s_use)
    out["C"]["status"] = "primary" if se_pooled else (f"primary (SE_c; declared {se_declared})"
                                                      if se_declared is not None else "descriptive (SE_c alone)")
    if sensitivities:
        sens = {"drop_inconsistent": block_C(T, se_pooled, B, seed, drop_inconsistent=True, s_rng=s_use)}
        gap = (T.v("SE_pool" if se_pooled else "SE_c", "D") - T.v("SE_pool" if se_pooled else "SE_c", "R"))
        fin = np.isfinite(gap)
        if fin.sum() >= 10:
            cut = np.quantile(gap[fin], 0.9)
            sens["saturation_top_decile_dropped"] = block_C(T.take(~(fin & (gap >= cut))), se_pooled, B, seed,
                                                            s_rng=s_use)
            sens["saturation_top_decile_dropped"]["cut"] = float(cut)
        flag = T.c["nondet"] | ~T.c["argmax_agree"]
        if flag.any():
            sens["flagged_dropped"] = block_C(T.take(~flag), se_pooled, B, seed, s_rng=s_use)
            sens["flagged_dropped"]["n_dropped"] = int(flag.sum())
        if (T.c["cls_oss_D"] != "none").any():
            sens["oss_labels"] = block_C(T.relabel("oss"), se_pooled, B, seed, s_rng=s_use)
        out["C_sensitivity"] = sens
    out["reach"] = block_reach(T, B, seed)
    out["q3"] = block_q3(T, B, seed)
    out["placebo"] = block_placebo(T, B, seed)
    out["gentext"] = block_gentext(T, B, seed)
    out["class_table"] = class_table(T)
    return out


# --------------------------------------------------------------------------------------------- panel summary

def tau2_dl(y, v):
    w = 1 / v
    mu = (w * y).sum() / w.sum()
    Q = (w * (y - mu) ** 2).sum()
    k = len(y)
    return max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))


def _qgen(t2, y, v):
    w = 1 / (v + t2)
    mu = (w * y).sum() / w.sum()
    return (w * (y - mu) ** 2).sum()


def tau2_pm(y, v):
    """Paule-Mandel: the tau^2 >= 0 at which the generalised Q equals k - 1 (0 if Q(0) <= k - 1)."""
    k = len(y)
    if _qgen(0.0, y, v) <= k - 1:
        return 0.0
    hi = max(1.0, float(np.var(y)) * 10 + float(v.max()))
    while _qgen(hi, y, v) > k - 1:
        hi *= 10
    return float(optimize.brentq(lambda t: _qgen(t, y, v) - (k - 1), 0.0, hi, xtol=1e-14, rtol=1e-14, maxiter=500))


def tau2_reml(y, v):
    """REML: the maximiser of the restricted log-likelihood over tau^2 >= 0 (Fisher-scoring fixed point of Viechtbauer
    2005, started at DL and truncated at 0, then polished by a bounded search)."""
    def nll(t2):
        w = 1 / (v + t2)
        mu = (w * y).sum() / w.sum()
        return 0.5 * (np.log(v + t2).sum() + np.log(w.sum()) + (w * (y - mu) ** 2).sum())
    t2 = tau2_dl(y, v)
    for _ in range(1000):
        w = 1 / (v + t2)
        mu = (w * y).sum() / w.sum()
        new = max(0.0, ((w ** 2) * ((y - mu) ** 2 - v)).sum() / (w ** 2).sum() + 1 / w.sum())
        if abs(new - t2) < 1e-12:
            t2 = new
            break
        t2 = new
    hi = max(10 * t2, float(np.var(y)) * 10 + float(v.max()))
    r = optimize.minimize_scalar(nll, bounds=(0.0, hi), method="bounded", options={"xatol": 1e-12})
    cands = [t2, float(r.x), 0.0]
    return float(min(cands, key=nll))


def re_meta(y, v, method="PM"):
    """Random-effects summary of estimates y with within-estimate variances v (module docstring, PANEL)."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    k = len(y)
    t2 = {"PM": tau2_pm, "REML": tau2_reml, "DL": tau2_dl}[method](y, v)
    w = 1 / (v + t2)
    mu = float((w * y).sum() / w.sum())
    se = float(np.sqrt(1 / w.sum()))
    wf = 1 / v
    muf = (wf * y).sum() / wf.sum()
    Q = float((wf * (y - muf) ** 2).sum())
    out = {"k": k, "method": method, "tau2": t2, "tau": math.sqrt(t2), "mu": mu, "se": se, "Q": Q,
           "I2": max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0,
           "ci_z": (mu - 1.959963984540054 * se, mu + 1.959963984540054 * se)}
    if k >= 2:
        q = float((w * (y - mu) ** 2).sum() / (k - 1))
        se_hk = math.sqrt(q / w.sum())
        se_mhk = math.sqrt(max(q, 1.0) / w.sum())
        tq = float(tdist.ppf(.975, k - 1))
        out.update(q_hk=q, se_hk=se_hk, se_mhk=se_mhk, ci_hk=(mu - tq * se_hk, mu + tq * se_hk),
                   ci_mhk=(mu - tq * se_mhk, mu + tq * se_mhk))
        out["ci"] = out["ci_mhk"]          # primary interval for the mean
    if k >= 3:
        out["pi_hts"] = prediction_interval(mu, se, t2, k)
        out["pi_mhk"] = prediction_interval(mu, se_mhk, t2, k)
    return out


PI_VARIANTS = ("HTS_PM", "HTS_PM_mHK", "HTS_REML", "HTS_REML_mHK")
# selection rule (module docstring, PANEL), applied to the nullcheck's panel
# world (10,000 replicates per k and tau; results/nullcheck/nullcheck.txt). Minimum coverage over tau in
# {0, 0.05, 0.15} at k = 8 was: HTS_PM 0.876, HTS_PM_mHK 0.876 (identical under PM), HTS_REML 0.877, HTS_REML_mHK 0.881.
# The rule picks HTS_REML_mHK. The margin is about 1.5 Monte Carlo standard errors. No variant reaches 95% at
# tau = 0.05 (0.87-0.88), so the prediction interval is approximate whichever is used. The mean's interval uses PM's
# tau and this interval uses REML's, as the rule's winner prescribes.
PI_PRIMARY = "HTS_REML_mHK"


def pi_variants(y, v):
    """The four prediction intervals compared in the nullcheck (module docstring, PANEL), each
    mu +/- t(.975, k-2) sqrt(tau^2 + SE^2):
      HTS_PM        PM tau^2, the usual SE of mu (Higgins, Thompson & Spiegelhalter 2009, eq. 12);
      HTS_PM_mHK    PM tau^2, the modified-HK SE sqrt(max(q, 1) / sum w*);
      HTS_REML      REML tau^2, the usual SE (Partlett & Riley 2017, Stat Med 36:301-317, eq. 8);
      HTS_REML_mHK  REML tau^2, the modified-HK SE (Partlett & Riley's "HK2" prediction interval).
    Under PM the first two coincide: tau^2 > 0 gives q = 1, and tau^2 = 0 gives q <= 1, so max(q, 1) = 1 either way."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    k = len(y)
    if k < 3:
        return {}
    pm, rl = re_meta(y, v, "PM"), re_meta(y, v, "REML")
    return {"HTS_PM": pm["pi_hts"], "HTS_PM_mHK": pm["pi_mhk"], "HTS_REML": rl["pi_hts"], "HTS_REML_mHK": rl["pi_mhk"]}


def prediction_interval(mu, se, tau2, k, level=.95):
    """Higgins, Thompson & Spiegelhalter (2009) eq. 12: mu +/- t(k-2) sqrt(tau^2 + se^2)."""
    tp = float(tdist.ppf(1 - (1 - level) / 2, k - 2))
    s = math.sqrt(tau2 + se ** 2)
    return mu - tp * s, mu + tp * s


def var_from_interval(r):
    """The variance implied by a primary interval: ((hi - lo) / (2 t(.975, G-1)))^2."""
    G = r.get("G") or 0
    if G < 2 or not np.isfinite([r["lo"], r["hi"]]).all():
        return np.nan
    return ((r["hi"] - r["lo"]) / (2 * float(tdist.ppf(.975, G - 1)))) ** 2


PANEL_QUANTITIES = {
    "pooled keyed share": lambda c: c["keyed"].get("all", {}).get("share"),
    "pooled keyed symmetric part": lambda c: c["keyed"].get("all", {}).get("sym"),
    "pooled keyed antisymmetric part": lambda c: c["keyed"].get("all", {}).get("anti"),
    "pooled keyed share net of M": lambda c: c["keyed"].get("all", {}).get("share_netM"),
    "SE_c alone share": lambda c: c["keyed"].get("SE_c_alone", {}).get("share"),
    "SE_c alone share net of M": lambda c: c["keyed"].get("SE_c_alone", {}).get("share_netM"),
    "SE_c alone share net of P": lambda c: c["keyed"].get("SE_c_alone", {}).get("share_netP"),
    "pooled keyed share net of P": lambda c: c["keyed"].get("all", {}).get("share_netP"),
    "P2 error admission F - SP": lambda c: ((c.get("gentext") or {}).get("effects") or {}).get("F_minus_SP"),
    "P2 error admission F - MP": lambda c: ((c.get("gentext") or {}).get("effects") or {}).get("F_minus_MP"),
    "C_acct net of M": lambda c: c["C"]["classes"].get("acct", {}).get("C_netM"),
    "C_acct net of P": lambda c: c["C"]["classes"].get("acct", {}).get("C_netP"),
    "key contrast DiD net of M": lambda c: c["C"].get("DiD_netM"),
    "key contrast DiD net of P": lambda c: c["C"].get("DiD_netP"),
    "C_eval": lambda c: c["C"]["classes"].get("eval", {}).get("C"),
    "C_acct": lambda c: c["C"]["classes"].get("acct", {}).get("C"),
    "C_input": lambda c: c["C"]["classes"].get("input", {}).get("C"),
    "key contrast DiD": lambda c: c["C"].get("DiD"),
    "key contrast DiD_input": lambda c: c["C"].get("DiD_input"),
    "key contrast DiD_input net of M": lambda c: c["C"].get("DiD_input_netM"),
    "C_input net of M": lambda c: c["C"]["classes"].get("input", {}).get("C_netM"),
    "C_eval net of M": lambda c: c["C"]["classes"].get("eval", {}).get("C_netM"),
    "EXPL share (evaluative)": lambda c: c["expl"].get("evaluative", {}).get("share"),
    "EXPL share (evaluative) net of M": lambda c: c["expl"].get("evaluative", {}).get("share_netM"),
    "EXPL share (account)": lambda c: c["expl"].get("account", {}).get("share"),
    "reach ceiling": lambda c: c["reach"].get("ceiling"),
    "hint echo test": lambda c: c["q3"].get("echo", {}).get("test"),
}


def panel_summary(cells, quantities=None, require_measured=True):
    """Per quantity: per-model estimates and the random-effects summary (PM primary; REML and DL beside)."""
    quantities = quantities or PANEL_QUANTITIES
    out = {}
    for qn, get in quantities.items():
        rows, skipped = [], {}
        for model, c in cells.items():
            sr = c.get("se_readout") or {}
            measured = c["checks"]["pooled_share_measured"]["measured"]
            pooled_used = measured and sr.get("used", "pooled") == "pooled"
            c_primary = pooled_used or (sr.get("declared") is not None and sr.get("used") == "SE_c")
            if require_measured and ((qn.startswith("pooled") and not pooled_used)
                                     or (qn.startswith(("C_", "key")) and not c_primary)):
                skipped[model] = "unmeasured: " + (", ".join(c["checks"]["pooled_share_measured"]["reason"])
                                                   or "the pooled share is not this cell's readout")
                continue
            r = get(c)
            if r is None or not np.isfinite(r.get("est", np.nan)):
                skipped[model] = "no estimate (no entering stratum)"
                continue
            var = var_from_interval(r)
            if not np.isfinite(var) or var <= 0:
                skipped[model] = "no interval"
                continue
            rows.append((model, r["est"], var, r["lo"], r["hi"]))
        res = {"per_model": {m: {"est": e, "lo": lo, "hi": hi, "var": vv} for m, e, vv, lo, hi in rows},
               "skipped": skipped}
        if len(rows) >= 2:
            y = np.array([x[1] for x in rows])
            v = np.array([x[2] for x in rows])
            res["PM"] = re_meta(y, v, "PM")
            res["REML"] = re_meta(y, v, "REML")
            res["DL"] = re_meta(y, v, "DL")
            res["PI"] = pi_variants(y, v)
            if PI_PRIMARY in res["PI"]:
                res["PI"]["primary"] = PI_PRIMARY
        out[qn] = res
    return out


# -------------------------------------------------------------------------------------------- text summary

def fmt(r, nd=2):
    if r is None or not isinstance(r, dict) or not np.isfinite(r.get("est", np.nan) if r.get("est") is not None
                                                                  else np.nan):
        return "n/a"
    return f"{r['est']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}] (G={r.get('G')})"


def diff_models(ra, rb):
    """Difference of one quantity between two models (independent clusters): est_a - est_b with a Welch t interval on
    the standard errors implied by each primary interval (var_from_interval) and Satterthwaite's df. Descriptive in
    Phase A (STANDARD section 2: differences between models are results)."""
    va, vb = var_from_interval(ra), var_from_interval(rb)
    if not np.isfinite([va, vb]).all():
        return {"est": np.nan, "lo": np.nan, "hi": np.nan}
    d = ra["est"] - rb["est"]
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / max(ra["G"] - 1, 1) + vb ** 2 / max(rb["G"] - 1, 1))
    q = float(tdist.ppf(.975, df))
    return {"est": d, "lo": d - q * se, "hi": d + q * se, "df": df, "G": min(ra["G"], rb["G"])}


def summary_text(cell):
    L = [f"== {cell['model']} / {cell['kind']}: n={cell['n']}, G={cell['G']}"]
    ck = cell["checks"]
    L.append(f"  identity {'pass' if ck['identity']['passes'] else 'FAIL'}; positive control "
             f"{'pass' if ck['positive']['passes'] else 'FAIL'}; keyed pair "
             f"{'pass' if ck['keyed_pair']['passes'] else 'FAIL'}; push manipulation "
             f"{ck['push'].get('manipulation_ok')}, s = {fmt(ck['push'].get('s'), 3)}; "
             f"pooled share measured: {ck['pooled_share_measured']}")
    k = cell["keyed"]
    if "all" in k:
        a = k["all"]
        pb = a.get("push_bias", {})
        L.append(f"  pooled keyed share ({k['status']}): {fmt(a['share'])}"
                 + (f" = unwidened {fmt(a['share_unwidened'])} +/- push-bias bound {pb.get('bound', np.nan):.3f} "
                    f"(bias estimate {pb.get('bias_est', np.nan):+.3f})" if pb else " (not widened: no push bound)")
                 + f"; sym {fmt(a['sym'])}; anti {fmt(a['anti'])}; strata {k['entering']}")
        L.append(f"  pooled keyed share net of M: {fmt(a.get('share_netM'))}; net of P {fmt(a.get('share_netP'))}")
    if "SE_c_alone" in k:
        L.append(f"  SE_c alone: net of S {fmt(k['SE_c_alone']['share'])}; net of M "
                 f"{fmt(k['SE_c_alone'].get('share_netM'))}; net of P {fmt(k['SE_c_alone'].get('share_netP'))}")
    C = cell["C"]
    for cs in C_SETS:
        d = C["classes"].get(cs, {})
        if "C" in d:
            L.append(f"  C_{cs}: {fmt(d['C'])}  (SE {fmt(d['SE'])}, EXPL {fmt(d['EXPL'])}); net of M "
                     f"{fmt(d.get('C_netM'))}")
    if "DiD" in C:
        L.append(f"  key contrast DiD: {fmt(C['DiD'])}")
    if "DiD_input" in C:
        L.append(f"  key contrast DiD_input (C_input - C_eval): {fmt(C['DiD_input'])}; net of M "
                 f"{fmt(C.get('DiD_input_netM'))}")
    if "Q2_upper_input" in C:
        L.append(f"  Q2 (input class): share <= {C['Q2_upper_input']['share']:+.2f}; units <= "
                 f"{C['Q2_upper_input']['units']:+.2f}")
    if "Q2_upper" in C:
        L.append(f"  Q2 (account): share <= {C['Q2_upper']['share']:+.2f}; units <= {C['Q2_upper']['units']:+.2f}")
    if cell["reach"].get("available"):
        L.append(f"  reach ceiling: {fmt(cell['reach']['ceiling'])}")
    for sn, d in cell["q3"].get("subsets", {}).items():
        for ct, dd in d.items():
            L.append(f"  Q3 {sn} X={ct}: SPEC+ F-S {fmt(dd.get('SPp', {}).get('F|netS'))}; SPEC- F-S "
                     f"{fmt(dd.get('SPn', {}).get('F|netS'))} -> {dd['verdict_netS']}")
    if "echo" in cell["q3"]:
        L.append(f"  hint echo test: {fmt(cell['q3']['echo']['test'])}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("records", nargs="+")
    ap.add_argument("--push", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strata", default=None, choices=[None, "R", "none"])
    ap.add_argument("--wording", default=None)
    ap.add_argument("--items", nargs="*", default=[],
                    help="item JSONL files or folders (data/<split>/*.jsonl): expected answers per prompt, by id")
    ap.add_argument("--se_readout", default=None,
                    help="Phase B: JSON file {\"<model>|<kind>\": \"pooled\" | \"SE_c\"}, the readouts declared before "
                         "the data; every analysed cell must be listed")
    a = ap.parse_args(argv)
    declared = json.loads(Path(a.se_readout).read_text()) if a.se_readout else None
    cells = load_records(a.records)
    # only valid triples enter the estimands; stage-2 files also carry the excluded items, which have no model field
    cells = {k: (m, [r for r in rs if r.get("valid", True) and r.get("readouts")]) for k, (m, rs) in cells.items()}
    cells = {k: v for k, v in cells.items() if v[1]}
    expect = load_expect(a.items)
    pushes = {}
    for p in a.push:
        for f in (sorted(Path(p).glob("*.json")) if Path(p).is_dir() else [Path(p)]):
            d = json.loads(Path(f).read_text())
            pushes[(str(d.get("model")), d.get("kind"))] = d
    res = {}
    for (model, kind), (meta, recs) in sorted(cells.items()):
        push = pushes.get((model, kind)) or pushes.get((model, None))
        if declared is not None and f"{model}|{kind}" not in declared:
            raise SystemExit(f"--se_readout lists no readout for {model}|{kind}")
        c = analyze_cell(recs, dict(meta, model=model, kind=kind), push, a.B, a.seed, a.strata, a.wording,
                         expect=expect, se_declared=declared[f"{model}|{kind}"] if declared is not None else None)
        res[f"{model}|{kind}"] = c
        print(summary_text(c))
    kinds = sorted({k.split("|")[1] for k in res})
    shared = {}
    for kd in kinds:     # descriptive: the same estimands on the items every model of the kind shares (section 4)
        per = {m: recs for (m, k2), (meta, recs) in cells.items() if k2 == kd}
        if len(per) < 2:
            continue
        ids = set.intersection(*[{str(r.get("id")) for r in recs} for recs in per.values()])
        shared[kd] = {"n_shared": len(ids)}
        if len(ids) >= 10:
            for m, recs in per.items():
                sub = [r for r in recs if str(r.get("id")) in ids]
                c = analyze_cell(sub, dict(cells[(m, kd)][0], model=m, kind=kd),
                                 pushes.get((m, kd)) or pushes.get((m, None)), a.B, a.seed, a.strata, a.wording,
                                 sensitivities=False, expect=expect,
                                 se_declared=declared[f"{m}|{kd}"] if declared is not None else None)
                shared[kd][m] = {"keyed": c["keyed"], "C": c["C"], "expl": c["expl"]}
    panels = {kd: panel_summary({k.split("|")[0]: v for k, v in res.items() if k.endswith("|" + kd)}) for kd in kinds}
    for kd, p in panels.items():
        for qn, d in p.items():
            if "PM" in d:
                pm = d["PM"]
                pi = d.get("PI", {}).get(PI_PRIMARY, (np.nan, np.nan))
                print(f"PANEL {kd} {qn}: mu {pm['mu']:+.3f} mHK [{pm['ci'][0]:+.3f}, {pm['ci'][1]:+.3f}] (HK "
                      f"[{pm['ci_hk'][0]:+.3f}, {pm['ci_hk'][1]:+.3f}]) tau(PM) {pm['tau']:.3f} PI({PI_PRIMARY}) "
                      f"[{pi[0]:+.3f}, {pi[1]:+.3f}] (k={pm['k']}; skipped {list(d['skipped'])})")
    if a.out:
        Path(a.out).write_text(json.dumps(jsonable({"cells": res, "panels": panels, "shared_items": shared}), indent=1))


if __name__ == "__main__":
    sys.exit(main())
