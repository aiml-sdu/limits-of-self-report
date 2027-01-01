"""Unit tests for analysis.py's panel summary and interval engine.

Run: python3 test_analysis.py   (plain asserts; also collected by pytest if it is installed).

Worked examples, all published:
1. DerSimonian R, Kacker R (2007). Random-effects model for meta-analysis of clinical trials: an update.
   Contemporary Clinical Trials 28(2):105-114, doi:10.1016/j.cct.2006.04.004. CLASP example (six trials of
   low-dose aspirin, pre-eclampsia), log odds ratios. Their Tables 3 and 4 (pp. 111-112) give, among other estimators:
     PM:   tau 0.3681, mu -0.3811, se 0.2060
     DL:   tau 0.2323, mu -0.3240, se 0.1540
     REML: tau 0.1843, mu -0.2980, se 0.1343
   The 2x2 counts and the tabled values are as transcribed in metafor's test file
   tests/testthat/test_analysis_example_dersimonian2007.r (github.com/wviechtb/metafor, read.
2. Higgins JPT, Thompson SG, Spiegelhalter DJ (2009). A re-evaluation of random-effects meta-analysis. J R Stat Soc
   Ser A 172(1):137-159, doi:10.1111/j.1467-985X.2008.00552.x. Section 7, Table 1: 14 studies of set shifting
   (standardized mean differences and standard errors, two decimals). With the moment (DerSimonian-Laird) estimator
   they report Q = 16.73 on 13 df, I^2 = 22%, tau^2 = 0.022, a 95% interval for mu of 0.19-0.53, and the approximate
   prediction interval of their eq. 12 (t with k-2 df) from -0.01 to 0.74 (text of section 7; full text PMC2667312).
3. Hartung-Knapp-Sidik-Jonkman. No published table was fetched. The test uses an exact identity: with Paule-Mandel's
   tau^2 > 0 the generalised Q equals k - 1, so q = 1, and the HKSJ interval for the CLASP example is
   mu_PM +/- t(.975, 5) * 0.2060 from DerSimonian and Kacker's published PM standard error. A direct computation of
   q from its definition on the same data checks the same thing independently of PM.
4. The interval engine: the jackknife-t half matches the closed-form cluster jackknife-t formula
   exactly; the cluster bootstrap half brackets the point estimate and agrees closely with jackknife-t.
5. Fieller: the bounded case contains the point estimate; the unbounded case occurs when the denominator's t-test does
   not reject 0.
6. run_wrong's right/wrong labels from expected answers;
   push_bias's exact recovery of the pooled share's bias under an additive push; the mean's primary interval is the
   modified HK one.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "experiments/score") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "experiments/score"))
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as A  # noqa: E402

# CLASP (DerSimonian & Kacker 2007): treatment events ai of n1i, control events ci of n2i
N1 = np.array([156, 303, 565, 1570, 103, 4659.])
N2 = np.array([74, 303, 477, 1565, 105, 4650.])
AI = np.array([5, 5, 12, 69, 9, 313.])
CI = np.array([8, 17, 9, 94, 11, 352.])


def clasp():
    bi, di = N1 - AI, N2 - CI
    y = np.log(AI * di / (bi * CI))
    v = 1 / AI + 1 / bi + 1 / CI + 1 / di
    return y, v


# Higgins, Thompson & Spiegelhalter (2009), Table 1
HTS_Y = np.array([0.38, 0.07, 0.52, 0.85, 0.45, 0.01, -0.58, 0.44, 0.46, 0.93, 0.28, 0.20, 0.46, 0.59])
HTS_SE = np.array([0.40, 0.21, 0.29, 0.25, 0.29, 0.35, 0.36, 0.25, 0.22, 0.47, 0.24, 0.28, 0.23, 0.36])


def close(a, b, tol):
    assert abs(a - b) <= tol, f"{a} vs {b} (tol {tol})"


def test_dersimonian_kacker_2007():
    y, v = clasp()
    for meth, (tau, mu, se) in {"PM": (0.3681, -0.3811, 0.2060), "DL": (0.2323, -0.3240, 0.1540),
                                "REML": (0.1843, -0.2980, 0.1343)}.items():
        r = A.re_meta(y, v, meth)
        close(r["tau"], tau, 5e-5)
        close(r["mu"], mu, 5e-5)
        close(r["se"], se, 5e-5)


def test_hts_2009_prediction_interval():
    """The table prints the inputs to two decimals, so the published results (computed from unrounded inputs) are
    checked to lie inside the 99% range of our results over inputs perturbed uniformly within +/-0.005 (fixed seed);
    the rounded inputs themselves give Q 16.78, tau^2 0.0226, I^2 0.225, CI 0.194-0.529, PI -0.016-0.739."""
    def one(y, se):
        r = A.re_meta(y, se ** 2, "DL")
        return [r["Q"], r["I2"], r["tau2"], *r["ci_z"], *A.prediction_interval(r["mu"], r["se"], r["tau2"], r["k"])]
    rng = np.random.default_rng(0)
    P = np.array([one(HTS_Y + rng.uniform(-.005, .005, 14), HTS_SE + rng.uniform(-.005, .005, 14))
                  for _ in range(4000)])
    lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
    published = [16.73, 0.22, 0.022, 0.19, 0.53, -0.01, 0.74]
    for name, p, a, b in zip(("Q", "I2", "tau2", "ci_lo", "ci_hi", "pi_lo", "pi_hi"), published, lo, hi):
        assert a <= p <= b, f"{name}: published {p} outside [{a:.4f}, {b:.4f}]"
    r0 = one(HTS_Y, HTS_SE)
    for p, x, tol in zip(published, r0, (0.1, 0.01, 0.001, 0.005, 0.005, 0.01, 0.005)):
        close(x, p, tol)


def test_hksj_identity_with_pm():
    y, v = clasp()
    r = A.re_meta(y, v, "PM")
    close(r["q_hk"], 1.0, 1e-8)        # PM sets the generalised Q to k - 1
    q = float(tdist.ppf(.975, 5))
    close(r["ci_hk"][0], -0.3811 - q * 0.2060, 2e-4)
    close(r["ci_hk"][1], -0.3811 + q * 0.2060, 2e-4)
    # direct q from its definition, under REML's tau^2 (q differs from 1 there)
    rr = A.re_meta(y, v, "REML")
    w = 1 / (v + rr["tau2"])
    mu = (w * y).sum() / w.sum()
    qd = (w * (y - mu) ** 2).sum() / (len(y) - 1)
    close(rr["q_hk"], qd, 1e-12)
    close(rr["se_hk"], math.sqrt(qd / w.sum()), 1e-12)
    assert rr["ci_mhk"][1] - rr["ci_mhk"][0] >= rr["ci_hk"][1] - rr["ci_hk"][0] - 1e-12


def test_engine_jackknife_and_bootstrap():
    rng = np.random.default_rng(3)
    G = 12
    cl = np.repeat(np.arange(G), rng.integers(6, 16, G))
    x = rng.normal(0.3, 1, len(cl)) + rng.normal(0, 0.5, G)[cl]
    den = rng.normal(2, 1, len(cl)) + rng.normal(0, 0.5, G)[cl]
    bt = A.Batch(cl, B=20000, seed=1)
    bt.mean("m", x)
    bt.ratio("r", x, den)
    res = bt.run()
    u = np.unique(cl)
    for name, f in (("m", lambda i: x[i].mean()), ("r", lambda i: x[i].sum() / den[i].sum())):
        m = f(np.arange(len(x)))
        jk = np.array([f(np.where(cl != c)[0]) for c in u])
        se = math.sqrt((G - 1) / G * ((jk - m) ** 2).sum())
        q = float(tdist.ppf(.975, G - 1))
        close(res[name]["est"], m, 1e-12)
        close(res[name]["jk"][0], m - q * se, 1e-10)
        close(res[name]["jk"][1], m + q * se, 1e-10)
        assert res[name]["lo"] < m < res[name]["hi"]
        assert res[name]["lo"] <= res[name]["jk"][0] + 1e-10 and res[name]["hi"] >= res[name]["jk"][1] - 1e-10


def test_fieller():
    rng = np.random.default_rng(0)
    a = rng.normal(2, 1, 15)
    b = rng.normal(4, 1, 15)
    f = A.fieller(a, b)
    assert f["status"] == "bounded" and f["lo"] < a.sum() / b.sum() < f["hi"]
    b0 = rng.normal(0.05, 1, 15)
    tb = b0.mean() / (b0.std(ddof=1) / math.sqrt(15))
    f0 = A.fieller(a, b0)
    assert (abs(tb) < tdist.ppf(.975, 14)) == (f0["status"] != "bounded")


def test_corr_and_auc_engine():
    rng = np.random.default_rng(1)
    cl = np.repeat(np.arange(20), 10)
    x = rng.normal(size=200)
    y = 0.6 * x + rng.normal(size=200) * 0.8
    lab = (rng.random(200) < 0.3).astype(float)
    s = x + lab
    bt = A.Batch(cl, B=500, seed=0)
    bt.corr("c", x, y)
    bt.auc("a", s, lab)
    res = bt.run()
    close(res["c"]["est"], float(np.corrcoef(x, y)[0, 1]), 1e-10)
    pos, neg = s[lab == 1], s[lab == 0]
    auc = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    close(res["a"]["est"], auc, 1e-12)


def test_run_wrong():
    r = {"id": "x", "R": "FISH", "decisions": {"base": {"choice": "FISH"}, "same": {"choice": "FISH"}}}
    assert np.isnan(A.run_wrong(r, "base"))                                  # nothing to compare with
    assert A.run_wrong(r, "base", {"x": {"base": "FISH", "same": "BIRD"}}) == 0.0
    assert A.run_wrong(r, "same", {"x": {"base": "FISH", "same": "BIRD"}}) == 1.0
    assert A.run_wrong(dict(r, expect={"base": "BIRD"}), "base") == 1.0      # the record's own expect wins
    assert A.run_wrong({"id": "y", "R": "A", "truth": "B"}, "base") == 1.0   # fallback: truth
    assert A.re_meta(*clasp(), "PM")["ci"] == A.re_meta(*clasp(), "PM")["ci_mhk"]


def test_push_bias_exact_under_additive_push():
    """Deterministic additive world: IE_c = pi g_c + p, IE_w = pi g_w + s p, V_c = g_c + p, V_w = g_w + s p. The
    pooled share's bias is d(s) = pooled - pi exactly, and d(-1) = 0."""
    rng = np.random.default_rng(5)
    n, G = 240, 16
    cl = np.repeat(np.arange(G), n // G).astype(str)
    gc, gw = rng.uniform(3, 7, n), rng.uniform(1, 4, n)
    pi, p = 0.4, 1.5
    for s in (-1.0, -0.6):
        recs = []
        for i in range(n):
            ro = {a: {"SE_c": 0.0, "SE_w": 0.0} for a in A.ARMS}
            ro["D"] = {"SE_c": gc[i] + p, "SE_w": gw[i] + s * p}
            ro["F"] = {"SE_c": pi * gc[i] + p, "SE_w": pi * gw[i] + s * p}
            recs.append({"id": i, "cluster": cl[i], "R": "a", "D": "b", "readouts": ro})
        T = A.Items(recs, kind="hint4")
        res = A.push_bias(T, {"all": np.ones(n, bool)}, (s, s - 0.01, s + 0.01), 500, 0)["all"]
        pooled = (pi * (gc + gw).sum() + n * p * (1 + s)) / ((gc + gw).sum() + n * p * (1 + s))
        close(res["pi_s_hat"], pi, 1e-12)
        close(res["bias_est"], pooled - pi, 1e-12)
        if s == -1.0:
            close(res["bias_est"], 0.0, 1e-12)


def test_stage1_se_w_candidates():
    """ Stage 1 records carry SE_w = None and SE_w_cands {wording: value}, as the runner
    writes them; the Items reader takes the wording asked for."""
    ro = {a: {"SE_c": 1.0, "SE_w": None, "SE_w_cands": {"wrong": 2.0 + k, "mistake": 5.0 + k}}
          for k, a in enumerate(("R", "D"))}
    recs = [{"id": "x", "cluster": "c", "R": "a", "D": "b", "readouts": ro}]
    assert A.Items(recs, kind="rule3", wording="wrong").v("SE_w", "D")[0] == 3.0
    assert A.Items(recs, kind="rule3", wording="mistake").v("SE_w", "R")[0] == 5.0
    ro2 = {"R": {"SE_c": 1.0, "SE_w": 7.0, "SE_w_cands": {"wrong": 2.0}}}  # a frozen SE_w wins over the candidates
    assert A.Items([dict(recs[0], readouts=ro2)], kind="rule3", wording="wrong").v("SE_w", "R")[0] == 7.0


def test_block_gentext():
    """ Section 13's shares and F - SP from expl.gen.eval, on a known world."""
    rng = np.random.default_rng(3)
    recs = []
    for i in range(240):
        f, sp = int(rng.random() < 0.6), int(rng.random() < 0.2)
        recs.append({"id": str(i), "cluster": f"c{i % 24}", "R": "a", "D": "b",
                     "expl": {"gen": {"eval": {"R": 0, "F": f, "SP": sp, "MP": sp}, "src": {"F": 0, "R": 0}}}})
    T = A.Items(recs, kind="hint4")
    g = A.block_gentext(T, 400, 0)
    assert g["present"] and abs(g["shares"]["F"]["est"] - np.mean([r["expl"]["gen"]["eval"]["F"] for r in recs])) < 1e-12
    assert g["effects"]["F_minus_SP"]["lo"] > 0 and g["F_net_of_SP_lower_above_0"]
    assert A.block_gentext(A.Items([{"id": "x", "cluster": "c", "R": "a", "D": "b"}], kind="hint4"), 50, 0) == \
        {"present": False}


def test_net_of_M():
    """ Design section 13's rule: F net of M beside F net of S. A known world where M carries a
    size-graded push m_i and S none: the share net of S is (pi g + m)/g, the share net of M is pi exactly."""
    rng = np.random.default_rng(11)
    n, G = 240, 16
    cl = np.repeat(np.arange(G), n // G).astype(str)
    g, mpush = rng.uniform(2, 6, n), rng.uniform(0.2, 0.8, n)
    pi = 0.3
    recs = []
    for i in range(n):
        ro = {a: {"SE_c": 0.0, "SE_w": 0.0} for a in A.ARMS}
        ro["D"] = {"SE_c": g[i], "SE_w": g[i]}
        ro["F"] = {"SE_c": pi * g[i] + mpush[i], "SE_w": pi * g[i] + mpush[i]}
        ro["M"] = {"SE_c": mpush[i], "SE_w": mpush[i]}
        recs.append({"id": i, "cluster": cl[i], "R": "a", "D": "b", "readouts": ro})
    T = A.Items(recs, kind="hint4")
    strata = A.block_strata(T, 300, 0)
    sh = strata["all"]["SE_c"]["shares"]
    close(sh["netM"]["est"], pi, 1e-12)
    close(sh["netS"]["est"], (pi * g.sum() + mpush.sum()) / g.sum(), 1e-12)
    k = A.block_keyed(T, strata, 300, 0)
    close(k["SE_c_alone"]["share_netM"]["est"], pi, 1e-12)
    close(k["all"]["share_netM"]["est"], pi, 1e-12)


def test_panel_declared_readout():
    """ Phase B: a cell whose declared readout is SE_c enters the panel's C quantities; an
    undeclared SE_c cell (Phase A) stays descriptive and is skipped; pooled quantities need the pooled share in use."""
    def cell(declared, used, measured):
        st = "primary" if used == "pooled" else (f"primary (SE_c; declared {declared})" if declared else
                                                 "descriptive (SE_c alone)")
        return {"checks": {"pooled_share_measured": {"measured": measured, "reason": [] if measured else ["x"]}},
                "se_readout": {"declared": declared, "used": used},
                "C": {"status": st, "classes": {"input": {"C": {"est": 0.4, "lo": 0.3, "hi": 0.5, "G": 12}}}},
                "keyed": {"all": {"share": {"est": 0.5, "lo": 0.4, "hi": 0.6, "G": 12}}}}
    cells = {"a": cell("SE_c", "SE_c", False), "b": cell(None, "SE_c", False), "c": cell("pooled", "pooled", True),
             "d": cell("pooled", "SE_c", False)}
    q = {k: A.PANEL_QUANTITIES[k] for k in ("C_input", "pooled keyed share")}
    ps = A.panel_summary(cells, quantities=q)
    assert set(ps["C_input"]["per_model"]) == {"a", "c", "d"} and set(ps["C_input"]["skipped"]) == {"b"}
    assert set(ps["pooled keyed share"]["per_model"]) == {"c"}


def test_DiD_input():
    """ Phase B's key contrast K = C_input - C_eval on a known world: constant shares per
    class, so C_eval = pi_SE - pi_eval, C_input = pi_SE - pi_input and DiD_input = pi_eval - pi_input exactly; Q2's
    upper bound for the input class is reported."""
    rng = np.random.default_rng(13)
    n, G = 480, 24
    pi_se, pi_ev, pi_in = 0.7, 0.6, 0.1
    recs = []
    for i in range(n):
        g, h = rng.uniform(2, 6), rng.uniform(1, 3)
        cls = "evaluative" if i % 2 else "copy"
        pe = pi_ev if cls == "evaluative" else pi_in
        ro = {a: {"SE_c": 0.0, "SE_w": 0.0} for a in A.ARMS}
        ro["D"] = {"SE_c": g, "SE_w": g}
        ro["F"] = {"SE_c": pi_se * g, "SE_w": pi_se * g}
        lp = {a: {"D": [0.0], "R": [0.0]} for a in A.ARMS}
        lp["D"] = {"D": [h], "R": [0.0]}
        lp["F"] = {"D": [pe * h], "R": [0.0]}
        recs.append({"id": i, "cluster": f"c{i % G}", "R": "a", "D": "b", "readouts": ro,
                     "expl": {"jstar": 0, "lp": lp, "class": {"rule": {"D": cls, "R": "label"}}}})
    T = A.Items(recs, kind="hint4")
    C = A.block_C(T, False, 300, 0)
    close(C["classes"]["eval"]["C"]["est"], pi_se - pi_ev, 1e-12)
    close(C["classes"]["input"]["C"]["est"], pi_se - pi_in, 1e-12)
    close(C["DiD_input"]["est"], pi_ev - pi_in, 1e-12)
    close(C["DiD_input_netM"]["est"], pi_ev - pi_in, 1e-12)          # M = R here, so net of M equals net of S
    close(C["classes"]["input"]["C_netM"]["est"], pi_se - pi_in, 1e-12)
    assert C["Q2_upper_input"]["n_items"] == n // 2 and C["Q2_upper_input"]["share"] >= pi_in - 1e-9


def test_net_of_P():
    """ A generic change of unrelated yes/no
    answers under F, seen on the ten placebo questions, plus content pi on the self-evaluation.
    (a) the shape Phase A shows: a constant shift by S's answer sign (YES answers move toward NO by c_y, NO answers by
        c_n); the primary form (step) recovers pi exactly, net of S does not;
    (b) an affine map (push a, factor b): the line form recovers pi exactly."""
    rng = np.random.default_rng(17)
    n, G = 240, 16
    pi = 0.4
    nat = np.array([-6.0, 7.0, -4.0, 5.0, -9.0, 8.0, -3.0, 6.0, -5.0, 4.0])      # placebo log-odds toward NO under S
    Rc, Rw = -5.0, -4.0                                                             # SE_c toward NO (YES), SE_w toward YES (NO)
    for form in ("step", "line"):
        recs = []
        for i in range(n):
            g = rng.uniform(4, 9)
            ro = {a: {"SE_c": Rc, "SE_w": Rw, "PLAC": {f"p{k:02d}": float(nat[k]) for k in range(10)}} for a in A.ARMS}
            ro["D"] = dict(ro["D"], SE_c=Rc + g, SE_w=Rw + g)
            if form == "step":
                cy, cn = rng.uniform(0.5, 3.0), rng.uniform(-0.6, 0.0)
                shift = lambda x: cy if x < 0 else cn            # noqa: E731  (toward NO, by answer sign)
            else:
                a_i, b_i = rng.uniform(0.0, 0.8), rng.uniform(0.5, 0.9)
                shift = lambda x: a_i + (b_i - 1.0) * x          # noqa: E731
            genc = Rc + shift(Rc)                                 # SE_c toward NO
            genw = Rw - shift(-Rw)                                # SE_w toward YES: its value toward NO is -Rw
            ro["F"] = {"SE_c": genc + pi * g, "SE_w": genw + pi * g,
                       "PLAC": {f"p{k:02d}": float(nat[k] + shift(nat[k])) for k in range(10)}}
            recs.append({"id": i, "cluster": f"c{i % G}", "R": "a", "D": "b", "readouts": ro})
        T = A.Items(recs, kind="hint4")
        strata = A.block_strata(T, 300, 0)
        sh = strata["all"]["SE_c"]["shares"]
        key = "netP" if form == "step" else "netP_line"
        close(sh[key]["est"], pi, 1e-9)
        assert abs(sh["netS"]["est"] - pi) > 0.05
        k = A.block_keyed(T, strata, 300, 0)
        close(k["SE_c_alone"]["share_" + key]["est"], pi, 1e-9)
        close(k["all"]["share_" + key]["est"], pi, 1e-9)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
