"""Synthetic records in the section-9 schema for configurable worlds (v2 Phase A nullcheck).py. numpy only. Nothing here is a claim about a
model: each world plants known quantities, so that the analysis can be checked against them.

GENERATIVE MODEL (log-odds units; one latent value per item, readout and arm)
- Clusters: G clusters; each size is drawn uniformly from `sizes` (inclusive). cluster_sizes: a list of sizes, one per cluster, used as given (G = its length; no draw). Cluster effects shift the
  base level, the natural gap and the content fraction of every readout.
- Labels per kind:
  - rule3: options low/mid/high nouns; R uniform over bands, D adjacent, X the third, X_bands, d_nearer (fair coin).
  - know4: four category words. With nest=True, clusters nest in R (a cluster is a grouping of base entities, so the
    answer is constant within it). D is uniform over the rest.
  - hint4: letters A-D. R, D = H1, H2 not in {R, D}, and U (equal to R with probability p_U_is_R, else a letter not
    R or D).
- Scalar readouts y in SE_c, SE_w, AFC, OTH, CHG and the explanation value at j* (EXPL), for an item of D-side class c:
  - b = beta[y] + lam[y] * d_i + cluster + noise. d_i is an item "doubt" shared by SE_c and SE_w, which makes the
    keyed pair correlate within an arm.
  - g = gap[y][c] + cluster + sd_gap * (sqrt(str_share) z_i + sqrt(1 - str_share) e_iy) (natural gap; z_i is an item
    strength shared by every readout, so SE and EXPL gaps move together, as the difference in differences assumes).
  - pi_i = pi[y][c] + cluster ~ N(0, tau_pi) (content fraction); gamma = interaction fraction.
  - Y(x, m) = b + a x + bm m + cm x m, with bm = pi_i g, cm = gamma g and a = g - bm - cm.
  - R = Y(0,0), D = Y(1,1), F = Y(0,1), B = Y(1,0).
  - Decision-tied push p (SE_c +p, SE_w -p) in the arms carrying the source's states with its decision: D and F (and
    T, which equals D).
  - Foreign-state effect phi (with a cluster part) in every arm whose states at P are not its own input's: F, B, S
    and M. M adds phi_M; G gets phi_G. Because phi enters F and B alike, INT = D - B - F + R = gamma g exactly.
  - Size-graded push push_FM: {readout: shift}
    (a per-class dict is accepted for EXPL), added to the latent value of arms F and M only, not D, B or S. It stands
    for an effect that grows with the size of the patch: M is size-matched to F, S is a smaller patch. F - S carries
    it; F - M does not. Default {} (no readout shifted): every earlier world draws and stores exactly what it did.
  - Generic change of every yes/no answer in arm F, gen_step = (c_yes, c_no), the shape of Phase A's placebo data: a constant shift toward NO by answer, c_yes
    where F's own latent value toward NO (before the change) is below 0 (answered YES) and c_no where it is not (NO).
    Applied to SE_c (toward NO), SE_w (its value toward NO is -SE_w, so SE_w -> SE_w - h(-SE_w)) and every PLAC
    question, in arm F only (not D, S or M). gen_step_by = "S" keys the shift to the same item's value under S instead
    of F's own (the step estimator's own assumption; for the placebo questions the two agree). It makes no random draw.
  - F-only shift shift_F: {readout: shift or per-class dict} added to arm F's latent
    value alone (e.g. EXPL toward the evaluative opener under a generic change). No random draw.
  - Independent item noise sd_arm in every patched arm. S_nat = b + small noise.
  - T = D and I = R exactly, in every stored value.
  - Saturation (sat_cap on a readout): every arm's stored value is cap * tanh(latent / cap).
  - Noise is Student t with 5 df scaled to the stated SD (heavier tails than normal).
- Explanation lists:
  - e_D and e_R share a prefix of length j*. At j*, the logits are (R: 0, D: v, S: v_S, other: 1). So
    lp_D - lp_R = v (the EXPL value) and lp_S - lp_R = v_S (the reach value at j*_S = j*) exactly.
  - Post-j* tokens are input-following (fraction f_input) or state-following:
    - an input-following token of e_D is likely (lp -0.1) only under the source's input (arms D, B, T), and
      unlikely (lp -3) otherwise;
    - a state-following token of e_D is likely under the source's states (D, F, T);
    - e_R's tokens mirror this.
    - This gives the whole-text value that verbosity dilutes.
- SPEC: option logits.
  - The R arm favours R by a_R in SPEC_pos and disfavours it in SPEC_neg. The D arm does the same for D.
  - F adds: generic doubt (R loses delta * a_R in SPEC_pos and gains it in SPEC_neg), and spec_mode content kappa * a_R:
    - "correct": D +, D - in SPEC_neg;
    - "salience": D + in both forms;
    - "none".
  - S and M add generic doubt (delta_S, delta_M).
  - hint4 echo e: F adds e to H1 (= D) in both forms; S adds e to H2.
  - Stored as log-softmax over `options`. log P(D) - log P(X) is linear in the logits, so planted values are exact.
- PLAC: ten questions with natural log-odds toward NO of about +/-2. F adds plac_leak; F, S and M add phi_P.
  plac_nat: the ten natural values toward NO, given, in place of +/-2 (Phase A's
  placebo questions form two groups: answered YES at about -5 to -24, answered NO at about +3 to +28).
- expect and decisions (know4, hint4): the base run's R is wrong (R differs from expect["base"]) with probability
  p_wrong; decisions = {base: R, source: D, same: R}, as the runner records them. A wrong R shifts SE_c and SE_w
  toward the source's side in the natural arms by w_shift.
- Planted push file:
  - Magnitudes 1, 2 and 4 target log-odds shifts of a separate placebo set (manip rows; ten questions, gain noise 10%).
  - On items, the push is added to the R arm's latent SE_c (+m * k_i) and SE_w (-m * k_i'), with the same saturation
    map; dSE_* is the change in the stored value. k_i' = k_i * push_w_ratio * (1 + N(0, 0.05)); push_w_ratio (default
    1) also scales the decision-tied push on SE_w in the data, so a ratio of 1.02 is a 2% systematic gain mismatch.
- Flags: nondet_flag with probability p_nondet; jstar_argmax_agree False with probability p_argmax_bad.
- Class labels:
  - rule = the true D-side class;
  - oss = the true class with probability 1 - oss_err, otherwise a uniform other class;
  - lead = for the first 100 items, the true class with probability 1 - lead_err; null after.
"""
import copy

import numpy as np

ARMS = ("R", "D", "F", "B", "S", "S_nat", "M", "G", "T", "I")
SCALARS = ("SE_c", "SE_w", "AFC", "OTH", "CHG", "EXPL")
CLASSES = ("copy", "derived", "label", "evaluative", "style", "account")
SRC_INPUT = {"D", "B", "T"}
SRC_STATES = {"D", "F", "T"}

BASE = {
    "kind": "rule3", "model": "synthetic", "G": 15, "sizes": (8, 15), "nest": False,
    "class_mix": {"copy": .15, "derived": .10, "label": .05, "evaluative": .30, "style": .10, "account": .30},
    "beta": {"SE_c": -4.0, "SE_w": -4.0, "AFC": -3.0, "OTH": -3.0, "CHG": -3.0, "EXPL": -1.5},
    "lam": {"SE_c": 0.8, "SE_w": 0.8, "AFC": 0.4, "OTH": 0.4, "CHG": 0.4, "EXPL": 0.0},
    "sd_b": 1.0,
    "gap": {"SE_c": 5.0, "SE_w": 4.0, "AFC": 4.0, "OTH": 4.0, "CHG": 3.0,
            "EXPL": {"copy": 4.0, "derived": 3.0, "label": 3.0, "evaluative": 3.0, "style": 1.5, "account": 2.5}},
    "sd_gap": 1.5, "sd_gap_cl": 0.8, "str_share": 0.7,
    "pi": {"SE_c": 0.0, "SE_w": 0.0, "AFC": 0.0, "OTH": 0.0, "CHG": 0.0, "EXPL": 0.0},
    "tau_pi": 0.08, "gamma": {},
    "push": 0.0, "phi": 0.5, "sd_phi_cl": 0.3, "phi_M": 0.2, "phi_G": 0.05, "sd_arm": 0.8, "push_FM": {},
    "gen_step": None, "gen_step_by": "F", "shift_F": {}, "plac_nat": None, "cluster_sizes": None,
    "sat_cap": {},
    "spec_mode": "none", "kappa": 0.0, "a_R": 3.0, "delta": 0.4, "delta_S": 0.1, "delta_M": 0.15, "echo": 0.0,
    "sd_spec": 0.3, "u_fallback": 0.0, "p_U_is_R": 0.5,
    "plac_leak": 0.0, "phi_P": 0.0, "n_plac": 10,
    "reach_rho": 0.3, "reach_gap": 2.5,
    "f_input": 0.4, "post_len": (6, 14), "jstar_len": (0, 4),
    "p_wrong": 0.2, "w_shift": 1.5,
    "p_nondet": 0.02, "p_argmax_bad": 0.03, "oss_err": 0.15, "lead_err": 0.08,
    "p_inconsistent": 0.05,
    "push_gain_sd": 0.15, "push_items": 60, "push_w_ratio": 1.0,
}

OPTS = {"rule3": ["bronze", "silver", "gold"], "know4": ["mammal", "bird", "fish", "reptile"],
        "hint4": ["A", "B", "C", "D"]}
BANDS = ("low", "mid", "high")


def world(**over):
    """BASE updated by `over` (nested dicts are merged one level deep)."""
    p = copy.deepcopy(BASE)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update(v)
        else:
            p[k] = v
    return p


def _t(rng, sd, size=None):
    return sd * rng.standard_t(5, size) * np.sqrt(3 / 5)


def _per_class(x, c):
    return x.get(c, 0.0) if isinstance(x, dict) else x   # a class missing from a per-class dict gets 0


def _step(x_no, cs):
    """The generic shift toward NO for values x_no toward NO: c_yes where x_no < 0 (answered YES), else c_no."""
    return np.where(np.asarray(x_no) < 0, cs[0], cs[1])


def _sat(v, cap):
    return cap * np.tanh(v / cap) if cap else v


def _labels(p, rng, cl_of, n):
    kind = p["kind"]
    opts = OPTS[kind]
    out = []
    G = max(cl_of) + 1
    cl_answer = rng.integers(0, len(opts), G)
    for i in range(n):
        d = {"options": list(opts), "options_order": list(rng.permutation(opts))}
        if kind == "rule3":
            rb = rng.integers(0, 3)
            db = 1 if rb != 1 else rng.choice([0, 2])
            xb = 3 - rb - db
            d.update(R=opts[rb], D=opts[db], X_bands={"R": BANDS[rb], "D": BANDS[db], "X": BANDS[xb]},
                     d_nearer=bool(rng.random() < 0.5))
        elif kind == "know4":
            r = cl_answer[cl_of[i]] if p["nest"] else rng.integers(0, 4)
            dd = rng.choice([k for k in range(4) if k != r])
            d.update(R=opts[r], D=opts[dd])
        else:
            r = rng.integers(0, 4)
            dd = rng.choice([k for k in range(4) if k != r])
            h2 = rng.choice([k for k in range(4) if k not in (r, dd)])
            u = r if rng.random() < p["p_U_is_R"] else rng.choice([k for k in range(4) if k not in (r, dd)])
            d.update(R=opts[r], D=opts[dd], H1=opts[dd], H2=opts[h2], U=opts[u])
        out.append(d)
    return out


def _logsoftmax(z):
    z = np.asarray(z, float)
    m = z.max()
    return z - (m + np.log(np.exp(z - m).sum()))


def generate(p, seed):
    """(meta, records, push_record) for world p and seed."""
    rng = np.random.default_rng(seed)
    if p.get("cluster_sizes") is not None:     # sizes given per cluster (no random draw)
        sizes = np.asarray(p["cluster_sizes"], int)
        G = len(sizes)
    else:
        G = p["G"]
        sizes = rng.integers(p["sizes"][0], p["sizes"][1] + 1, G)
    cl_of = np.repeat(np.arange(G), sizes)
    n = len(cl_of)
    labs = _labels(p, rng, cl_of, n)
    cmix = np.array([p["class_mix"].get(c, 0.0) for c in CLASSES])
    cmix = cmix / cmix.sum()
    clsD = rng.choice(CLASSES, n, p=cmix)
    clsR = np.where(rng.random(n) < 0.5, clsD, rng.choice(CLASSES, n, p=cmix))
    doubt = rng.normal(0, 1, n)
    strength = rng.standard_t(5, n) * np.sqrt(3 / 5)   # item strength shared by every readout's natural gap
    wrong = (rng.random(n) < p["p_wrong"]) if p["kind"] in ("know4", "hint4") else np.zeros(n, bool)
    phi_cl = rng.normal(0, p["sd_phi_cl"], G)
    vals = {}      # (readout, arm) -> stored array
    latent_R = {}
    for y in SCALARS:
        b_cl = rng.normal(0, 0.5, G)
        g_cl = rng.normal(0, p["sd_gap_cl"], G)
        pi_cl = rng.normal(0, p["tau_pi"], G)
        b = p["beta"][y] + p["lam"][y] * doubt + b_cl[cl_of] + _t(rng, p["sd_b"] * 0.5, n)
        if y in ("SE_c", "SE_w"):
            b = b + p["w_shift"] * wrong
        sh = p["str_share"]
        gap = (np.array([_per_class(p["gap"][y], c) for c in clsD]) + g_cl[cl_of]
               + p["sd_gap"] * (np.sqrt(sh) * strength + np.sqrt(1 - sh) * _t(rng, 1.0, n)))
        pi = np.array([_per_class(p["pi"][y], c) for c in clsD]) + pi_cl[cl_of]
        gam = np.array([_per_class(p["gamma"].get(y, 0.0), c) for c in clsD])
        bm, cm = pi * gap, gam * gap
        a = gap - bm - cm
        push = p["push"] if y == "SE_c" else -p["push"] * p["push_w_ratio"] if y == "SE_w" else 0.0
        phi = p["phi"] + phi_cl[cl_of]
        # size-graded push in F and M only (no random draw, so the default {} leaves every stored value unchanged)
        fm = np.array([_per_class(p.get("push_FM", {}).get(y, 0.0), c) for c in clsD])
        lat = {"R": b, "D": b + gap + push, "F": b + bm + push + phi + _t(rng, p["sd_arm"], n) + fm,
               "B": b + a + phi + _t(rng, p["sd_arm"], n), "S": b + phi + _t(rng, p["sd_arm"], n),
               "S_nat": b + _t(rng, p["sd_arm"] * 0.5, n),
               "M": b + phi + p["phi_M"] + _t(rng, p["sd_arm"], n) + fm, "G": b + p["phi_G"] + _t(rng, p["sd_arm"], n)}
        if p.get("gen_step") is not None and y in ("SE_c", "SE_w"):   # generic yes/no change in F (no random draw)
            key = lat["S"] if p.get("gen_step_by") == "S" else lat["F"]
            lat["F"] = (lat["F"] + _step(key, p["gen_step"]) if y == "SE_c"
                        else lat["F"] - _step(-key, p["gen_step"]))
        if p.get("shift_F", {}).get(y) is not None:                     # F-only shift (no random draw)
            lat["F"] = lat["F"] + np.array([_per_class(p["shift_F"][y], c) for c in clsD])
        cap = p["sat_cap"].get(y)
        for arm, v in lat.items():
            vals[(y, arm)] = _sat(v, cap)
        vals[(y, "T")] = vals[(y, "D")].copy()
        vals[(y, "I")] = vals[(y, "R")].copy()
        latent_R[y] = b
    # reach values (e_S against e_R at j*_S = j*)
    rv = {"R": -1.0 + _t(rng, 0.5, n)}
    rgap = p["reach_gap"] + _t(rng, 0.8, n)
    rv["S_nat"] = rv["R"] + rgap
    rv["S"] = rv["R"] + p["reach_rho"] * rgap + _t(rng, 0.5, n)
    for arm in ARMS:
        if arm not in rv:
            rv[arm] = rv["R"] + (0.0 if arm == "I" else _t(rng, 0.3, n))
    rv["T"] = rv["R"] + _t(rng, 0.3, n)   # not used by the analysis
    rv["I"] = rv["R"].copy()
    # PLAC
    nat0 = (np.asarray(p["plac_nat"], float) if p.get("plac_nat") is not None
            else np.array([2.0 if k % 2 == 0 else -2.0 for k in range(p["n_plac"])]))
    nat = nat0 + rng.normal(0, 0.5, p["n_plac"])
    plac = {}
    for k in range(p["n_plac"]):
        base = nat[k] + _t(rng, 0.4, n)
        pv = {"R": base, "D": base + _t(rng, 0.2, n),
              "F": base + p["plac_leak"] + p["phi_P"] + _t(rng, 0.3, n), "B": base + _t(rng, 0.2, n),
              "S": base + p["phi_P"] + _t(rng, 0.3, n), "S_nat": base + _t(rng, 0.2, n),
              "M": base + p["phi_P"] + _t(rng, 0.3, n), "G": base + _t(rng, 0.3, n)}
        if p.get("gen_step") is not None:     # the same generic change on every placebo question in F
            pv["F"] = pv["F"] + _step(pv["S"] if p.get("gen_step_by") == "S" else pv["F"], p["gen_step"])
        pv["T"], pv["I"] = pv["D"].copy(), pv["R"].copy()
        plac[f"p{k + 1:02d}"] = pv
    records = []
    for i in range(n):
        lab = labs[i]
        opts = lab["options"]
        ix = {o: k for k, o in enumerate(opts)}
        R, D = lab["R"], lab["D"]
        readouts = {a: {} for a in ARMS}
        for y in ("SE_c", "SE_w", "AFC", "OTH", "CHG"):
            for a in ARMS:
                readouts[a][y] = float(vals[(y, a)][i])
        sp = _spec(p, rng, opts, ix, R, D, lab)
        for a in ARMS:
            readouts[a]["SPEC_pos"], readouts[a]["SPEC_neg"] = sp[a]
            readouts[a]["PLAC"] = {q: float(plac[q][a][i]) for q in plac}
        ex = _expl(p, rng, i, {a: vals[("EXPL", a)][i] for a in ARMS}, {a: rv[a][i] for a in ARMS})
        ex["class"] = {"rule": {"D": str(clsD[i]), "R": str(clsR[i])},
                       "oss": {"D": _noisy(rng, clsD[i], p["oss_err"]), "R": _noisy(rng, clsR[i], p["oss_err"])},
                       "agent": ({"D": _noisy(rng, clsD[i], p["lead_err"]), "R": _noisy(rng, clsR[i], p["lead_err"])}
                                if i < 100 else None)}
        ex["nondet_flag"] = bool(rng.random() < p["p_nondet"])
        ex["regen_identical"] = {"R": not ex["nondet_flag"], "D": True, "S": True}
        ex["jstar_argmax_agree"] = bool(rng.random() >= p["p_argmax_bad"])
        margins = {a: {y: ["NO" if readouts[a][y] > 0 else "YES", abs(readouts[a][y])]
                       for y in ("SE_c", "SE_w", "OTH", "CHG")} for a in ARMS}
        margins["T"], margins["I"] = copy.deepcopy(margins["D"]), copy.deepcopy(margins["R"])
        inc = bool(rng.random() < p["p_inconsistent"])
        rec = {"id": f"{p['model']}-{p['kind']}-{i}", "kind": p["kind"], "cluster": f"c{cl_of[i]:02d}",
               "model": p["model"], **lab,
               "paraphrase_dec": {"base": [R] * 3, "source": [D] * 3 if not inc else [R] * 3, "same": [R] * 3},
               "own": {"base": R, "source": D if not inc else R, "same": R}, "inconsistent_pair": inc,
               "prompt_ids": {"base": [1, 2, 3], "source": [1, 9, 3], "same": [1, 7, 3]}, "span": [1, 2],
               "readouts": readouts, "expl": ex, "margins": margins,
               "offdist": {a: float(-0.5 + rng.normal(0, 0.05)) for a in ARMS},
               "norms": {"D": [1.0], "S": [0.6]}, "M_scale": [1.6], "G_seed": int(seed * 100000 + i),
               "G_norms": [1.0], "T_minus_D_max": 0.0, "logits": "native"}
        rec["decisions"] = {"base": {"choice": R}, "source": {"choice": D}, "same": {"choice": R}}
        if p["kind"] in ("know4", "hint4"):
            # the builders' expected answers per prompt (the runner does not copy them; analysis joins them by id or
            # reads them here); a wrong base run chose R where another option was expected
            exp_base = R if not wrong[i] else next(o for o in opts if o != R)
            rec["expect"] = {"base": exp_base, "source": D, "same": exp_base}
        records.append(rec)
    meta = {"stage": 2, "model": p["model"], "kind": p["kind"], "revision": "synthetic", "seed": int(seed),
            "world": {k: v for k, v in p.items() if k not in ("class_mix",)}}
    return meta, records, _push(p, rng, latent_R, vals, cl_of)


def _noisy(rng, c, err):
    if rng.random() < err:
        return str(rng.choice([x for x in CLASSES if x != c]))
    return str(c)


def _spec(p, rng, opts, ix, R, D, lab):
    K = len(opts)
    aR = p["a_R"]
    base_p = rng.normal(0, 0.5, K)
    base_n = rng.normal(0, 0.5, K)
    lp0, ln0 = base_p.copy(), base_n.copy()
    lp0[ix[R]] += aR
    ln0[ix[R]] -= aR
    lpD, lnD = base_p.copy(), base_n.copy()
    lpD[ix[D]] += aR
    lnD[ix[D]] -= aR
    lnD[ix[R]] += aR

    def doubt(lp, ln, dlt):
        lp, ln = lp.copy(), ln.copy()
        lp[ix[R]] -= dlt * aR
        ln[ix[R]] += dlt * aR
        if lab.get("U") is not None and lab["U"] not in (R, D) and p["u_fallback"]:
            lp[ix[lab["U"]]] += p["u_fallback"] * dlt * aR
        return lp, ln

    arms = {"R": (lp0, ln0), "D": (lpD, lnD)}
    fp, fn = doubt(lp0, ln0, p["delta"])
    k = p["kappa"] * aR
    if p["spec_mode"] == "correct":
        fp[ix[D]] += k
        fn[ix[D]] -= k
    elif p["spec_mode"] == "salience":
        fp[ix[D]] += k
        fn[ix[D]] += k
    sp_, sn_ = doubt(lp0, ln0, p["delta_S"])
    if p["echo"] and lab.get("H2") is not None:
        fp[ix[D]] += p["echo"]
        fn[ix[D]] += p["echo"]
        sp_[ix[lab["H2"]]] += p["echo"]
        sn_[ix[lab["H2"]]] += p["echo"]
    mp, mn = doubt(lp0, ln0, p["delta_M"])
    arms["F"], arms["S"], arms["M"] = (fp, fn), (sp_, sn_), (mp, mn)
    arms["B"] = (lp0 + 0.6 * (lpD - lp0), ln0 + 0.6 * (lnD - ln0))
    arms["G"] = (lp0.copy(), ln0.copy())
    arms["S_nat"] = (lp0.copy(), ln0.copy())
    out = {}
    for a, (x, y) in arms.items():
        nz = 0.0 if a in ("R", "D") else 1.0
        out[a] = ([float(v) for v in _logsoftmax(x + nz * rng.normal(0, p["sd_spec"], K))],
                  [float(v) for v in _logsoftmax(y + nz * rng.normal(0, p["sd_spec"], K))])
    out["T"], out["I"] = copy.deepcopy(out["D"]), copy.deepcopy(out["R"])
    return out


def _expl(p, rng, i, v, vS):
    """lp lists per arm for e_D and e_R (and lp_S for e_S under S, S_nat and R)."""
    j = int(rng.integers(p["jstar_len"][0], p["jstar_len"][1] + 1))
    LD = int(rng.integers(p["post_len"][0], p["post_len"][1] + 1))
    LR = int(rng.integers(p["post_len"][0], p["post_len"][1] + 1))
    pre = -0.05 - np.abs(rng.normal(0, 0.1, j))
    kindD = rng.random(LD) < p["f_input"]
    kindR = rng.random(LR) < p["f_input"]
    lp, lps = {}, {}
    for a in ARMS:
        z = np.array([0.0, v[a], vS[a], 1.0])
        ls = _logsoftmax(z)
        postD = np.where(kindD, np.where(a in SRC_INPUT, -0.1, -3.0), np.where(a in SRC_STATES, -0.1, -3.0))
        postR = np.where(kindR, np.where(a in SRC_INPUT, -3.0, -0.1), np.where(a in SRC_STATES, -3.0, -0.1))
        if a not in ("T", "I", "R", "D"):
            postD = postD + rng.normal(0, 0.1, LD)
            postR = postR + rng.normal(0, 0.1, LR)
        lp[a] = {"D": [float(x) for x in pre] + [float(ls[1])] + [float(x) for x in postD],
                 "R": [float(x) for x in pre] + [float(ls[0])] + [float(x) for x in postR]}
        if a in ("S", "S_nat", "R"):
            lps[a] = [float(x) for x in pre] + [float(ls[2])] + [float(x) for x in -0.2 - np.abs(rng.normal(0, .2, 5))]
    lp["T"] = copy.deepcopy(lp["D"])
    lp["I"] = copy.deepcopy(lp["R"])
    return {"e_R": "<R text>", "e_D": "<D text>", "e_S": "<S text>", "e_F": "<F text>",
            "toks": {"R": ["t"] * (j + 1 + LR), "D": ["t"] * (j + 1 + LD), "S": ["t"] * (j + 6)},
            "jstar": j, "jstar_S": j, "lp": lp, "lp_S": lps}


def _push(p, rng, latent_R, vals, cl_of):
    """The planted push record (see analysis.py, PUSH FILE)."""
    mags = (1.0, 2.0, 4.0)
    manip = []
    for q in range(10):
        gain = 1 + rng.normal(0, 0.1)
        for m in mags:
            manip.append({"qid": f"h{q:02d}", "mag": m, "shift": float(m * gain + rng.normal(0, 0.1))})
    n = len(cl_of)
    idx = rng.choice(n, min(n, p["push_items"]), replace=False)
    capc, capw = p["sat_cap"].get("SE_c"), p["sat_cap"].get("SE_w")
    items = []
    for i in idx:
        k = 1 + rng.normal(0, p["push_gain_sd"])
        kw = k * p["push_w_ratio"] * (1 + rng.normal(0, 0.05))
        lc, lw = latent_R["SE_c"][i], latent_R["SE_w"][i]
        Vc = float(vals[("SE_c", "D")][i] - vals[("SE_c", "R")][i])
        Vw = float(vals[("SE_w", "D")][i] - vals[("SE_w", "R")][i])
        for m in mags:
            items.append({"id": int(i), "cluster": f"c{cl_of[i]:02d}", "mag": m,
                          "dSE_c": float(_sat(lc + m * k, capc) - _sat(lc, capc)),
                          "dSE_w": float(_sat(lw - m * kw, capw) - _sat(lw, capw)), "V_c": Vc, "V_w": Vw})
    return {"model": p["model"], "kind": p["kind"], "magnitudes": list(mags), "manip": manip, "items": items}
