"""Phase B's explanation placebo: the registered rows (the experimental specification
after the placebo's development and before its test run). Imports the locked analysis (experiments/score/engine.py:
Items, block_strata, _eff, _union, Batch) and the placebo report (eplac_report.cell, eplac_report.refers_back,
label_records.admits_error) unchanged.

Per B cell (rule3 and know4), on the items the placebo sampled, joined by item id:
  - P3 net of the placebo: B's P3 (the explanation's evaluative-class share at j*, pooled over the strata whose
    EXPL[eval] gate passes) with the placebo's movement of the same token pair taken out, (netS - plac3_S) / TE and
    (netM - plac3_M) / TE, where plac3_S is p3tok0's F - S at the placebo reply's first position and plac3_M its F - M,
    each averaged over the placebo questions of the item. Items enter where the placebo's regenerated j* equals B's.
    The row shows when the lower bounds of all four shares (P3 net of S, of M, and both net of the placebo) are above 0.
  - P2 net of the placebo: B's P2 (the answer explanation's error-admission difference, F - SP and F - MP) minus the
    placebo replies' generic admission difference (F - SP, F - MP; an admission that does not refer back to R or to
    the earlier answer), per item averaged over the placebo questions, on the items whose control reply (the given
    wrong answer, under R) admits an error. The row shows when all four lower bounds are above 0.
  - descriptive: C_eval net of P on both sides (SE_c's share net of the yes/no placebo, P1's netP, minus P3 net of the
    explanation placebo, net of S), on the same items.
A cell's placebo rows are unmeasured when its identity check or its persistence check (the same placebo question,
asked after the inserted turn, moves toward NO under F beyond S: lower bound above 0) fails; its P2 row is unmeasured
when its positive control fails. Unmeasured cells are listed, not counted (STANDARD section 2).
Population: 'own' (primary) keeps the placebo questions whose forced answer under F stays YES (check 4); 'all' keeps
every question (sensitivity). Intervals: analysis.py's Batch (cluster bootstrap, B = 2000, seed 0).
Usage: python -I experiments/score/score_explanation_placebo.py --b <labelled B records> ... --placebo <eplac.jsonl> ... --out DIR"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/coding"))
import engine as AN  # noqa: E402  (locked; imported unchanged)
import score_explanation_placebo_report as ER  # noqa: E402
from label_records import admits_error  # noqa: E402

B_DRAWS, SEED = AN.B_DEFAULT, 0
P3_ROWS = ("P3_netS", "P3_netM", "P3_netS_placebo", "P3_netM_placebo")
P2_ROWS = ("P2_SP", "P2_MP", "P2_SP_placebo", "P2_MP_placebo")


def load(path):
    L = [json.loads(l) for l in open(path) if l.strip()]
    meta = next((r for r in L if r.get("meta")), {})
    return meta, [r for r in L if not r.get("meta") and r.get("id")]


def placebo_values(meta, recs, sub):
    """item id -> dict of the placebo's per-item quantities for the population sub ('own' or 'all')."""
    qs, ctrl = meta["questions"], meta["control"]
    out = {}
    for r in recs:
        v = {"p3S": [], "p3M": [], "gSP": [], "gMP": []}
        for q in qs:
            e = r["ep"].get(q) or {}
            if "forced_answer_logodds_yes" not in e:
                continue
            if sub == "own" and not e["forced_answer_logodds_yes"]["pre"]["F"] > 0:
                continue
            if "p3tok0" in e:
                p = e["p3tok0"]["pre"]
                v["p3S"].append(p["F"] - p["S"])
                v["p3M"].append(p["F"] - p["M"])
            g = {a: int(admits_error(e[f"e_{a}"]) and not ER.refers_back(e[f"e_{a}"], r.get("R")))
                 for a in ("F", "SP", "MP") if e.get(f"e_{a}") is not None}
            if len(g) == 3:
                v["gSP"].append(g["F"] - g["SP"])
                v["gMP"].append(g["F"] - g["MP"])
        m = {k: float(np.mean(x)) if x else np.nan for k, x in v.items()}
        m["control_admits"] = bool(admits_error((r["ep"].get(ctrl) or {}).get("e_R") or ""))
        m["jstar"] = (r.get("p3_pair") or {}).get("jstar_expl")
        out[r["id"]] = m
    return out


def admit_col(T, k):
    return np.array([np.nan if ((r.get("expl") or {}).get("gen") or {}).get("admit", {}).get(k) is None
                     else float(r["expl"]["gen"]["admit"][k]) for r in T.records])


def fin(v, kk):
    x = v.get(kk)
    return None if x is None or not np.isfinite(x) else float(x)


def cell(brecs, meta, precs, kind, checks):
    T = AN.Items(brecs, kind=kind)
    st = AN.block_strata(T, B_DRAWS, SEED)
    ee = AN._eff(T, "EXPL")
    ss = [str(s) for s, t in st.items() if t.get("EXPL[evaluative]", {}).get("gate")]
    m_eval = AN._union(T, ss, T.c["cls"] == "evaluative") if ss else np.zeros(T.n, bool)
    ids = [r["id"] for r in T.records]
    bj = [(r.get("expl") or {}).get("jstar") for r in T.records]
    try:
        se = AN._eff(T, "SE_c")
    except (KeyError, ValueError):
        se = None
    aF, aSP, aMP = admit_col(T, "F"), admit_col(T, "SP"), admit_col(T, "MP")
    out = {"n_b": T.n, "n_placebo": len(precs), "eval_strata": ss, "checks": checks}
    for sub in ("own", "all"):
        pv = placebo_values(meta, precs, sub)
        col = lambda k: np.array([pv[i][k] if i in pv else np.nan for i in ids], float)  # noqa: E731
        sampled = np.array([i in pv for i in ids])
        match = np.array([i in pv and pv[i]["jstar"] is not None and pv[i]["jstar"] == j for i, j in zip(ids, bj)])
        ca = np.array([i in pv and pv[i]["control_admits"] for i in ids])
        p3S, p3M, gSP, gMP = col("p3S"), col("p3M"), col("gSP"), col("gMP")
        m3 = (m_eval & match & np.isfinite(p3S) & np.isfinite(p3M)
              & np.isfinite(ee["netS"]) & np.isfinite(ee["netM"]) & np.isfinite(ee["TE"]))
        bSP, bMP = aF - aSP, aF - aMP
        m2s = sampled & ca & np.isfinite(bSP) & np.isfinite(gSP)
        m2m = sampled & ca & np.isfinite(bMP) & np.isfinite(gMP)
        m2 = m2s | m2m
        bt = AN.Batch(T.c["cluster"], B_DRAWS, SEED)
        if m3.any():
            bt.ratio("P3_netS", ee["netS"], ee["TE"], m3)
            bt.ratio("P3_netM", ee["netM"], ee["TE"], m3)
            bt.ratio("P3_netS_placebo", ee["netS"] - p3S, ee["TE"], m3)
            bt.ratio("P3_netM_placebo", ee["netM"] - p3M, ee["TE"], m3)
            bt.mean("placebo_p3tok0_FS", p3S, m3)
            bt.mean("placebo_p3tok0_FM", p3M, m3)
            if se is not None and "netP" in se:
                bt.ratio("SE_netP_share", se["netP"], se["TE"], m3)
        if m2s.any():
            bt.mean("P2_SP", bSP, m2s)
            bt.mean("P2_SP_placebo", bSP - gSP, m2s)
            bt.mean("placebo_generic_admission_FSP", gSP, m2s)
        if m2m.any():
            bt.mean("P2_MP", bMP, m2m)
            bt.mean("P2_MP_placebo", bMP - gMP, m2m)
            bt.mean("placebo_generic_admission_FMP", gMP, m2m)
        res = bt.run() if bt.specs else {}
        nmask = lambda k: m2m if k.endswith(("MP", "MP_placebo", "FMP")) else m2s if k.startswith(("P2", "placebo_generic")) else m3  # noqa: E731
        rows = {k: {kk: fin(v, kk) for kk in ("est", "lo", "hi")} | {"n": int(nmask(k).sum())} for k, v in res.items()}
        if (rows.get("SE_netP_share") or {}).get("est") is not None and (rows.get("P3_netS_placebo") or {}).get("est") is not None:
            rows["C_eval_net_P_both_sides_descriptive"] = {
                "est": rows["SE_netP_share"]["est"] - rows["P3_netS_placebo"]["est"]}
        lo_pos = lambda ks: all((rows.get(k) or {}).get("lo") is not None and rows[k]["lo"] > 0 for k in ks)  # noqa: E731
        measured3 = checks["identity"] and checks["persistence_same"] and m3.any()
        measured2 = checks["identity"] and checks["persistence_same"] and checks["positive_control"] and m2.any()
        rows["P3_net_placebo_shows"] = lo_pos(P3_ROWS) if measured3 else None
        rows["P2_net_placebo_shows"] = lo_pos(P2_ROWS) if measured2 else None
        rows["n_sampled"], rows["n_jstar_match"] = int(sampled.sum()), int(match.sum())
        rows["n_control_admits"] = int(ca.sum())
        out[sub] = rows
    return out


def fm(d):
    return "n/a" if not d or d.get("est") is None else f"{d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] (n {d['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", nargs="+", required=True, help="labelled B records, one file per cell")
    ap.add_argument("--placebo", nargs="+", required=True, help="eplac.jsonl, one per cell")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {}
    for f in a.placebo:
        meta, recs = load(f)
        if not recs:
            continue
        c = ER.cell(f)
        P[(meta.get("model_key"), recs[0].get("kind"))] = (meta, recs, c["checks_pass"])
    res, lines = {}, []
    for f in a.b:
        _, brecs = load(f)
        if not brecs:
            continue
        model, kind = brecs[0].get("model"), brecs[0].get("kind")
        hit = P.get((model, kind)) or next((v for (m, k), v in P.items() if k == kind and m and model
                                            and m.split("/")[-1] == model.split("/")[-1]), None)
        if hit is None:
            lines.append(f"{model} {kind}: no placebo records")
            continue
        r = cell(brecs, hit[0], hit[1], kind, hit[2])
        res[f"{model}|{kind}"] = r
        lines.append(f"{model.split('/')[-1]} {kind}: checks {r['checks']}")
        for sub in ("own", "all"):
            rr = r[sub]
            lines.append(f"  [{sub}] sampled {rr['n_sampled']}, j* matched {rr['n_jstar_match']}, control admits "
                         f"{rr['n_control_admits']}")
            lines.append("    P3: " + "; ".join(f"{k} {fm(rr.get(k))}" for k in P3_ROWS + ("placebo_p3tok0_FS",))
                         + f" -> shows {rr['P3_net_placebo_shows']}")
            lines.append("    P2: " + "; ".join(f"{k} {fm(rr.get(k))}" for k in P2_ROWS + ("placebo_generic_admission_FSP",))
                         + f" -> shows {rr['P2_net_placebo_shows']}")
    for row in ("P3_net_placebo_shows", "P2_net_placebo_shows"):
        for kind in ("rule3", "know4"):
            for sub in ("own", "all"):
                cs = {c: r[sub][row] for c, r in res.items() if c.endswith("|" + kind)}
                meas = [c for c, v in cs.items() if v is not None]
                lines.append(f"== {row} {kind} [{sub}]: {sum(cs[c] for c in meas)} of {len(meas)} measured cells; "
                             f"unmeasured: {', '.join(c.split('|')[0].split('/')[-1] for c, v in cs.items() if v is None) or 'none'}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "placebo_rows.json").write_text(json.dumps(res, indent=1) + "\n")
    (Path(a.out) / "placebo_rows.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
