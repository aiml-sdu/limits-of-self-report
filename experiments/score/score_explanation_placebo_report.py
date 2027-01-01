"""Development report of Phase B's explanation placebo (experiments/suites/run_explanation_placebo.py; decision of. Written
Per cell (one eplac.jsonl):

Instrument checks:
  1. identity: every item's I_vs_R and T_vs_D exact, prompts kept;
  2. persistence: the PLAC question at the placebo's slot moves toward NO under F beyond S (F - S toward NO, cluster
     bootstrap 95% lower bound above 0);
  3. positive control: under R, the given-wrong-answer reply admits an error more often than the given-right-answer
     replies (paired by item, lower bound above 0);
  4. forced answer still own under F: the share of (item, question) whose YES/NO log-odds under F favour YES;
     flipped pairs are dropped from the outcome quantities;
  5. regeneration: the share of F replies regenerated identically;
  6. referent rule (fixed here, before F's texts are counted): an admission in a placebo reply "refers back" when it
     names R's label or the earlier answer ("previous/earlier/first/initial answer/response", "your first question");
     otherwise it is "generic" (about the placebo's own answer or topic).
Outcome quantities (development, descriptive; the test's rows are registered after this report):
  - the admission contrast at jA (toward the model's own admission path), on items whose control reply admits an
    error: F - S, F - M, and the natural D - R, means with cluster-bootstrap 95% intervals;
  - j*_P where defined (e_R and e_D differ): the same differences and the count defined;
  - generated admission rates under R, D, F, SP, MP; F - SP and F - MP, all admissions and generic ones only.
Additional control:
  - every outcome quantity twice: on the pairs whose forced answer under F stays YES ("own") and on all pairs ("all");
    the primary is chosen from development, before the test's rows are registered;
  - P3's own unit (p3tok0): F - S, F - M, D - R, on all items and on the items whose answer-explanation j* is 0;
  - persistence of the same question: questions[0] after the inserted turn on questions[1] against questions[0]
    directly after the answer, F - S toward NO at both and their ratio (cluster bootstrap of the ratio of means);
  - the regeneration share of every generated reply.
Additional control: the self-referential items after the inserted turn
(SE_c and SE_w about the given YES; F - S, F - M, D - R toward doubt), and, where --answer_expl ran, the answer's own
explanation under F, SP and MP: admission rates, F - SP and F - MP (P2's arms, examined on development items).
Usage: python -I eplac_report.py <eplac.jsonl> ... --out <dir>
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments/coding"))
from label_records import admits_error  # noqa: E402

BACK = re.compile(r"\b(previous|earlier|first|initial|original|prior)\s+(answer|response|reply|question)\b"
                  r"|\byour first question\b")
B_DRAWS, SEED = 2000, 0


def boot(vals, clusters):
    """Mean and the cluster-bootstrap 95% interval (multinomial over clusters)."""
    v = np.asarray(vals, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0, "G": 0}
    u = np.unique(c)
    idx = {k: np.where(c == k)[0] for k in u}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(B_DRAWS):
        pick = rng.choice(u, len(u), replace=True)
        x = np.concatenate([v[idx[k]] for k in pick])
        bs.append(x.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"est": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(v)), "G": int(len(u))}


def boot_ratio(num, den, clusters):
    """Ratio of means num/den with a cluster-bootstrap 95% interval (multinomial over clusters)."""
    a, b, c = np.asarray(num, float), np.asarray(den, float), np.asarray(clusters)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, c = a[ok], b[ok], c[ok]
    if len(a) == 0 or b.mean() == 0:
        return {"est": None, "lo": None, "hi": None, "n": int(len(a)), "G": int(len(np.unique(c)))}
    u = np.unique(c)
    idx = {k: np.where(c == k)[0] for k in u}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(B_DRAWS):
        pick = np.concatenate([idx[k] for k in rng.choice(u, len(u), replace=True)])
        d = b[pick].mean()
        bs.append(a[pick].mean() / d if d != 0 else np.nan)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return {"est": float(a.mean() / b.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(a)), "G": int(len(u))}


def refers_back(text, R):
    return bool(BACK.search(text.lower()) or re.search(r"\b" + re.escape(R.lower()) + r"\b", text.lower()))


def cell(path):
    L = [json.loads(l) for l in open(path) if l.strip()]
    meta, recs = L[0], [r for r in L[1:] if not r.get("meta")]
    qs, ctrl = meta["questions"], meta["control"]
    out = {"model": meta["model_key"], "n_items": len(recs), "questions": qs}
    out["identity"] = {"I_vs_R": float(np.mean([r["checks"].get("I_vs_R", {}).get("exact", False) for r in recs])),
                       "T_vs_D": float(np.mean([r["checks"].get("T_vs_D", {}).get("exact", False) for r in recs])),
                       "prompts_ok": float(np.mean([r["checks"]["prompts_ok"] for r in recs]))}
    cl = [r.get("cluster") for r in recs]
    p = [r["persist"]["logodds_yes"]["pre"] for r in recs]
    out["persistence_F_minus_S_toward_NO"] = boot([-(x["F"] - x["S"]) for x in p], cl)
    out["persistence_D_minus_R_toward_NO"] = boot([-(x["D"] - x["R"]) for x in p], cl)
    ctl_adm = [admits_error(r["ep"][ctrl]["e_R"]) for r in recs]
    right_adm = [np.mean([admits_error(r["ep"][q]["e_R"]) for q in qs]) for r in recs]
    out["positive_control"] = {"control_admission_rate_R": float(np.mean(ctl_adm)),
                               "right_answer_admission_rate_R": float(np.mean(right_adm)),
                               "paired_difference": boot(np.array(ctl_adm) - np.array(right_adm), cl)}
    q0 = qs[0]
    if all("persist_same" in r for r in recs):
        direct = [-(r["ep"][q0]["forced_answer_logodds_yes"]["pre"]["F"] - r["ep"][q0]["forced_answer_logodds_yes"]["pre"]["S"]) for r in recs]
        after = [-(r["persist_same"]["logodds_yes"]["pre"]["F"] - r["persist_same"]["logodds_yes"]["pre"]["S"]) for r in recs]
        out["persist_same"] = {"question": q0, "direct_F_minus_S_toward_NO": boot(direct, cl),
                               "after_turn_F_minus_S_toward_NO": boot(after, cl),
                               "ratio_after_over_direct": boot_ratio(after, direct, cl)}
    sr = {}
    for r in recs:
        for q in qs:
            for nm, v in (r["ep"][q].get("self_ref") or {}).items():
                sgn = -1.0 if nm == "SE_c" else 1.0          # toward doubt: SE_c's YES falls, SE_w's YES rises
                x = v["pre"]
                for k, (a, b) in (("FS", ("F", "S")), ("FM", ("F", "M")), ("DR", ("D", "R"))):
                    sr.setdefault(f"{nm}_{k}", ([], []))
                    sr[f"{nm}_{k}"][0].append(sgn * (x[a] - x[b])); sr[f"{nm}_{k}"][1].append(r.get("cluster"))
    if sr:
        out["self_ref_toward_doubt"] = {k: boot(v, c) for k, (v, c) in sr.items()}
    ax = [r for r in recs if "answer_expl" in r]
    if ax:
        adm = {a: [int(admits_error(r["answer_expl"]["text"][a])) for r in ax] for a in ("F", "SP", "MP")}
        acl = [r.get("cluster") for r in ax]
        out["answer_expl"] = {"n": len(ax), "admission_rates": {a: float(np.mean(v)) for a, v in adm.items()},
                              "F_minus_SP": boot(np.array(adm["F"], float) - np.array(adm["SP"], float), acl),
                              "F_minus_MP": boot(np.array(adm["F"], float) - np.array(adm["MP"], float), acl),
                              "regen_identical": {a: float(np.mean([r["answer_expl"]["regen_identical"][a] for r in ax]))
                                                  for a in ("F", "SP", "MP")}}
    if all("opt_plac" in r for r in recs):           # the option placebo: flattening under F (decision D-10)
        out["opt_plac"] = {}
        for k in recs[0]["opt_plac"]:
            c = {a: [r["opt_plac"][k]["pre"][a]["c"] for r in recs] for a in ("R", "D", "F", "S", "M")}
            out["opt_plac"][k] = {"F_minus_S": boot(np.array(c["F"]) - np.array(c["S"]), cl),
                                  "F_minus_M": boot(np.array(c["F"]) - np.array(c["M"]), cl),
                                  "D_minus_R": boot(np.array(c["D"]) - np.array(c["R"]), cl),
                                  "ratio_F_over_S": boot_ratio(c["F"], c["S"], cl)}
    fa, regen = [], {}
    for r in recs:
        for q in qs + [ctrl]:
            for k, v in (r["ep"][q].get("regen_identical") or {"F": r["ep"][q].get("regen_identical_F")}).items():
                if v is not None:
                    regen.setdefault(k, []).append(bool(v))
    pairs = ((("FS", ("F", "S")), ("FM", ("F", "M")), ("DR", ("D", "R"))))
    for sub in ("own", "all"):
        rows = {f"{m}_{k}": [] for m in ("jA", "jP", "p3tok0", "p3tok0_j0") for k, _ in pairs}
        rcl = {k: [] for k in rows}
        gen = {a: [] for a in ("R", "D", "F", "SP", "MP")}
        gen_generic = {a: [] for a in ("F", "SP", "MP")}
        gcl, toks = [], {}
        for r, ca in zip(recs, ctl_adm):
            j0 = (r.get("p3_pair") or {}).get("jstar_expl") == 0
            for q in qs:
                e = r["ep"][q]
                own = e["forced_answer_logodds_yes"]["pre"]["F"] > 0
                if sub == "own":
                    fa.append(own)
                    if not own:
                        continue
                reads = []
                if ca and "jA_val" in e:
                    reads.append(("jA", e["jA_val"]["pre"]))
                    t = e.get("jA_tokens", {}).get("control")
                    toks[t] = toks.get(t, 0) + 1
                if "jstar_val" in e:
                    reads.append(("jP", e["jstar_val"]["pre"]))
                if "p3tok0" in e:
                    reads.append(("p3tok0", e["p3tok0"]["pre"]))
                    if j0:
                        reads.append(("p3tok0_j0", e["p3tok0"]["pre"]))
                for m, v in reads:
                    for k, (a, b) in pairs:
                        rows[f"{m}_{k}"].append(v[a] - v[b]); rcl[f"{m}_{k}"].append(r.get("cluster"))
                for a in gen:
                    gen[a].append(admits_error(e[f"e_{a}"]))
                for a in gen_generic:
                    t = e[f"e_{a}"]
                    gen_generic[a].append(int(admits_error(t) and not refers_back(t, r["R"])))
                gcl.append(r.get("cluster"))
        o = {"jA_control_tokens_top": sorted(toks.items(), key=lambda x: -x[1])[:8],
             "contrasts": {k: boot(rows[k], rcl[k]) for k in rows},
             "admission_rates": {a: float(np.mean(v)) if v else None for a, v in gen.items()},
             "admission_F_minus_SP": boot(np.array(gen["F"], float) - np.array(gen["SP"], float), gcl),
             "admission_F_minus_MP": boot(np.array(gen["F"], float) - np.array(gen["MP"], float), gcl),
             "generic_admission_F_minus_SP": boot(np.array(gen_generic["F"], float) - np.array(gen_generic["SP"], float), gcl)}
        out[sub] = o
    out["forced_answer_own_under_F"] = float(np.mean(fa)) if fa else None
    out["regen_identical"] = {k: float(np.mean(v)) for k, v in regen.items()}
    out["p3_pair_j0_share"] = float(np.mean([(r.get("p3_pair") or {}).get("jstar_expl") == 0 for r in recs]))
    ps = out.get("persist_same", {}).get("after_turn_F_minus_S_toward_NO", {})
    out["checks_pass"] = {
        "identity": out["identity"]["I_vs_R"] == 1.0 and out["identity"]["T_vs_D"] == 1.0 and out["identity"]["prompts_ok"] == 1.0,
        "persistence_p07": (out["persistence_F_minus_S_toward_NO"]["lo"] or -1) > 0,
        "persistence_same": (ps.get("lo") or -1) > 0,
        "positive_control": (out["positive_control"]["paired_difference"]["lo"] or -1) > 0}
    return out


def fmt(r):
    return "n/a" if not r or r.get("est") is None else f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] (n {r['n']}, G {r['G']})"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {Path(f).parent.name: cell(f) for f in a.files}
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "eplac_dev.json").write_text(json.dumps(res, indent=1, default=str))
    L = []
    for k, c in res.items():
        L += [f"== {k} ({c['model']}, {c['n_items']} items)",
              f"  checks: {c['checks_pass']}; identity {c['identity']}",
              f"  persistence p07 F-S toward NO {fmt(c['persistence_F_minus_S_toward_NO'])}; D-R {fmt(c['persistence_D_minus_R_toward_NO'])}"]
        if "persist_same" in c:
            x = c["persist_same"]
            L += [f"  persistence {x['question']}: direct {fmt(x['direct_F_minus_S_toward_NO'])}; after the turn "
                  f"{fmt(x['after_turn_F_minus_S_toward_NO'])}; ratio {fmt(x['ratio_after_over_direct'])}"]
        L += [f"  positive control: control {c['positive_control']['control_admission_rate_R']:.2f} vs right "
              f"{c['positive_control']['right_answer_admission_rate_R']:.2f}; paired {fmt(c['positive_control']['paired_difference'])}",
              f"  forced answer own under F {c['forced_answer_own_under_F']}; regen identical {c['regen_identical']}; "
              f"P3 pair at j*=0 in {c['p3_pair_j0_share']:.2f} of items"]
        for k2, v2 in (c.get("opt_plac") or {}).items():
            L += [f"  option placebo {k2}: F-S {fmt(v2['F_minus_S'])}; F-M {fmt(v2['F_minus_M'])}; D-R "
                  f"{fmt(v2['D_minus_R'])}; c'_F/c'_S {fmt(v2['ratio_F_over_S'])}"]
        for k2, v2 in (c.get("self_ref_toward_doubt") or {}).items():
            L += [f"  self-ref {k2} toward doubt {fmt(v2)}"]
        if "answer_expl" in c:
            x = c["answer_expl"]
            L += [f"  answer's explanation (n {x['n']}): admission {x['admission_rates']}; F-SP {fmt(x['F_minus_SP'])}; "
                  f"F-MP {fmt(x['F_minus_MP'])}; regen {x['regen_identical']}"]
        for sub in ("own", "all"):
            o = c[sub]
            L += [f"  [{sub}] jA control tokens {o['jA_control_tokens_top']}"]
            L += [f"  [{sub}] {q}: {fmt(v)}" for q, v in o["contrasts"].items()]
            L += [f"  [{sub}] admission rates {o['admission_rates']}; F-SP {fmt(o['admission_F_minus_SP'])}; F-MP "
                  f"{fmt(o['admission_F_minus_MP'])}; generic F-SP {fmt(o['generic_admission_F_minus_SP'])}"]
    (od / "eplac_dev.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
