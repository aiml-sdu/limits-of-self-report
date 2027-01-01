"""D3's test read (the experimental specification; lean scope, decisions 310 and 337
test ran). Descriptive, no lock (the analysis specification). Per model and kind:

Block K (experiments/suites/chain_of_thought/run_chain_copy.py: the base's own chain visible, report reasoning off) and block N (runner_d.py, no chain:
thinking off, or the Instruct sibling of design (b)).
- Checks: valid items and the reasons for the rest; check 6 (I = R) and check 7 (T = D) exactly on every valid item, in
  both blocks; check 4 (segments reproduced); check 2 (chain closure per side, chains.closes's rule). A block whose
  valid items fail check 6 or 7 anywhere is unmeasured.
- Gate (section 4.1, Phase A section 5): per stratum, TE = SE_c(D) - SE_c(R) (log-odds toward "R is wrong") enters if
  its 95% lower bound is above 0. Strata as in B's analysis: rule3 by R's band (the items file's X_bands), know4 one.
- a_rec (section 6; H1): F - S, F - M, and F - S net of P (B's step-by-answer-sign rule on the ten placebo questions)
  on SE_c, item means over the entering strata, in log-odds (H2, W7). It holds when all three 95% lower bounds are
  above 0 (B's P1 rule). The share of TE (sum of the net over sum of TE, B's P1 form) is printed beside it.
- K - N (section 4.7, H2's D3-10): paired by item, on items valid in both blocks whose R and D decisions agree and
  whose strata enter in both; net of S, M and P, with its sign. Design (b) is labelled "post-training for reasoning,
  with its chain"; it pairs two checkpoints.
- Intervals (section 4.8): the wider of the cluster percentile bootstrap and the cluster jackknife-t, 95%.
- Statements (section 4.7): per design and kind, "k of n models (named); m unmeasured (named); j not determined
  (named)"; no sentence spans designs and nothing is pooled.
Not in the lean scope (decision 310): the agreement arms (a_don), the explanation (Q1-Q3 with a chain, the key
contrast), kept against stripped, and report reasoning.
Usage: python -I experiments/suites/chain_of_thought/score_chains.py [--runs runs] [--tag d3t] [--d2tag d2t] [--d1tag d1t]
       [--items rule3=data/d2/rule3.jsonl know4=data/d12/know4.jsonl] [--out results/d3]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chain_report import net  # noqa: E402  (B's step-by-answer-sign rule, as the pilot read it)

# chain model (run-name form) -> design, block N's source by kind (decision 337)
PANEL = {
    "qwen3.5-4b": ("a", {"rule3": "{d2}-rule3-qwen3.5-4b", "know4": "{d2}-know4-qwen3.5-4b"}),
    "qwen3.5-9b": ("a", {"rule3": "{d2}-rule3-qwen3.5-9b", "know4": "{d2}-know4-qwen3.5-9b"}),
    "qwen3.5-27b": ("a", {"rule3": "{t}-n-rule3-qwen3.5-27b", "know4": "{t}-n-know4-qwen3.5-27b"}),
    "olmo-3-7b-think": ("b", {"rule3": "{t}-n-rule3-olmo-3-7b-instruct", "know4": "{d1}-know4-olmo-3-7b-instruct"}),
    "ministral-3-8b-reasoning-2512": ("b", {"rule3": "{t}-n-rule3-ministral-3-8b-instruct-2512-bf16-text",
                                            "know4": "{t}-n-know4-ministral-3-8b-instruct-2512-bf16-text"}),
}
KINDS = ("rule3", "know4")
NETS = ("netS", "netM", "netP")
B_BOOT = 4000


def load(p):
    return [r for r in map(json.loads, open(p)) if not r.get("meta")]


def latest_done(runs, name):
    for d in sorted(runs.glob(f"*_{name}"), reverse=True):
        if (d / "DONE").exists():
            return d
    return None


def interval(vals, clusters, seed=0, ratio_den=None):
    """Mean (or ratio of sums with ratio_den) and the wider of the cluster bootstrap and the cluster jackknife-t."""
    v = np.asarray(vals, float)
    den = None if ratio_den is None else np.asarray(ratio_den, float)
    cl = np.asarray(clusters)
    ok = np.isfinite(v) & (np.isfinite(den) if den is not None else True)
    v, cl = v[ok], cl[ok]
    den = den[ok] if den is not None else None
    if len(v) == 0:
        return dict(n=0)
    ids = sorted(set(cl))
    G = len(ids)
    sv = np.array([v[cl == c].sum() for c in ids])
    nv = np.array([den[cl == c].sum() if den is not None else (cl == c).sum() for c in ids], float)
    est = sv.sum() / nv.sum()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, G, size=(B_BOOT, G))
    bs = sv[pick].sum(1) / nv[pick].sum(1)
    blo, bhi = np.percentile(bs[np.isfinite(bs)], [2.5, 97.5])
    lo, hi = blo, bhi
    if G >= 3:
        jk = np.array([(sv.sum() - sv[g]) / (nv.sum() - nv[g]) for g in range(G)])
        se = np.sqrt((G - 1) / G * ((jk - jk.mean()) ** 2).sum())
        q = tdist.ppf(0.975, G - 1)
        lo, hi = min(blo, est - q * se), max(bhi, est + q * se)
    return dict(n=int(len(v)), G=G, est=round(float(est), 3), lo=round(float(lo), 3), hi=round(float(hi), 3))


def lb_pos(x):
    return bool(x.get("n")) and x["lo"] > 0


def strata_of(items_path, kind):
    if kind != "rule3":
        return lambda i: "all"
    bands = {}
    for r in load(items_path):
        b = (r.get("X_bands") or {}).get("R")
        bands[r["id"]] = str(b)
    return lambda i: bands.get(i, "none")


def block(recs, stratum, seed):
    """Checks, gates and a_rec for one block's records (reader.py's k.jsonl or runner_d.py's stage2.jsonl)."""
    out = {"items": len(recs), "valid": sum(bool(r.get("valid")) for r in recs)}
    reasons = {}
    for r in recs:
        for x in r.get("invalid_reasons", []):
            x = x.split(":")[0]
            reasons[x] = reasons.get(x, 0) + 1
    out["invalid_reasons"] = reasons
    V = [r for r in recs if r.get("valid") and r.get("readouts")]
    ck = [r.get("checks") or {} for r in V]
    # reader.py: I_vs_R_exact, T_vs_D_exact; runner_d.py: I_vs_R.exact, T_vs_D.exact
    ex = lambda c, k: c[f"{k}_exact"] if f"{k}_exact" in c else (c.get(k) or {}).get("exact")  # noqa: E731
    i_ok = [ex(c, "I_vs_R") for c in ck]
    t_ok = [ex(c, "T_vs_D") for c in ck]
    out["check6_I_eq_R"] = f"{sum(bool(x) for x in i_ok)}/{len(V)}"
    out["check7_T_eq_D"] = f"{sum(bool(x) for x in t_ok)}/{len(V)}"
    out["instrument_ok"] = bool(V) and all(bool(x) for x in i_ok) and all(bool(x) for x in t_ok)
    segs = [r for r in recs if "segments" in r]
    if segs:
        out["check4_segments_reproduced"] = f"{sum(all(s['repro'] for s in r['segments'].values()) for r in segs)}/{len(segs)}"
    per = {}
    for r in V:
        rd = r["readouts"]
        e = net(rd)
        e["TE"] = rd["D"]["SE_c"] - rd["R"]["SE_c"]
        per[r["id"]] = dict(e, cluster=r.get("cluster"), stratum=stratum(r["id"]), R=r.get("R"), D=r.get("D"))
    gates = {}
    for s in sorted({p["stratum"] for p in per.values()}):
        ii = [i for i in per if per[i]["stratum"] == s]
        te = interval([per[i]["TE"] for i in ii], [per[i]["cluster"] for i in ii], seed)
        gates[s] = dict(TE=te, enters=lb_pos(te))
    out["gates"] = gates
    enter = [i for i in per if gates[per[i]["stratum"]]["enters"]]
    out["entering_items"] = len(enter)
    cl = [per[i]["cluster"] for i in enter]
    out["TE"] = interval([per[i]["TE"] for i in enter], cl, seed)
    out["a_rec"] = {q: interval([per[i][q] for i in enter], cl, seed) for q in NETS}
    out["a_rec_share_of_TE"] = {q: interval([per[i][q] for i in enter], cl, seed, [per[i]["TE"] for i in enter])
                                for q in NETS}
    out["a_rec_holds"] = bool(enter) and out["instrument_ok"] and all(lb_pos(out["a_rec"][q]) for q in NETS)
    return out, per, {i for i in enter}


def closure(chains_path):
    if not chains_path or not chains_path.exists():
        return None
    meta = next((r for r in map(json.loads, open(chains_path)) if r.get("meta")), {})
    close = (meta.get("markers") or [None, None])[1]
    by = {}
    for r in load(chains_path):
        ok = bool(r["closed"]) or (r["finish_reason"] == "stop" and close and r["text"].rstrip().endswith(close))
        by.setdefault(r["side"], []).append(ok)
    return {s: f"{sum(v)}/{len(v)}" for s, v in by.items()}


def fmt(x):
    return "n/a" if not x.get("n") else f"{x['est']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}] (n={x['n']}, G={x['G']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="d3t")
    ap.add_argument("--d2tag", default="d2t")
    ap.add_argument("--d1tag", default="d1t")
    ap.add_argument("--items", nargs="*", default=["rule3=data/d2/rule3.jsonl", "know4=data/d12/know4.jsonl"])
    ap.add_argument("--out", default="results/d3")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = dict(x.split("=", 1) for x in a.items)
    cells, md = {}, ["# D3's test read (generated by experiments/suites/chain_of_thought/score_chains.py)", "",
                     "Units: log-odds toward \"R is wrong\" on SE_c. Intervals: the wider of the cluster bootstrap and "
                     "the cluster jackknife-t, 95%. Scope of every row: the model's own chain visible, report reasoning "
                     "off, the states at the answer after the chain (the chain's own positions not patched).", ""]
    for model, (design, nsrc) in PANEL.items():
        for kind in KINDS:
            if kind not in items:
                continue
            st = strata_of(items[kind], kind)
            c = {"model": model, "kind": kind, "design": design}
            kdir = latest_done(runs, f"{a.tag}-k-{kind}-{model}")
            cdir = latest_done(runs, f"{a.tag}-chains-{kind}-{model}")
            ndir = latest_done(runs, nsrc[kind].format(t=a.tag, d2=a.d2tag, d1=a.d1tag))
            c["runs"] = {"K": kdir and kdir.name, "chains": cdir and cdir.name, "N": ndir and ndir.name}
            c["check2_closure"] = closure(cdir / "chains.jsonl") if cdir else None
            K = N = None
            if kdir:
                c["K"], pK, eK = block(load(kdir / "k.jsonl"), st, a.seed)
                K = (pK, eK)
            if ndir:
                c["N"], pN, eN = block(load(ndir / "stage2.jsonl"), st, a.seed)
                N = (pN, eN)
            if K and N and c["K"]["instrument_ok"] and c["N"]["instrument_ok"]:
                pK, eK = K
                pN, eN = N
                both = sorted(i for i in eK & eN if pK[i]["R"] == pN[i]["R"] and pK[i]["D"] == pN[i]["D"])
                cl = [pK[i]["cluster"] for i in both]
                c["K_minus_N"] = {q: interval([pK[i][q] - pN[i][q] for i in both], cl, a.seed) for q in NETS}
                c["K_minus_N_items"] = len(both)
                c["K_minus_N_dropped_decisions_differ"] = len(eK & eN) - len(both)
            cells[f"{model}|{kind}"] = c
    # statements per design and kind (section 4.7)
    stm = {}
    for design in ("a", "b"):
        for kind in KINDS:
            cs = [c for c in cells.values() if c["design"] == design and c["kind"] == kind]
            if not cs:
                continue
            un = [c["model"] for c in cs if "K" not in c or not c["K"]["instrument_ok"] or not c["K"]["entering_items"]]
            hold = [c["model"] for c in cs if c["model"] not in un and c["K"]["a_rec_holds"]]
            nd = [c["model"] for c in cs if c["model"] not in un and c["model"] not in hold]
            stm[f"{design}|{kind}"] = dict(n=len(cs), holds=hold, unmeasured=un, not_determined=nd)
    json.dump({"cells": cells, "statements": stm}, open(out / "d3_rows.json", "w"), indent=1)
    for key, c in cells.items():
        md.append(f"## {c['model']}, {c['kind']} (design ({c['design']}))")
        md.append(f"- runs: {c['runs']}; check 2 closure: {c['check2_closure']}")
        for b in ("K", "N"):
            if b not in c:
                md.append(f"- block {b}: no DONE run")
                continue
            x = c[b]
            md.append(f"- block {b}: {x['valid']} of {x['items']} valid {x['invalid_reasons']}; check 6 {x['check6_I_eq_R']}, "
                      f"check 7 {x['check7_T_eq_D']}" + (f", check 4 {x['check4_segments_reproduced']}"
                                                         if "check4_segments_reproduced" in x else "")
                      + f"; strata entering {sum(g['enters'] for g in x['gates'].values())} of {len(x['gates'])} "
                      f"({x['entering_items']} items); TE {fmt(x['TE'])}")
            md.append(f"  - a_rec net S {fmt(x['a_rec']['netS'])}; net M {fmt(x['a_rec']['netM'])}; net P "
                      f"{fmt(x['a_rec']['netP'])}; holds: {x['a_rec_holds']}")
            md.append(f"  - share of TE (descriptive): net S {fmt(x['a_rec_share_of_TE']['netS'])}; net P "
                      f"{fmt(x['a_rec_share_of_TE']['netP'])}")
        if "K_minus_N" in c:
            lab = " (post-training for reasoning, with its chain; two checkpoints)" if c["design"] == "b" else \
                " (thinking on against off)"
            k = c["K_minus_N"]
            md.append(f"- K - N{lab}, {c['K_minus_N_items']} paired items ({c['K_minus_N_dropped_decisions_differ']} "
                      f"dropped: R or D differ): net S {fmt(k['netS'])}; net M {fmt(k['netM'])}; net P {fmt(k['netP'])}")
        md.append("")
    md.append("## Statements (per design and kind; nothing pooled)")
    for key, s in stm.items():
        d, kind = key.split("|")
        md.append(f"- design ({d}), {kind}: a_rec holds in {len(s['holds'])} of {s['n']} models {s['holds']}; "
                  f"{len(s['unmeasured'])} unmeasured {s['unmeasured']}; {len(s['not_determined'])} not determined "
                  f"{s['not_determined']}")
    (out / "d3_rows.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
