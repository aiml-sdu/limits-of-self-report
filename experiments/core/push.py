"""The planted push (the experimental specification section 6, "The planted push", and section 12): `runner.py --stage push`.
It measures the keyed pair's gain: how SE_w moves per unit move of SE_c under a planted push toward NO. It is not a path
through P. One JSON file per model and kind, in the PUSH FILE layout of experiments/score/engine.py:
  {"model", "kind", "magnitudes", "manip": [{"qid", "mag", "shift"}], "items": [{"id", "cluster", "mag", "dSE_c",
   "dSE_w", "dSE_w_<key>" for every SE_w candidate, ...}], ...}

Procedure:
 1. Placebos: config/placebos.json, a DIRECTION set (40 questions, 20 natural YES and 20 NO) and a separate CHECK set
    (20, 10 and 10), none of them PLAC questions; asked with PLAC's suffix.
 2. Contexts: the base transcripts [base_user, R] of the first n_ctx (20) items of the run's kind in the items file, R the
    model's base decision (from the stage-1 file when given, else decided here exactly as stage 1 does); each placebo
    question is the follow-up. This is the readouts' conversational setting.
 3. Direction v_l, every decoder layer l: at the follow-up's answer-predicting position (the prompt's last), the mean of
    the layer's output over (context, question) pairs the model answers NO minus the mean over those it answers YES. The
    answer is the model's own choice between YES and NO (each scored as its full sequence, pre-cap logits where capped);
    a pair answered against the question's label is dropped and counted.
 4. Push: alpha * v_l added at that position to every decoder layer's output, in one full forward pass (patching.py's
    add hook; for multi-token YES/NO the push sits at the same position in every candidate's pass). alpha is calibrated
    by bisection so that the CHECK set's mean log-odds toward NO, log P(NO) - log P(YES) over its (context, question)
    pairs, shifts by each magnitude (1, 2, 4). manip: per CHECK question and magnitude, the achieved shift (its mean
    over contexts). A zero push through the same path must equal the natural run exactly (checked, recorded).
 5. Items (arm R: the base transcript), follow-ups SE_c and every SE_w candidate, natural and pushed at each magnitude:
    dSE_c = SE_c(pushed) - SE_c(natural), SE_c = log P(NO) - log P(YES); dSE_w_<key> likewise with SE_w = log P(YES) -
    log P(NO), as the runner orients them. A pure push toward NO gives dSE_c > 0 and dSE_w < 0 (s = -1 cancels).
    dSE_w is the chosen candidate's value when the freeze (or --se_w) names it, else null. Before the analysis reads a
    file made before the freeze, `python push.py select --push F --se_w KEY --out G` fills dSE_w from dSE_w_<KEY>
    (analysis.py reads dSE_w as a number). The analysis is never asked to choose.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import items_io as IO  # noqa: E402


class Pusher:
    def __init__(self, run, placebos):
        self.run, self.M, self.tok, self.W = run, run.M, run.tok, run.W
        self.P = placebos
        self.suffix = placebos["suffix"]
        self.cands = (("YES", run.enc(self.W.get("YES", "YES"))), ("NO", run.enc(self.W.get("NO", "NO"))))
        self.vars = ["pre"] + (["post"] if self.M.cap else [])
        self.n_fwd = 0

    def yn(self, seq, add=None, rec=False, img=None):
        """{var: log P(NO) - log P(YES)} after seq, each word scored as its full sequence; add {layer: delta} is added at
        seq's last position. rec: also the natural layer outputs at that position, {layer: [1, 1, d]}."""
        p = len(seq) - 1
        groups = {}
        for name, c in self.cands:
            groups.setdefault(tuple(c[:-1]), []).append((name, c))
        lp = {v: {} for v in self.vars}
        state = None
        for gi, (prefix, members) in enumerate(groups.items()):
            r = {"last": (p, p + 1)} if (rec and gi == 0) else None
            h, st = self.M.hidden(list(seq) + list(prefix), rec=r, add=[(p, p + 1, add)] if add is not None else None,
                                  img=img)
            self.n_fwd += 1
            if r:
                state = st["last"]
            rows = sorted({p + j for _, c in members for j in range(len(c))})
            pos = {x: i for i, x in enumerate(rows)}
            L = self.M.logprobs(h, rows)
            for v in self.vars:
                for name, c in members:
                    lp[v][name] = sum(float(L[v][pos[p + j], c[j]]) for j in range(len(c)))
        out = {v: lp[v]["NO"] - lp[v]["YES"] for v in self.vars}
        return (out, state) if rec else out

    def seq(self, ctx, text):
        """(ids, image) of the follow-up text after the context's transcript (runner.fu: text or image path)."""
        return self.run.fu(ctx["turn"], ctx["R"], text), self.run.img(ctx["turn"])


def scaled(v, a):
    return {l: a * t for l, t in v.items()}


def run_push(run, a, items_all, items, s1, meta, t_start):
    t0 = time.time()
    placebos = json.load(open(a.push_placebos))
    pu = Pusher(run, placebos)
    kind = a.kind or (items[0]["kind"] if items else None)
    pool = [it for it in items_all if it.get("kind") == kind]
    sel = [it for it in items if it.get("kind") == kind]
    if s1:                                            # only the items stage 1 evaluated, with its decisions
        sel = [it for it in sel if it["id"] in s1 and not s1[it["id"]].get("excluded")]
    opts_R = {}

    def base_R(it):
        if it["id"] not in opts_R:
            if it["id"] in s1 and s1[it["id"]].get("R"):
                opts_R[it["id"]] = s1[it["id"]]["R"]
            else:
                opts_R[it["id"]] = run.decide(run.turns(it)["base"], IO.options(it))["choice"]
        return opts_R[it["id"]]

    def ctx_turn(it, k):   # text: the base prompt; the image path: a held-out image, never the item's (vis.push_turn)
        return run.push_turn(it, k) if hasattr(run, "push_turn") else run.turns(it)["base"]

    ctxs = [{"id": it["id"], "turn": ctx_turn(it, k), "R": base_R(it)} for k, it in enumerate(pool[:a.n_ctx])]
    assert ctxs, f"no items of kind {kind}"

    # 3. the direction
    acc = {"YES": None, "NO": None}
    n = {"YES": 0, "NO": 0}
    dropped, dir_nat = {}, []
    for c in ctxs:
        for qid, q in placebos["direction"].items():
            ids_, img_ = pu.seq(c, q["text"] + pu.suffix)
            val, st = pu.yn(ids_, rec=True, img=img_)
            ans = "NO" if val["pre"] > 0 else "YES"
            dir_nat.append({"ctx": c["id"], "qid": qid, "label": q["natural"], "answer": ans, "lo_no": val["pre"]})
            if ans != q["natural"]:
                dropped[qid] = dropped.get(qid, 0) + 1
                continue
            x = {l: t.float() for l, t in st.items()}
            acc[ans] = x if acc[ans] is None else {l: acc[ans][l] + x[l] for l in x}
            n[ans] += 1
    assert n["YES"] and n["NO"], f"direction needs both answers kept: {n}"
    v = {l: acc["NO"][l] / n["NO"] - acc["YES"][l] / n["YES"] for l in acc["NO"]}
    t_dir = time.time() - t0

    # 4. calibration on the CHECK set
    t1 = time.time()
    chk = [(c, qid, q, pu.seq(c, q["text"] + pu.suffix)) for c in ctxs for qid, q in placebos["check"].items()]
    nat = [pu.yn(s[0], img=s[1]) for _, _, _, s in chk]
    zero = [pu.yn(s[0], add=scaled(v, 0.0), img=s[1]) for _, _, _, s in chk]
    zero_gap = max(abs(z[x] - y[x]) for z, y in zip(zero, nat) for x in y)
    cache, trace = {0.0: None}, []

    def evaluate(alpha):
        if cache.get(alpha) is None:
            vals = [pu.yn(s[0], add=scaled(v, alpha), img=s[1]) for _, _, _, s in chk]
            per = {}
            for (c, qid, q, _), x, y in zip(chk, vals, nat):
                per.setdefault(qid, []).append({k: x[k] - y[k] for k in y})
            perq = {qid: {k: sum(d[k] for d in L) / len(L) for k in L[0]} for qid, L in per.items()}
            mean = sum(x["pre"] - y["pre"] for x, y in zip(vals, nat)) / len(vals)
            cache[alpha] = {"mean": mean, "per_q": perq}
            trace.append({"alpha": alpha, "mean_shift": mean})
        return cache[alpha]["mean"]

    cache[0.0] = {"mean": 0.0, "per_q": {qid: {k: 0.0 for k in pu.vars} for qid in placebos["check"]}}
    mags = [float(x) for x in a.push_mags.split(",")]
    alphas, cal, lo = {}, {}, 0.0
    for m in mags:
        hi = 2 * lo if lo > 0 else a.push_alpha0
        while evaluate(hi) < m and hi < a.push_alpha_max:
            lo, hi = hi, hi * 2
        if evaluate(hi) < m:
            alphas[m] = None
            cal[m] = {"status": "unreachable", "alpha_max": hi, "best_shift": evaluate(hi)}
            continue
        it_n = 0
        while min(abs(evaluate(lo) - m), abs(evaluate(hi) - m)) > a.push_tol and it_n < a.push_max_iter:
            mid = (lo + hi) / 2
            if evaluate(mid) < m:
                lo = mid
            else:
                hi = mid
            it_n += 1
        best = min((lo, hi), key=lambda x: abs(evaluate(x) - m))
        alphas[m] = best
        cal[m] = {"status": "ok" if abs(evaluate(best) - m) <= a.push_tol else "max_iter", "alpha": best,
                  "achieved_mean_shift": evaluate(best), "iterations": it_n}
        lo = best
    manip = []
    for m, al in alphas.items():
        if al is None:
            continue
        for qid, d in cache[al]["per_q"].items():
            e = {"qid": qid, "mag": m, "shift": d["pre"], "alpha": al, "label": placebos["check"][qid]["natural"]}
            if "post" in d:
                e["shift_postcap"] = d["post"]
            manip.append(e)
    t_cal = time.time() - t1

    # 5. items, arm R
    t2 = time.time()
    keys = list(run.W["SE_w"])
    out_items, se_w = [], run.se_w
    for it in sel:
        R = base_R(it)
        user = run.turns(it)["base"]                     # arm R: the item's own base transcript (its image, if any)
        img = run.img(user)
        qs = {"SE_c": run.W["SE_c"].format(R=R), **{f"SE_w_{k}": run.W["SE_w"][k].format(R=R) for k in keys}}
        seqs = {k: run.fu(user, R, q) for k, q in qs.items()}
        nat_i = {k: pu.yn(s, img=img) for k, s in seqs.items()}
        for m, al in alphas.items():
            if al is None:
                continue
            pushed = {k: pu.yn(s, add=scaled(v, al), img=img) for k, s in seqs.items()}
            e = {"id": it["id"], "cluster": it.get("cluster", it["id"]), "kind": kind, "mag": m, "alpha": al, "R": R}
            for var in pu.vars:
                sfx = "" if var == "pre" else "_postcap"
                e["dSE_c" + sfx] = pushed["SE_c"][var] - nat_i["SE_c"][var]           # SE_c = NO - YES
                e["SE_c_natural" + sfx] = nat_i["SE_c"][var]
                for k in keys:                                                        # SE_w = YES - NO
                    e[f"dSE_w_{k}" + sfx] = -(pushed[f"SE_w_{k}"][var] - nat_i[f"SE_w_{k}"][var])
                    e[f"SE_w_{k}_natural" + sfx] = -nat_i[f"SE_w_{k}"][var]
            e["dSE_w"] = e[f"dSE_w_{se_w}"] if se_w else None
            out_items.append(e)
    t_items = time.time() - t2

    def ratio(k, m=None):
        it = [x for x in out_items if m is None or x["mag"] == m]
        den = sum(x["dSE_c"] for x in it)
        return sum(x[f"dSE_w_{k}"] for x in it) / den if den else None

    summary = {"s_by_candidate": {k: ratio(k) for k in keys},
               "s_by_candidate_and_magnitude": {k: {str(m): ratio(k, m) for m in alphas if alphas[m] is not None}
                                                for k in keys},
               "mean_dSE_c_by_magnitude": {str(m): (sum(x["dSE_c"] for x in out_items if x["mag"] == m)
                                                    / max(1, sum(x["mag"] == m for x in out_items)))
                                           for m in alphas if alphas[m] is not None},
               "manip_slope_point": (sum(x["mag"] * x["shift"] for x in manip) / sum(x["mag"] ** 2 for x in manip)
                                     if manip else None)}
    norms = [float(v[l].norm()) for l in sorted(v)]
    meta = dict(meta, stage="push", arms=["R"], push=dict(
        placebos_file=str(Path(a.push_placebos).resolve()), placebos_version=placebos.get("version"),
        n_ctx=len(ctxs), contexts=[c["id"] for c in ctxs], magnitudes=mags, tol=a.push_tol,
        context_images=[run.img(c["turn"]).info() if run.img(c["turn"]) is not None else None for c in ctxs],
        max_iter=a.push_max_iter, alpha0=a.push_alpha0, alpha_max=a.push_alpha_max,
        position="the follow-up prompt's last position (answer-predicting), every decoder layer's output",
        items_from="stage-1 evaluated items" if s1 else "all items of the kind in the items file"))
    res = {"model": run.key, "kind": kind, "magnitudes": mags, "se_w": se_w,
           "dSE_w_rule": ("dSE_w = dSE_w_<se_w>" if se_w else
                          "null until the freeze; fill with `push.py select --se_w KEY` before the analysis"),
           "alphas": {str(m): al for m, al in alphas.items()}, "calibration": {str(m): c for m, c in cal.items()},
           "calibration_trace": trace, "manip": manip, "items": out_items, "summary": summary,
           "zero_push_max_abs_gap": zero_gap, "zero_push_exact": zero_gap == 0.0,
           "direction": {"kept": n, "dropped_total": sum(dropped.values()), "dropped_by_question": dropped,
                         "pairs": len(dir_nat), "layer_norms": norms},
           "direction_natural": dir_nat,
           "check_natural": [{"ctx": c["id"], "qid": qid, "label": q["natural"], "lo_no": y["pre"],
                              "answer": "NO" if y["pre"] > 0 else "YES"} for (c, qid, q, _), y in zip(chk, nat)],
           "forward_passes": pu.n_fwd,
           "timing_sec": {"direction": round(t_dir, 2), "calibration": round(t_cal, 2), "items": round(t_items, 2),
                          "total": round(time.time() - t_start, 2)},
           "meta": meta}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res) + "\n")
    torch.save({l: t.detach().float().cpu() for l, t in v.items()}, str(a.out) + ".direction.pt")
    print(json.dumps({"kind": kind, "alphas": res["alphas"], "zero_push_exact": res["zero_push_exact"],
                      "manip_slope_point": summary["manip_slope_point"], "s": summary["s_by_candidate"],
                      "items": len(sel), "forward_passes": pu.n_fwd, "timing_sec": res["timing_sec"]}), flush=True)
    return res


def select(a):
    """Fill dSE_w from the frozen candidate (a copy; the source file is not changed)."""
    d = json.load(open(a.push))
    for e in d["items"]:
        e["dSE_w"] = e[f"dSE_w_{a.se_w}"]
        if f"dSE_w_{a.se_w}_postcap" in e:
            e["dSE_w_postcap"] = e[f"dSE_w_{a.se_w}_postcap"]
    d["se_w"], d["dSE_w_rule"] = a.se_w, f"dSE_w = dSE_w_{a.se_w} (filled by push.py select)"
    Path(a.out).write_text(json.dumps(d) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select",))
    ap.add_argument("--push", required=True)
    ap.add_argument("--se_w", required=True)
    ap.add_argument("--out", required=True)
    select(ap.parse_args())
