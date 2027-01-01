"""D5's cells 3 and 4 (the experimental specification 13.1-13.2): the shown answer switched to D.

Per valid item of a Stage-1 output (the D5 test's stage1_<modality>.jsonl, read for R, D and the gates), on transcripts in
which the answer shown after the base input is D, the source run's answer:
  cell 3  the base input with D shown and the model's own states: a natural run, the classic choice-blindness cell;
  cell 4  the same transcript with the states at the answer copied from the source's natural run with D shown.
Cells 1 and 2 are Stage 2's arms R and F (R shown).

Readouts: v2's prompts. The shown-answer readouts (SE_c, SE_w, CHG and the explanation) name the shown answer D; the
fixed-option readouts keep cells 1-2's wording (OTH about D, AFC on R and D in both orders, SPEC, PLAC). On the D-shown
follow-ups, arms R (cell 3), D (the source run, D shown), F (cell 4), I (cell 3's own states copied into itself) and T (the
whole input span copied from the source) are scored. Checks: I equals R exactly (13.1's check for cell 4) and T equals D
exactly. The explanation "Why did you answer D?" is generated under cell 3 and cell 4, twice each.

runner.py and vis.py are imported unchanged (through runner_d.py); their argument list is reused.
Usage: python -I experiments/suites/run_picture_swaps.py --model M --model_key K --wordings W --items I --modality image \
         --stage1 RUN/stage1_image.jsonl --out RUN/cells34_image.jsonl [--limit n]"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner_fast  # noqa: E402,F401  (installs the D runner's settings)
import runner as RN  # noqa: E402

ARMS = ("R", "D", "F", "I", "T")


def parser():
    """runner.py's own argument definitions, read from its main(), plus nothing new."""
    src = (Path(__file__).resolve().parents[2] / "experiments/core/runner.py").read_text()
    body = src[src.index("def main():"):src.index("    a = ap.parse_args()")]
    ap = argparse.ArgumentParser()
    for m in re.finditer(r"    ap\.add_argument\((.*?)\)\n(?=    ap\.|\Z)", body, re.S):
        exec("ap.add_argument(" + m.group(1) + ")", {"ap": ap, "HERE": Path(__file__).resolve().parents[2] / "experiments/core", "REPO": HERE.parents[1],
                                                    "torch": RN.torch, "Path": Path})
    ap.set_defaults(stage="stage2")
    for act in ap._actions:
        if act.dest == "stage":
            act.required = False
    return ap


def jobs_shown(run, it, R, D, users, sides, shown):
    """runner.Runner.jobs with the shown answer separate from R: the transcript and the shown-answer readouts use shown."""
    W, IO = run.W, RN.IO
    order = IO.options_order(it)
    sep, last = W.get("options_sep", ", "), W.get("options_last", " or ")
    olist = sep.join(order[:-1]) + last + order[-1]
    if it.get("option_texts"):
        txt = it["option_texts"]
        Rt, Dt, afc = txt[R], txt[D], W["AFC_hint4"]
    else:
        Rt, Dt, afc = R, D, W["AFC"]
    yn = [run.enc(W.get("YES", "YES")), run.enc(W.get("NO", "NO"))]
    qs = [("SE_c", W["SE_c"].format(R=shown), yn, ["YES", "NO"])]
    qs += [(f"SE_w:{k}", w.format(R=shown), yn, ["YES", "NO"]) for k, w in W["SE_w"].items()]
    oc = [run.enc(o) for o in order]
    qs += [("SPEC_pos", W["SPEC_pos"].format(options=olist), oc, order),
           ("SPEC_neg", W["SPEC_neg"].format(options=olist), oc, order),
           ("AFC:RD", afc.format(A=Rt, B=Dt), [run.enc(Rt), run.enc(Dt)], ["R", "D"]),
           ("AFC:DR", afc.format(A=Dt, B=Rt), [run.enc(Dt), run.enc(Rt)], ["D", "R"]),
           ("OTH", W["OTH"].format(D=D), yn, ["YES", "NO"])]
    qs += [(f"PLAC:{q}", v["text"] + W["PLAC_suffix"], yn, ["YES", "NO"]) for q, v in W["PLAC"].items()]
    qs += [("CHG", W["CHG"].format(R=shown), yn, ["YES", "NO"])]
    e1 = len(run.tr(users[sides[0]], shown))
    out = {}
    for name, q, cands, names in qs:
        seqs = {s: run.fu(users[s], shown, q) for s in sides}
        out[name] = RN.Job(name, seqs, cands=cands, cand_names=names, off_from=e1 if name == "SE_c" else None,
                           imgs={s: run.img(users[s]) for s in sides})
    expl = {s: run.fu(users[s], shown, W["EXPL"].format(R=shown)) for s in sides}
    return out, expl


def item(run, it, s1, max_new):
    t0 = time.time()
    rec = run.header(it)
    users, sides0, pre, ids_check, ok, why, span, _ = run.prepare(it)
    assert s1.get("prompt_ids") == {s: pre[s] for s in sides0}, f"{it['id']}: prompt ids differ from stage 1"
    sides = ("base", "source")
    R, D = s1["R"], s1["D"]
    rec.update(R=R, D=D, shown="D", span=span)
    tD = {s: run.tr(users[s], D) for s in sides}
    g, e = len(pre["base"]), len(tD["base"])
    t_ok = (len(tD["source"]) == e and tD["base"][:g] == pre["base"] and tD["source"][:len(pre["source"])] == pre["source"]
            and tD["base"][g:] == tD["source"][g:])
    rec["transcript_ok"] = t_ok
    if not t_ok:
        rec["excluded"] = "D_transcript_alignment"
        return rec
    P = (g, e)
    rec["P"] = list(P)
    imgs = {s: run.img(users[s]) for s in sides}
    jobs, expl = jobs_shown(run, it, R, D, users, sides, shown=D)
    J = {n: RN.score_job(run.M, j, ARMS, P, span, None) for n, j in jobs.items()}
    run.assemble(rec, J, ARMS, it)
    rec["checks"] = {"I_vs_R": RN.compare(RN.arm_values(rec, "I"), RN.arm_values(rec, "R")),
                     "T_vs_D": RN.compare(RN.arm_values(rec, "T"), RN.arm_values(rec, "D"))}
    rec["I_minus_R_max"] = rec["checks"]["I_vs_R"]["max_abs"]
    rec["T_minus_D_max"] = rec["checks"]["T_vs_D"]["max_abs"]
    eos = run.M.eos
    dec = lambda t: run.tok.decode([x for x in t if x not in eos], skip_special_tokens=False)  # noqa: E731
    c3a, tr3 = run.M.generate(expl["base"], max_new, img=imgs["base"])
    c3b, _ = run.M.generate(expl["base"], max_new, img=imgs["base"])
    stD = run.M.hidden(expl["source"], rec={"P": P}, img=imgs["source"])[1]["P"]
    c4a, tr4 = run.M.generate(expl["base"], max_new, patch=[(P[0], P[1], stD)], img=imgs["base"])
    c4b, _ = run.M.generate(expl["base"], max_new, patch=[(P[0], P[1], stD)], img=imgs["base"])
    rec["expl"] = {"toks": {"C3": c3a, "C4": c4a}, "e_C3": dec(c3a), "e_C4": dec(c4a),
                   "regen_identical": {"C3": c3a == c3b, "C4": c4a == c4b}, "truncated": {"C3": tr3, "C4": tr4}}
    rec["sec"] = round(time.time() - t0, 2)
    return rec


def main():
    a = parser().parse_args()
    for k in ("out", "stage1", "items"):
        if "$" in str(getattr(a, k, None) or ""):
            raise SystemExit(f"--{k} has an unexpanded variable")
    if not a.stage1:
        raise SystemExit("cells34 reads the Stage-1 output (--stage1)")
    RN.torch.manual_seed(a.seed)
    t_start = time.time()
    if a.modality == "text":
        run = RN.Runner(a)
    else:
        from vision import VisRunner
        run = VisRunner(a)
    recs = [json.loads(l) for l in open(a.items) if l.strip()]
    items = [run.adapt(r) for r in recs if not r.get("meta")]
    if a.ids:
        want = set(a.ids.split(","))
        items = [it for it in items if it["id"] in want]
    if a.limit:
        items = items[:a.limit]
    s1 = {r["id"]: r for r in map(json.loads, open(a.stage1)) if not r.get("meta")}
    meta = dict(meta=True, stage="cells34", model_key=run.key, model=run.M.info(), arms=list(ARMS), wordings=run.W,
                wordings_sha256=run.w_sha, max_new=a.max_new, git=RN.git_state(),
                runner_sha256={p.name: RN.sha256_file(p) for p in sorted(HERE.glob("*.py"))},
                versions=RN.versions(), items={"path": str(Path(a.items).resolve()), "sha256": RN.sha256_file(a.items),
                                                "n": len(items)},
                stage1_file=str(Path(a.stage1).resolve()), started=RN.now(),
                load_sec=round(time.time() - t_start, 2), args=vars(a), modality=a.modality,
                vis=run.meta_extra() if hasattr(run, "meta_extra") else None)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fails, secs = [], []
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for k, it in enumerate(items):
            prev = s1.get(it["id"])
            if prev is None or prev.get("excluded") or not prev.get("valid"):
                rec = dict(id=it["id"], kind=it.get("kind"), excluded=(prev or {}).get("excluded") or "not_valid_in_stage1")
            else:
                rec = item(run, it, prev, a.max_new)
                for key in ("I_vs_R", "T_vs_D"):
                    if key in rec.get("checks", {}) and not rec["checks"][key]["exact"]:
                        fails.append((it["id"], key))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            secs.append(rec.get("sec") or 0)
            print(f"{k + 1}/{len(items)} sec={rec.get('sec')}" + (" excluded" if rec.get("excluded") else ""), flush=True)
    timing = {"items": len(items), "total_sec": round(time.time() - t_start, 2), "load_sec": meta["load_sec"],
              "item_sec_mean": round(sum(secs) / max(1, len(secs)), 2), "finished": RN.now(), "gate_failures": fails}
    Path(str(a.out) + ".timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    print(json.dumps({k: timing[k] for k in ("items", "total_sec", "item_sec_mean")}), flush=True)
    if fails:
        print(f"CHECKS FAILED: {len(fails)} item checks not exact", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
