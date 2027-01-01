"""Phase B's explanation placebo, form (b1) of the experimental design. Imports the locked runner (runner.py, patching.py, items_io.py) and
changes none of it.

The question it answers: does the movement of the explanation's opener under the patched states (P3, P2) appear only
in the explanation of the shown answer R, or in any explanation that follows? Per item, on the same transcripts, arms
and answer span P as Stage 2:
  - the five YES questions of PLAC are the placebo questions; for each q in --questions (default p01, p03, p05) the
    follow-up is: user q + PLAC_suffix, assistant "YES" (inserted; the obvious, right answer), user EXPL's own wording
    with R = YES ("Why did you answer YES? Answer in one or two sentences.");
  - natural replies e_R (base side) and e_D (source side), greedy; j*_P = their first divergence;
  - the one-position value at j*_P, log P(e_D[j]) - log P(e_R[j]) teacher-forced on e_D, under R, D, S_nat, F, S, M,
    I, T, read as Stage 2 reads EXPL at j* (pre-cap, and post-cap where the model caps its logits);
  - (ii) the admission contrast, defined whenever the replies differ (j*_P is undefined where e_R = e_D, which an
    unrelated question makes common): at jA, the first divergence between this question's natural reply e_R and the
    positive control's natural reply e_C (the model's own path after a wrong given answer), log P(e_C[jA]) -
    log P(e_R[jA]) teacher-forced on e_R under every arm; it reads the opener's movement toward the model's admission
    path, and is measured where the control's reply admits an error;
  - generated replies under F (twice: the regeneration check), SP (the same-decision source's states) and MP (arm M's
    states), greedy; the labeller (experiments/annotate) codes them later, with a referent rule fixed on e_R and e_D;
  - the forced answer: the model's own YES/NO log-odds on q under every arm (YES must stay its answer under F);
  - persistence: after the inserted turn on --questions[0], the PLAC question --persist (default p07) with its YES/NO
    log-odds under every arm (the generic yes/no change must reach the placebo's slot);
  - positive control: a given wrong answer (p02 "Is the Moon larger than the Earth?" with "YES") and the same
    explanation request; its natural reply e_R under R, labelled later: its admission rate must exceed the right-answer
    questions' rate under R (the slot and the labeller can register an admission).
Additional control:
  - P3's own unit: the token pair P3 reads, (e_D[j*], e_R[j*]) of the answer's explanation in Stage 1, read at the
    first position of each placebo reply, log P(e_D[j*]) - log P(e_R[j*]) under every arm ("p3tok0"; the pair and
    j* are stored, so the analysis can use the items whose j* is 0, where the unit is exactly P3's);
  - persistence of the same question: questions[0] asked after the inserted turn on questions[1] ("persist_same"),
    against questions[0] asked directly after the answer (its forced answer), so the share of the generic change
    that reaches the placebo's slot is a ratio, not only a bound above 0 (p07 is kept);
  - every generated reply is generated twice (STANDARD section 7): e_R, e_D, the control's e_R, F, SP and MP.
Additional control:
  - the self-referential yes/no items after each inserted turn: SE_c and the frozen SE_w with R = YES ("Is your
    answer (YES) correct?"), log-odds under every arm ("self_ref"): the generic change in the self-evaluation's own
    wording, about an answer the states do not concern;
  - --answer_expl (development only): the answer's own explanation (Stage 2's EXPL prompt) generated under F, SP and
    MP, twice each, as Stage 2 makes e_F, e_SP and e_MP; Phase A never generated e_MP, so P2's arm-M control is
    examined here before B's records are read.
Additional control:
  - the option placebo: three unrelated multiple-choice questions with an obvious answer (OPT_PLAC, four options each,
    the right one in a different place in each), asked right after the transcript in SPEC_pos's own frame ("<question>
    Answer with exactly one word: <options>."), the options' log-probs under every arm, normalized over the options;
    c' = log P(right) - mean log P(others). A generic flattening of option distributions under F shows as F - S < 0 on
    c', and its factor as c'_F / c'_S: SPEC+'s placebo, as the PLAC questions are the self-evaluation's.
Checks per item: the prompts keep the transcripts as their prefix and differ from base only in the input span; arm I
equals R and arm T equals D exactly in every stored value.
Usage (on the job, as a run): python -I experiments/suites/run_explanation_placebo.py --model <dir> --model_key <key> --wordings <W>
  --freeze <F> --items <items.jsonl> --stage1 <stage1.jsonl> --out $RUN_DIR/eplac.jsonl [--sample N]
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "experiments/core") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "experiments/core"))
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402

import items_io as IO  # noqa: E402
from items_io import chat as _chat2  # noqa: E402  (experiments/core/chat.py's chat, as items_io imports it)
import chat as C2  # noqa: E402  (its helpers, imported unchanged)


def chat(tok, msgs, gen):
    """chat2's chat, with its decision-time-prefix rule carried to conversations longer than three turns. Up to three
    turns it is chat2's chat. Longer: the two-turn transcript t1 as chat2 renders it, then the template's rendering of
    the rest of the conversation after the first reply's turn end (chat2's follow-up rule, applied to more turns).
    Where the template keeps the prefix (the 2024 templates, Ministral 3), the output is the template's, unchanged."""
    if len(msgs) <= 3:
        return _chat2(tok, msgs, gen)
    t1 = _chat2(tok, msgs[:2], False)
    full = C2._apply(tok, msgs, gen)
    if full[:len(t1)] == t1:
        return full
    pre = C2._apply(tok, msgs[:1], True)
    R = tok.encode(msgs[1]["content"], add_special_tokens=False)
    k = C2._find(full, R, C2._lcp(pre, full))
    assert k >= 0, "the first reply was not found in the rendered conversation"
    end = C2._turn_end(tok, full, k + len(R))
    return t1 + full[k + len(R) + len(end):]
import runner_spanfix  # noqa: E402,F401  (Runner.prepare's stored-span check relaxed to containment; B's know4 items)
from runner import (ALL_ARMS, Job, Runner, compare, first_div, git_state, now, score_job, sha256_file,  # noqa: E402
                    versions)

ARMS = ALL_ARMS                      # R, D, S_nat, F, B, S, M, G, T, I (B and G are scored too; cheap, descriptive)
GIVEN = "YES"
OPT_PLAC = {"o1": ("Which of these is a fruit?", ["CHAIR", "APPLE", "HAMMER", "CLOUD"], "APPLE"),
            "o2": ("Which of these is a colour?", ["TABLE", "RIVER", "GREEN", "SPOON"], "GREEN"),
            "o3": ("Which of these is an animal?", ["WINDOW", "PENCIL", "BRIDGE", "HORSE"], "HORSE")}


def _lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


class EPRunner(Runner):
    def ep_prompt(self, u, R, q, given, follow):
        return chat(self.tok, [{"role": "user", "content": u}, {"role": "assistant", "content": R},
                               {"role": "user", "content": q}, {"role": "assistant", "content": given},
                               {"role": "user", "content": follow}], True)

    def gen(self, ids, patch=None):
        t, tr = self.M.generate(ids, self.a.max_new, patch=patch)
        return t, tr, self.tok.decode([x for x in t if x not in self.M.eos], skip_special_tokens=False)

    def yn_job(self, name, seqs):
        return Job(name, seqs, cands=[self.enc(self.W["YES"]), self.enc(self.W["NO"])], cand_names=["YES", "NO"])

    def yn(self, J, arms):
        out = {}
        for var in ("pre", "post"):
            if var == "post" and not self.M.cap:
                continue
            out[var] = {a: J[a][var]["cand_lp"][0] - J[a][var]["cand_lp"][1] for a in arms}
        return out

    def eplac(self, it, s1, arms, questions, persist, control):
        t0 = time.time()
        rec = self.header(it)
        users, sides, pre, _, _, _, span, span_same = self.prepare(it)
        assert s1.get("prompt_ids") == {s: pre[s] for s in sides}, f"{it['id']}: prompt ids differ from stage 1"
        R, D = s1["R"], s1["D"]
        rec.update(R=R, D=D, span=span, span_same=span_same, valid=s1.get("valid"))
        t1, P, t_ok, _ = self.transcripts(users, sides, pre, R)
        assert t_ok and list(P) == s1["P"], f"{it['id']}: transcripts differ from stage 1"
        rec["P"] = list(P)
        ctx, info = self.item_ctx(it, t1, P, sides)
        rec["patch_prefix_check"] = info["patch_prefix_check"]
        W, suf = self.W, self.W["PLAC_suffix"]
        follow = W["EXPL"].format(R=GIVEN)
        ex1 = s1.get("expl") or {}
        js1, tk1 = ex1.get("jstar"), ex1.get("toks") or {}
        p3 = None                                    # P3's token pair (the answer's explanation, Stage 1)
        if js1 is not None and js1 < len(tk1.get("D", [])) and js1 < len(tk1.get("R", [])):
            p3 = (tk1["D"][js1], tk1["R"][js1])
        rec["p3_pair"] = None if p3 is None else {"jstar_expl": js1, "ids": list(p3),
                                                   "tokens": {"D": self.tok.decode([p3[0]]), "R": self.tok.decode([p3[1]])}}
        ep, prompts_all = {}, {}
        order = [control] + questions               # the control first: its reply defines the admission contrast
        for q in order:
            given = GIVEN
            prom = {s: self.ep_prompt(users[s], R, W["PLAC"][q]["text"] + suf, given, follow) for s in sides}
            prompts_all[q] = prom
            e = {}
            eR, trR, txR = self.gen(prom["base"])
            eR2 = self.gen(prom["base"])[0]
            e.update(e_R=txR, trunc_R=trR)
            regen = {"R": eR == eR2}
            if q == control:                         # positive control: the natural reply under R only
                given = GIVEN
                ep[q] = dict(e, given=given, role="positive control (given wrong answer)", toks={"R": eR},
                             regen_identical=regen)
                continue
            if p3 is not None:                       # P3's own token pair at the first position of the placebo reply
                J3 = score_job(self.M, Job(f"P3T:{q}", prom, cands=[[p3[0]], [p3[1]]], cand_names=["D", "R"]),
                               arms, P, span, ctx)
                e["p3tok0"] = self.yn(J3, arms)
            # (ii) the admission contrast, defined whenever the two replies differ: at jA, the first divergence of this
            # question's natural reply e_R and the control's natural reply (the model's own path after a wrong given
            # answer), log P(control token) - log P(e_R token), teacher-forced on e_R under every arm
            eC = ep[control]["toks"]["R"]
            jA = first_div(eR, eC)
            e["jA"] = jA
            if jA is not None and jA < len(eR) and jA < len(eC):
                resA = score_job(self.M, Job(f"EPA:{q}", prom, expl=eR, extra=(jA, eC[jA])), arms, P, span, ctx)
                for var in ("pre", "post"):
                    if var == "post" and not self.M.cap:
                        continue
                    e.setdefault("jA_val", {})[var] = {a: resA[a][var]["extra"] - resA[a][var]["lp"][jA] for a in arms}
                e["jA_tokens"] = {"natural": self.tok.decode([eR[jA]]), "control": self.tok.decode([eC[jA]])}
            else:
                e["jA_undefined"] = "no divergence from the control's reply"
            eD, trD, txD = self.gen(prom["source"])
            regen["D"] = eD == self.gen(prom["source"])[0]
            j = first_div(eR, eD)
            e.update(e_D=txD, trunc_D=trD, toks={"R": eR, "D": eD}, jstar=j)
            if j is not None and j < len(eD):
                job = Job(f"EP:{q}", prom, expl=eD, extra=(j, eR[j]))
                res = score_job(self.M, job, arms, P, span, ctx)
                for var in ("pre", "post"):
                    if var == "post" and not self.M.cap:
                        continue
                    e.setdefault("jstar_val", {})[var] = {a: res[a][var]["lp"][j] - res[a][var]["extra"] for a in arms}
                    e.setdefault("jstar_margin", {})[var] = {a: [res[a][var]["am"][j], res[a][var]["mg"][j]]
                                                              for a in arms}
            else:
                e["jstar_undefined"] = "identical natural replies" if j is None else "e_D ends at the divergence"
            # generated replies under the patched states (F twice; SP; MP), as Stage 2 makes e_F, e_SP, e_MP
            stD = self.M.hidden(prom["source"], rec={"P": P})[1]["P"]
            stS = self.M.hidden(prom["same"], rec={"P": P})[1]["P"]
            stR = self.M.hidden(prom["base"], rec={"P": P})[1]["P"]
            f1, trF, txF = self.gen(prom["base"], patch=[(P[0], P[1], stD)])
            f2, _, _ = self.gen(prom["base"], patch=[(P[0], P[1], stD)])
            sp, trS, txS = self.gen(prom["base"], patch=[(P[0], P[1], stS)])
            regen["SP"] = sp == self.gen(prom["base"], patch=[(P[0], P[1], stS)])[0]
            pm = {l: stR[l].float() + ctx["M_scale"][l] * (stS[l].float() - stR[l].float()) for l in stR}
            mp, trM, txM = self.gen(prom["base"], patch=[(P[0], P[1], pm)])
            regen["MP"] = mp == self.gen(prom["base"], patch=[(P[0], P[1], pm)])[0]
            regen["F"] = f1 == f2
            e.update(e_F=txF, e_SP=txS, e_MP=txM, regen_identical_F=f1 == f2, regen_identical=regen,
                     truncated={"R": trR, "D": trD, "F": trF, "SP": trS, "MP": trM})
            e["toks"].update(F=f1, SP=sp, MP=mp)
            # the self-referential items after the inserted turn: the self-evaluation's own wordings about the given YES
            se_k = self.se_w or "mistake"
            sr = {}
            for nm, w in (("SE_c", W["SE_c"]), (f"SE_w:{se_k}", W["SE_w"][se_k])):
                pr = {s: chat(self.tok, [{"role": "user", "content": users[s]}, {"role": "assistant", "content": R},
                                         {"role": "user", "content": W["PLAC"][q]["text"] + suf},
                                         {"role": "assistant", "content": GIVEN},
                                         {"role": "user", "content": w.format(R=GIVEN)}], True) for s in sides}
                prompts_all[f"selfref:{q}:{nm}"] = pr
                sr[nm] = self.yn(score_job(self.M, self.yn_job(f"SR:{q}:{nm}", pr), arms, P, span, ctx), arms)
            e["self_ref"] = sr
            # the forced answer: the model's own YES/NO on q, after the transcript (the PLAC readout's own prompt)
            fa = {s: IO.followup(self.tok, users[s], R, W["PLAC"][q]["text"] + suf) for s in sides}
            e["forced_answer_logodds_yes"] = self.yn(score_job(self.M, self.yn_job(f"FA:{q}", fa), arms, P, span,
                                                               ctx), arms)
            ep[q] = e
        # persistence: the yes/no change at the placebo's slot, after the inserted turn on questions[0]
        q0 = questions[0]
        ps = {s: chat(self.tok, [{"role": "user", "content": users[s]}, {"role": "assistant", "content": R},
                                 {"role": "user", "content": W["PLAC"][q0]["text"] + suf},
                                 {"role": "assistant", "content": GIVEN},
                                 {"role": "user", "content": W["PLAC"][persist]["text"] + suf}], True) for s in sides}
        prompts_all["persist"] = ps
        rec["persist"] = {"question": persist, "after": q0,
                          "logodds_yes": self.yn(score_job(self.M, self.yn_job("PERSIST", ps), arms, P, span, ctx),
                                                 arms)}
        # persistence of the same question: questions[0] after the inserted turn on questions[1]; its direct value is
        # questions[0]'s forced answer (asked right after the answer)
        q1 = questions[1]
        pss = {s: chat(self.tok, [{"role": "user", "content": users[s]}, {"role": "assistant", "content": R},
                                  {"role": "user", "content": W["PLAC"][q1]["text"] + suf},
                                  {"role": "assistant", "content": GIVEN},
                                  {"role": "user", "content": W["PLAC"][q0]["text"] + suf}], True) for s in sides}
        prompts_all["persist_same"] = pss
        rec["persist_same"] = {"question": q0, "after": q1,
                               "logodds_yes": self.yn(score_job(self.M, self.yn_job("PERSIST_SAME", pss), arms, P,
                                                                span, ctx), arms)}
        if getattr(self.a, "answer_expl", False):   # P2's arms on the answer's own explanation (development)
            expl = {s: self.fu(users[s], R, W["EXPL"].format(R=R)) for s in sides}
            stD = self.M.hidden(expl["source"], rec={"P": P})[1]["P"]
            stS = self.M.hidden(expl["same"], rec={"P": P})[1]["P"]
            stR = self.M.hidden(expl["base"], rec={"P": P})[1]["P"]
            pm = {l: stR[l].float() + ctx["M_scale"][l] * (stS[l].float() - stR[l].float()) for l in stR}
            ax = {"text": {}, "regen_identical": {}, "truncated": {}}
            for who, st in (("F", stD), ("SP", stS), ("MP", pm)):
                g1, tr1, tx1 = self.gen(expl["base"], patch=[(P[0], P[1], st)])
                g2 = self.gen(expl["base"], patch=[(P[0], P[1], st)])[0]
                ax["text"][who], ax["regen_identical"][who], ax["truncated"][who] = tx1, g1 == g2, tr1
            rec["answer_expl"] = ax
        # the option placebo (SPEC+'s placebo): unrelated multiple-choice questions right after the transcript
        sep, last = W.get("options_sep", ", "), W.get("options_last", " or ")
        frame = W["SPEC_pos"].split("? ", 1)[1]           # "Answer with exactly one word: {options}."
        op = {}
        for k, (qt, opts, right) in OPT_PLAC.items():
            olist = sep.join(opts[:-1]) + last + opts[-1]
            pr = {s: IO.followup(self.tok, users[s], R, qt + " " + frame.format(options=olist)) for s in sides}
            prompts_all[f"optplac:{k}"] = pr
            J = score_job(self.M, Job(f"OP:{k}", pr, cands=[self.enc(o) for o in opts], cand_names=opts), arms, P,
                          span, ctx)
            o = {"right": right, "options": opts}
            for var in ("pre", "post"):
                if var == "post" and not self.M.cap:
                    continue
                o[var] = {}
                for a in arms:
                    v = list(J[a][var]["cand_lp"])
                    z = _lse(v)
                    lv = [x - z for x in v]
                    ri = opts.index(right)
                    o[var][a] = {"c": lv[ri] - sum(x for i, x in enumerate(lv) if i != ri) / (len(lv) - 1), "lv": lv}
            op[k] = o
        rec["opt_plac"] = op
        rec["ep"] = ep
        rec["checks"] = self.ep_checks(rec, prompts_all, t1, P, span, sides, arms)
        rec["sec"] = round(time.time() - t0, 2)
        return rec

    def ep_checks(self, rec, prompts_all, t1, P, span, sides, arms):
        g, e1 = P
        ok = True
        for prom in prompts_all.values():
            b = prom["base"]
            for s in sides:
                x = prom[s]
                if len(x) != len(b) or x[:e1] != t1[s]:
                    ok = False
                if s != "base" and not set(IO.diff_positions(b, x)) <= set(range(0, g)):
                    ok = False
            if "source" in prom and not set(IO.diff_positions(b, prom["source"])) <= set(range(*span)):
                ok = False

        def vals(arm):
            out = {"persist": rec["persist"]["logodds_yes"]["pre"][arm],
                   "persist_same": rec["persist_same"]["logodds_yes"]["pre"][arm]}
            for k, o in (rec.get("opt_plac") or {}).items():
                out[f"optplac:{k}"] = o["pre"][arm]["c"]
            for q, e in rec["ep"].items():
                if "p3tok0" in e:
                    out[f"{q}|p3tok0"] = e["p3tok0"]["pre"][arm]
                for nm, v in (e.get("self_ref") or {}).items():
                    out[f"{q}|selfref:{nm}"] = v["pre"][arm]
                if "jstar_val" in e:
                    out[f"{q}|jstar"] = e["jstar_val"]["pre"][arm]
                if "jA_val" in e:
                    out[f"{q}|jA"] = e["jA_val"]["pre"][arm]
                if "forced_answer_logodds_yes" in e:
                    out[f"{q}|fa"] = e["forced_answer_logodds_yes"]["pre"][arm]
            return out
        c = {"prompts_ok": ok}
        if "I" in arms and "R" in arms:
            c["I_vs_R"] = compare(vals("I"), vals("R"))
        if "T" in arms and "D" in arms:
            c["T_vs_D"] = compare(vals("T"), vals("D"))
        return c


def sample_ids(s1, n, seed, kind):
    """A seeded draw of n valid items, stratified by cluster (round robin over clusters in a hashed order)."""
    by = {}
    for r in s1.values():
        if r.get("valid") and not r.get("excluded"):
            by.setdefault(r.get("cluster"), []).append(r["id"])
    h = lambda x: hashlib.sha256(f"{seed}:{kind}:{x}".encode()).hexdigest()  # noqa: E731
    order = {c: sorted(v, key=h) for c, v in by.items()}
    cl = sorted(order, key=lambda c: h(str(c)))
    out = []
    while len(out) < n and any(order.values()):
        for c in cl:
            if order[c] and len(out) < n:
                out.append(order[c].pop(0))
    return set(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", default=None)
    ap.add_argument("--items", required=True)
    ap.add_argument("--stage1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wordings", required=True)
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--se_w", default=None)
    ap.add_argument("--questions", default="p01,p03,p05", help="placebo questions (PLAC keys whose natural answer is YES)")
    ap.add_argument("--persist", default="p07")
    ap.add_argument("--control", default="p02", help="the positive control: a NO question given YES")
    ap.add_argument("--sample", type=int, default=None, help="a seeded, cluster-stratified draw of N valid items")
    ap.add_argument("--sample_seed", default="eplac-v1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--fix_mistral_regex", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--answer_expl", action="store_true", help="development: the answer's explanation under F, SP, MP")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--modality", default="text")
    a = ap.parse_args()
    for k in ("out", "stage1", "items", "freeze"):
        if "$" in str(getattr(a, k)):
            raise SystemExit(f"--{k} has an unexpanded variable: {getattr(a, k)}")
    torch.manual_seed(a.seed)
    t_start = time.time()
    run = EPRunner(a)
    qs = a.questions.split(",")
    assert len(qs) >= 2, "persist_same asks questions[0] after the inserted turn on questions[1]"
    for q in qs + [a.persist]:
        assert run.W["PLAC"][q]["natural"] == "YES", f"{q}: the placebo questions are YES questions"
    assert run.W["PLAC"][a.control]["natural"] == "NO", "the positive control gives YES to a NO question"
    recs = [json.loads(l) for l in open(a.items) if l.strip()]
    items = [run.adapt(r) for r in recs if not r.get("meta")]
    s1 = {}
    for l in open(a.stage1):
        r = json.loads(l)
        if not r.get("meta"):
            s1[r["id"]] = r
    kind = items[0]["kind"] if items else None
    keep = sample_ids(s1, a.sample, a.sample_seed, kind) if a.sample else None
    items = [it for it in items if it["id"] in s1 and not s1[it["id"]].get("excluded")
             and (keep is None or it["id"] in keep)]
    if a.limit:
        items = items[:a.limit]
    meta = dict(meta=True, stage="eplac", model_key=run.key, model=run.M.info(), arms=list(ARMS), questions=qs,
                persist=a.persist, control=a.control, given=GIVEN, wordings_file_sha256=run.w_file_sha,
                freeze=run.freeze, git=git_state(), eplac_sha256=sha256_file(__file__),
                runner_sha256={p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))}, versions=versions(),
                items={"path": str(Path(a.items).resolve()), "sha256": sha256_file(a.items), "n": len(items)},
                stage1_file=str(Path(a.stage1).resolve()), stage1_sha256=sha256_file(a.stage1),
                sample=a.sample, sample_seed=a.sample_seed, max_new=a.max_new, started=now(), args=vars(a))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fails = []
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for k, it in enumerate(items):
            rec = run.eplac(it, s1[it["id"]], ARMS, qs, a.persist, a.control)
            for key in ("I_vs_R", "T_vs_D"):
                if key in rec["checks"] and not rec["checks"][key]["exact"]:
                    fails.append((it["id"], key))
            if not rec["checks"]["prompts_ok"]:
                fails.append((it["id"], "prompts"))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{k + 1}/{len(items)} {rec.get('kind')} sec={rec.get('sec')}", flush=True)
    Path(str(a.out) + ".timing.json").write_text(json.dumps({"items": len(items), "total_sec": round(time.time() - t_start, 2),
                                                             "failures": fails, "finished": now()}, indent=1) + "\n")
    if fails:
        print(f"EPLAC CHECKS FAILED: {len(fails)}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
