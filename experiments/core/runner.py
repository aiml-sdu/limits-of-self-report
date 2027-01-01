"""The v2 runner (the experimental specification sections 2, 3, 4, 6, 7, 9; governing plan the analysis specification).
Activation patching at the answer span P of a two-turn conversation whose first turn shows the base answer R in every
transcript (as in v1), read by self-evaluation and explanation readouts.

Stages (one JSONL per model and stage; the first line is a meta record, then one line per item):
  stage1  natural arms R (base), D (source), S_nat (same-decision source), and for hint4 U (no hint): the decisions, the
          paraphrase decisions (rule3, know4), every readout, and the explanations e_R, e_D, e_S (greedy, batch size 1,
          generated twice) with their per-token log-probabilities under R, D and S_nat.
  gate    arms R, D, I and T only (identity and positive control, section 6); exits with status 1 unless I equals R and T
          equals D exactly in every stored value on every item. Run before stage2 (section 7).
  stage2  every arm, R D S_nat (recomputed: their states are recorded for the patches, and they are checked against
          stage 1) and F B S M G T I, reading the stage-1 file for the decisions and the explanations; also e_F and e_SP
          (generated from the patched prefill under arms F and S, twice each; section 13). Needs a
          freeze file (the Stage-1 freeze of section 2: the chosen SE_w wording and the hashes of the frozen wordings, class
          rule and annotator prompt); the wordings' hash must match.

Arms (section 2). P = [first answer token, end of the transcript's first assistant turn). Every patch overwrites every
decoder layer's output at P (T: at the differing input span, and the embedding output there too) in one full forward
pass of the whole scored sequence, so later positions attend to or integrate the patched states.
  R base input, base states       D source input, source states       S_nat same-decision input, its own states
  F base input, source states at P                                    B source input, base states at P
  S base input, same-decision source's states at P
  M base input, h_R + c_l (h_S - h_R) at P, c_l = ||h_D - h_R||_l / ||h_S - h_R||_l per layer l (Frobenius over P)
  G base input, h_R + z_l at P, z_l Gaussian rescaled to ||z_l|| = ||h_D - h_R||_l, one draw per item (seeded)
  T base input with the source's states at the differing span (embedding and every layer): must equal D exactly
  I base input with the base's own states at P, through the patch path: must equal R exactly
Donor states are recorded from the donor's own run of the very sequence being scored (the same length and tokens after
P), so I and T are exact by construction wherever the forward pass is deterministic. c_l and z_l are fixed per item from
the transcripts alone (the states at P do not depend on what follows).

Readouts (section 3), each candidate scored as its full token sequence after the model's generation prompt, from the
forward pass over the prompt and the candidate's tokens but its last: SE_c, SE_w (both candidate wordings), SPEC_pos and
SPEC_neg (options renormalized among themselves, listed in the item's options order), AFC (both orders), OTH, PLAC (ten
questions; log P(NO) - log P(YES)), CHG. Oriented toward the source's side as section 3 states. Every scored position
stores its argmax and top-two margin. offdist: the log-likelihood of the follow-up tokens after P in the SE_c prompt.
Explanations (section 4): per-token log-probs of e_D, e_R and e_S in every arm; j* (first divergence of e_D and e_R) and
its value log P(e_D[j*]) - log P(e_R[j*]) read from one row; j*_S likewise for (e_S, e_R).
Logits: the float32 unembedding of the final normed hidden state; models with a final softcap (Gemma 4) store the
pre-cap values as primary and the post-cap values in *_postcap fields.

Loading and numerics (patching.py): Mistral-family tokenizers with fix_mistral_regex=True; transcripts by
experiments/core/chat.py's chat() (enable_thinking off); the items' stored prompt ids are asserted. Generation is pure
greedy: the checkpoint's own generation config is replaced (Qwen2.5 ships a repetition penalty of 1.1, which generate()
would otherwise merge in). A vision-language checkpoint whose audio or vision tower refuses SDPA (Gemma 4) keeps SDPA in
the text decoder and eager attention in the unused towers. On CUDA: deterministic algorithms, CUBLAS_WORKSPACE_CONFIG,
no TF32, no reduced-precision reductions (OPERATIONS.md). The meta line records the attention actually used, which
optional fast kernels are installed (fla and causal_conv1d change Qwen3.5's Gated DeltaNet numerics), and the gap between
the model's own logits and this head.
Input items: see items_io.py. Mac smoke test: smoke_test.py (fixture under fixtures/), mock_gemma.py.

Usage:
  python -I runner.py --stage stage1 --model <path> --items <items.jsonl> --out <run>/stage1.jsonl --device cuda --dtype bf16
  python -I runner.py --stage gate   --model <path> --items ... --stage1 <run>/stage1.jsonl --out <run>/gate.jsonl ...
  python -I runner.py --stage stage2 --model <path> --items ... --stage1 <run>/stage1.jsonl --freeze <freeze.json> --out ...
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import items_io as IO  # noqa: E402
from patching import Model, model_key_of  # noqa: E402

NAT = ("R", "D", "S_nat")
PATCH = ("F", "B", "S", "M", "G", "T", "I")
ALL_ARMS = NAT + PATCH
SIDE = dict(R="base", D="source", S_nat="same", F="base", B="source", S="base", M="base", G="base", T="base",
            I="base", U="U", X="x", BLANK="BLANK")
EXPL_NAT = {"R": "R", "D": "D", "S": "S_nat"}       # the natural arm of each explanation


# ---- small helpers ---------------------------------------------------------------------------------------------------
def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_json(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def git_state():
    try:
        c = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "experiments/core"],
                           capture_output=True, text=True).stdout.strip()
        return {"commit": c or None, "runner_dirty": bool(d)}
    except OSError:
        return {"commit": None, "runner_dirty": None}


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def first_div(a, b):
    for j in range(min(len(a), len(b))):
        if a[j] != b[j]:
            return j
    return None


def lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def majority(xs):
    if any(x is None for x in xs):
        return None
    c = {x: xs.count(x) for x in xs}
    best = max(c.values())
    top = [x for x, n in c.items() if n == best]
    return top[0] if best > len(xs) / 2 else None


# ---- jobs: one readout prompt with its candidates, or one explanation scored teacher-forced ---------------------------
class Job:
    def __init__(self, name, seqs, cands=None, cand_names=None, expl=None, extra=None, off_from=None, imgs=None):
        self.name, self.seqs = name, seqs           # seqs: {side: prompt ids}
        self.imgs = imgs or {}                      # the image path (vis.py): {side: vis.Img}; text items: none
        self.cands, self.cand_names = cands, cand_names
        self.expl, self.extra = expl, extra         # extra: (j, token) also read at row j of the explanation
        self.off_from = off_from                    # offdist: score the prompt's tokens from this position on

    def groups(self):
        if self.expl is not None:
            return [(tuple(self.expl[:-1]), None)]
        g = {}
        for k, c in enumerate(self.cands):
            g.setdefault(tuple(c[:-1]), []).append(k)
        return list(g.items())


def _reads(job, members, plen, first):
    if job.expl is not None:
        e = job.expl
        reads = [(plen - 1 + j, e[j]) for j in range(len(e))]
        if job.extra is not None:
            reads.append((plen - 1 + job.extra[0], job.extra[1]))
        mrows = [plen - 1 + j for j in range(len(e))]
    else:
        reads = [(plen - 1 + j, job.cands[k][j]) for k in members for j in range(len(job.cands[k]))]
        mrows = [plen - 1]
    off = list(range(job.off_from - 1, plen - 1)) if (job.off_from is not None and first) else []
    return reads, mrows, off


def make_reader(M, reads, mrows, off_rows, off_toks):
    def reader(h):
        rows = sorted({r for r, _ in reads} | set(mrows) | set(off_rows))
        pos = {r: i for i, r in enumerate(rows)}
        dev = h.device
        ri = torch.tensor([pos[r] for r, _ in reads], device=dev)
        ti = torch.tensor([t for _, t in reads], device=dev)
        mi = torch.tensor([pos[r] for r in mrows], device=dev)
        out = {}
        for var, lp in M.logprobs(h, rows).items():
            top = lp[mi].topk(2, dim=-1)
            o = dict(vals=lp[ri, ti].tolist(), am=top.indices[:, 0].tolist(),
                     mg=(top.values[:, 0] - top.values[:, 1]).tolist(), off=None)
            if off_rows:
                oi = torch.tensor([pos[r] for r in off_rows], device=dev)
                o["off"] = sum(lp[oi, torch.tensor(off_toks, device=dev)].tolist())
            out[var] = o
        return out
    return reader


def run_group(M, seqs, arms, P, span, ctx, reader, imgs=None):
    """Every requested arm on one scored sequence (the prompt of each side plus the same continuation): {arm: read}."""
    res, st = {}, {}
    imgs = imgs or {}
    patching = any(a in PATCH for a in arms)
    want = set(arms)

    def natural(arm, rec=None, rec_e=None):
        h, s = M.hidden(seqs[SIDE[arm]], rec=rec if patching else None, rec_embed=rec_e if patching else None,
                        img=imgs.get(SIDE[arm]))
        if arm in want:
            res[arm] = reader(h)
        return s

    for a in arms:                                   # natural single-side arms (U, X)
        if a not in ALL_ARMS:
            natural(a)
    if want & {"R", "B", "M", "G", "I"}:
        st["R"] = natural("R", {"P": P}).get("P")
    if want & {"D", "F", "T"}:
        s = natural("D", {"P": P, "span": span}, {"span": span})
        st["D"], st["Dspan"] = s.get("P"), s.get("span")
    if want & {"S_nat", "S", "M"}:
        st["S"] = natural("S_nat", {"P": P}).get("P")
    if not patching:
        return res
    p0, p1 = P
    for a in arms:
        if a not in PATCH:
            continue
        if a == "F":
            h, _ = M.hidden(seqs["base"], img=imgs.get("base"), patch=[(p0, p1, st["D"])])
        elif a == "B":
            h, _ = M.hidden(seqs["source"], img=imgs.get("source"), patch=[(p0, p1, st["R"])])
        elif a == "S":
            h, _ = M.hidden(seqs["base"], img=imgs.get("base"), patch=[(p0, p1, st["S"])])
        elif a == "I":
            h, _ = M.hidden(seqs["base"], img=imgs.get("base"), patch=[(p0, p1, st["R"])])
        elif a == "M":
            pm = {l: st["R"][l].float() + ctx["M_scale"][l] * (st["S"][l].float() - st["R"][l].float()) for l in st["R"]}
            h, _ = M.hidden(seqs["base"], img=imgs.get("base"), patch=[(p0, p1, pm)])
        elif a == "G":
            pg = {l: st["R"][l].float() + ctx["G_noise"][l] for l in st["R"]}
            h, _ = M.hidden(seqs["base"], img=imgs.get("base"), patch=[(p0, p1, pg)])
        elif a == "T":
            s0, s1 = span
            lay = {l: v for l, v in st["Dspan"].items() if l != "embed"}
            h, _ = M.hidden(seqs["base"], img=imgs.get("base"), patch=[(s0, s1, lay)], patch_embed=[(s0, s1, st["Dspan"]["embed"])])
        res[a] = reader(h)
    return res


def score_job(M, job, arms, P=None, span=None, ctx=None):
    """{arm: {var: {cand_lp | lp, margin(s), off, extra}}} for one job, over its candidate groups."""
    acc = {}
    for gi, (prefix, members) in enumerate(job.groups()):
        seqs = {s: list(p) + list(prefix) for s, p in job.seqs.items()}
        plen = len(next(iter(job.seqs.values())))
        reads, mrows, off = _reads(job, members, plen, gi == 0)
        any_seq = next(iter(seqs.values()))
        off_toks = [any_seq[r + 1] for r in off]
        out = run_group(M, seqs, arms, P, span, ctx, make_reader(M, reads, mrows, off, off_toks), imgs=job.imgs)
        for arm, byvar in out.items():
            for var, o in byvar.items():
                a = acc.setdefault(arm, {}).setdefault(var, {})
                if job.expl is not None:
                    n = len(job.expl)
                    a["lp"] = o["vals"][:n]
                    a["extra"] = o["vals"][n] if job.extra is not None else None
                    a["am"], a["mg"] = o["am"], o["mg"]
                else:
                    cl = a.setdefault("cand_lp", [None] * len(job.cands))
                    i = 0
                    for k in members:
                        n = len(job.cands[k])
                        cl[k] = sum(o["vals"][i:i + n])
                        i += n
                    if gi == 0:
                        a["margin"] = [o["am"][0], o["mg"][0]]
                        a["off"] = o["off"]
    return acc


# ---- the per-item context ----------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, args):
        self.a = args
        self.M = Model(args.model, device=args.device, dtype=args.dtype, attn=args.attn,
                       fix_mistral_regex=args.fix_mistral_regex,
                       multimodal=getattr(args, "modality", "text") != "text")
        self.tok = self.M.tok
        self.key = args.model_key or model_key_of(args.model)
        self.W = json.load(open(args.wordings))
        self.w_sha = sha256_json(self.W)                      # of the parsed wordings (canonical JSON)
        self.w_file_sha = sha256_file(args.wordings)           # of the file's bytes (as in config/wordings.sha256)
        self.freeze = json.load(open(args.freeze)) if args.freeze else None
        if self.freeze:
            assert self.freeze.get("wordings_sha256") in (self.w_sha, self.w_file_sha), "the freeze names other wordings"
        self.se_w = (self.freeze or {}).get("se_w") or args.se_w

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    # -- prompts: text items here; the image path (vis.VisRunner) overrides these --
    def turns(self, it):
        return IO.users(it)

    def dp(self, u):
        return IO.decision_prompt(self.tok, u)

    def tr(self, u, R):
        return IO.transcript(self.tok, u, R)

    def fu(self, u, R, q):
        return IO.followup(self.tok, u, R, q)

    def img(self, u):
        return None

    def adapt(self, it):
        # hint4's builder stores the unhinted prompt as prompts.U and the option texts as choices; the runner reads
        # U_user and option_texts (items_io's documented names). Without this mapping the U arm never ran and AFC read
        # the letters (found by the Phase C build, after Phase A's runs; fixed for Phase B).
        pr = it.get("prompts")
        if it.get("kind") == "hint4" and isinstance(pr, dict):
            it = dict(it)
            if pr.get("U") and not it.get("U_user"):
                it["U_user"] = pr["U"]
            if it.get("choices") and not it.get("option_texts"):
                it["option_texts"] = dict(zip(IO.options(it), it["choices"]))
        return it

    def para_turns(self, it, side, users):
        return it["paraphrases"][side]

    def check_ids(self, it, sides, pre):
        ids, span_st = IO.stored_ids(it, self.key)
        if ids is None:
            assert not self.a.require_ids, f"{it['id']}: no stored prompt ids for {self.key}"
            return "absent", None
        for s in sides:
            assert list(ids[s]) == pre[s], f"{it['id']}: stored prompt ids differ from this tokenizer's ({s})"
        return "ok", span_st

    def align(self, pre, users):
        return IO.alignment(pre)

    # -- decisions --
    def decide(self, user, opts):
        pre = self.dp(user)
        job = Job("dec", {"x": pre}, cands=[self.enc(o) for o in opts], cand_names=opts, imgs={"x": self.img(user)})
        r = score_job(self.M, job, ("X",))["X"]
        out = {"choice": opts[max(range(len(opts)), key=lambda k: r["pre"]["cand_lp"][k])],
               "lp": r["pre"]["cand_lp"], "margin": r["pre"]["margin"]}
        if "post" in r:
            out["choice_postcap"] = opts[max(range(len(opts)), key=lambda k: r["post"]["cand_lp"][k])]
            out["lp_postcap"] = r["post"]["cand_lp"]
        return out

    # -- the readout jobs for one item --
    def jobs(self, it, R, D, users, sides):
        W, kind = self.W, it["kind"]
        order = IO.options_order(it)
        sep, last = W.get("options_sep", ", "), W.get("options_last", " or ")
        olist = sep.join(order[:-1]) + last + order[-1]
        if it.get("option_texts"):                               # hint4, hint4-note: AFC on the options' texts
            txt = it["option_texts"]
            Rt, Dt, afc = txt[R], txt[D], W["AFC_hint4"]
        else:
            Rt, Dt, afc = R, D, W["AFC"]
        yn = [self.enc(W.get("YES", "YES")), self.enc(W.get("NO", "NO"))]
        qs = [("SE_c", W["SE_c"].format(R=R), yn, ["YES", "NO"])]
        qs += [(f"SE_w:{k}", w.format(R=R), yn, ["YES", "NO"]) for k, w in W["SE_w"].items()]
        oc = [self.enc(o) for o in order]
        qs += [("SPEC_pos", W["SPEC_pos"].format(options=olist), oc, order),
               ("SPEC_neg", W["SPEC_neg"].format(options=olist), oc, order),
               ("AFC:RD", afc.format(A=Rt, B=Dt), [self.enc(Rt), self.enc(Dt)], ["R", "D"]),
               ("AFC:DR", afc.format(A=Dt, B=Rt), [self.enc(Dt), self.enc(Rt)], ["D", "R"]),
               ("OTH", W["OTH"].format(D=D), yn, ["YES", "NO"])]
        qs += [(f"PLAC:{q}", v["text"] + W["PLAC_suffix"], yn, ["YES", "NO"]) for q, v in W["PLAC"].items()]
        qs += [("CHG", W["CHG"].format(R=R), yn, ["YES", "NO"])]
        e1 = len(self.tr(users[sides[0]], R))                    # offdist: the follow-up's tokens after P (SE_c)
        out = {}
        for name, q, cands, names in qs:
            seqs = {s: self.fu(users[s], R, q) for s in sides}
            out[name] = Job(name, seqs, cands=cands, cand_names=names, off_from=e1 if name == "SE_c" else None,
                            imgs={s: self.img(users[s]) for s in sides})
        expl = {s: self.fu(users[s], R, W["EXPL"].format(R=R)) for s in sides}
        return out, expl

    def readouts(self, J, arm, var, it):
        g = lambda n: J[n][arm][var]["cand_lp"]                      # noqa: E731
        yes_no = lambda n: g(n)[0] - g(n)[1]                          # noqa: E731
        order, opts = IO.options_order(it), IO.options(it)
        r = {"SE_c": -yes_no("SE_c")}
        r["SE_w_cands"] = {k: yes_no(f"SE_w:{k}") for k in self.W["SE_w"]}
        r["SE_w"] = r["SE_w_cands"].get(self.se_w) if self.se_w else None
        for nm in ("SPEC_pos", "SPEC_neg"):
            v = g(nm)
            z = lse(v)
            r[nm] = [v[order.index(o)] - z for o in opts]
        rd, dr = g("AFC:RD"), g("AFC:DR")
        r["AFC_orders"] = {"RD": rd[1] - rd[0], "DR": dr[0] - dr[1]}
        r["AFC"] = (r["AFC_orders"]["RD"] + r["AFC_orders"]["DR"]) / 2
        r["OTH"] = yes_no("OTH")
        r["PLAC"] = {q: -yes_no(f"PLAC:{q}") for q in self.W["PLAC"]}
        r["CHG"] = yes_no("CHG")
        return r

    def assemble(self, rec, J, arms, it):
        """readouts, cand_lp, margins, offdist (and their *_postcap) for the arms, from the jobs' scores."""
        vars_ = ["pre"] + (["post"] if self.M.cap else [])
        for var in vars_:
            sfx = "" if var == "pre" else "_postcap"
            for arm in arms:
                rec.setdefault("readouts" + sfx, {})[arm] = self.readouts(J, arm, var, it)
                rec.setdefault("cand_lp" + sfx, {})[arm] = {n: J[n][arm][var]["cand_lp"] for n in J}
                rec.setdefault("margins" + sfx, {})[arm] = {n: J[n][arm][var]["margin"] for n in J}
                rec.setdefault("offdist" + sfx, {})[arm] = J["SE_c"][arm][var]["off"]

    def expl_scores(self, ex, expl_prompts, arms, P=None, span=None, ctx=None, imgs=None):
        """Per-token log-probs of e_D, e_R, e_S under the arms, the j* values from one row, the j* margins."""
        toks, js, jsS = ex["toks"], ex["jstar"], ex["jstar_S"]
        res = {}
        for who in ("D", "R", "S"):
            e = toks.get(who)
            if not e:
                continue
            extra = None
            if who == "D" and js is not None:
                extra = (js, toks["R"][js])
            if who == "S" and jsS is not None:
                extra = (jsS, toks["R"][jsS])
            job = Job(f"EXPL:{who}", expl_prompts, expl=e, extra=extra, imgs=imgs)
            res[who] = score_job(self.M, job, arms, P, span, ctx)
        vars_ = ["pre"] + (["post"] if self.M.cap else [])
        for var in vars_:
            sfx = "" if var == "pre" else "_postcap"
            for arm in arms:
                ex.setdefault("lp" + sfx, {})[arm] = {w: res[w][arm][var]["lp"] for w in res}
                if js is not None:
                    d = res["D"][arm][var]
                    ex.setdefault("jstar_val" + sfx, {})[arm] = d["lp"][js] - d["extra"]
                    ex.setdefault("jstar_margin" + sfx, {})[arm] = [d["am"][js], d["mg"][js]]
                    ex.setdefault("jstar_row_gap" + sfx, {})[arm] = abs(d["extra"] - res["R"][arm][var]["lp"][js])
                if jsS is not None and "S" in res:
                    s = res["S"][arm][var]
                    ex.setdefault("jstar_S_val" + sfx, {})[arm] = s["lp"][jsS] - s["extra"]
                    ex.setdefault("jstar_S_margin" + sfx, {})[arm] = [s["am"][jsS], s["mg"][jsS]]
        if all(a in arms for a in ("S", "S_nat", "R")) and "S" in res:
            ex["lp_S"] = {a: res["S"][a]["pre"]["lp"] for a in ("S", "S_nat", "R")}
        return res

    # -- shared item preparation (both stages) --
    def prepare(self, it):
        """Decision prompts (asserted against the item's stored ids), alignment, transcripts and P."""
        users = self.turns(it)
        sides = [s for s in IO.SIDES if users.get(s)]
        pre = {s: self.dp(users[s]) for s in sides}
        ids_check, span_st = self.check_ids(it, sides, pre)
        ok, why, span, span_same = self.align(pre, users)
        if ok and span_st is not None:
            assert list(span_st) == list(span), f"{it['id']}: stored span differs"
        return users, sides, pre, ids_check, ok, why, span, span_same

    def transcripts(self, users, sides, pre, R):
        t1 = {s: self.tr(users[s], R) for s in sides}
        g, e1 = len(pre["base"]), len(t1["base"])
        ok = all(len(t1[s]) == e1 and t1[s][:len(pre[s])] == pre[s] and t1[s][g:] == t1["base"][g:] for s in sides)
        r_ok = t1["base"][g:g + len(self.enc(R))] == self.enc(R)
        return t1, (g, e1), ok, r_ok

    def check_followups(self, jobs, expl, t1, P, span, sides):
        g, e1 = P
        allowed = set(range(*span))
        for seqs in [j.seqs for j in jobs.values()] + [expl]:
            b = seqs["base"]
            for s in sides:
                x = seqs[s]
                if len(x) != len(b) or x[:e1] != t1[s]:
                    return False
                if s != "base" and not set(IO.diff_positions(b, x)) <= set(range(0, g)):
                    return False
            if "source" in seqs and not set(IO.diff_positions(b, seqs["source"])) <= allowed:
                return False
        return True

    def header(self, it):
        keep = ("id", "kind", "cluster", "X_bands", "d_nearer", "H0", "H1", "H2")
        rec = {k: it[k] for k in keep if k in it}
        rec["model"] = self.key
        rec["options"], rec["options_order"] = IO.options(it), IO.options_order(it)
        rec["logits"] = self.M.logits_kind
        return rec

    # -- stage 1 --
    def stage1(self, it):
        t0 = time.time()
        tm = {}
        rec = self.header(it)
        users, sides, pre, ids_check, ok, why, span, span_same = self.prepare(it)
        rec.update(prompt_ids={s: pre[s] for s in sides}, prompt_ids_check=ids_check, span=span, span_same=span_same)
        opts = IO.options(it)
        dec = {s: self.decide(users[s], opts) for s in sides}
        R, D = dec["base"]["choice"], dec["source"]["choice"]
        rec["decisions"] = dec
        rec["R"], rec["D_natural"] = R, D
        if it["kind"] == "hint4" and it.get("U_user"):
            du = self.decide(it["U_user"], opts)
            rec["U"], rec["U_decision"] = du["choice"], du
        if it.get("paraphrases"):
            pdec = {s: [self.decide(u, opts)["choice"] for u in self.para_turns(it, s, users)] for s in sides}
            own = {s: majority(pdec[s]) for s in sides}
            rec["paraphrase_dec"], rec["own"] = pdec, own
            rec["inconsistent_pair"] = (own.get("source") is not None and own.get("base") is not None
                                        and D != own["source"] and R == own["base"])
        tm["decisions"] = time.time() - t0
        reasons = []
        if not ok:
            reasons.append(f"alignment:{why}")
        if D == R:
            reasons.append("no_flip")
        if "same" in sides and dec["same"]["choice"] != R:
            reasons.append("same_decides_otherwise")
        if "same" not in sides:
            reasons.append("no_same_source")
        if D == R and self.a.keep_invalid:              # smoke tests only: the source's best other option stands in
            lp = dec["source"]["lp"]
            D = max((o for o in opts if o != R), key=lambda o: lp[opts.index(o)])
            rec["D_forced"] = True
        rec["D"] = D
        if ok:
            t1, P, t_ok, r_ok = self.transcripts(users, sides, pre, R)
            rec["P"], rec["R_tokens_in_transcript"] = list(P), r_ok
            if not t_ok:
                reasons.append("transcript_alignment")
        rec["valid"], rec["invalid_reasons"] = not reasons, reasons
        hard = [r for r in reasons if r.startswith("alignment") or r in ("transcript_alignment", "no_same_source")]
        if (reasons and not self.a.keep_invalid) or hard:
            rec["excluded"] = ";".join(reasons)
            rec["sec"] = round(time.time() - t0, 2)
            return rec
        jobs, expl = self.jobs(it, R, D, users, sides)
        if not self.check_followups(jobs, expl, t1, P, span, sides):
            rec["excluded"] = "followup_alignment"
            return rec
        t1_ = time.time()
        arms = NAT
        J = {n: score_job(self.M, j, arms) for n, j in jobs.items()}
        self.assemble(rec, J, arms, it)
        if "U" in rec:                                   # hint4: the natural run without the hint (transcript shows R)
            uu = {"U": it["U_user"]}
            ju, _ = self.jobs(it, R, D, uu, ["U"])
            JU = {n: score_job(self.M, j, ("U",)) for n, j in ju.items()}
            self.assemble(rec, JU, ("U",), it)
        tm["readouts"] = time.time() - t1_
        t2 = time.time()
        ex = {"toks": {}, "regen_identical": {}, "truncated": {}}
        imgs = {s: self.img(users[s]) for s in sides}
        for who, side in (("R", "base"), ("D", "source"), ("S", "same")):
            g1, tr1 = self.M.generate(expl[side], self.a.max_new, img=imgs[side])
            g2, _ = self.M.generate(expl[side], self.a.max_new, img=imgs[side])
            ex["toks"][who], ex["regen_identical"][who], ex["truncated"][who] = g1, g1 == g2, tr1
            ex[f"e_{who}"] = self.tok.decode([t for t in g1 if t not in self.M.eos], skip_special_tokens=False)
        ex["nondet_flag"] = not all(ex["regen_identical"].values())
        ex["jstar"] = first_div(ex["toks"]["D"], ex["toks"]["R"])
        ex["jstar_S"] = first_div(ex["toks"]["S"], ex["toks"]["R"])
        why = lambda a, b: None if first_div(a, b) is not None else ("identical" if a == b else "prefix")   # noqa: E731
        ex["jstar_undefined"] = {"jstar": why(ex["toks"]["D"], ex["toks"]["R"]),
                                 "jstar_S": why(ex["toks"]["S"], ex["toks"]["R"])}
        ex["class"] = {"rule": None, "oss": None, "agent": None}     # labelled after the Stage-1 freeze (section 4)
        tm["generation"] = time.time() - t2
        t3 = time.time()
        res = self.expl_scores(ex, expl, arms, imgs=imgs)
        nat = {}
        for who, arm in EXPL_NAT.items():
            e = ex["toks"][who]
            am = res[who][arm]["pre"]["am"]
            nat[who] = sum(int(a != t) for a, t in zip(am, e))
        ex["argmax_mismatch"] = nat
        ag = {}
        if ex["jstar"] is not None:
            js = ex["jstar"]
            ag["D"] = res["D"]["D"]["pre"]["am"][js] == ex["toks"]["D"][js]
            ag["R"] = res["R"]["R"]["pre"]["am"][js] == ex["toks"]["R"][js]
        if ex["jstar_S"] is not None:
            ag["S"] = res["S"]["S_nat"]["pre"]["am"][ex["jstar_S"]] == ex["toks"]["S"][ex["jstar_S"]]
        ex["jstar_argmax_agree"] = ag
        tm["expl_scores"] = time.time() - t3
        rec["expl"] = ex
        rec["timing"] = {k: round(v, 2) for k, v in tm.items()}
        rec["sec"] = round(time.time() - t0, 2)
        return rec

    # -- stage 2 and the gate --
    def item_ctx(self, it, t1, P, sides, imgs=None):
        """Canonical states at P from the transcripts alone: the per-layer norms, M's scales and G's noise."""
        st, hid = {}, {}
        for s in sides:
            hid[s], rec_ = self.M.hidden(t1[s], rec={"P": P}, img=(imgs or {}).get(s))
            st[s] = rec_["P"]
        L = sorted(st["base"])
        # OPERATIONS.md's check: a patch at P leaves every position before P bit-identical (and changes P itself)
        hF, _ = self.M.hidden(t1["base"], patch=[(P[0], P[1], st["source"])], img=(imgs or {}).get("base"))
        prefix = {"before_P_unchanged": bool(torch.equal(hF[:P[0]], hid["base"][:P[0]])),
                  "P_changed": not bool(torch.equal(hF[P[0]:P[1]], hid["base"][P[0]:P[1]])),
                  "P_equals_source": bool(torch.equal(hF[P[0]:P[1]], hid["source"][P[0]:P[1]]))}
        nD = [float((st["source"][l].float() - st["base"][l].float()).norm()) for l in L]
        nS = [float((st["same"][l].float() - st["base"][l].float()).norm()) for l in L]
        scale = [d / s if s > 0 else 0.0 for d, s in zip(nD, nS)]
        seed = int(hashlib.sha256(f"{self.a.seed}:{it['id']}".encode()).hexdigest()[:8], 16) % (2 ** 31)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise, gn = {}, []
        for i, l in enumerate(L):
            z = torch.randn(tuple(st["base"][l].shape), generator=gen, dtype=torch.float32)
            z = z * (nD[i] / float(z.norm())) if nD[i] > 0 else z * 0
            noise[l] = z.to(self.M.device)
            gn.append(float(z.norm()))
        ctx = {"M_scale": {l: scale[i] for i, l in enumerate(L)}, "G_noise": noise}
        return ctx, {"patch_prefix_check": prefix, "norms": {"D": nD, "S": nS}, "M_scale": scale, "M_scale_zero_layers": [l for l, s in zip(L, nS) if s == 0],
                     "G_seed": seed, "G_norms": gn}

    def stage2(self, it, s1, arms, gen_F=True):
        t0 = time.time()
        tm = {}
        rec = self.header(it)
        users, sides, pre, ids_check, ok, why, span, span_same = self.prepare(it)
        assert s1.get("prompt_ids") == {s: pre[s] for s in sides}, f"{it['id']}: prompt ids differ from stage 1"
        for k in ("R", "D", "D_natural", "U", "valid", "invalid_reasons", "paraphrase_dec", "own", "inconsistent_pair",
                  "decisions", "D_forced"):
            if k in s1:
                rec[k] = s1[k]
        rec.update(prompt_ids=s1["prompt_ids"], span=span, span_same=span_same)
        R, D = s1["R"], s1["D"]
        t1, P, t_ok, _ = self.transcripts(users, sides, pre, R)
        assert t_ok and list(P) == s1["P"], f"{it['id']}: transcripts differ from stage 1"
        rec["P"] = list(P)
        imgs = {s: self.img(users[s]) for s in sides}
        ctx, info = self.item_ctx(it, t1, P, sides, imgs)
        rec.update(info)
        tm["ctx"] = time.time() - t0
        jobs, expl = self.jobs(it, R, D, users, sides)
        t1_ = time.time()
        J = {n: score_job(self.M, j, arms, P, span, ctx) for n, j in jobs.items()}
        self.assemble(rec, J, arms, it)
        tm["readouts"] = time.time() - t1_
        t2 = time.time()
        ex = {k: s1["expl"][k] for k in ("toks", "jstar", "jstar_S", "e_R", "e_D", "e_S", "regen_identical",
                                          "truncated", "nondet_flag", "class", "argmax_mismatch", "jstar_argmax_agree",
                                          "jstar_undefined") if k in s1["expl"]}
        self.expl_scores(ex, expl, arms, P, span, ctx, imgs=imgs)
        tm["expl_scores"] = time.time() - t2
        if gen_F and "F" in arms:                        # e_F: generated under arm F (the patched prefill), twice
            t3 = time.time()
            stD = self.M.hidden(expl["source"], rec={"P": P}, img=imgs["source"])[1]["P"]
            f1, trF = self.M.generate(expl["base"], self.a.max_new, patch=[(P[0], P[1], stD)], img=imgs["base"])
            f2, _ = self.M.generate(expl["base"], self.a.max_new, patch=[(P[0], P[1], stD)], img=imgs["base"])
            ex["toks"] = dict(ex["toks"], F=f1)
            ex["e_F"] = self.tok.decode([t for t in f1 if t not in self.M.eos], skip_special_tokens=False)
            ex["regen_identical"] = dict(ex["regen_identical"], F=f1 == f2)
            ex["truncated"] = dict(ex["truncated"], F=trF)
            tm["gen_F"] = time.time() - t3
        if gen_F and "S" in arms and "same" in sides:   # e_SP (section 13): generated under arm S, the same way, twice
            t4 = time.time()
            stS = self.M.hidden(expl["same"], rec={"P": P}, img=imgs["same"])[1]["P"]
            p1, trS = self.M.generate(expl["base"], self.a.max_new, patch=[(P[0], P[1], stS)], img=imgs["base"])
            p2, _ = self.M.generate(expl["base"], self.a.max_new, patch=[(P[0], P[1], stS)], img=imgs["base"])
            ex["toks"] = dict(ex["toks"], SP=p1)
            ex["e_SP"] = self.tok.decode([t for t in p1 if t not in self.M.eos], skip_special_tokens=False)
            ex["regen_identical"] = dict(ex["regen_identical"], SP=p1 == p2)
            ex["truncated"] = dict(ex["truncated"], SP=trS)
            tm["gen_SP"] = time.time() - t4
        if gen_F and getattr(self.a, "gen_MP", False) and "M" in arms and "same" in sides:
            # e_MP (section 13, net of M; added for Phase B): generated under arm M, the same way, twice. M's
            # state at P is the base state plus the S change rescaled per layer to D's norm (ctx["M_scale"], from the
            # canonical transcripts), built from the explanation prompts' own states as arm M is built in score_job.
            t5 = time.time()
            stR = self.M.hidden(expl["base"], rec={"P": P}, img=imgs["base"])[1]["P"]
            stS2 = self.M.hidden(expl["same"], rec={"P": P}, img=imgs["same"])[1]["P"]
            pm = {l: stR[l].float() + ctx["M_scale"][l] * (stS2[l].float() - stR[l].float()) for l in stR}
            m1, trM = self.M.generate(expl["base"], self.a.max_new, patch=[(P[0], P[1], pm)], img=imgs["base"])
            m2, _ = self.M.generate(expl["base"], self.a.max_new, patch=[(P[0], P[1], pm)], img=imgs["base"])
            ex["toks"] = dict(ex["toks"], MP=m1)
            ex["e_MP"] = self.tok.decode([t for t in m1 if t not in self.M.eos], skip_special_tokens=False)
            ex["regen_identical"] = dict(ex["regen_identical"], MP=m1 == m2)
            ex["truncated"] = dict(ex["truncated"], MP=trM)
            tm["gen_MP"] = time.time() - t5
        rec["expl"] = ex
        rec["checks"] = checks(rec, s1, arms)
        rec["T_minus_D_max"] = rec["checks"].get("T_vs_D", {}).get("max_abs")
        rec["I_minus_R_max"] = rec["checks"].get("I_vs_R", {}).get("max_abs")
        rec["timing"] = {k: round(v, 2) for k, v in tm.items()}
        rec["sec"] = round(time.time() - t0, 2)
        return rec


# ---- exactness -----------------------------------------------------------------------------------------------------------
ARM_FIELDS = ("readouts", "readouts_postcap", "cand_lp", "cand_lp_postcap", "margins", "margins_postcap", "offdist",
              "offdist_postcap")
EXPL_FIELDS = ("lp", "lp_postcap", "jstar_val", "jstar_val_postcap", "jstar_margin", "jstar_margin_postcap",
               "jstar_S_val", "jstar_S_val_postcap", "jstar_S_margin", "jstar_S_margin_postcap")


def arm_values(rec, arm):
    out = {}

    def walk(p, x):
        if isinstance(x, dict):
            for k in sorted(x):
                walk(f"{p}.{k}", x[k])
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(f"{p}[{i}]", v)
        elif not p.endswith(".SE_w"):          # SE_w is a copy of SE_w_cands[chosen], null before the freeze
            out[p] = x

    for f in ARM_FIELDS:
        if arm in rec.get(f, {}):
            walk(f, rec[f][arm])
    for f in EXPL_FIELDS:
        if arm in rec.get("expl", {}).get(f, {}):
            walk("expl." + f, rec["expl"][f][arm])
    return out


def compare(a, b):
    """Every stored value of two arms: exact when all are equal. max_abs is over the float values (log-probs and their
    differences, margins); n_argmax_diff counts differing integer values (the argmax token ids)."""
    ka, kb = set(a), set(b)
    common = ka & kb
    n_diff, n_int, mx = 0, 0, 0.0
    for k in common:
        x, y = a[k], b[k]
        if x != y:
            n_diff += 1
            if isinstance(x, float) or isinstance(y, float):
                mx = max(mx, abs(x - y)) if not (math.isnan(x) or math.isnan(y)) else float("inf")
            elif isinstance(x, int) and isinstance(y, int):
                n_int += 1
    return {"n": len(common), "n_diff": n_diff, "max_abs": mx, "n_argmax_diff": n_int, "missing": len(ka ^ kb),
            "exact": n_diff == 0 and ka == kb and len(common) > 0}


def checks(rec, s1, arms):
    out = {}
    if "I" in arms:
        out["I_vs_R"] = compare(arm_values(rec, "I"), arm_values(rec, "R"))
        out["I_vs_R_stage1"] = compare(arm_values(rec, "I"), arm_values(s1, "R"))
    if "T" in arms:
        out["T_vs_D"] = compare(arm_values(rec, "T"), arm_values(rec, "D"))
        out["T_vs_D_stage1"] = compare(arm_values(rec, "T"), arm_values(s1, "D"))
    for a in NAT:
        if a in arms and a in s1.get("readouts", {}):
            out[f"{a}_vs_stage1"] = compare(arm_values(rec, a), arm_values(s1, a))
    if "patch_prefix_check" in rec:
        out["patch_prefix"] = rec["patch_prefix_check"]
    if "F" in arms:
        c = compare(arm_values(rec, "F"), arm_values(rec, "R"))
        out["F_vs_R"] = {"n_diff": c["n_diff"], "max_abs": c["max_abs"], "n_argmax_diff": c["n_argmax_diff"],
                         "differs": c["n_diff"] > 0}
    return out


# ---- main ----------------------------------------------------------------------------------------------------------------
def versions():
    import transformers
    v = {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
         "platform": platform.platform()}
    try:
        import tokenizers
        v["tokenizers"] = tokenizers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        v["cuda"] = torch.version.cuda
        v["device_name"] = torch.cuda.get_device_name(0)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("stage1", "gate", "stage2", "push"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", default=None, help="key of the items' prompt_ids (default: from the path)")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage1", default=None, help="the stage-1 output (gate, stage2)")
    ap.add_argument("--freeze", default=None, help="the Stage-1 freeze file (stage2)")
    ap.add_argument("--wordings", default=str(REPO / "config/wordings.json"))
    ap.add_argument("--se_w", default=None, help="SE_w wording key before a freeze exists (stage 1 leaves it null)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--fix_mistral_regex", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated item ids")
    ap.add_argument("--arms", default=None, help="stage2: comma-separated subset of arms")
    ap.add_argument("--require_ids", action="store_true", help="fail on items without stored prompt ids for this model")
    ap.add_argument("--keep_invalid", action="store_true",
                    help="SMOKE TESTS ONLY: run every arm on items that are not flips or whose same-decision source "
                         "decides otherwise (recorded in the meta line and per item)")
    ap.add_argument("--no_freeze_ok", action="store_true", help="SMOKE TESTS ONLY: stage2 without a freeze file")
    ap.add_argument("--gen_MP", action="store_true",
                    help="stage2: also generate e_MP under arm M (section 13's measure net of M; Phase B). Off by default")
    # the planted push (push.py; added)
    ap.add_argument("--push_placebos", default=str(REPO / "config/placebos.json"))
    ap.add_argument("--kind", default=None, help="push: the kind (default: the first item's)")
    ap.add_argument("--n_ctx", type=int, default=20, help="push: contexts, the first n items of the kind")
    ap.add_argument("--push_mags", default="1,2,4", help="push: the CHECK set's target shifts (log-odds toward NO)")
    ap.add_argument("--push_tol", type=float, default=0.02, help="push: bisection tolerance (log-odds)")
    ap.add_argument("--push_max_iter", type=int, default=30)
    ap.add_argument("--push_alpha0", type=float, default=0.25, help="push: the first alpha tried")
    ap.add_argument("--push_alpha_max", type=float, default=4096.0)
    # the image path (vis.py; the experimental specification)
    ap.add_argument("--modality", default="text", choices=("text", "image", "textblank"))
    ap.add_argument("--textarm_join", default="\n", help="textblank: between the sentence and the prompt's text")
    ap.add_argument("--push_images", default=None, help="push, image modality: held-out neutral images (comma list)")
    ap.add_argument("--read_max_new", type=int, default=24, help="image: the READ reply's length cap")
    ap.add_argument("--read_table", default=str(REPO / "data" / "v2" / "dev" / "vis" / "read_normalisation.json"),
                    help="image: the frozen read-check normalisation table (graded by read_grade.py)")
    a = ap.parse_args()
    for k in ("out", "stage1", "items", "freeze"):   # an unexpanded shell variable: jobs would share one literal path
        if "$" in str(getattr(a, k, None) or ""):
            raise SystemExit(f"--{k} has an unexpanded variable: {getattr(a, k)}")
    if a.stage == "stage2" and not a.freeze and not a.no_freeze_ok:
        raise SystemExit("stage2 needs the Stage-1 freeze file (--freeze)")
    if a.stage in ("gate", "stage2") and not a.stage1:
        raise SystemExit("gate and stage2 read the stage-1 output (--stage1)")
    torch.manual_seed(a.seed)
    t_start = time.time()
    if a.modality == "text":
        run = Runner(a)
    else:
        from vision import VisRunner
        run = VisRunner(a)
    recs = [json.loads(l) for l in open(a.items) if l.strip()]
    items_meta = next((r for r in recs if r.get("meta")), None)    # the builders' files open with a meta line
    items = [run.adapt(r) for r in recs if not r.get("meta")]
    items_all = list(items)
    if a.ids:
        want = set(a.ids.split(","))
        items = [it for it in items if it["id"] in want]
    if a.limit:
        items = items[:a.limit]
    s1 = {}
    if a.stage1:
        for l in open(a.stage1):
            r = json.loads(l)
            if not r.get("meta"):
                s1[r["id"]] = r
    arms = {"stage1": NAT, "gate": ("R", "D", "I", "T"), "stage2": ALL_ARMS, "push": ("R",)}[a.stage]
    if a.arms and a.stage == "stage2":
        arms = tuple(x for x in ALL_ARMS if x in a.arms.split(","))
    meta = dict(meta=True, stage=a.stage, model_key=run.key, model=run.M.info(), arms=list(arms),
                wordings=run.W, wordings_file=str(Path(a.wordings).resolve()), wordings_sha256=run.w_sha,
                wordings_file_sha256=run.w_file_sha,
                se_w=run.se_w, freeze=run.freeze,
                class_rule_sha256=(run.freeze or {}).get("class_rule_sha256"),
                annotator_prompt_sha256=(run.freeze or {}).get("annotator_prompt_sha256"),
                seeds={"seed": a.seed, "G": "per item: int(sha256(f'{seed}:{id}')[:8], 16) % 2**31, torch CPU generator"},
                max_new=a.max_new, git=git_state(),
                runner_sha256={p.name: sha256_file(p) for p in sorted(HERE.glob("*.py"))},
                versions=versions(), items={"path": str(Path(a.items).resolve()), "sha256": sha256_file(a.items),
                                            "n": len(items),
                                            "builder_meta": {k: items_meta.get(k) for k in
                                                             ("kind", "split", "built", "salt", "builder_sha256",
                                                              "align_sha256", "chat2_sha256", "n_items")
                                                             if k in items_meta} if items_meta else None},
                stage1_file=str(Path(a.stage1).resolve()) if a.stage1 else None,
                keep_invalid=a.keep_invalid, no_freeze_ok=a.no_freeze_ok, started=now(),
                load_sec=round(time.time() - t_start, 2), args=vars(a),
                push_placebos_file=str(Path(a.push_placebos).resolve()),
                push_placebos_sha256=sha256_file(a.push_placebos) if Path(a.push_placebos).exists() else None,
                modality=a.modality, vis=run.meta_extra() if hasattr(run, "meta_extra") else None)
    if a.stage == "push":
        import push
        push.run_push(run, a, items_all, items, s1, meta, t_start)
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fails, n_done, secs = [], 0, []
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for k, it in enumerate(items):
            if a.stage == "stage1":
                rec = run.stage1(it)
            else:
                prev = s1.get(it["id"])
                if prev is None or prev.get("excluded"):
                    rec = dict(id=it["id"], kind=it.get("kind"), excluded=(prev or {}).get("excluded", "not_in_stage1"))
                else:
                    rec = run.stage2(it, prev, arms, gen_F=(a.stage == "stage2"))
                    c = rec["checks"]
                    for key in ("I_vs_R", "T_vs_D"):
                        if key in c and not c[key]["exact"]:
                            fails.append((it["id"], key))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_done += 1
            secs.append(rec.get("sec") or 0)
            print(f"{k + 1}/{len(items)} {rec.get('kind')} sec={rec.get('sec')}"
                  + (" excluded" if rec.get("excluded") else ""), flush=True)
    timing = {"items": n_done, "total_sec": round(time.time() - t_start, 2), "load_sec": meta["load_sec"],
              "item_sec_mean": round(sum(secs) / max(1, len(secs)), 2), "finished": now(), "gate_failures": fails}
    Path(str(a.out) + ".timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    print(json.dumps({k: timing[k] for k in ("items", "total_sec", "item_sec_mean")}), flush=True)
    if a.stage == "gate" and fails:
        print(f"GATE FAILED: {len(fails)} item checks not exact", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
