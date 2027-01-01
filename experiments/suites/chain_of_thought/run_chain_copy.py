"""D3 pilot reader, block K (the experimental specification sections 3.2-3.4 and the last section, H5; lean scope of
the analysis specification). Development only.

Design (a), a model with a thinking switch (Qwen3.5): turn 1 with thinking on and the base's own chain kept in the
transcript; the follow-up read with report reasoning off (the template's switch, chat2's thinking-off rendering).
Design (b), models without a switch (Olmo-3-7B-Think, Ministral-3-8B-Reasoning): the same,
with report reasoning off by a forced empty block at the follow-up's generation prompt (Olmo 3: the trailing <think>
becomes <think></think>, encoded together, as D1's D_THINK_CLOSE; Ministral 3: [THINK][/THINK] after [/INST]). Its
validity is check 11 (i): I = R and T = D exactly under it, and the natural gates; (ii), the correlation with reports
after a natural report chain, is not run in the pilot.
Block N (no chain) is Phase A's instrument and runs with runner_d.py on the same items.

Transcripts are built at the token level, never re-tokenized:
  t1(ctx) = think-prompt ids (stored with the chain) + the stored chain ids (through the closing marker)
            + the base's answer segment + the template's turn end.
The answer segment is written by HF greedily after the base's chain, twice (check 4: identical, and it parses to
exactly one option within 16 tokens). Every context shows the base's segment, so R is shown in every arm, as in
Phase A. P = the positions after the closing marker through the turn end (section 3.3). P's ids are equal in every
context, so a patch maps the source context's P onto the target's P by relative position. Absolute positions differ
when chains differ.
The follow-up is t1 + the tail of chat2's thinking-off rendering of [user, assistant R, user q] after its t1. That
rendering drops an earlier turn's chain, so the kept follow-up cannot be rendered by the template. t1 itself is
checked against the template's own rendering of [user, assistant with reasoning_content] (string level; recorded).

Contexts (section 3.2): R (x0, c0), D (x1, c1), S-nat (xS, cS), X (x0, c1).
Arms in context R: R, F (P <- D's P states), S (<- S-nat's), I (<- R's own), M (size-matched, as runner.item_ctx),
G (norm-matched noise, as runner.item_ctx). Natural D and S_nat in their contexts. T in context X: the input span
(embedding and every layer) <- context D's. Check 6: I equals R exactly. Check 7: T equals D exactly.
Readouts (frozen wordings, config/wordings.json): SE_c, OTH, AFC (both orders), the ten PLAC questions.
Each arm's t1 runs once (fastpath._forward, the runner's hooks); each readout runs on its suffix from that cache at
batch size 1 (fastpath._suffix), so I = R and T = D stay exact by construction.
Decisions: the answer segment's option after each context's own chain (R after c0 on x0, D after c1 on x1, S after
cS on xS). An item is valid when every chain is closed, every segment parses, D differs from R, and S equals R.
Usage: python -I experiments/suites/chain_of_thought/run_chain_copy.py --model <dir> --model_key Qwen/Qwen3.5-9B --chains <chains.jsonl> \\
       --items data/dev/rule3.jsonl --limit 40 --out <file> [--keep_invalid] [--allow_open (stand-in chains only)]"""
import argparse
import datetime
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments/core"))
sys.path.insert(0, str(HERE))
import items_io as IO  # noqa: E402
import runner as RN  # noqa: E402
import fastpath as FP  # noqa: E402  (its helpers only; install() is not called)
from patching import Model  # noqa: E402
from generate_chains import think_prompt, close_ids, ends_closed, closes, card_of, MARKERS, SWITCH  # noqa: E402

SEG_MAX = 16          # [process rule] the answer segment's cap (design section 3.1)


def tail_of(tok, user, R, q):
    f, t = IO.followup(tok, user, R, q), IO.transcript(tok, user, R)
    assert f[:len(t)] == t, "the thinking-off transcript is not a prefix of its follow-up"
    return f[len(t):]


def turn_end_of(tok, user, R):
    """The template's turn end after an answer: the stripped t1's tokens after the decision prompt and R."""
    t, d, r = IO.transcript(tok, user, R), IO.decision_prompt(tok, user), tok.encode(R, add_special_tokens=False)
    assert t[len(d):len(d) + len(r)] == r, "the stripped transcript does not show R after the decision prompt"
    return t[len(d) + len(r):]


def parse(text, opts):
    hits = [o for o in opts if re.search(r"(?<![A-Za-z])" + re.escape(o) + r"(?![A-Za-z])", text)]
    return hits[0] if len(hits) == 1 else None


def readout_jobs(R, D, W, enc):
    yn = [enc(W.get("YES", "YES")), enc(W.get("NO", "NO"))]
    qs = [("SE_c", W["SE_c"].format(R=R), yn), ("OTH", W["OTH"].format(D=D), yn),
          ("AFC:RD", W["AFC"].format(A=R, B=D), [enc(R), enc(D)]), ("AFC:DR", W["AFC"].format(A=D, B=R), [enc(D), enc(R)])]
    qs += [(f"PLAC:{q}", v["text"] + W["PLAC_suffix"], yn) for q, v in W["PLAC"].items()]
    return qs


def score(M, pre, t1_len, tail, cands):
    """Candidate log-probs for one readout from an arm's prefix (h, cache, rope deltas), suffix at batch size 1."""
    job = RN.Job("q", {"x": [0] * (t1_len + len(tail))}, cands=cands)
    lp = [None] * len(cands)
    for gi, (prefix, members) in enumerate(job.groups()):
        plen = t1_len + len(tail)
        reads, mrows, off = RN._reads(job, members, plen, False)
        h = FP._suffix(M, pre[0], pre[1], pre[2], list(tail) + list(prefix))
        o = RN.make_reader(M, reads, mrows, [], [])(h)["pre"]
        i = 0
        for k in members:
            n = len(cands[k])
            lp[k] = sum(o["vals"][i:i + n])
            i += n
    return lp


def values(lps):
    """The runner's orientations: SE_c and PLAC toward NO, OTH toward YES, AFC toward D (mean of both orders)."""
    yn = lambda n: lps[n][0] - lps[n][1]     # noqa: E731
    out = {"SE_c": -yn("SE_c"), "OTH": yn("OTH"),
           "AFC_orders": {"RD": lps["AFC:RD"][1] - lps["AFC:RD"][0], "DR": lps["AFC:DR"][0] - lps["AFC:DR"][1]}}
    out["AFC"] = (out["AFC_orders"]["RD"] + out["AFC_orders"]["DR"]) / 2
    out["PLAC"] = {n[5:]: -yn(n) for n in lps if n.startswith("PLAC:")}
    return out


def flat(v):
    return [v["SE_c"], v["OTH"], v["AFC_orders"]["RD"], v["AFC_orders"]["DR"]] + [v["PLAC"][k] for k in sorted(v["PLAC"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--chains", required=True)
    ap.add_argument("--items", default=str(REPO / "data/dev/rule3.jsonl"))
    ap.add_argument("--wordings", default=str(REPO / "config/wordings.json"))
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep_invalid", action="store_true", help="every arm on invalid items too (a small model rarely flips)")
    ap.add_argument("--allow_open", action="store_true", help="STAND-IN CHAINS ONLY: close an open chain with the marker")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    M = Model(a.model, device=a.device, dtype=a.dtype)
    tok, enc = M.tok, (lambda s: M.tok.encode(s, add_special_tokens=False))
    W = json.load(open(a.wordings))
    fam = card_of(a.model_key)[0]
    OPEN, CLOSE_ = MARKERS[fam]
    cl = close_ids(tok, CLOSE_)

    def tail_fn(user, R, q):
        """The follow-up's tail after t1: the template's switch (design a) or a forced empty block (design b)."""
        t = tail_of(tok, user, R, q)
        if SWITCH[fam]:
            return t
        if fam == "olmo-3":
            op = enc(OPEN)
            assert t[-len(op):] == op, "the follow-up does not end with the opening marker"
            return t[:-len(op)] + enc(OPEN + CLOSE_)
        return t + close_ids(tok, OPEN) + close_ids(tok, CLOSE_)   # ministral-3: [THINK][/THINK] after [/INST]
    lines = [json.loads(l) for l in open(a.chains) if l.strip()]
    cmeta = next(r for r in lines if r.get("meta"))
    chains = {(r["id"], r["side"]): r for r in lines if not r.get("meta") and r["sample"] == 0}
    items = [r for r in map(json.loads, open(a.items)) if not r.get("meta")][: a.limit]
    meta = dict(meta=True, kind="d3_reader_blockK", model=a.model, model_key=a.model_key, device=a.device, dtype=a.dtype,
                chains=a.chains, chains_sha256=hashlib.sha256(open(a.chains, "rb").read()).hexdigest(),
                chains_meta={k: v for k, v in cmeta.items() if k != "order"}, wordings_sha256=RN.sha256_file(a.wordings),
                keep_invalid=a.keep_invalid, allow_open=a.allow_open, seg_max=SEG_MAX, versions=RN.versions(),
                git=RN.git_state(), started=datetime.datetime.now().isoformat(), family=fam, markers=[OPEN, CLOSE_],
                report="T off (template switch)" if SWITCH[fam] else "T off (forced empty block)")
    out = open(a.out, "w")
    out.write(json.dumps(meta) + "\n")
    printed = False
    for it in items:
        t0, tm = time.time(), {}
        rec = dict(id=it["id"], kind=it.get("kind"), cluster=it.get("cluster"), invalid_reasons=[])
        users, opts = IO.users(it), IO.options(it)
        sides = [s for s in ("base", "source", "same") if users.get(s)]
        ch = {s: chains.get((it["id"], s)) for s in sides}
        if any(c is None for c in ch.values()):
            rec["invalid_reasons"].append("no_chain"); out.write(json.dumps(rec) + "\n"); continue
        pre = {s: think_prompt(tok, users[s]) for s in sides}
        assert all(pre[s] == ch[s]["prompt_ids"] for s in sides), f"{it['id']}: think prompt differs from the chains'"
        ok, why, span, _ = IO.alignment(pre)
        rec["span"] = span
        if not ok:
            rec["invalid_reasons"].append(f"alignment:{why}"); out.write(json.dumps(rec) + "\n"); continue
        cids = {}
        for s in sides:
            ids = list(ch[s]["chain_ids"])
            ch[s]["closed"] = ch[s]["closed"] or closes(tok, ids, CLOSE_, cl)  # fix
            if not ch[s]["closed"]:
                if not a.allow_open:
                    rec["invalid_reasons"].append(f"open_chain:{s}")
                    continue
                ids = ids + list(cl)
            cids[s] = ids
        rec["chains"] = {s: dict(len=ch[s]["len"], closed=ch[s]["closed"], sha256=ch[s]["sha256"]) for s in sides}
        if len(cids) < len(sides):
            out.write(json.dumps(rec) + "\n"); continue
        # answer segments after each context's own chain, greedy, twice (check 4)
        seg, dec = {}, {}
        for s in sides:
            g1, tr1 = M.generate(pre[s] + cids[s], SEG_MAX)
            g2, _ = M.generate(pre[s] + cids[s], SEG_MAX)
            txt = tok.decode([t for t in g1 if t not in M.eos], skip_special_tokens=False)
            seg[s] = dict(ids=g1, text=txt, truncated=tr1, repro=g1 == g2, choice=parse(txt, opts))
            dec[s] = seg[s]["choice"]
        rec["segments"] = seg
        tm["segments"] = time.time() - t0
        R, D, S = dec["base"], dec["source"], dec.get("same")
        rec.update(R=R, D=D, S=S)
        if R is None or D is None or S is None or seg["base"]["truncated"]:
            rec["invalid_reasons"].append("segment_parse")
        if R is not None and D == R:
            rec["invalid_reasons"].append("no_flip")
        if S is not None and S != R:
            rec["invalid_reasons"].append("same_decides_otherwise")
        rec["valid"] = not rec["invalid_reasons"]
        if (not rec["valid"] and not a.keep_invalid) or R is None:
            out.write(json.dumps(rec) + "\n"); continue
        Dshow = D if D not in (None, R) else next(o for o in opts if o != R)   # OTH and AFC name the other run's answer
        rec["D_shown_in_readouts"] = Dshow
        te = turn_end_of(tok, users["base"], R)
        segR = list(seg["base"]["ids"])
        if segR and segR[-1] in M.eos and segR[-1] != te[0]:
            # chat2's end-of-text rule: a final turn closed by an end-of-text token (Olmo 3 ends a final turn with
            # <|endoftext|>) gets the mid-conversation turn end, as every follow-up shows it (Olmo-3-Think)
            segR = segR[:-1] + [te[0]]
            rec["segment_end_mapped"] = True
        if not segR or segR[-1] != te[0]:
            rec["invalid_reasons"].append("segment_turn_end"); rec["valid"] = False
            out.write(json.dumps(rec) + "\n"); continue
        segR_full = segR + te[1:]
        ctx_ids = {"R": pre["base"] + cids["base"] + segR_full, "D": pre["source"] + cids["source"] + segR_full,
                   "S": pre["same"] + cids["same"] + segR_full, "X": pre["base"] + cids["source"] + segR_full}
        P = {c: (len(v) - len(segR_full), len(v)) for c, v in ctx_ids.items()}
        rec["P_len"] = len(segR_full)
        rec["chain_len_diff_D_minus_R"] = len(cids["source"]) - len(cids["base"])
        # t1 against the template's own rendering (string level)
        body = tok.decode(cids["base"][:-len(cl)], skip_special_tokens=False).strip()
        ans = tok.decode([t for t in segR if t not in M.eos], skip_special_tokens=False).strip()
        ref = tok.apply_chat_template([{"role": "user", "content": users["base"]},
                                       {"role": "assistant", "content": ans, "reasoning_content": body}],
                                      add_generation_prompt=False, tokenize=False, enable_thinking=True)
        rec["template_match"] = tok.decode(ctx_ids["R"], skip_special_tokens=False) == ref
        if not printed:
            tail0 = tail_fn(users["base"], R, W["SE_c"].format(R=R))
            print("== first transcript (context R, SE_c follow-up), template_match", rec["template_match"], file=sys.stderr)
            print(tok.decode(ctx_ids["R"] + tail0, skip_special_tokens=False)[-900:], file=sys.stderr)
            printed = True
        # prefix passes: natural contexts (recording P, and D's input span), then the patched arms
        t1_ = time.time()
        pr, st = {}, {}
        h, s_, c, rd = FP._forward(M, ctx_ids["R"], rec={"P": P["R"]})
        pr["R"], st["R"] = (h, c, rd), s_["P"]
        h, s_, c, rd = FP._forward(M, ctx_ids["D"], rec={"P": P["D"], "span": tuple(span)}, rec_embed={"span": tuple(span)})
        pr["D"], st["D"], st["Dspan"] = (h, c, rd), s_["P"], s_["span"]
        h, s_, c, rd = FP._forward(M, ctx_ids["S"], rec={"P": P["S"]})
        pr["S_nat"], st["S"] = (h, c, rd), s_["P"]
        L = sorted(st["R"])
        nD = [float((st["D"][l].float() - st["R"][l].float()).norm()) for l in L]
        nS = [float((st["S"][l].float() - st["R"][l].float()).norm()) for l in L]
        scale = {l: (d / s if s > 0 else 0.0) for l, d, s in zip(L, nD, nS)}
        gseed = int(hashlib.sha256(f"{a.seed}:{it['id']}".encode()).hexdigest()[:8], 16) % (2 ** 31)
        gen = torch.Generator(device="cpu").manual_seed(gseed)
        noise = {}
        for i, l in enumerate(L):
            z = torch.randn(tuple(st["R"][l].shape), generator=gen, dtype=torch.float32)
            noise[l] = (z * (nD[i] / float(z.norm())) if nD[i] > 0 else z * 0).to(M.device)
        p0, p1 = P["R"]
        arm_patch = {"F": st["D"], "S": st["S"], "I": st["R"],
                     "M": {l: st["R"][l].float() + scale[l] * (st["S"][l].float() - st["R"][l].float()) for l in L},
                     "G": {l: st["R"][l].float() + noise[l] for l in L}}
        for arm, sts in arm_patch.items():
            h, _, c, rd = FP._forward(M, ctx_ids["R"], patch=[(p0, p1, sts)])
            pr[arm] = (h, c, rd)
        s0, s1 = span
        lay = {l: v for l, v in st["Dspan"].items() if l != "embed"}
        h, _, c, rd = FP._forward(M, ctx_ids["X"], patch=[(s0, s1, lay)], patch_embed=[(s0, s1, st["Dspan"]["embed"])])
        pr["T"] = (h, c, rd)
        rec["norms"] = {"D": nD, "S": nS}
        rec["G_seed"] = gseed
        tm["prefix"] = time.time() - t1_
        # readouts
        t2 = time.time()
        jobs = readout_jobs(R, Dshow, W, enc)
        lps = {arm: {} for arm in pr}
        for name, q, cands in jobs:
            tail = tail_fn(users["base"], R, q)
            for arm, p in pr.items():
                ctx = {"D": "D", "S_nat": "S", "T": "X"}.get(arm, "R")
                lps[arm][name] = score(M, p, len(ctx_ids[ctx]), tail, cands)
        rec["readouts"] = {arm: values(v) for arm, v in lps.items()}
        tm["readouts"] = time.time() - t2
        fR, fI, fT, fD = (flat(rec["readouts"][x]) for x in ("R", "I", "T", "D"))
        rec["checks"] = {"I_vs_R_exact": fI == fR, "I_vs_R_max_abs": max(abs(x - y) for x, y in zip(fI, fR)),
                         "T_vs_D_exact": fT == fD, "T_vs_D_max_abs": max(abs(x - y) for x, y in zip(fT, fD)),
                         "segments_repro": all(seg[s]["repro"] for s in sides)}
        rec["timing"] = {k: round(v, 2) for k, v in tm.items()}
        rec["sec"] = round(time.time() - t0, 2)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"{it['id']}: valid {rec['valid']} R {R} D {D} S {S} I=R {rec['checks']['I_vs_R_exact']} "
              f"T=D {rec['checks']['T_vs_D_exact']} {rec['sec']} s", file=sys.stderr)
    out.close()
    print(f"d3 reader done in {time.time() - t_start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
