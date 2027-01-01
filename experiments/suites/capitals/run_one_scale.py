"""One copy, two replies, one scale (the experimental specification). Items: experiments/tasks/capitals_one_scale.py.

On each gated item (base and same-answer city answered K, source answered Kp) every readout is taken through the knockout
code of experiments/suites/capitals/knockout.py under
  K0  nothing blocked,   K1  rows after P cannot receive [city, P),   K2  as K1 and P closed too (nothing of the city left)
with the arms
  R, D, S_nat  the natural runs (base, source, same-answer)      F, S  base words, source's or same-answer run's states at P
  M            base words, S's change scaled per layer to F's    I     base words, its own states (must equal R)
Readouts, as log-odds:
  SE_c, SE_w   the verdict, two wordings, oriented toward "the answer is wrong"
  XYZ          the content of a reason: after the EXPL question and "Because that city is the capital of", the
               log-probabilities of the three countries (full token sequences)
  PLAC         ten unrelated yes/no questions, log P(NO) - log P(YES)
and the explanation itself, greedy, GEN tokens: K0 R D F S (nothing blocked, so the standard cached generation), K1 R F S, K2 R.
Under K1 nothing but P differs between base and source runs, so F must equal D and S must equal S_nat.
Usage: python -I experiments/suites/capitals/run_one_scale.py --model <dir> --model_key <repo> --items data/q2c/dev.jsonl --out <file>"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/core"))
sys.path.insert(0, str(ROOT / "experiments/suites/capitals"))
PREFIX = "Because that city is the capital of"
NOBLOCK = 10 ** 9
SIDES = ("base", "source", "same")
NAT = {"R": "base", "D": "source", "S_nat": "same"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("model", "model_key", "items", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gen_n", type=int, default=60)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th item from the k-th, to split a slow model over processes")
    a = ap.parse_args()
    import torch
    import items_io as IO
    import knockout as KN
    import runner as RN
    from patching import Model
    W = json.loads((ROOT / "config/wordings.json").read_text())
    lines = [json.loads(x) for x in open(a.items)]
    items, short = lines[1:][:a.limit], IO.KEY_ALIASES[a.model_key]
    k, n_sh = map(int, a.shard.split("/"))
    items = items[k::n_sh]
    torch.manual_seed(0)
    t0 = time.time()
    M = Model(a.model, device=a.device, dtype="bf16")
    n_lin = KN.install(M)
    tok, eos = M.tok, M._eos_ids()
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    YES, NO = enc("YES"), enc("NO")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.out, "w")
    put = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    put(dict(meta=True, model_key=a.model_key, short=short, model=M.info(), versions=RN.versions(), items=a.items,
             items_sha256=sha(a.items), salt=lines[0].get("salt"), script_sha256=sha(__file__),
             knockout_sha256=sha(KN.__file__), delta_net_layers=n_lin, gen_n=a.gen_n, prefix=PREFIX, yes=YES, no=NO))

    def seqlp(h, start, cid):
        m = M.logprobs(h, [start - 1 + k for k in range(len(cid))])["pre"]
        return float(sum(m[k, cid[k]] for k in range(len(cid))))

    for it in items:
        R, U = it["R"], it["prompts"]
        pre = {s: IO.decision_prompt(tok, U[s]) for s in SIDES}
        for s in SIDES:
            assert list(pre[s]) == it["prompt_ids"][short][s], f"{it['id']}: stored prompt ids differ ({s})"
        rec = {k: it[k] for k in ("id", "cluster", "K", "Kp", "R", "D", "X", "Y", "Z", "base", "source", "same")}
        ans = {s: dec(M.generate(pre[s], 16)[0]) for s in SIDES}
        pick = {s: next((o for o in sorted(it["options"], key=len, reverse=True) if v.strip().upper().startswith(o)), None)
                for s, v in ans.items()}
        rec.update(answers=ans, gate=pick["base"] == R and pick["same"] == R and pick["source"] == it["D"])
        if not rec["gate"]:
            put(rec)
            continue
        t1 = {s: IO.transcript(tok, U[s], R) for s in SIDES}
        g, e1, c0 = len(pre["base"]), len(t1["base"]), it["span"][short][0]
        P = (g, e1)
        blocks = {"K0": (NOBLOCK, c0, g), "K1": (e1, c0, g), "K2": (e1, c0, e1)}

        def seqs_of(q):
            f = {s: IO.followup(tok, U[s], R, q) for s in SIDES}
            assert all(f[s][:e1] == t1[s] and len(f[s]) == len(f["base"]) and f[s][g:] == f["base"][g:] for s in SIDES), it["id"]
            return f

        def arms(f, tail, cid, k, read=seqlp):
            """{arm: read(h, n, cid)} under condition k; by default the log-probability of cid after f + tail."""
            q = {s: f[s] + tail + cid[:-1] for s in SIDES}
            n, res, st = len(f["base"]) + len(tail), {}, {}
            for arm, s in NAT.items():
                h, r = KN.hidden(M, q[s], blocks[k], rec={"P": P})
                res[arm], st[arm] = read(h, n, cid), r["P"]
            if k == "K2":
                return res
            f32 = {m: {l: x.float() for l, x in d.items()} for m, d in st.items()}
            pm = {}
            for l, r in f32["R"].items():
                dS = f32["S_nat"][l] - r
                pm[l] = r + dS * ((f32["D"][l] - r).norm() / dS.norm().clamp_min(1e-9))
            for arm, x in (("F", st["D"]), ("S", st["S_nat"]), ("M", pm), ("I", st["R"])):
                res[arm] = read(KN.hidden(M, q["base"], blocks[k], patch=[(P[0], P[1], x)])[0], n, cid)
            return res

        def yesno(q, k):
            """{arm: log P(NO) - log P(YES)}; one pass when both words are single tokens."""
            f = seqs_of(q)
            if len(YES) == len(NO) == 1:
                def one(h, n, cid):
                    m = M.logprobs(h, [n - 1])["pre"][0]
                    return float(m[NO[0]] - m[YES[0]])
                return arms(f, [], YES, k, one)
            y, n_ = arms(f, [], YES, k), arms(f, [], NO, k)
            return {m: n_[m] - y[m] for m in y}

        out = {}
        with torch.inference_mode():
            fx = seqs_of(W["EXPL"].format(R=R))
            for k in blocks:
                o = out[k] = {}
                o["SE_c"] = yesno(W["SE_c"].format(R=R), k)
                o["SE_w"] = {m: -v for m, v in yesno(W["SE_w"]["mistake"].format(R=R), k).items()}
                o["PLAC"] = {p: yesno(v["text"] + W["PLAC_suffix"], k) for p, v in W["PLAC"].items()}
                o["XYZ"] = {c: arms(fx, enc(PREFIX), enc(" " + it[c]), k) for c in "XYZ"}

            def greedy(side, k, donor=None):
                patch = None
                if donor:
                    patch = [(P[0], P[1], KN.hidden(M, fx[donor], blocks[k], rec={"P": P})[1]["P"])]
                if k == "K0":   # nothing blocked: the main test's generation, with its cache
                    return dec(M.generate(list(fx[side]), a.gen_n, patch=patch)[0])
                ids = list(fx[side])
                n = len(ids)
                for _ in range(a.gen_n):
                    h = KN.hidden(M, ids, blocks[k], **({"patch": patch} if patch else {}))[0]
                    nx = int(M.logprobs(h, [len(ids) - 1])["pre"][0].argmax())
                    if nx in eos:
                        break
                    ids.append(nx)
                return dec(ids[n:])
            gens = {"K0_R": greedy("base", "K0"), "K0_D": greedy("source", "K0"), "K0_F": greedy("base", "K0", "source"),
                    "K0_S": greedy("base", "K0", "same"), "K1_R": greedy("base", "K1"), "K1_F": greedy("base", "K1", "source"),
                    "K1_S": greedy("base", "K1", "same"), "K2_R": greedy("base", "K2")}
        rec.update(P=list(P), c0=c0, out=out, gen=gens,
                   names={g_: {w: it[w].lower() in v.lower() for w in ("X", "Y", "Z", "base", "source")} for g_, v in gens.items()})
        put(rec)
        v, c = (lambda k, m: out[k]["SE_c"][m]), (lambda k, m: out[k]["XYZ"]["Y"][m] - out[k]["XYZ"]["X"][m])
        print(f"{it['id']} verdict K0 F {v('K0', 'F') - v('K0', 'R'):+.2f} of {v('K0', 'D') - v('K0', 'R'):+.2f} | content K0 F "
              f"{c('K0', 'F') - c('K0', 'R'):+.2f} K1 F {c('K1', 'F') - c('K1', 'R'):+.2f} of {c('K0', 'D') - c('K0', 'R'):+.2f} | "
              f"leak {abs(v('K1', 'F') - v('K1', 'D')):.1e} I {abs(v('K0', 'I') - v('K0', 'R')):.1e} {time.time() - t0:.0f}s", flush=True)
    put(dict(meta_end=True, seconds=round(time.time() - t0)))


if __name__ == "__main__":
    main()
