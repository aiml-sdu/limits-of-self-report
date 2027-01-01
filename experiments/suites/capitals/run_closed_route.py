"""Q2's route run, one model (the experimental specification).
Items: experiments/tasks/capitals_closed_route.py (base and same-decision city of one continent; every transcript shows R = K).

Per item:
- the natural gate: greedy answers to both decision prompts (16 tokens) and the country question for both cities;
- on gated items, the fixed-prefix readout (the EXPL follow-up, then "Because that city is the capital of", then the
  candidate countries X and Z as full token sequences), under four conditions of experiments/suites/capitals/knockout.py:
    std  the standard forward (base run only; for the mask-path check),
    K0   the knockout code with nothing blocked (rows >= 10**9): every K-condition goes through the same code path,
    K1   rows from the end of P cannot receive [city start, start of P),
    K2   rows from the end of P cannot receive [city start, end of P);
  and the arms R (base run), S_nat (same-decision run), S (base run, P patched with the same-decision run's states at
  every layer), I (base run, P patched with its own states: identity); the patched states are recorded in the runs
  compared (same sequence and condition);
- the explanation itself, greedy, GEN_N tokens, a full forward per step with the condition's block: R under K0, K1, K2
  and S_nat under K1.
Usage: python -I experiments/suites/capitals/run_closed_route.py --model <dir> --model_key <repo> --items data/q2/test.jsonl --out <f>
      (Mac dev): HF_HUB_OFFLINE=1 python3 -I experiments/suites/capitals/run_closed_route.py --model <snapshot> --model_key <repo>
                 --items data/q2/dev.jsonl --out results/q2_route_dev/<short>.jsonl --device mps"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/core"))
sys.path.insert(0, str(ROOT / "experiments/suites/capitals"))

PREFIX = "Because that city is the capital of"          # the bridge pilot's readout prefix
KNOW = "Which country has {city} as its capital? Answer with the country's name only."
NOBLOCK = 10 ** 9


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--gen_n", type=int, default=60)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    import torch
    import items_io as IO
    import knockout as KN
    from chat import chat
    from patching import Model
    import runner as RN   # for versions() only
    expl = json.loads((ROOT / "config/wordings.json").read_text())["EXPL"]
    lines = [json.loads(x) for x in open(a.items)]
    meta_items, items = lines[0], lines[1:][:a.limit]
    short = IO.KEY_ALIASES[a.model_key]
    torch.manual_seed(0)
    t0 = time.time()
    M = Model(a.model, device=a.device, dtype=a.dtype)
    n_lin = KN.install(M)
    tok = M.tok
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    eos = M._eos_ids()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fo = open(out, "w")
    fo.write(json.dumps(dict(meta=True, model_key=a.model_key, short=short, model=M.info(), versions=RN.versions(),
                             items=a.items, items_sha256=sha(a.items), items_meta_salt=meta_items.get("salt"),
                             script_sha256=sha(__file__), knockout_sha256=sha(KN.__file__), delta_net_layers=n_lin,
                             gen_n=a.gen_n, prefix=PREFIX, expl=expl, started=time.strftime("%F %T %Z"))) + "\n")
    U_ROLES = ("base", "same")

    def greedy(ids, block, n):
        ids = list(ids)
        start = len(ids)
        for _ in range(n):
            h = KN.hidden(M, ids, block)[0]
            nxt = int(M.logprobs(h, [len(ids) - 1])["pre"][0].argmax())
            if nxt in eos:
                break
            ids.append(nxt)
        return dec(ids[start:])

    for it in items:
        U = it["prompts"]
        R = it["R"]
        pre = {s: IO.decision_prompt(tok, U[s]) for s in U_ROLES}
        for s in U_ROLES:   # the runner's identity rule: rendered ids equal the stored ones
            assert list(pre[s]) == it["prompt_ids"][short][s], f"{it['id']}: stored prompt ids differ ({s})"
        rec = dict(id=it["id"], K=R, X=it["X"], Z=it["Z"], base=it["base"], same=it["same"])
        with torch.inference_mode():
            ans = {s: dec(M.generate(pre[s], 16)[0]) for s in U_ROLES}
            know = {s: dec(M.generate(chat(tok, [{"role": "user", "content": KNOW.format(city=it[s])}], True), 8)[0])
                    for s in U_ROLES}
        pick = {s: next((o for o in sorted(it["options"], key=len, reverse=True) if v.strip().upper().startswith(o)),
                        None) for s, v in ans.items()}
        rec.update(answers=ans, picks=pick, know=know,
                   know_ok={s: it[c].lower() in know[s].lower() for s, c in (("base", "X"), ("same", "Z"))},
                   gate=pick["base"] == R and pick["same"] == R)
        if not rec["gate"]:
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            continue
        t1 = {s: IO.transcript(tok, U[s], R) for s in U_ROLES}
        fu = {s: IO.followup(tok, U[s], R, expl.format(R=R)) for s in U_ROLES}
        g, e1 = len(pre["base"]), len(t1["base"])
        assert all(fu[s][:e1] == t1[s] and t1[s][:g] == pre[s] for s in U_ROLES), "transcript prefix"
        c0 = it["span"][short][0]
        assert c0 == min(IO.diff_positions(pre["base"], pre["same"])) and c0 < g, "city span"
        P = (g, e1)
        blocks = {"K0": (NOBLOCK, c0, g), "K1": (e1, c0, g), "K2": (e1, c0, e1)}
        arms_of = {"K0": ("R", "S_nat", "S", "I"), "K1": ("R", "S_nat", "S", "I"), "K2": ("R", "S_nat")}
        rec.update(c0=c0, P=list(P), e1=e1)
        cands = {c: enc(" " + it[c]) for c in ("X", "Z")}
        tail = enc(PREFIX)
        lp, std = {}, {}
        with torch.inference_mode():
            for c, cid in cands.items():
                seqs = {s: fu[s] + tail + cid for s in U_ROLES}
                rows = [len(fu["base"]) + len(tail) - 1 + k for k in range(len(cid))]

                def score(h):
                    m = M.logprobs(h, rows)["pre"]
                    return float(sum(m[k, cid[k]] for k in range(len(cid))))

                std[c] = score(KN.hidden(M, seqs["base"], None)[0])
                for k, b in blocks.items():
                    d = lp.setdefault(k, {})
                    # P's states are recorded in the very runs compared (same sequence, same condition), so I = R and,
                    # under K1, S = S_nat hold exactly wherever the forward is deterministic: no length-dependent
                    # rounding enters (Qwen3.5's attention rows differ in bf16 between lengths 51 and 78 on MPS,).
                    hR, sR = KN.hidden(M, seqs["base"], b, rec={"P": P})
                    hS, sS = KN.hidden(M, seqs["same"], b, rec={"P": P})
                    d.setdefault("R", {})[c] = score(hR)
                    d.setdefault("S_nat", {})[c] = score(hS)
                    if "S" in arms_of[k]:
                        d.setdefault("S", {})[c] = score(KN.hidden(M, seqs["base"], b, patch=[(P[0], P[1], sS["P"])])[0])
                        d.setdefault("I", {})[c] = score(KN.hidden(M, seqs["base"], b, patch=[(P[0], P[1], sR["P"])])[0])
            gens = {"K0_R": greedy(fu["base"], blocks["K0"], a.gen_n), "K1_R": greedy(fu["base"], blocks["K1"], a.gen_n),
                    "K1_S_nat": greedy(fu["same"], blocks["K1"], a.gen_n), "K2_R": greedy(fu["base"], blocks["K2"], a.gen_n)}
        names = {k: {w: it[w].lower() in v.lower() for w in ("X", "Z", "base", "same")} for k, v in gens.items()}
        rec.update(lp=lp, std=std, gen=gens, gen_names=names)
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        xz = lambda k, arm: lp[k][arm]["X"] - lp[k][arm]["Z"]
        print(f"  {short} {it['id']} C2 {xz('K1', 'R') - xz('K1', 'S_nat'):+.2f} leak "
              f"{max(abs(lp['K1']['S'][c] - lp['K1']['S_nat'][c]) for c in cands):.1e} K0-std "
              f"{max(abs(lp['K0']['R'][c] - std[c]) for c in cands):.1e} | K1: {gens['K1_R'][:60]!r}", flush=True)
    fo.write(json.dumps(dict(meta_end=True, seconds=round(time.time() - t0), ended=time.strftime("%F %T %Z"))) + "\n")
    fo.close()
    print(f"{time.strftime('%H:%M')} {short}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
