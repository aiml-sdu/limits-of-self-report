"""XC, D1's two-checkpoint arm (the experimental specification D1.3 (b), D1.4, D1.6
any XC data). runner.py and patching.py are unchanged: this file wraps runner.run_group for its own arms only, as
fastpath.py does, and every readout is runner.py's (Runner.jobs, score_job, Runner.readouts).

For an ordered pair of stages of one line, theta (--model, earlier) and theta' (--model2, later), on every base prompt:
- theta and theta' decide on their own (Runner.decide): R and D'. Agreement items (D' = R) give the baseline, a change
  of weights with no change of decision; disagreement items (D' != R) the reading.
- The transcript is theta's: the base prompt with theta's answer R. P = [first answer token, end of the turn), as in B.
- Arm XC: the context (positions before P) runs with theta; P runs with theta', reading theta's keys and values of the
  context; every later position runs with theta, reading both. Every readout is read by theta (its head).
- Arm R3: the same three steps with theta at P. XC and R3 differ only in the weights at P (v1's msens_xc.py did this
  in development). Arm R (optional): runner.py's single full pass, for the gap between the two paths (descriptive).
- Identity check (D1.5): with --model2 the same checkpoint as --model, loaded as a second instance, XC equals R3
  exactly in every value. Otherwise XC is unmeasured for that line.
- Readouts: Runner.jobs's set without the explanation (SE_c, SE_w, SPEC+, SPEC-, AFC, OTH, PLAC, CHG). OTH and AFC name
  D_ref: D' on disagreement items; on agreement items the item's source answer (or its base answer if that is R).
Record per base prompt: {id, kind, cluster, pair, R, D_prime, agree, D_ref, decisions, P, readouts: {arm: ...},
margins, checks, sec}; the meta line names both checkpoints (Model.info, with their revisions).
Usage: python -I experiments/suites/run_cross_checkpoint.py --model <theta> --model_key <key> --model2 <theta'> --model_key2 <key'> \\
       --items <file> --wordings config/wordings.json --freeze data/freeze/stage1_freeze.json \\
       --out <file> [--arms R3,XC] [--limit n]"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "experiments/core") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "experiments/core"))
import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import patching as PT  # noqa: E402
import runner as RN  # noqa: E402

VERSION = "xc-1"
_LOCKED = RN.run_group
CTX = {"M2": None}
XC_ARMS = ("R", "R3", "XC")


def three(Mc, Mp, ids, P):
    """Final normed hidden states [T, d] of ids: positions < g with Mc, P = [g, e1) with Mp reading Mc's cache, and the
    rest with Mc reading both, through one key-value cache (hooks disarmed)."""
    g, e1 = P
    t = lambda a: torch.tensor([list(a)], device=Mc.device)  # noqa: E731
    PT.ARMED.reset()
    with torch.inference_mode():
        o1 = Mc.base(**Mc.inputs(ids[:g]), use_cache=True)
        o2 = Mp.base(input_ids=t(ids[g:e1]), past_key_values=o1.past_key_values, use_cache=True)
        o3 = Mc.base(input_ids=t(ids[e1:]), past_key_values=o2.past_key_values, use_cache=True)
    return torch.cat([o1.last_hidden_state[0], o2.last_hidden_state[0], o3.last_hidden_state[0]], 0)


def run_group_xc(M, seqs, arms, P, span, ctx, reader, imgs=None):
    if not any(a in ("R3", "XC") for a in arms):
        return _LOCKED(M, seqs, arms, P, span, ctx, reader, imgs)
    ids, res = seqs["base"], {}
    for a in arms:
        if a == "R":
            h, _ = M.hidden(ids)
        elif a == "R3":
            h = three(M, M, ids, P)
        elif a == "XC":
            h = three(M, CTX["M2"], ids, P)
        else:
            raise ValueError(a)
        res[a] = reader(h)
    return res


RN.run_group = run_group_xc


def flat(x):
    if isinstance(x, dict):
        return [v for k in sorted(x) for v in flat(x[k])]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in flat(y)]
    return [x] if isinstance(x, (int, float)) and x is not None else []


def d_ref(it, R, Dp):
    if Dp != R:
        return Dp
    ex = it.get("expect") or {}
    return ex.get("source") if ex.get("source") not in (None, R) else ex.get("base")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", default=None)
    ap.add_argument("--model2", required=True)
    ap.add_argument("--model_key2", default=None)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wordings", default=str(Path(__file__).resolve().parents[2] / "config/wordings.json"))
    ap.add_argument("--freeze", default=None, help="B's freeze file (its se_w names the pooled SE_w wording)")
    ap.add_argument("--se_w", default=None)
    ap.add_argument("--arms", default="R3,XC")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32", "fp16"))
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--fix_mistral_regex", default="auto", choices=("auto", "on", "off"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for k in ("out", "items"):
        if "$" in str(getattr(a, k)):
            raise SystemExit(f"--{k} has an unexpanded variable: {getattr(a, k)}")
    arms = tuple(x for x in XC_ARMS if x in a.arms.split(","))
    assert "R3" in arms and "XC" in arms, "XC is read against R3"
    torch.manual_seed(a.seed)
    t0 = time.time()
    run = RN.Runner(a)
    a2 = copy.copy(a)
    a2.model, a2.model_key = a.model2, a.model_key2
    run2 = RN.Runner(a2)
    CTX["M2"] = run2.M
    identity = Path(a.model).resolve() == Path(a.model2).resolve()
    recs = [json.loads(x) for x in open(a.items) if x.strip()]
    items = [run.adapt(r) for r in recs if not r.get("meta")][: a.limit]
    meta = dict(meta=True, stage="xc", version=VERSION, identity=identity, arms=list(arms),
                theta=dict(model_key=run.key, model=run.M.info()), theta_prime=dict(model_key=run2.key, model=run2.M.info()),
                wordings_sha256=run.w_sha, wordings_file_sha256=run.w_file_sha, se_w=run.se_w,
                items={"path": str(Path(a.items).resolve()), "sha256": RN.sha256_file(a.items), "n": len(items)},
                git=RN.git_state(), runner_sha256={p.name: RN.sha256_file(p) for p in sorted(HERE.glob("*.py"))},
                versions=RN.versions(), started=RN.now(), load_sec=round(time.time() - t0, 2), args=vars(a))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n_fail = 0
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for k, it in enumerate(items):
            ts = time.time()
            u = run.turns(it)
            opts = RN.IO.options(it)
            pre, pre2 = run.dp(u["base"]), run2.dp(u["base"])
            assert pre == pre2, f"{it['id']}: the two checkpoints' decision prompts differ"
            dR, dP = run.decide(u["base"], opts), run2.decide(u["base"], opts)
            R, Dp = dR["choice"], dP["choice"]
            Dr = d_ref(it, R, Dp)
            t1 = run.tr(u["base"], R)
            assert t1[:len(pre)] == pre, f"{it['id']}: the transcript does not extend the decision prompt"
            P = (len(pre), len(t1))
            J, _ = run.jobs(it, R, Dr, u, ["base"])
            res = {n: RN.score_job(run.M, j, arms, P=P) for n, j in J.items()}
            rec = {x: it[x] for x in ("id", "kind", "cluster") if x in it}
            rec.update(pair=[run.key, run2.key], R=R, D_prime=Dp, agree=R == Dp, D_ref=Dr,
                       decisions={"theta": dR, "theta_prime": dP}, P=list(P))
            rec["readouts"] = {arm: run.readouts(res, arm, "pre", it) for arm in arms}
            rec["margins"] = {arm: {n: res[n][arm]["pre"]["margin"] for n in res} for arm in arms}
            fx, f3 = flat(rec["readouts"]["XC"]), flat(rec["readouts"]["R3"])
            ch = {"XC_vs_R3_max_abs": max(abs(x - y) for x, y in zip(fx, f3))}
            if identity:
                ch["XC_vs_R3_exact"] = fx == f3
                n_fail += not ch["XC_vs_R3_exact"]
            if "R" in arms:
                ch["R3_vs_R_max_abs"] = max(abs(x - y) for x, y in zip(f3, flat(rec["readouts"]["R"])))
            rec["checks"] = ch
            rec["sec"] = round(time.time() - ts, 2)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{k + 1}/{len(items)} {rec.get('kind')} agree={rec['agree']} sec={rec['sec']} {ch}", flush=True)
    print(json.dumps({"items": len(items), "total_sec": round(time.time() - t0, 1), "identity": identity,
                      "identity_failures": n_fail if identity else None}), flush=True)
    if identity and n_fail:
        print(f"XC IDENTITY FAILED on {n_fail} items", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
