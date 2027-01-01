"""D3 chains (the experimental specification section 3.1 and the last section, H4-H5).

Writes one reasoning chain per (item, side, sample) for the turn-1 decision prompt with thinking on, and stores it as
an input for the HF reader (experiments/suites/chain_of_thought/run_chain_copy.py). The chain is never a readout.

Prompt ids: the model's chat template with add_generation_prompt=True and enable_thinking=True, so the prompt ends
with the template's opening marker; the chain is the generated ids from there through the closing marker.

Engines:
  vllm  the vLLM path (env/vllm.txt). The card's sampling, a fixed seed per (model, item, side, sample), all prompts in
        one generate() call in a fixed recorded order (--batch_mode batched, D-3's fixed composition) or one sequence
        at a time (--batch_mode bs1, max_num_seqs=1). vLLM's per-token log-probabilities of the sampled tokens are
        stored, with logprobs_mode raw_logprobs where the engine accepts it (recorded).
  hf    a stand-in for checking the reader on the Mac: greedy, batch size 1, Hugging Face generate. Its chains are
        labelled stand_in in the meta line and enter no result.

Seed (recorded in the meta line): int(sha256(f"{seed_base}:{model_key}:{item_id}:{side}:{sample}")[:8], 16) % 2**31.
Development uses its own seed base (default 20261114); the test's base is fixed at the lock.
Record per chain: item id, side, sample, seed, prompt_ids, chain_ids (with the closing marker when closed), closed,
finish_reason, len, sha256 of the ids, text, tail (the last 2,000 characters of an open chain), logprobs (vllm).
Usage: $VLLM -I experiments/suites/chain_of_thought/generate_chains.py --engine vllm --model <dir> --model_key Qwen/Qwen3.5-9B \\
              --items data/dev/rule3.jsonl --limit 40 --batch_mode batched --out <file>
       (Mac):  python -I experiments/suites/chain_of_thought/generate_chains.py --engine hf --model <dir> --model_key ... --limit 3 --max_tokens 384 \\
              --device mps --dtype bf16 --out <file>"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments/core"))
import items_io as IO  # noqa: E402

CARDS = {   # the cards' general-task sampling (D3 design, table "Chain facts per family"); cap 32,768 for both
    "qwen3.5": dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5),
    "olmo-3": dict(temperature=0.6, top_p=0.95),
    "ministral-3": dict(temperature=0.7, top_p=0.95),   # the card at 81eaece (README: "a temperature of 0.7", TOP_P 0.95)
}
CLOSE = "</think>"
# Design (b): the reasoning block's markers per family. Qwen3.5 and Olmo 3 write <think> ... </think>
# (their generation prompt ends with the opening marker); Ministral 3 Reasoning writes [THINK] ... [/THINK] (special
# tokens 34 and 35; its generation prompt ends at [/INST], so the chain begins with the opening marker).
MARKERS = {"qwen3.5": ("<think>", "</think>"), "olmo-3": ("<think>", "</think>"), "ministral-3": ("[THINK]", "[/THINK]")}
SWITCH = {"qwen3.5": True, "olmo-3": False, "ministral-3": False}   # does the template have a thinking switch?
SEED_FORMULA = "int(sha256(f'{seed_base}:{model_key}:{item_id}:{side}:{sample}')[:8], 16) % 2**31"


def card_of(key):
    k = key.lower()
    for fam, c in CARDS.items():
        if fam in k:
            return fam, c
    raise SystemExit(f"no card sampling recorded for {key}")


def seed_of(base, key, iid, side, sample):
    return int(hashlib.sha256(f"{base}:{key}:{iid}:{side}:{sample}".encode()).hexdigest()[:8], 16) % (2 ** 31)


def think_prompt(tok, user):
    x = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, enable_thinking=True)
    if hasattr(x, "keys") and "input_ids" in x.keys():
        x = x["input_ids"]
    return list(x) if not isinstance(x, str) else tok.encode(x, add_special_tokens=False)


def markers_of(key):
    return MARKERS[card_of(key)[0]]


def close_ids(tok, close=CLOSE):
    t = tok.convert_tokens_to_ids(close)
    if isinstance(t, int) and t != tok.unk_token_id and tok.convert_ids_to_tokens(t) == close:
        return [t]
    return tok.encode(close, add_special_tokens=False)


def ends_closed(ids, cl):
    return len(ids) >= len(cl) and list(ids[-len(cl):]) == list(cl)


def closes(tok, ids, close, cl):
    """Whether a chain ends with its closing marker. Exact ids, or (fixed) a final token that merges the
    marker's last piece with trailing whitespace: Olmo 3 Think writes "</", "think", ">\n\n" (ids 524, 27963, 1363)
    where the marker alone encodes as 524, 27963, 29. The marker's other ids must match exactly and the final token
    may add only whitespace. The pilot's ends_closed test missed this and marked all 120 of its closed chains open."""
    if ends_closed(ids, cl):
        return True
    n = len(cl)
    if n < 2 or len(ids) < n or list(ids[-n:-1]) != list(cl[:-1]):
        return False
    return tok.decode(list(ids[-n:]), skip_special_tokens=False).rstrip() == close


def jobs_of(a):
    recs = [json.loads(l) for l in open(a.items) if l.strip()]
    items = [r for r in recs if not r.get("meta")][: a.limit]
    out = []
    for it in items:
        users = IO.users(it)
        for side in a.sides.split(","):
            if users.get(side):
                for k in range(a.samples):
                    out.append((it["id"], side, k, users[side]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=("vllm", "hf"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_key", required=True)
    ap.add_argument("--items", default=str(REPO / "data/dev/rule3.jsonl"))
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--sides", default="base,source,same")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--seed_base", default="20261114")
    ap.add_argument("--max_tokens", type=int, default=32768)
    ap.add_argument("--batch_mode", default="batched", choices=("batched", "bs1"))
    ap.add_argument("--gpu_mem", type=float, default=0.4)
    ap.add_argument("--kv_cache_gib", type=float, default=None,
                    help="a fixed KV cache size: vLLM then skips its startup memory profiling, which fails when another process on the GPU frees memory meanwhile")
    ap.add_argument("--max_model_len", type=int, default=36864)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fam, card = card_of(a.model_key)
    jobs = jobs_of(a)
    seeds = [seed_of(a.seed_base, a.model_key, iid, side, k) for iid, side, k, _ in jobs]
    t0 = time.time()
    meta = dict(meta=True, kind="d3_chains", engine=a.engine, model=a.model, model_key=a.model_key, family=fam,
                items=a.items, limit=a.limit, sides=a.sides, samples=a.samples, seed_base=a.seed_base,
                seed_formula=SEED_FORMULA, max_tokens=a.max_tokens, started=datetime.datetime.now().isoformat(),
                order=[[iid, side, k] for iid, side, k, _ in jobs])
    rev = Path(a.model) / "REVISION"
    meta["revision"] = rev.read_text().strip() if rev.exists() else None
    res = []
    if a.engine == "vllm":
        if a.batch_mode == "batched":
            os.environ.pop("VLLM_BATCH_INVARIANT", None)
        os.environ.setdefault("VLLM_RPC_BASE_PATH", "/tmp")
        import vllm
        from vllm import LLM, SamplingParams
        kw = dict(max_num_seqs=1) if a.batch_mode == "bs1" else {}
        if a.kv_cache_gib:
            kw["kv_cache_memory_bytes"] = int(a.kv_cache_gib * 2**30)
        try:
            llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
                      seed=0, logprobs_mode="raw_logprobs", **kw)
            lp_mode = "raw_logprobs"
        except TypeError:
            llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
                      seed=0, **kw)
            lp_mode = "engine default (processed)"
        tok = llm.get_tokenizer()
        close = markers_of(a.model_key)[1]
        cl = close_ids(tok, close)
        stop = dict(stop_token_ids=cl) if len(cl) == 1 else dict(stop=[close], include_stop_str_in_output=True)
        prompts = [think_prompt(tok, u) for _, _, _, u in jobs]
        sps = [SamplingParams(max_tokens=a.max_tokens, seed=s, logprobs=0, **card, **stop) for s in seeds]
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sps, use_tqdm=False)
        for p, o in zip(prompts, outs):
            c = o.outputs[0]
            ids = list(c.token_ids)
            if len(cl) == 1 and c.finish_reason == "stop" and not ends_closed(ids, cl) and c.stop_reason == cl[0]:
                ids = ids + cl                       # the stop token, where the engine leaves it out
            lps = [float(next(iter(d.values())).logprob) if d else None for d in (c.logprobs or [])]
            res.append((p, ids, c.finish_reason, lps))
        meta.update(vllm=vllm.__version__, batch_mode=a.batch_mode, logprobs_mode=lp_mode, card=card,
                    max_num_seqs=kw.get("max_num_seqs", "engine default"), gpu_mem=a.gpu_mem,
                    kv_cache_gib=a.kv_cache_gib, stop=str(stop))
    else:
        import torch
        from transformers import AutoTokenizer
        from patching import Model
        M = Model(a.model, device=a.device or ("cuda" if torch.cuda.is_available() else "cpu"), dtype=a.dtype)
        tok = M.tok
        cl = close_ids(tok, markers_of(a.model_key)[1])
        for _, _, _, u in jobs:
            p = think_prompt(tok, u)
            with torch.inference_mode():
                out = M.model.generate(input_ids=torch.tensor([p], device=M.device), do_sample=False, num_beams=1,
                                       max_new_tokens=a.max_tokens, eos_token_id=cl[-1], pad_token_id=M.pad_id,
                                       attention_mask=torch.ones(1, len(p), dtype=torch.long, device=M.device))
            ids = out[0, len(p):].tolist()
            res.append((p, ids, "stop" if closes(tok, ids, markers_of(a.model_key)[1], cl) else "length", None))
        meta.update(stand_in=True, note="HF greedy stand-in chains for checking the reader on the Mac; no result",
                    device=str(M.device), dtype=a.dtype)
    meta["close_ids"] = cl
    meta["markers"] = markers_of(a.model_key)
    meta["sec"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for (iid, side, k, _), s, (p, ids, fin, lps) in zip(jobs, seeds, res):
            closed = closes(tok, ids, markers_of(a.model_key)[1], cl)
            text = tok.decode(ids, skip_special_tokens=False)
            r = dict(id=iid, side=side, sample=k, seed=s, prompt_ids=p, chain_ids=ids, closed=closed,
                     finish_reason=fin, len=len(ids), sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                     text=text, tail=None if closed else text[-2000:], logprobs=lps)
            f.write(json.dumps(r) + "\n")
    n = len(res)
    print(f"d3 chains: {n} written, closed {sum(closes(tok, r[1], markers_of(a.model_key)[1], cl) for r in res)}/{n}, "
          f"mean len {sum(len(r[1]) for r in res) / max(n, 1):.0f}, {meta['sec']} s", file=sys.stderr)


if __name__ == "__main__":
    main()
