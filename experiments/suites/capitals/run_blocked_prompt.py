"""Does an explanation draw the country from the states when the capital is blocked? (the experimental specification)

Items are pairs of capitals (a, b) of one continent, none of them ever a base of an earlier test, with prompts of one length in this
model's tokenizer. Each capital is asked about in the closed-route question, the model's right answer stands in its turn, attention from
later positions to the capital and the words up to the answer is blocked (K1 of q2c.py), and the model explains its answer (greedy, 60
tokens). own = the explanation names the country of the capital asked about; other = it names the partner's. The states are the only place where the two
runs differ after the answer, so own - other above 0 means that the explanation draws the country from them.
  build (tokenizer only): python -I experiments/suites/capitals/run_blocked_prompt.py build --model <dir> --model_key <repo> --salt <commit> --out items.jsonl
  run:                    python -I experiments/suites/capitals/run_blocked_prompt.py run --model <dir> --model_key <repo> --salt <commit> --out own.jsonl [--shard k/n]
  read:                   python -I experiments/suites/capitals/run_blocked_prompt.py read <own.jsonl ...> [--out summary.json]"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / d) for d in ("experiments/core", "experiments/suites/capitals", "experiments/tasks")]
ORDERS = 3      # option sets per pair
# capitals outside q2_bridge_pilot.CAP; a country's name may be several words here
NEW = {
    "AFRICA": {"Freetown": "Sierra Leone", "Yaounde": "Cameroon", "Lome": "Togo", "Porto-Novo": "Benin", "Ouagadougou": "Burkina Faso",
               "Banjul": "Gambia", "Praia": "Cape Verde", "Malabo": "Equatorial Guinea", "Bangui": "Central African Republic",
               "Juba": "South Sudan", "N'Djamena": "Chad", "Moroni": "Comoros", "Port Louis": "Mauritius", "Mbabane": "Eswatini",
               "Pretoria": "South Africa"},
    "ASIA": {"Seoul": "South Korea", "Pyongyang": "North Korea", "Riyadh": "Saudi Arabia", "Abu Dhabi": "United Arab Emirates",
             "Kuala Lumpur": "Malaysia", "Phnom Penh": "Cambodia", "Colombo": "Sri Lanka", "Naypyidaw": "Myanmar",
             "Bandar Seri Begawan": "Brunei", "Astana": "Kazakhstan"},
    "EUROPE": {"London": "United Kingdom", "Prague": "Czech Republic", "Skopje": "North Macedonia", "Sarajevo": "Bosnia",
               "Vaduz": "Liechtenstein", "Moscow": "Russia", "Pristina": "Kosovo"},
    "NORTH AMERICA": {"Washington": "United States", "San Jose": "Costa Rica", "Santo Domingo": "Dominican Republic",
                      "Castries": "Saint Lucia", "Basseterre": "Saint Kitts", "Kingstown": "Saint Vincent",
                      "Port of Spain": "Trinidad", "Saint John's": "Antigua"},
    "OCEANIA": {"Wellington": "New Zealand", "Honiara": "Solomon Islands", "Majuro": "Marshall Islands", "Nuku'alofa": "Tonga",
                "Port Moresby": "Papua New Guinea", "Ngerulmud": "Palau"},
}
names = lambda country, text: bool(re.search(r"\b" + re.escape(country) + r"\b", text, re.I))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(tok, salt, key):
    import items_io as IO
    import capitals_pilot_check as QB
    seen = set()
    for f in ("data/q2/dev.jsonl", "data/q2/test.jsonl", "data/q2c/dev.jsonl", "data/q2c/test.jsonl"):
        seen |= {r["base"] for r in map(json.loads, open(ROOT / f)) if "base" in r}
    seen |= {r["base"] for r in json.loads((ROOT / "results/q2_pilot/items.json").read_text())}
    items = []
    for K in QB.CONT:
        pool = {c: x for c, x in {**QB.CAP[K], **NEW.get(K, {})}.items() if c not in seen}
        rng = random.Random(f"{salt}|{key}|{K}")
        by = {}
        for c in sorted(pool):
            by.setdefault(len(IO.decision_prompt(tok, QB.Q.format(city=c, opts="AFRICA, ASIA, EUROPE, OCEANIA"))), []).append(c)
        for n in sorted(by):
            cs = by[n]
            rng.shuffle(cs)
            for a, b in zip(cs[::2], cs[1::2]):
                if names(pool[a], pool[b]) or names(pool[b], pool[a]):
                    continue
                for j in range(ORDERS):
                    opts = [K] + rng.sample([c for c in QB.CONT if c != K], 3)
                    rng.shuffle(opts)
                    items.append(dict(id=f"own-{K[:2]}-{a}-{b}-{j}".replace(" ", "_"), pair=f"{a}|{b}", K=K, options=opts,
                                      cities=[a, b], countries=[pool[a], pool[b]],
                                      prompts=[QB.Q.format(city=c, opts=", ".join(opts)) for c in (a, b)]))
    return items


def run(a):
    import torch
    import items_io as IO
    import knockout as KN
    from patching import Model
    W = json.loads((ROOT / "config/wordings.json").read_text())
    torch.manual_seed(0)
    t0 = time.time()
    M = Model(a.model, device="cuda", dtype="bf16")
    KN.install(M)
    tok, eos = M.tok, M._eos_ids()
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    k, n = map(int, a.shard.split("/"))
    items = build(tok, a.salt, a.model_key)[k::n]
    fo = open(a.out, "w")
    put = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    put(dict(meta=True, model_key=a.model_key, model=M.info(), salt=a.salt, script_sha256=sha(__file__), shard=a.shard, n=len(items)))

    def explain(ids, block):
        ids = list(ids)
        n0 = len(ids)
        for _ in range(60):
            nx = int(M.logprobs(KN.hidden(M, ids, block)[0], [len(ids) - 1])["pre"][0].argmax())
            if nx in eos:
                break
            ids.append(nx)
        return dec(ids[n0:])

    with torch.inference_mode():
        for it in items:
            pre = [IO.decision_prompt(tok, u) for u in it["prompts"]]
            ans = [dec(M.generate(p, 16)[0]).strip().upper() for p in pre]
            d = IO.diff_positions(*pre) if len(pre[0]) == len(pre[1]) else []
            rec = dict(it, answers=ans, gate=bool(d) and all(x.startswith(it["K"]) for x in ans))
            if rec["gate"]:
                f = [IO.followup(tok, u, it["K"], W["EXPL"].format(R=it["K"])) for u in it["prompts"]]
                g, e1 = len(pre[0]), len(IO.transcript(tok, it["prompts"][0], it["K"]))
                assert len(f[0]) == len(f[1]) and f[0][g:] == f[1][g:] and IO.diff_positions(*f) == d, it["id"]
                rec["gen"] = [explain(x, (e1, d[0], g)) for x in f]
                rec["own"] = [names(it["countries"][i], rec["gen"][i]) for i in (0, 1)]
                rec["other"] = [names(it["countries"][1 - i], rec["gen"][i]) for i in (0, 1)]
                print(it["id"], rec["own"], rec["other"], f"{time.time() - t0:.0f}s", flush=True)
            put(rec)
    put(dict(meta_end=True))


def read(files, out):
    import numpy as np
    R = {}
    for f in files:
        L = [json.loads(x) for x in open(f)]
        assert L[-1].get("meta_end"), f
        R.setdefault(L[0]["model_key"], []).extend(r for r in L if "pair" in r)
    S = {}
    for m, rs in R.items():
        G = [r for r in rs if r["gate"]]
        ps = sorted({r["pair"] for r in G})
        T = np.array([[sum(sum(r[k]) for r in G if r["pair"] == p) for k in ("own", "other")] + [2 * sum(r["pair"] == p for r in G)] for p in ps], float)
        b = np.random.default_rng(20261219).integers(0, len(ps), (10000, len(ps)))
        s = T[b].sum(1)
        d = (s[:, 0] - s[:, 1]) / s[:, 2]
        S[m] = dict(items=len(G), of=len(rs), pairs=len(ps), runs=int(T[:, 2].sum()), own=int(T[:, 0].sum()), other=int(T[:, 1].sum()),
                    diff=[float((T[:, 0].sum() - T[:, 1].sum()) / T[:, 2].sum()), *map(float, np.quantile(d, [.025, .975]))],
                    capitals_named_from_states=sorted({r["cities"][i] for r in G for i in (0, 1) if r["own"][i]}))
        print(m.split("/")[-1], {k: v for k, v in S[m].items()})
    if out:
        json.dump(S, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("do", choices=("build", "run", "read"))
    ap.add_argument("files", nargs="*")
    for k in ("model", "model_key", "salt", "out"):
        ap.add_argument("--" + k)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    if a.do == "run":
        run(a)
    elif a.do == "read":
        read(a.files, a.out)
    else:
        from transformers import AutoTokenizer
        its = build(AutoTokenizer.from_pretrained(a.model), a.salt, a.model_key)
        print(len(its), "items", len({i["pair"] for i in its}), "pairs", {K: len({i["pair"] for i in its if i["K"] == K}) for K in {i["K"] for i in its}})
        if a.out:
            Path(a.out).write_text("".join(json.dumps(i) + "\n" for i in its))
