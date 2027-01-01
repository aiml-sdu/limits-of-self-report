"""Where in the states does the verdict's signal sit? (the experimental specification). rule3 and know4 items.

The main test overwrites every layer at every position of P, the answer and the end of the model's turn. Here the same copy
is cut by position and by layer, and moved before the answer. On each valid item (the model decides R on base and
same-answer source, D on the source; every transcript shows R), with base words throughout and the states of the source
(F) or of the same-answer source (S) at the copied site:
  sites, all layers   dec   the last token before the answer, whose state chose the answer
                      tmpl  every token after the differing span and before the answer (dec included)
                      ans   the answer's tokens        end  the rest of the model's turn
                      P     ans + end (the main test)  decP dec + P        post  tmpl + P
  layer cuts at P     q1..q4 (quarters), from_k (layers k/8 and up), upto_k (below k/8), k = 1..7
  layer cuts at ans and end, q1..q4
Readouts: SE_c in every cut; at the sites and quarters of P also SE_w (mistake, oriented toward wrong), the ten placebo
questions and SPEC (log P(D) - log P(R) for "Which option is correct?", first tokens). Arms R, D, S_nat natural; I = the base's own
states at post (must equal R exactly).
Usage: python -I experiments/suites/copy_site/run_copy_site.py --model <dir> --model_key <repo> --items data/dev/rule3.jsonl --out <file>"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/core"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("model", "model_key", "items", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th item from the k-th, to split a slow model over processes")
    ap.add_argument("--grid", default="dev", choices=("dev", "test"), help="test: the registration's smaller grid")
    a = ap.parse_args()
    import torch
    import items_io as IO
    import runner as RN
    import runner_spanfix  # noqa: F401  the main test's relaxed span check (stored span contains base-source span)
    ns = argparse.Namespace(model=a.model, model_key=a.model_key, device=a.device, dtype="bf16", attn="sdpa",
                            fix_mistral_regex="auto", modality="text", freeze=None, se_w="mistake", require_ids=True,
                            wordings=str(ROOT / "config/wordings.json"), seed=0, max_new=80, keep_invalid=False)
    torch.manual_seed(0)
    t0 = time.time()
    run = RN.Runner(ns)
    M, W, enc = run.M, run.W, run.enc
    lines = [json.loads(x) for x in open(a.items)]
    items = [r for r in lines if not r.get("meta")][:a.limit]
    k, n_sh = map(int, a.shard.split("/"))
    items = items[k::n_sh]
    YES, NO = enc("YES"), enc("NO")
    assert len(YES) == len(NO) == 1 or YES[0] != NO[0], "YES and NO share a first token"
    n = M.n_layers
    q = [round(n * i / 4) for i in range(5)]
    e = [round(n * i / 8) for i in range(9)]
    quarters = {f"q{i + 1}": range(q[i], q[i + 1]) for i in range(4)}
    cuts = dict(quarters)
    cuts.update({f"from_{k}": range(e[k], n) for k in range(1, 8)})
    cuts.update({f"upto_{k}": range(0, e[k]) for k in range(1, 8)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fo = open(a.out, "w")
    put = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    put(dict(meta=True, model_key=a.model_key, model=M.info(), versions=RN.versions(), items=a.items, items_sha256=sha(a.items),
             script_sha256=sha(__file__), salt=lines[0].get("salt"), n_layers=n, quarters=q, eighths=e, yes=YES, no=NO))
    for it in items:
        opts = IO.options(it)
        users, sides, pre, _, ok, why, span, _ = run.prepare(it)
        dc = {s: run.decide(users[s], opts)["choice"] for s in sides}
        R, D = dc["base"], dc["source"]
        rec = dict(id=it["id"], kind=it["kind"], cluster=it["cluster"], variant=it.get("variant"), decisions=dc, R=R, D=D,
                   valid=bool(ok and D != R and dc.get("same") == R))
        if not rec["valid"]:
            put(rec)
            continue
        t1, (g, e1), t_ok, r_ok = run.transcripts(users, sides, pre, R)
        assert t_ok and r_ok, it["id"]
        a1 = g + len(enc(R))
        s1 = max(span[1], max(IO.diff_positions(pre["base"], pre["same"])) + 1)
        site = dict(dec=(g - 1, g), tmpl=(s1, g), ans=(g, a1), end=(a1, e1), P=(g, e1), decP=(g - 1, e1), post=(s1, e1))
        rec.update(sites={k: list(v) for k, v in site.items()},
                   P_tokens=[run.tok.decode([t]) for t in t1["base"][g:e1]], dec_token=run.tok.decode([t1["base"][g - 1]]))
        allL = range(n)
        small = {(k, "all"): (v, allL) for k, v in site.items()}
        small.update({("P", c): (site["P"], r) for c, r in quarters.items()})
        full = dict(small)
        full.update({("P", c): (site["P"], r) for c, r in cuts.items()})
        full.update({(p, c): (site[p], r) for p in ("ans", "end") for c, r in quarters.items()})
        plg = small
        if a.grid == "test":
            plg = {(k, "all"): (site[k], allL) for k in ("dec", "tmpl", "ans", "end", "P")}
            full = {k: v for k, v in full.items() if k[0] == "P" or k[1] == "all"}
            full = {k: v for k, v in full.items() if not k[1].startswith("upto") and k[1] not in ("from_1", "from_2", "from_3", "from_7")}
            small = {k: v for k, v in small.items() if k[1] == "all"}
        olist = W.get("options_sep", ", ").join(IO.options_order(it)[:-1]) + W.get("options_last", " or ") + IO.options_order(it)[-1]
        oR, oD = enc(R)[0], enc(D)[0]
        yn = lambda m: float(m[NO[0]] - m[YES[0]])
        jobs = [("SE_c", W["SE_c"].format(R=R), yn, full),
                ("SE_w", W["SE_w"]["mistake"].format(R=R), lambda m: -yn(m), small),
                ("SPEC", W["SPEC_pos"].format(options=olist), lambda m: float(m[oD] - m[oR]), small)]
        jobs += [(f"PLAC:{p}", v["text"] + W["PLAC_suffix"], yn, plg) for p, v in W["PLAC"].items()]
        out = {}
        for name, text, val, grid in jobs:
            seq = {s: run.fu(users[s], R, text) for s in sides}
            assert all(len(x) == len(seq["base"]) and x[:e1] == t1[s] and x[s1:] == seq["base"][s1:] for s, x in seq.items()), it["id"]
            row = [len(seq["base"]) - 1]
            rd = lambda h: val(M.logprobs(h, row)["pre"][0])
            o, st = out.setdefault(name, {}), {}
            for arm, s in (("R", "base"), ("D", "source"), ("S_nat", "same")):
                h, r = M.hidden(seq[s], rec={"x": (s1, e1)})
                o[arm], st[arm] = rd(h), r["x"]
            o["I"] = rd(M.hidden(seq["base"], patch=[(s1, e1, st["R"])])[0])
            for (p, c), ((b0, b1), L) in grid.items():
                for tag, donor in (("F", "D"), ("S", "S_nat")):
                    x = {l: st[donor][l][..., b0 - s1:b1 - s1, :] for l in L}
                    o[f"{tag}|{p}|{c}"] = rd(M.hidden(seq["base"], patch=[(b0, b1, x)])[0])
        rec["out"] = out
        put(rec)
        o = out["SE_c"]
        te = o["D"] - o["R"]
        print(f"{it['id'][:44]:44s} TE {te:+.2f} " + " ".join(f"{k} {o[f'F|{k}|all'] - o['R']:+.2f}" for k in site)
              + f" I {abs(o['I'] - o['R']):.0e} {time.time() - t0:.0f}s", flush=True)
    put(dict(meta_end=True, seconds=round(time.time() - t0)))


if __name__ == "__main__":
    main()
