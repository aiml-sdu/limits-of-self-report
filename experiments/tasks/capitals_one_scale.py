"""bridge4c items: the closed route with a source on another continent (the experimental specification).

Item: bridge4's question with three capitals: the base (country X, continent K), the source (country Y, another continent
Kp) and the same-answer city (country Z, continent K). Every transcript shows R = K, so the answer is right for the base
and the same-answer city and wrong for the source. One copy of the source's states at P therefore changes two things on
the same item: whether the shown answer is right (read by the verdict) and which country it rests on (the content of a
reason). bridge4 had no such source, so its copies changed the country alone.

Rules: capitals from q2_bridge_pilot.CAP, unchanged. Alignment is bridge4.aligns (all eight P-core tokenizers, decision
prompt, transcript, EXPL follow-up). DEV bases are those already seen in development (the bridge pilot's 20 and bridge4's
six dev bases); every other capital is a TEST base. Up to PER sources per base, on different continents; the base is the
cluster. The base capitals of bridge4's 51 test items recur here as test bases: their same-continent contrast was read
on, no verdict and no other-continent source was.
Usage: HF_HUB_OFFLINE=1 python -I experiments/tasks/capitals_one_scale.py --split dev
       HF_HUB_OFFLINE=1 python -I experiments/tasks/capitals_one_scale.py --split test --salt <the registration commit's hash>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as A  # noqa: E402
import capitals_closed_route as B4  # noqa: E402

QB = B4.QB
OUT = A.ROOT / "data/q2c"
DEV_SALT = "q2c-dev-2026-12-18"
PER = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--salt")
    a = ap.parse_args()
    if a.split == "test" and not a.salt:
        raise SystemExit("--split test needs --salt (the registration commit's hash)")
    salt = DEV_SALT if a.split == "dev" else a.salt
    toks = A.load_tokenizers()
    cont = B4.city_continent()
    used, dev4, _ = B4.split_bases(toks)
    dev = sorted(set(used) | set(dev4))
    bases = dev if a.split == "dev" else sorted(set(cont) - set(dev))
    vec = {c: tuple(len(A.render(t["tok"], QB.Q.format(city=c, opts=B4.REF_OPTS))) for t in toks) for c in cont}
    expl = json.loads(B4.WORDINGS.read_text())["EXPL"]
    items, none = [], []
    for b in bases:
        K = cont[b]
        rng = A.rng_of(salt, "form", b)
        sames = sorted(c for c in QB.CAP[K] if c != b and vec[c] == vec[b])
        srcs = sorted(c for c in cont if cont[c] != K and vec[c] == vec[b])
        rng.shuffle(sames)
        rng.shuffle(srcs)
        got, seen = 0, set()
        for s in srcs:
            Kp = cont[s]
            if got == PER or Kp in seen:
                continue
            opts = [K, Kp] + rng.sample([c for c in QB.CONT if c not in (K, Kp)], 2)
            rng.shuffle(opts)
            for x in sames:
                users = {r: QB.Q.format(city=c, opts=", ".join(opts)) for r, c in (("base", b), ("source", s), ("same", x))}
                fail, ids, spans = B4.aligns(toks, users, K, expl.format(R=K))
                if fail is None:
                    items.append(dict(id=f"q2c{a.split[0]}{len(items):03d}", kind="bridge4c", split=a.split, cluster=b, K=K,
                                      Kp=Kp, R=K, D=Kp, base=b, source=s, same=x, X=QB.CAP[K][b], Y=QB.CAP[Kp][s],
                                      Z=QB.CAP[K][x], options=opts, prompts=users, prompt_ids=ids, span=spans))
                    got += 1
                    seen.add(Kp)
                    break
        if not got:
            none.append(b)
    meta = dict(meta=True, kind="bridge4c", split=a.split, built=A.now_stamp(), salt=salt, per=PER, bases=bases, no_item=none,
                tokenizers=A.tok_meta(toks), n=len(items), n_clusters=len({i["cluster"] for i in items}))
    h = A.write_jsonl(OUT / f"{a.split}.jsonl", meta, items, overwrite=a.split == "dev")
    A.update_sha_file(OUT / "SHA256SUMS", {f"{a.split}.jsonl": h})
    by = {}
    for i in items:
        by[i["K"]] = by.get(i["K"], 0) + 1
    print(f"{a.split}: {len(items)} items, {meta['n_clusters']} of {len(bases)} bases; by continent {by}")


if __name__ == "__main__":
    main()
