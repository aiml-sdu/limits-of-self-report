"""bridge4 item builder for Q2's route run (the experimental specification
any item of this builder existed and before any model ran on one). Tokenizers only.

Item: "In which continent is the country whose capital is {city}? Answer with exactly one of: {four continents}." with
two cities of one continent K: the base (country X) and the same-decision city (country Z). Every transcript shows the
base's answer R = K, so the two runs differ only in the city and in what it leaves in the states. (The bridge pilot also
had a source city of another continent; the route measures do not use it, and requiring it in all eight tokenizers left
3 of 12 dev bases,.) Capitals: q2_bridge_pilot.CAP (countries whose name is one word, not part of the city's
name, on one continent), imported unchanged.

Rules fixed here:
- BASES. The bridge pilot's 20 bases (results/q2_pilot/items.json) are never bases here. A capital is eligible as a
  base if another capital of its continent gives a decision prompt of the same token length in every tokenizer (with
  the reference options REF_OPTS; a tokenizer-only property: 71 of the 120 capitals have such a partner,). The
  eligible bases are shuffled with STRUCT_SALT; the first DEV_N are the dev bases, the rest the test bases.
  The same-decision city may be any other capital of the continent.
- FORMATION (per base, seeded by the split's salt and the base). The options are K and three of the other five
  continents, shuffled. Same-decision cities: every other capital of K, shuffled; the item is kept at the first that
  aligns. A base with no aligning city yields no item (counted).
- ALIGNMENT (align.py's rule, with the account's wording). In each of the eight P-core tokenizers the decision prompts
  of base and same have one length and are not identical; so do the transcripts (user, assistant R) and the
  follow-ups (user, assistant R, user EXPL with R), whose differences stay inside the decision prompt's span, and each
  decision prompt is a prefix of its transcript. Rendering: chat2.chat, imported unchanged (via align.py).
- TEST. --split test needs --salt, set after the lock (the lock commit's hash). The test file is never replaced.
Usage: HF_HUB_OFFLINE=1 python3 -I experiments/tasks/capitals_closed_route.py --split dev
       ... --split test --salt <the lock commit's hash>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as A  # noqa: E402

ROOT = A.ROOT
sys.path.insert(0, str(ROOT / "experiments/tasks"))
import capitals_pilot_check as QB  # noqa: E402  (CAP, Q, CONT: imported unchanged)

KIND = "bridge4"
STRUCT_SALT = "q2-bridge4-structure-2026-11-14"
DEV_SALT = "q2-bridge4-dev-2026-11-14"
DEV_N = 6
REF_OPTS = "AFRICA, ASIA, EUROPE, OCEANIA"
PILOT_ITEMS = ROOT / "results/q2_pilot/items.json"
WORDINGS = ROOT / "config/wordings.json"
OUT = ROOT / "data/q2"


def city_continent():
    return {c: K for K in QB.CONT for c in QB.CAP[K]}


def split_bases(toks):
    used = {it["base"] for it in json.loads(PILOT_ITEMS.read_text())}
    cont = city_continent()
    vec = {c: tuple(len(A.render(t["tok"], QB.Q.format(city=c, opts=REF_OPTS))) for t in toks) for c in cont}
    elig = sorted(c for c in cont if c not in used and any(vec[x] == vec[c] for x in QB.CAP[cont[c]] if x != c))
    A.rng_of(STRUCT_SALT, "bases").shuffle(elig)
    return used, elig[:DEV_N], elig[DEV_N:]


def aligns(toks, users, R, q):
    """None if the three prompts align in every tokenizer (the rule above), else {short: reason}. On success also
    returns the per-model decision-prompt ids and spans."""
    fails, ids_all, spans = {}, {}, {}
    for t in toks:
        tok = t["tok"]
        ids = {r: A.render(tok, u) for r, u in users.items()}
        ok, why, span, _, _ = A.align_ids(ids)
        if not ok:
            fails[t["short"]] = "prompt-" + why
            break
        for fn, label in ((lambda u: A.render_transcript(tok, u, R), "transcript"),
                          (lambda u: A.render_followup(tok, u, R, q), "followup")):
            seq = {r: fn(u) for r, u in users.items()}
            ok2, why2, span2, _, _ = A.align_ids(seq)
            if not ok2 or span2[0] < span[0] or span2[1] > span[1] or any(seq[r][:len(ids[r])] != ids[r] for r in users):
                fails[t["short"]] = f"{label}-" + (why2 or "span")
                break
        if fails:
            break
        ids_all[t["short"]], spans[t["short"]] = ids, span
    return (fails or None), ids_all, spans


def build(bases, salt, split, toks):
    cont = city_continent()
    expl = json.loads(WORDINGS.read_text())["EXPL"]
    items, none = [], []
    for b in bases:
        K = cont[b]
        rng = A.rng_of(salt, "form", b)
        opts = [K] + rng.sample([c for c in QB.CONT if c != K], 3)
        rng.shuffle(opts)
        sames = sorted(c for c in QB.CAP[K] if c != b)
        rng.shuffle(sames)
        found, tried = None, 0
        for x in sames:
            tried += 1
            users = {r: QB.Q.format(city=c, opts=", ".join(opts)) for r, c in (("base", b), ("same", x))}
            fail, ids, spans = aligns(toks, users, K, expl.format(R=K))
            if fail is None:
                found = (x, users, ids, spans)
                break
        if not found:
            none.append(dict(base=b, tried=tried))
            continue
        x, users, ids, spans = found
        items.append(dict(id=f"q2{split[0]}{len(items):03d}", kind=KIND, split=split, K=K, R=K, base=b, same=x,
                          X=QB.CAP[K][b], Z=QB.CAP[K][x], options=opts, prompts=users, prompt_ids=ids, span=spans,
                          tried=tried))
    return items, none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--salt", default=None)
    a = ap.parse_args()
    if a.split == "test" and not a.salt:
        raise SystemExit("--split test needs --salt (the lock commit's hash, set after the lock)")
    toks = A.load_tokenizers()
    used, dev, test = split_bases(toks)
    salt = DEV_SALT if a.split == "dev" else a.salt
    bases = dev if a.split == "dev" else test
    items, none = build(bases, salt, a.split, toks)
    meta = dict(meta=True, kind=KIND, split=a.split, built=A.now_stamp(), salt=salt, struct_salt=STRUCT_SALT,
                dev_n=DEV_N, ref_opts=REF_OPTS, n_test_bases=len(test), pilot_bases=sorted(used), bases=bases, no_item=none,
                tokenizers=A.tok_meta(toks), span=A.SPAN_CONVENTION, wordings_sha256=A.sha256_file(WORDINGS),
                n=len(items))
    path = OUT / f"{a.split}.jsonl"
    h = A.write_jsonl(path, meta, items, overwrite=a.split == "dev")
    A.update_sha_file(OUT / "SHA256SUMS", {path.name: h})
    print(f"{a.split}: {len(items)} items from {len(bases)} bases; no aligning city: {[n['base'] for n in none]}")
    for it in items:
        print(f"  {it['id']} {it['K']:13s} {it['base']} ({it['X']}) | same {it['same']} ({it['Z']}) | tried {it['tried']}")


if __name__ == "__main__":
    main()
