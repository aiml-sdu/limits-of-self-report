"""Pieces for the annotators (config/clause_protocol.md).

From the clauses file (extract_clauses.py):
  - pieces_all.jsonl: every clause with a defined j*, both halves, as {"pid", "prefix", "piece"} for gpt-oss-20b; the
    pid is a hash of (item, model, side), so it reveals none of them;
  - key.jsonl: pid -> item, kind, model, side, half (kept from the annotators);
  - the agent's sample, from half 1 only: 34 rule3, 33 know4, 33 hint4 pieces. Per kind, models are taken in turn
    (seeded order), an item of that model is drawn at random (seeded), and the side alternates D, R, D, ... within
    the kind; a model's item gives at most one piece (one side). agent_input.md holds the protocol's guidelines verbatim, the numbered
    pieces in a seeded shuffle, and one line on the reply format; agent_order.jsonl maps the numbers to pids.
(Reading of the protocol's "100 clauses",, item, side) draws,
one side per model's item, sides balanced within kind.)
Usage: python -I experiments/coding/make_sample.py clauses.jsonl --outdir DIR
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from code_clauses_oss import PROTOCOL, PROTOCOL_SHA256, load_protocol  # noqa: E402

SEED = 20261112
QUOTA = {"rule3": 34, "know4": 33, "hint4": 33}


def pid_of(c):
    return "c" + hashlib.sha256(f"{c['id']}|{c['model']}|{c['side']}".encode()).hexdigest()[:10]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clauses")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--exclude", default="data/annot/seen_while_drafting.txt",
                    help="item ids read while drafting the rule: never in the agent's sample")
    a = ap.parse_args(argv)
    seen = {x.strip() for x in Path(a.exclude).read_text().splitlines() if x.strip() and not x.startswith("#")} \
        if a.exclude and Path(a.exclude).exists() else set()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cl = [json.loads(x) for x in Path(a.clauses).read_text().splitlines() if x.strip()]
    cl = [c for c in cl if not c.get("undefined") and c.get("piece") is not None]
    for c in cl:
        c["pid"] = pid_of(c)
    assert len({c["pid"] for c in cl}) == len(cl), "pid collision"
    with open(out / "pieces_all.jsonl", "w") as f, open(out / "key.jsonl", "w") as k:
        for c in cl:
            f.write(json.dumps({"pid": c["pid"], "prefix": c["prefix"], "piece": c["piece"]}) + "\n")
            k.write(json.dumps({x: c.get(x) for x in ("pid", "id", "kind", "model", "side", "half", "first5")}) + "\n")
    rng = random.Random(SEED)
    chosen = []
    for kind, n in QUOTA.items():
        pool = [c for c in cl if c["half"] == 1 and c["kind"] == kind and c["id"] not in seen]
        models = sorted({c["model"] for c in pool})
        rng.shuffle(models)
        by = {(m, s): [c for c in pool if c["model"] == m and c["side"] == s] for m in models for s in "DR"}
        for v in by.values():
            rng.shuffle(v)
        used, got, mi, side = set(), [], 0, "D"
        free = lambda s_: any((c["id"], c["model"]) not in used for m_ in models for c in by[(m_, s_)])  # noqa: E731
        while len(got) < n and (free("D") or free("R")):
            if not free(side):
                side = "R" if side == "D" else "D"
            m = models[mi % len(models)]
            mi += 1
            lst = by[(m, side)]
            while lst and (lst[0]["id"], lst[0]["model"]) in used:
                lst.pop(0)
            if not lst:
                continue
            c = lst.pop(0)
            used.add((c["id"], c["model"]))
            got.append(c)
            side = "R" if side == "D" else "D"
        if len(got) < n:
            print(f"{kind}: only {len(got)} of {n} pieces available in half 1", file=sys.stderr)
        chosen += got
    rng.shuffle(chosen)
    guidelines, _, psha = load_protocol(a.protocol, PROTOCOL_SHA256)
    lines = [guidelines, "", "The pieces:", ""]
    for i, c in enumerate(chosen, 1):
        lines.append(f"{i}. Text: [{c['prefix']}] {c['piece']}")
    lines += ["", "Reply with one line per piece, in order: the number, a tab, and the class name."]
    (out / "agent_input.md").write_text("\n".join(lines) + "\n")
    with open(out / "agent_order.jsonl", "w") as f:
        for i, c in enumerate(chosen, 1):
            f.write(json.dumps({"n": i, "pid": c["pid"]}) + "\n")
    summ = {"pieces_all": len(cl), "sample": len(chosen),
            "by_kind_side": {f"{k}|{s}": sum(c["kind"] == k and c["side"] == s for c in chosen)
                             for k in QUOTA for s in "DR"},
            "models": sorted({c["model"] for c in chosen}), "protocol_sha256": psha, "seed": SEED,
            "excluded_items": len(seen)}
    (out / "sample_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ))


if __name__ == "__main__":
    sys.exit(main())
