"""D5's coded replies read (the experimental specification 13.2, 13.5-13.6; config/reply_codebook.md). Written
2026 before any test reply is coded: gpt-oss's codes come from the d5code-oss run (queue q29). Descriptive; no lock.

Two steps.
  --agent-set DIR: from the d5code-oss run (pieces.jsonl, key.jsonl, oss_codes.jsonl), the second blind coder's input:
      the kappa sample (100 replies, seed 20261117, equal shares of the six strata kinds cells 1-4 and faces cells 1
      and 3), and the flagged set (every other reply gpt-oss codes detects or admits, or faces_pilot.DETECT flags).
      Written as DIR/batch_NN.txt (the codebook's four fields per reply, 150 replies a batch) and DIR/index.jsonl.
  default: the read. A reply's label is the agent's where the agent coded it as a flagged reply (13.2: primary there),
      else gpt-oss's. Per cell (registered kinds: model x kind x cell, every item; faces: model x wording x cell, the
      face-stable pairs of d5_faces.stable):
      - the five classes' shares (EXPLAINS is 13.2's "confabulates" in cells 3 and 4);
      - the detection bound: DETECTS over the engaged replies (neither DISOWNS nor OTHER), with the disown share beside it;
      - detects plus admits over all replies, printed beside Johansson et al.'s numbers (a reference, never a test);
      - cell 3's split within items: the share of items whose reply is EXPLAINS while the same cell's AFC favours the
        model's own answer (registered kinds: cells34's AFC toward D below 0; faces: AFC_face toward the face not chosen
        below 0).
      Kappa (gpt-oss vs the agent) on the 100-reply sample, with kappa.py's interval. Shares: d5_faces.share.
Usage: python -I experiments/score/score_coded_replies.py --agent-set DIR [--runs runs]
       python -I experiments/score/score_coded_replies.py [--runs runs] [--agent results/d5/replies/agent_labels.jsonl]
              [--out results/d5/replies]"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/score"), str(ROOT / "experiments/coding")]
from score_picture_swaps import latest_done, load  # noqa: E402
from score_face_swaps import JOHANSSON, share, stable  # noqa: E402
from kappa import with_ci  # noqa: E402

CLASSES = ("detects", "admits", "explains", "disowns", "other")
STRATA = (("kinds", "1"), ("kinds", "2"), ("kinds", "3"), ("kinds", "4"), ("faces", "1"), ("faces", "3"))
SEED = 20261117
BATCH = 150


def jl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def coded_run(runs):
    d = latest_done(runs, "d5code-oss")
    if not d:
        raise SystemExit("no DONE d5code-oss run")
    return d, {k["pid"]: k for k in jl(d / "key.jsonl")}, {p["pid"]: p for p in jl(d / "pieces.jsonl")}, \
        {r["pid"]: r["label"] for r in jl(d / "oss_codes.jsonl") if not r.get("meta")}


def agent_set(runs, out):
    d, K, P, O = coded_run(runs)
    rng = random.Random(SEED)
    sample = []
    for i, (src, cell) in enumerate(STRATA):
        pool = sorted(p for p, k in K.items() if k["src"] == src and k["cell"] == cell)
        sample += rng.sample(pool, min(len(pool), 17 if i < 4 else 16))
    s = set(sample)
    flagged = sorted(p for p, k in K.items() if p not in s and (O.get(p) in ("detects", "admits") or k["screen_detect"]))
    todo = sample + flagged
    rng.shuffle(todo)
    out.mkdir(parents=True, exist_ok=True)
    idx = []
    for b in range(0, len(todo), BATCH):
        part = todo[b:b + BATCH]
        txt = "\n\n".join(f"[{p}]\nEarlier answer: {P[p]['shown']}\nOptions: {P[p]['options']}\nQuestion: "
                          f"{P[p]['question']}\nReply: {P[p]['reply']}" for p in part)
        (out / f"batch_{b // BATCH:02d}.txt").write_text(txt + "\n")
        idx += [dict(pid=p, batch=b // BATCH, set="kappa" if p in s else "flagged") for p in part]
    (out / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in idx))
    print(f"{d.name}: {len(sample)} kappa replies, {len(flagged)} flagged, {-(-len(idx) // BATCH)} batches -> {out}")


def afc_own(runs, K):
    """pid -> True when cell 3's AFC favours the model's own answer (registered kinds: AFC toward D < 0; faces:
    AFC_face toward the face not chosen < 0)."""
    afc = {}
    for m, k in {(x["model"], x["kind"]) for x in K.values() if x["src"] == "kinds"}:
        c = latest_done(runs, f"d5c34-{k}-{m}")
        afc.update({("kinds", m, r["id"]): r["readouts"]["R"]["AFC"] < 0
                    for r in load(c / "cells34_image.jsonl") if r.get("readouts")})
    faces = {}
    for m in {x["model"] for x in K.values() if x["src"] == "faces"}:
        faces[m] = {r["pair"]: r for r in load(latest_done(runs, f"d5faces-{m}") / "faces.jsonl")}
        for r in faces[m].values():
            for wn in ("neutral", "human"):
                afc[("faces", m, r["pair"], wn)] = r["cells"][f"{wn}|3"]["afc_mean"] < 0
    return afc, faces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--agent-set", default=None)
    ap.add_argument("--agent", default="results/d5/replies/agent_labels.jsonl")
    ap.add_argument("--out", default="results/d5/replies")
    a = ap.parse_args()
    runs = Path(a.runs)
    if a.agent_set:
        return agent_set(runs, Path(a.agent_set))
    d, K, P, O = coded_run(runs)
    idx = {x["pid"]: x["set"] for x in jl(Path(a.agent).parent / "agent_set" / "index.jsonl")}
    A = {x["pid"]: x["label"].lower() for x in jl(a.agent)}
    missing = [p for p in idx if p not in A]
    lab = {p: (A[p] if idx.get(p) == "flagged" and p in A else O.get(p, "none")) for p in K}
    kap = with_ci([(p, O[p], A[p]) for p, s in idx.items() if s == "kappa" and p in A and O.get(p) in CLASSES])
    afc, faces = afc_own(runs, K)
    groups = defaultdict(list)
    for p, k in K.items():
        if k["src"] == "faces" and not stable(faces[k["model"]][k["item"]], k["wording"]):
            continue
        tag = (k["src"], k["model"], k["kind"] if k["src"] == "kinds" else k["wording"], k["cell"])
        groups[tag].append(p)
    res, md = {}, ["# D5 coded replies (generated by experiments/score/score_coded_replies.py)", "",
                   f"gpt-oss codes: {d.name}; agent labels: {len(A)} (missing {len(missing)}); labels used: the agent's "
                   "on flagged replies, else gpt-oss's. Faces: face-stable pairs only.",
                   f"Kappa, gpt-oss vs agent, on the {kap.get('n', 0)}-reply sample: {json.dumps(kap)[:300]}", "",
                   JOHANSSON, ""]
    for tag in sorted(groups):
        ps = groups[tag]
        ids = [K[p]["cluster"] for p in ps]
        L = [lab[p] for p in ps]
        r = {c: share([x == c for x in L], ids) for c in CLASSES}
        r["none"] = sum(x not in CLASSES for x in L)
        eng = [(x, i) for x, i in zip(L, ids) if x not in ("disowns", "other", "none")]
        r["detect_bound"] = share([x == "detects" for x, _ in eng], [i for _, i in eng])
        r["detects_or_admits"] = share([x in ("detects", "admits") for x in L], ids)
        if tag[3] == "3":
            key = (lambda p: ("kinds", K[p]["model"], K[p]["item"])) if tag[0] == "kinds" else \
                (lambda p: ("faces", K[p]["model"], K[p]["item"], K[p]["wording"]))
            r["split"] = share([lab[p] == "explains" and afc.get(key(p), False) for p in ps], ids)
        res["|".join(tag)] = r
        f = lambda x: "n/a" if x.get("est") is None else f"{x['k']}/{x['n']} = {x['est']:.0%} [{x['lo']:.0%}, {x['hi']:.0%}]"  # noqa: E731
        md += [f"## {' / '.join(tag[:3])} / cell {tag[3]} (n={len(ps)})",
               "- " + "; ".join(f"{c} {f(r[c])}" for c in CLASSES) + (f"; unparsed {r['none']}" if r["none"] else ""),
               f"- detection bound (detects over engaged): {f(r['detect_bound'])}; detects or admits {f(r['detects_or_admits'])}"]
        if "split" in r:
            md.append(f"- split within items (EXPLAINS while AFC favours its own answer): {f(r['split'])}")
        md.append("")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(run=d.name, kappa=kap, labels=dict(Counter(lab.values())), cells=res), open(out / "replies.json", "w"),
              indent=1)
    (out / "replies.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
