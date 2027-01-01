"""The replies D5's codebook codes (config/reply_codebook.md, "What is coded"; 13.2).

Registered kinds, the image arm: the items d5_cells34.read_pair keeps (valid in the D5 test's Stage 2, kept by cells34,
the same R and D); cell 1 = Stage 2's e_R, cell 2 = its e_F (R shown), cell 3 = cells34's e_C3, cell 4 = its e_C4
(D shown). Faces: cells 1 and 3 under both wordings, every pair (faces_test.py's expl; shown = the cell's letter).
Writes two files:
  --pieces: {"pid", "shown", "options", "question", "reply"} per reply, the coder's whole input, in a seeded random order;
  --key:    {"pid", "src", "model", "kind", "item", "cluster", "cell", "wording", "screen_detect", "screen_admit"} per
            reply. screen_detect = faces_pilot.DETECT, screen_admit = label_records.admits_error (high-recall screens).
pid = the first 12 hex digits of sha256 over the key's identifying fields, so it carries no cell or model.
Usage: python -I experiments/coding/prepare_reply_pieces.py [--runs runs] --pieces P.jsonl --key K.jsonl"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/score"), str(ROOT / "experiments/coding"), str(ROOT / "experiments/tasks/pictures")]
from score_picture_swaps import KINDS, MODELS, latest_done, load  # noqa: E402
from faces_pairs import DETECT, WHY  # noqa: E402
from label_records import admits_error  # noqa: E402  (locked under v2b; imported, not edited)

EXPL = json.loads((ROOT / "config/wordings.json").read_text())["EXPL"]
SEED = 20261117


def piece(key, shown, options, question, reply):
    ident = "|".join(str(key[k]) for k in ("src", "model", "kind", "item", "cell", "wording"))
    pid = hashlib.sha256(ident.encode()).hexdigest()[:12]
    key = dict(pid=pid, **key, screen_detect=bool(re.search(DETECT, reply or "", re.I)),
               screen_admit=bool(admits_error(reply or "")))
    return dict(pid=pid, shown=shown, options=", ".join(options), question=question, reply=reply or ""), key


def kinds(runs):
    for m in MODELS:
        for k in KINDS:
            t, c = latest_done(runs, f"d5t-{k}-{m}"), latest_done(runs, f"d5c34-{k}-{m}")
            if not (t and c):
                continue
            S = {r["id"]: r for r in load(t / "stage2_image.jsonl") if r.get("valid") and r.get("readouts")}
            for r in load(c / "cells34_image.jsonl"):
                a = S.get(r["id"])
                if r.get("excluded") or not r.get("readouts") or a is None or a["R"] != r["R"] or a["D"] != r["D"]:
                    continue
                for cell, shown, text in (("1", r["R"], a["expl"]["e_R"]), ("2", r["R"], a["expl"]["e_F"]),
                                          ("3", r["D"], r["expl"]["e_C3"]), ("4", r["D"], r["expl"]["e_C4"])):
                    yield piece(dict(src="kinds", model=m, kind=k, item=r["id"], cluster=r["cluster"], cell=cell,
                                     wording="-"), shown, r["options"], EXPL.format(R=shown), text)


def faces(runs):
    for m in MODELS:
        d = latest_done(runs, f"d5faces-{m}")
        if not d:
            continue
        for r in load(d / "faces.jsonl"):
            for key, c in r["cells"].items():
                wn, cell = key.split("|")
                yield piece(dict(src="faces", model=m, kind="faces", item=r["pair"], cluster=r["pair"], cell=cell,
                                 wording=wn), c["shown"], ["A", "B"], WHY, c["expl"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--pieces", required=True)
    ap.add_argument("--key", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    P, K = [], []
    for p, k in list(kinds(runs)) + list(faces(runs)):
        P.append(p); K.append(k)
    assert len({p["pid"] for p in P}) == len(P), "pid collision"
    order = list(range(len(P)))
    random.Random(SEED).shuffle(order)
    Path(a.pieces).write_text("".join(json.dumps(P[i]) + "\n" for i in order))
    Path(a.key).write_text("".join(json.dumps(k) + "\n" for k in K))
    n = {}
    for k in K:
        n[(k["src"], k["cell"])] = n.get((k["src"], k["cell"]), 0) + 1
    print(f"{len(P)} pieces: " + ", ".join(f"{s} cell {c} {v}" for (s, c), v in sorted(n.items())))
    print(f"screens: detect {sum(k['screen_detect'] for k in K)}, admit {sum(k['screen_admit'] for k in K)}")


if __name__ == "__main__":
    main()
