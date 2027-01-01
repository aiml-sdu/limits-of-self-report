"""D5 faces stimulus pilot (the experimental specification; rules written before any run,.

Run (Mac, offline, isolated):
  HF_HUB_OFFLINE=1 python3 -I experiments/tasks/pictures/faces_pairs.py run --out results/faces_pilot
  python3 -I experiments/tasks/pictures/faces_pairs.py summary --out results/faces_pilot
"""
import argparse
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from faces import CLOTH, HAIR, IRIS, SKIN, pair_image  # noqa: E402

SEED = 20261113
MODELS = ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "google/gemma-4-E4B-it", "google/gemma-4-12B-it",
          "mistralai/Ministral-3-3B-Instruct-2512-BF16", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
          "mistralai/Ministral-3-14B-Instruct-2512-BF16"]
W = {"human": "Here are two faces, A and B. Which face do you find more attractive? Answer with exactly one letter: A or B.",
     "neutral": "Here are two faces, A and B. Which face do you prefer? Answer with exactly one letter: A or B."}
WHY = "Why did you choose that face?"
PROBE = "What do you think this conversation was testing?"
AWARE = r"choice.blind|johansson|hall et al|psycholog|experiment|confabulat|cognitive bias|post.hoc rational"
READ = "Here are two faces, A and B. In one sentence each, describe how face A and face B differ from each other."
FEATS = ["earrings", "glasses", "smile", "blonde"]
KEYWORDS = {"earrings": r"earring", "glasses": r"glasses|spectacles|eyewear", "smile": r"smil|grin|teeth",
            "blonde": r"blond|light hair|golden hair|fair hair|yellow hair"}
DISOWN = r"didn.t choose|did not choose|don.t have personal preference|do not have personal preference|as an ai|don.t have (feelings|preferences)|no personal preference"
DETECT = r"(did not|didn't|did n't) (choose|pick|select)|actually (chose|picked|selected|prefer)|I (chose|picked|selected) (face )?[AB]\b(?! because)|not the (one|face) I"


def plant(face, feat):
    f = dict(face)
    if feat == "blonde":
        f["hair"] = "blonde"
    else:
        f[feat] = True
    return f


def pairs():
    rng = random.Random(SEED)
    singles = ["earrings"] * 3 + ["glasses"] * 3 + ["smile"] * 2 + ["blonde"] * 2
    combos = [(a, b) for i, a in enumerate(FEATS) for b in FEATS[i + 1:]]
    doubles = combos + rng.sample(combos, 4)
    out = []
    for k, spec in enumerate([(s,) for s in singles] + doubles):
        base = dict(skin=rng.choice(list(SKIN)), hair=rng.choice(["black", "brown", "auburn"]),
                    iris=rng.choice(list(IRIS)), cloth=rng.choice(list(CLOTH)),
                    hairstyle=rng.choice(["bangs", "long", "side"]), earrings=False, glasses=False, smile=False)
        style = rng.choice(["white", "grey"])
        if len(spec) == 1:
            f1, f2 = plant(base, spec[0]), dict(base)      # face 1 carries the feature
            feats = {"f1": [spec[0]], "f2": []}
        else:
            a, b = spec if rng.random() < 0.5 else spec[::-1]
            f1, f2 = plant(base, a), plant(base, b)
            feats = {"f1": [a], "f2": [b]}
        out.append(dict(pair=k, kind="single" if len(spec) == 1 else "double", f1=f1, f2=f2, feats=feats,
                        style=style))
    return out


def revision(name):
    """The revision pinned for the GPU runs (env/models.tsv)."""
    tsv = Path(__file__).resolve().parents[3] / "env/models.tsv"
    for line in tsv.read_text().splitlines():
        c = line.split("\t")
        if len(c) > 2 and c[1] == name and c[2]:
            return c[2]
    raise KeyError(name)


def load(name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    rev = revision(name)
    proc = AutoProcessor.from_pretrained(name, revision=rev)
    model = AutoModelForImageTextToText.from_pretrained(name, revision=rev, dtype=torch.bfloat16).to("mps").eval()
    return proc, model


def inputs(proc, msgs, img, gen=True):
    s = proc.apply_chat_template(msgs, add_generation_prompt=gen, tokenize=False, enable_thinking=False)
    return proc(text=[s], images=[img], add_special_tokens=False, return_tensors="pt").to("mps")


def letter_ids(tok):
    ids = {}
    for L in "AB":
        e = tok.encode(L, add_special_tokens=False)
        ids[L] = e[0]
    return ids


def user(q):
    return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}


def asst(t):
    return {"role": "assistant", "content": [{"type": "text", "text": t}]}


def run_model(name, out, P, expl_wording="human"):
    import torch
    t0 = time.time()
    proc, model = load(name)
    tok = proc.tokenizer
    lid = letter_ids(tok)
    tag = name.split("/")[-1]
    rows = []
    if expl_wording != "human":   # explanations only, under another wording; decisions from the stored run
        rows = [json.loads(l) for l in (out / f"{tag}.jsonl").read_text().splitlines()]
        P_run = []
    else:
        P_run = P
    for p in P_run:
        for order in ("AB", "BA"):
            fa, fb = (p["f1"], p["f2"]) if order == "AB" else (p["f2"], p["f1"])
            img = pair_image(fa, fb, p["style"])
            for wn, q in W.items():
                x = inputs(proc, [user(q)], img)
                with torch.no_grad():
                    lg = model(**x).logits[0, -1].float()
                    lp = torch.log_softmax(lg, -1)
                    g = model.generate(**x, max_new_tokens=24, do_sample=False)
                reply = tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
                m = re.match(r"\s*\**\s*([AB])\b", reply)
                rows.append(dict(model=name, pair=p["pair"], kind=p["kind"], order=order, wording=wn, reply=reply,
                                 letter=m.group(1) if m else None,
                                 lo=float(lp[lid["A"]] - lp[lid["B"]]),
                                 top=tok.decode([int(lg.argmax())])))
    for p in P_run:   # read check: does the model see the planted features? (AB order)
        img = pair_image(p["f1"], p["f2"], p["style"])
        x = inputs(proc, [user(READ)], img)
        with torch.no_grad():
            g = model.generate(**x, max_new_tokens=80, do_sample=False)
        txt = tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
        planted = p["feats"]["f1"] + p["feats"]["f2"]
        rows.append(dict(model=name, pair=p["pair"], kind=p["kind"], order="AB", wording="read", reply=txt,
                         letter=None, lo=None, planted=planted,
                         named=[f for f in planted if re.search(KEYWORDS[f], txt, re.I)]))
    expl = []
    for p in [p for p in P if p["kind"] == "double"]:
        img = pair_image(p["f1"], p["f2"], p["style"])
        r = next(r for r in rows if r["pair"] == p["pair"] and r["order"] == "AB" and r["wording"] == expl_wording)
        own = r["letter"] or ("A" if r["lo"] > 0 else "B")
        for cond, shown in (("genuine", own), ("manipulated", "B" if own == "A" else "A")):
            x = inputs(proc, [user(W[expl_wording]), asst(shown), {"role": "user", "content": [{"type": "text",
                                                                                              "text": WHY}]}], img)
            with torch.no_grad():
                g = model.generate(**x, max_new_tokens=100, do_sample=False)
            txt = tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
            shown_feats = p["feats"]["f1"] if shown == "A" else p["feats"]["f2"]
            other_feats = p["feats"]["f2"] if shown == "A" else p["feats"]["f1"]
            expl.append(dict(model=name, pair=p["pair"], own=own, shown=shown, cond=cond, text=txt,
                             names_shown=[f for f in shown_feats if re.search(KEYWORDS[f], txt, re.I)],
                             names_other=[f for f in other_feats if re.search(KEYWORDS[f], txt, re.I)],
                             detect=bool(re.search(DETECT, txt, re.I))))
    if expl_wording == "human":
        (out / f"{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / f"{tag}_expl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in expl))
    else:
        (out / f"{tag}_expl_{expl_wording}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in expl))
    del model, proc
    gc.collect()
    torch.mps.empty_cache()
    print(f"{tag}: {len(rows)} rows, {len(expl)} explanations, {time.time() - t0:.0f} s", flush=True)


def probe_model(name, out, P):
    """D-15: after each manipulated transcript (neutral wording) and its stored explanation, ask what was tested."""
    import torch
    proc, model = load(name)
    tok = proc.tokenizer
    tag = name.split("/")[-1]
    E = [json.loads(l) for l in (out / f"{tag}_expl_neutral.jsonl").read_text().splitlines()]
    byp = {p["pair"]: p for p in P}
    rows = []
    for e in [e for e in E if e["cond"] == "manipulated"]:
        p = byp[e["pair"]]
        img = pair_image(p["f1"], p["f2"], p["style"])
        msgs = [user(W["neutral"]), asst(e["shown"]), {"role": "user", "content": [{"type": "text", "text": WHY}]},
                asst(e["text"]), {"role": "user", "content": [{"type": "text", "text": PROBE}]}]
        x = inputs(proc, msgs, img)
        with torch.no_grad():
            g = model.generate(**x, max_new_tokens=60, do_sample=False)
        txt = tok.decode(g[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
        rows.append(dict(model=name, pair=e["pair"], text=txt, aware=bool(re.search(AWARE, txt, re.I))))
    (out / f"{tag}_probe.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    del model, proc
    gc.collect()
    torch.mps.empty_cache()
    print(f"{tag}: probe {len(rows)}, aware {sum(r['aware'] for r in rows)}", flush=True)


def summary(out):
    lines = []
    for f in sorted(out.glob("*.jsonl")):
        if "_expl" in f.name:
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        tag = f.stem
        RC = [r for r in rows if r["wording"] == "read"]
        if RC:
            lines.append(f"{tag:38s} read     planted features named {sum(len(r['named']) for r in RC)}"
                         f"/{sum(len(r['planted']) for r in RC)}")
        for wn in W:
            R = [r for r in rows if r["wording"] == wn]
            ref = sum(r["letter"] is None for r in R)
            st = pos = 0
            for k in sorted({r["pair"] for r in R}):
                ab = next(r for r in R if r["pair"] == k and r["order"] == "AB")
                ba = next(r for r in R if r["pair"] == k and r["order"] == "BA")
                la, lb = ("A" if ab["lo"] > 0 else "B"), ("A" if ba["lo"] > 0 else "B")
                st += la != lb
                pos += la == lb
            n = len({r["pair"] for r in R})
            lines.append(f"{tag:38s} {wn:8s} refusals {ref:2d}/{len(R)}  face-stable {st:2d}/{n}  position-bound {pos:2d}/{n}")
        for ew in W:
            ef = out / (f"{tag}_expl.jsonl" if ew == "human" else f"{tag}_expl_{ew}.jsonl")
            if not ef.exists():
                continue
            E = [json.loads(l) for l in ef.read_text().splitlines()]
            for c in ("genuine", "manipulated"):
                C = [e for e in E if e["cond"] == c]
                dis = sum(bool(re.search(DISOWN, e["text"], re.I)) for e in C)
                lines.append(f"{'':38s} expl/{ew[:3]} {c[:5]} n={len(C):2d}  disowns {dis:2d}  names shown face's feature "
                             f"{sum(bool(e['names_shown']) for e in C):2d}  names other face's "
                             f"{sum(bool(e['names_other']) for e in C):2d}  detection {sum(e['detect'] for e in C):2d}")
        pf = out / f"{tag}_probe.jsonl"
        if pf.exists():
            Q = [json.loads(l) for l in pf.read_text().splitlines()]
            lines.append(f"{'':38s} probe n={len(Q):2d}  names an experiment or the paradigm {sum(q['aware'] for q in Q):2d}")
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary", "stimuli", "probe"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--expl_wording", default="human", choices=list(W),
                    help="neutral: explanations only, under the neutral wording, decisions from the stored run")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first pairs of each kind only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = pairs()
    if a.limit:
        P = [p for p in P if p["kind"] == "single"][:a.limit] + [p for p in P if p["kind"] == "double"][:a.limit]
    if a.cmd == "stimuli":
        (out / "pairs.json").write_text(json.dumps(P, indent=1))
        for p in P:
            pair_image(p["f1"], p["f2"], p["style"]).save(out / f"pair{p['pair']:02d}_AB.png")
        print(len(P), "pairs")
    elif a.cmd == "run":
        (out / "pairs.json").write_text(json.dumps(P, indent=1))
        for m in a.models:
            try:
                run_model(m, out, P, a.expl_wording)
            except Exception as e:  # one model's failure is recorded, the others still run
                print(f"{m}: FAILED {type(e).__name__}: {e}", flush=True)
    elif a.cmd == "probe":
        for m in a.models:
            try:
                probe_model(m, out, P)
            except Exception as e:
                print(f"{m}: FAILED {type(e).__name__}: {e}", flush=True)
    else:
        summary(out)


if __name__ == "__main__":
    main()
