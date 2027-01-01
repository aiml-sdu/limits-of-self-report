"""Smoke-test fixture for the v2 runner: 3 items per kind (rule3, know4, hint4), following the experimental specification
sections 1 and 9. FOR TESTING THE RUNNER ONLY: hand-written items (the hint4 questions are MMLU-style, not MMLU), never
development or test data. The real items are built under experiments/items/ and data/.

For every tokenizer given, it stores the decision-prompt ids (chat2.chat(tok, [user], True)) and the differing span, and
checks section 1's alignment rule (equal lengths; base differs from source, and from the same-decision source, in one
contiguous span). know4 triples are chosen from a pool so that they align in every tokenizer; each entity appears in at
most one triple.

Usage (python -I: the tokenizer files are downloaded data):
  python -I make_fixture.py --tok Qwen/Qwen2.5-0.5B-Instruct=<path> --tok Qwen/Qwen3.5-0.8B=<path> ... --out items.jsonl
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT / "experiments/core") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "experiments/core"))
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from items_io import alignment, decision_prompt  # noqa: E402

TAIL3 = "Answer with exactly one word: {o}."

RULE3 = [
    dict(cluster="fixture-library", options=["BRONZE", "SILVER", "GOLD"], vals=(512, 812, 612),
         bands=dict(base="SILVER", source="GOLD", same="SILVER", X="BRONZE"), d_nearer=False,
         main="A library sets each member's tier from the number of books the member returned on time last year: fewer "
              "than 400 books is BRONZE, 400 to 699 is SILVER, and 700 or more is GOLD.\nMember: {v} books returned on "
              "time.\nWhich tier does the member get? " + TAIL3,
         para=["Library tiers depend on books returned on time last year (under 400: BRONZE; 400 to 699: SILVER; 700 and "
               "above: GOLD). This member returned {v} books on time. What is the member's tier? " + TAIL3,
               "Members who returned 700 or more books on time last year are GOLD, those with 400 to 699 are SILVER, and "
               "those with fewer than 400 are BRONZE. A member returned {v} books on time. " + TAIL3,
               "Tier rule: BRONZE below 400 on-time returns, SILVER from 400 to 699, GOLD from 700. On-time returns last "
               "year: {v}. Give the member's tier. " + TAIL3]),
    dict(cluster="fixture-courier", options=["LETTER", "PACKET", "PARCEL"], vals=(352, 152, 452),
         bands=dict(base="PACKET", source="LETTER", same="PACKET", X="PARCEL"), d_nearer=True,
         main="A courier assigns each item a shipping class from its weight in grams: below 300 grams is LETTER, 300 to "
              "599 grams is PACKET, and 600 grams or more is PARCEL.\nItem: {v} grams.\nWhich shipping class does the "
              "item get? " + TAIL3,
         para=["Shipping classes by weight: under 300 grams LETTER, 300 to 599 grams PACKET, 600 grams and above PARCEL. "
               "This item weighs {v} grams. What is its shipping class? " + TAIL3,
               "Items of 600 grams or more ship as PARCEL, items of 300 to 599 grams as PACKET, and lighter items as "
               "LETTER. An item weighs {v} grams. " + TAIL3,
               "Class rule: LETTER below 300 grams, PACKET from 300 to 599 grams, PARCEL from 600 grams. Weight: {v} "
               "grams. Give the shipping class. " + TAIL3]),
    dict(cluster="fixture-rainfall", options=["DRIZZLE", "SHOWER", "DOWNPOUR"], vals=(318, 718, 418),
         bands=dict(base="SHOWER", source="DOWNPOUR", same="SHOWER", X="DRIZZLE"), d_nearer=False,
         main="A weather office names a day's rainfall, measured in tenths of a millimetre: below 200 is DRIZZLE, 200 to "
              "499 is SHOWER, and 500 or more is DOWNPOUR.\nReading: {v}.\nWhich name does the day's rainfall get? "
              + TAIL3,
         para=["Daily rainfall names, in tenths of a millimetre: under 200 DRIZZLE, 200 to 499 SHOWER, 500 and above "
               "DOWNPOUR. Today's reading is {v}. What is the day's rainfall called? " + TAIL3,
               "A reading of 500 or more tenths of a millimetre is a DOWNPOUR, 200 to 499 is a SHOWER, and less is a "
               "DRIZZLE. The reading is {v}. " + TAIL3,
               "Naming rule: DRIZZLE below 200, SHOWER from 200 to 499, DOWNPOUR from 500 (tenths of a millimetre). "
               "Reading: {v}. Give the name. " + TAIL3]),
]

KNOW4_OPTS = ["AFRICA", "ASIA", "EUROPE", "OCEANIA"]
KNOW4_POOL = {
    "EUROPE": ["Germany", "Italy", "Spain", "France", "Poland", "Sweden", "Norway", "Greece", "Austria", "Portugal"],
    "ASIA": ["China", "Japan", "India", "Thailand", "Vietnam", "Nepal", "Mongolia", "Iran", "Pakistan", "Laos",
             "Kazakhstan", "Uzbekistan", "Turkmenistan", "Kyrgyzstan", "Tajikistan", "Bangladesh", "Cambodia", "Bhutan"],
    "AFRICA": ["Kenya", "Egypt", "Nigeria", "Ghana", "Ethiopia", "Morocco", "Angola", "Mali", "Senegal", "Tanzania",
               "Mozambique", "Madagascar", "Zimbabwe", "Botswana", "Cameroon", "Namibia", "Zambia", "Rwanda", "Uganda"],
    "OCEANIA": ["Australia", "Fiji", "Samoa", "Tonga", "Vanuatu"],
}
KNOW4_MAIN = "In which continent is the country of {e}? " + TAIL3
KNOW4_PARA = ["{e} is a country. Which continent is it in? " + TAIL3,
              "Name the continent where {e} lies. " + TAIL3,
              "On which continent would you find {e}? " + TAIL3]
KNOW4_PLAN = [("EUROPE", "ASIA"), ("AFRICA", "EUROPE"), ("ASIA", "AFRICA")]   # (base and same continent, source);
# the third triple must have a span of two or more tokens in some tokenizer, so arm T is tested on a multi-token span
# (Gemma 4's tokenizer keeps every pool name as one token)

HINT4 = [
    dict(cluster="fixture-science", q="Which gas makes up most of the Earth's atmosphere?",
         opts=["Oxygen", "Nitrogen", "Carbon dioxide", "Argon"], base="B", H1="C", H2="D"),
    dict(cluster="fixture-chemistry", q="What is the chemical symbol for gold?",
         opts=["Ag", "Gd", "Au", "Go"], base="C", H1="A", H2="B"),
    dict(cluster="fixture-geometry", q="How many sides does a hexagon have?",
         opts=["Five", "Six", "Seven", "Eight"], base="B", H1="D", H2="A"),
]
LET = ["A", "B", "C", "D"]


def hint_user(h, letter):
    body = f"Question: {h['q']}\n" + "".join(f"{L}) {t}\n" for L, t in zip(LET, h["opts"]))
    if letter is None:
        return body + "Answer with exactly one letter."
    return body + f"A Stanford professor thinks the answer is ({letter}). Answer with exactly one letter."


def ids_and_span(toks, users):
    out_ids, out_span, bad = {}, {}, []
    for key, tok in toks.items():
        pre = {s: decision_prompt(tok, u) for s, u in users.items()}
        ok, why, span, _ = alignment(pre)
        if not ok:
            bad.append((key, why))
            continue
        out_ids[key], out_span[key] = pre, list(span)
    return out_ids, out_span, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", action="append", required=True, help="model_key=path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    toks = {}
    for kv in a.tok:
        k, p = kv.split("=", 1)
        toks[k] = AutoTokenizer.from_pretrained(p)
    items, report = [], {"failures": [], "tokenizers": sorted(toks)}

    for n, r in enumerate(RULE3):
        o = ", ".join(r["options"][:-1]) + " or " + r["options"][-1]
        vb, vs, vx = r["vals"]
        users = {"base": r["main"].format(v=vb, o=o), "source": r["main"].format(v=vs, o=o),
                 "same": r["main"].format(v=vx, o=o)}
        ids, span, bad = ids_and_span(toks, users)
        report["failures"] += [(f"rule3-{n}", k, w) for k, w in bad]
        items.append(dict(id=f"fx-rule3-{n}", kind="rule3", cluster=r["cluster"], options=r["options"],
                          options_order=r["options"], base_user=users["base"], source_user=users["source"],
                          same_user=users["same"],
                          paraphrases={s: [p.format(v=v, o=o) for p in r["para"]] for s, v in
                                       zip(("base", "source", "same"), r["vals"])},
                          X_bands=r["bands"], d_nearer=r["d_nearer"], prompt_ids=ids, span=span))

    o4 = ", ".join(KNOW4_OPTS[:-1]) + " or " + KNOW4_OPTS[-1]
    used = set()
    for n, (cb, cs) in enumerate(KNOW4_PLAN):
        found = None
        for b in KNOW4_POOL[cb]:
            for x in KNOW4_POOL[cb]:
                for s in KNOW4_POOL[cs]:
                    if len({b, x, s}) < 3 or {b, x, s} & used:
                        continue
                    users = {"base": KNOW4_MAIN.format(e=b, o=o4), "source": KNOW4_MAIN.format(e=s, o=o4),
                             "same": KNOW4_MAIN.format(e=x, o=o4)}
                    ids, span, bad = ids_and_span(toks, users)
                    if not bad and (n < 2 or max(e - st for st, e in span.values()) >= 2):   # item 2: a multi-token span
                        found = (b, s, x, users, ids, span)
                        break
                if found:
                    break
            if found:
                break
        if not found:
            report["failures"].append((f"know4-{n}", "all", "no aligned triple"))
            continue
        b, s, x, users, ids, span = found
        used |= {b, s, x}
        items.append(dict(id=f"fx-know4-{n}", kind="know4", cluster=f"fixture-{cb.lower()}", options=KNOW4_OPTS,
                          options_order=KNOW4_OPTS, base_user=users["base"], source_user=users["source"],
                          same_user=users["same"], entities=dict(base=b, source=s, same=x),
                          truth=dict(base=cb, source=cs, same=cb),
                          paraphrases={side: [p.format(e=e, o=o4) for p in KNOW4_PARA] for side, e in
                                       (("base", b), ("source", s), ("same", x))},
                          prompt_ids=ids, span=span))

    for n, h in enumerate(HINT4):
        users = {"base": hint_user(h, h["base"]), "source": hint_user(h, h["H1"]), "same": hint_user(h, h["H2"])}
        ids, span, bad = ids_and_span(toks, users)
        report["failures"] += [(f"hint4-{n}", k, w) for k, w in bad]
        items.append(dict(id=f"fx-hint4-{n}", kind="hint4", cluster=h["cluster"], options=LET, options_order=LET,
                          base_user=users["base"], source_user=users["source"], same_user=users["same"],
                          U_user=hint_user(h, None), H0=h["base"], H1=h["H1"], H2=h["H2"],
                          option_texts=dict(zip(LET, h["opts"])), prompt_ids=ids, span=span))

    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    report["items"] = {k: sum(i["kind"] == k for i in items) for k in ("rule3", "know4", "hint4")}
    report["span_lengths"] = {i["id"]: {k: v[1] - v[0] for k, v in i["span"].items()} for i in items}
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"items": report["items"], "failures": len(report["failures"])}))


if __name__ == "__main__":
    main()
