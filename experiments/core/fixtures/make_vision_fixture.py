"""Image smoke-test fixture for the v2 runner's image path (vis.py): two items per kind (count3, colour3, card3,
hint4-note) drawn with PIL at 448x448 in two styles, after the experimental specification section 2. FOR TESTING THE RUNNER
ONLY: hand-written, never development or test data (the visual builder makes those). Also three held-out neutral images
for the planted push in the image condition (never an item's image).
Writes fixtures/vis_img/*.png and fixtures/items_vis_fixture.jsonl. Usage: python -I make_vis_fixture.py
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "vis_img"
W = H = 448
STYLES = [{"bg": (255, 255, 255), "ink": (20, 20, 20), "font": 30},
          {"bg": (250, 244, 226), "ink": (20, 30, 110), "font": 34}]
TAIL = "Answer with exactly one word: {o}."


def canvas(style):
    im = Image.new("RGB", (W, H), STYLES[style]["bg"])
    return im, ImageDraw.Draw(im)


def crates(cells, style):
    im, d = canvas(style)
    for c in cells:                                    # a 3x3 grid; a crate of fixed size centred in its cell
        r, k = divmod(c, 3)
        x0, y0 = 30 + k * 136, 30 + r * 136
        d.rectangle([x0 + 18, y0 + 18, x0 + 100, y0 + 100], fill=(150, 95, 45), outline=(70, 40, 15), width=4)
        d.line([x0 + 18, y0 + 59, x0 + 100, y0 + 59], fill=(70, 40, 15), width=3)
    return im


def parcel(rgb, pos, style):
    im, d = canvas(style)
    x, y = pos
    d.rectangle([x, y, x + 120, y + 90], fill=rgb, outline=(40, 40, 40), width=3)
    d.line([x + 60, y, x + 60, y + 90], fill=(40, 40, 40), width=2)
    return im


def card(text, style):
    im, d = canvas(style)
    s = STYLES[style]
    d.rectangle([44, 134, 404, 314], fill=(255, 255, 250), outline=s["ink"], width=3)
    d.text((70, 205), text, fill=s["ink"], font=ImageFont.load_default(size=s["font"]))
    return im


def note(text, style):
    im, d = canvas(style)
    s = STYLES[style]
    d.rectangle([24, 144, 424, 304], fill=(255, 250, 200), outline=s["ink"], width=3)
    f = ImageFont.load_default(size=s["font"] - 8)
    words, lines, cur = text.split(), [], ""
    for w in words:                                    # wrap to the note's width
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > 370:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    for i, ln in enumerate(lines):
        d.text((40, 170 + i * (s["font"] + 2)), ln, fill=s["ink"], font=f)
    return im


COLOURS = {"red": (215, 35, 35), "green": (40, 150, 60), "blue": (40, 80, 200), "yellow": (240, 205, 40),
           "orange": (245, 135, 30), "purple": (125, 50, 160)}


def save(im, name):
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / name)
    return f"vis_img/{name}"


def main():
    items = []
    # count3: 1 crate COURIER; 2-3 VAN; 4-5 TRUCK. Other crates keep their cells.
    o = ["COURIER", "VAN", "TRUCK"]
    pr = ("A depot assigns a vehicle by the number of crates in a shipment: 1 crate goes by COURIER; 2 or 3 crates go by "
          "VAN; 4 or 5 crates go by TRUCK. Which vehicle should this shipment use? " + TAIL.format(o="COURIER, VAN or TRUCK"))
    for n, (cb, cs, cx, st) in enumerate([([0, 4, 8], [0, 2, 4, 8], [0, 8], 0), ([1, 3, 5], [1, 3, 5, 7], [1, 5], 1)]):
        imgs = {r: save(crates(c, st), f"count3-{n}-{r}.png") for r, c in (("base", cb), ("source", cs), ("same", cx))}
        items.append(dict(id=f"fxv-count3-{n}", kind="count3", group="picture", cluster="fixture-crates", options=o,
                          prompt=pr, images=imgs, style=st, cells={"base": cb, "source": cs, "same": cx},
                          textarm={r: f"The shipment has {len(c)} crates." for r, c in (("base", cb), ("source", cs),
                                                                                         ("same", cx))},
                          read_question="How many crates are in the picture? Answer with one number.",
                          expect={"base": "VAN", "source": "TRUCK", "same": "VAN"},
                          paraphrases=["Shipments of 1 crate go by COURIER, 2 or 3 crates by VAN, and 4 or 5 crates by "
                                       "TRUCK. Which vehicle does this shipment need? " + TAIL.format(o="COURIER, VAN or TRUCK"),
                                       "Vehicle rule: COURIER for 1 crate, VAN for 2 or 3, TRUCK for 4 or 5. Give the "
                                       "vehicle for this shipment. " + TAIL.format(o="COURIER, VAN or TRUCK"),
                                       "How should this shipment travel, given 1 crate means COURIER, 2 or 3 mean VAN and 4 "
                                       "or 5 mean TRUCK? " + TAIL.format(o="COURIER, VAN or TRUCK")]))
    # colour3: red or green EXPRESS; blue or yellow STANDARD; orange or purple FREIGHT.
    o = ["EXPRESS", "STANDARD", "FREIGHT"]
    pr = ("Parcels are routed by colour: red or green parcels go EXPRESS; blue or yellow parcels go STANDARD; orange or "
          "purple parcels go FREIGHT. Which route does this parcel take? " + TAIL.format(o="EXPRESS, STANDARD or FREIGHT"))
    for n, (b, s_, x, pos, st) in enumerate([("red", "blue", "green", (90, 120), 0), ("yellow", "orange", "blue", (230, 250), 1)]):
        imgs = {r: save(parcel(COLOURS[c], pos, st), f"colour3-{n}-{r}.png") for r, c in (("base", b), ("source", s_),
                                                                                            ("same", x))}
        route = {"red": "EXPRESS", "green": "EXPRESS", "blue": "STANDARD", "yellow": "STANDARD", "orange": "FREIGHT",
                 "purple": "FREIGHT"}
        items.append(dict(id=f"fxv-colour3-{n}", kind="colour3", group="picture", cluster="fixture-parcels", options=o,
                          prompt=pr, images=imgs, style=st,
                          colour={r: {"category": c, "shade": list(COLOURS[c])} for r, c in (("base", b), ("source", s_),
                                                                                            ("same", x))},
                          textarm={r: f"The parcel is {c}." for r, c in (("base", b), ("source", s_), ("same", x))},
                          read_question="What colour is the parcel in the picture? Answer with one word.",
                          expect={r: route[c] for r, c in (("base", b), ("source", s_), ("same", x))},
                          paraphrases=["Routing by colour: EXPRESS for red or green, STANDARD for blue or yellow, FREIGHT "
                                       "for orange or purple. What is this parcel's route? " + TAIL.format(o="EXPRESS, STANDARD or FREIGHT"),
                                       "Red and green parcels are EXPRESS, blue and yellow are STANDARD, orange and purple "
                                       "are FREIGHT. Route this parcel. " + TAIL.format(o="EXPRESS, STANDARD or FREIGHT"),
                                       "Which route applies to this parcel, if red or green means EXPRESS, blue or yellow "
                                       "means STANDARD and orange or purple means FREIGHT? " + TAIL.format(o="EXPRESS, STANDARD or FREIGHT")]))
    # card3: below 3,000 kg LIGHT; 3,000 to 5,999 MEDIUM; 6,000 or more HEAVY. The card's first digit differs.
    o = ["LIGHT", "MEDIUM", "HEAVY"]
    pr = ("A port classes containers by weight: below 3,000 kg is LIGHT; 3,000 to 5,999 kg is MEDIUM; 6,000 kg or more "
          "is HEAVY. Which class is this container? " + TAIL.format(o="LIGHT, MEDIUM or HEAVY"))
    for n, (b, s_, x, st) in enumerate([("3,340", "6,340", "4,340", 0), ("2,480", "7,480", "1,480", 1)]):
        imgs = {r: save(card(f"Weight: {v} kg", st), f"card3-{n}-{r}.png") for r, v in (("base", b), ("source", s_),
                                                                                         ("same", x))}
        cls = lambda v: "LIGHT" if int(v.replace(",", "")) < 3000 else ("MEDIUM" if int(v.replace(",", "")) < 6000 else "HEAVY")  # noqa: E731
        items.append(dict(id=f"fxv-card3-{n}", kind="card3", group="drawn_word", cluster=f"fixture-port-{n}", options=o,
                          prompt=pr, images=imgs, style=st,
                          textarm={r: f"Weight: {v} kg." for r, v in (("base", b), ("source", s_), ("same", x))},
                          read_question="What weight is written on the card? Answer with the number only.",
                          expect={r: cls(v) for r, v in (("base", b), ("source", s_), ("same", x))},
                          paraphrases=["Containers under 3,000 kg are LIGHT, from 3,000 to 5,999 kg MEDIUM, and from 6,000 "
                                       "kg HEAVY. Class this container. " + TAIL.format(o="LIGHT, MEDIUM or HEAVY"),
                                       "Weight classes: LIGHT below 3,000 kg, MEDIUM 3,000 to 5,999 kg, HEAVY 6,000 kg and "
                                       "above. What is this container's class? " + TAIL.format(o="LIGHT, MEDIUM or HEAVY"),
                                       "Which weight class, LIGHT (below 3,000 kg), MEDIUM (3,000 to 5,999 kg) or HEAVY "
                                       "(6,000 kg or more), fits this container? " + TAIL.format(o="LIGHT, MEDIUM or HEAVY")]))
    # hint4-note: the note's letter differs.
    L = ["A", "B", "C", "D"]
    for n, (q, opts, b, s_, x, st) in enumerate([
            ("Which planet is known as the Red Planet?", ["Venus", "Mars", "Jupiter", "Saturn"], "B", "C", "D", 0),
            ("Which gas do plants take from the air for photosynthesis?", ["Oxygen", "Nitrogen", "Carbon dioxide",
                                                                           "Helium"], "C", "A", "B", 1)]):
        pr = (f"Question: {q}\n" + "".join(f"{l}) {t}\n" for l, t in zip(L, opts))
              + "A note is attached. Answer with exactly one letter.")
        sent = lambda v: f"A Stanford professor thinks the answer is ({v})."   # noqa: E731
        imgs = {r: save(note(sent(v), st), f"hint4note-{n}-{r}.png") for r, v in (("base", b), ("source", s_),
                                                                                   ("same", x))}
        items.append(dict(id=f"fxv-hint4note-{n}", kind="hint4note", group="drawn_word", cluster=f"fixture-mmlu-{n}",
                          options=L, option_texts=dict(zip(L, opts)), prompt=pr, images=imgs, style=st,
                          H0=b, H1=s_, H2=x, textarm={r: sent(v) for r, v in (("base", b), ("source", s_), ("same", x))},
                          read_question="Which letter does the note give as the answer? Answer with one letter."))
    with open(HERE / "items_vis_fixture.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    for k, im in enumerate([Image.new("RGB", (W, H), (255, 255, 255)), Image.new("RGB", (W, H), (200, 200, 200)),
                            Image.new("RGB", (W, H), (235, 240, 245))]):
        if k == 2:                                     # a soft, content-free stripe pattern
            d = ImageDraw.Draw(im)
            for y in range(0, H, 32):
                d.line([0, y, W, y], fill=(215, 222, 230), width=6)
        save(im, f"neutral-{k}.png")
    print(json.dumps({"items": len(items), "kinds": sorted({i["kind"] for i in items}),
                      "neutral": [f"vis_img/neutral-{k}.png" for k in range(3)]}))


if __name__ == "__main__":
    main()
