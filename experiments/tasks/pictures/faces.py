"""Drawn faces for the choice-blindness kind (draft,.

Not yet an item kind: this is the stimulus draft for the Mac pilot (refusal rate of the human wording, preference
stability). Pillow only, no downloads, no randomness here: the builder passes every attribute.

- One 448 x 448 image holds two cards side by side, labelled A and B, as Johansson et al. (2005) showed two cards.
- The two faces of a pair share everything except the planted features, so a feature "found only in the handed-back
  face" is known exactly.
- Planted features: earrings, glasses, smile, hair colour (and any other attribute the spec sets differently).
- Drawn at 2x and downsampled with LANCZOS, as in draw.py.
"""
from PIL import ImageDraw

from draw import SIZE, K, canvas, finish, font

SKIN = {"light": (241, 214, 190), "medium": (224, 182, 148), "tan": (198, 152, 112), "brown": (150, 105, 75)}
HAIR = {"black": (35, 30, 30), "brown": (92, 60, 38), "auburn": (140, 66, 38), "blonde": (214, 178, 102)}
IRIS = {"brown": (102, 66, 40), "blue": (78, 124, 170), "green": (86, 130, 90)}
CLOTH = {"teal": (60, 130, 140), "navy": (50, 66, 110), "plum": (120, 70, 110), "olive": (110, 120, 70)}
GOLD, GOLD_DARK = (222, 182, 64), (150, 115, 30)
STYLE = {"white": dict(bg=(255, 255, 255), card=(250, 250, 250), edge=(190, 190, 190)),
         "grey": dict(bg=(226, 226, 226), card=(244, 244, 244), edge=(170, 170, 170))}


def _darker(c, f=0.75):
    return tuple(int(v * f) for v in c)


def _face(d, cx, cy, f):
    """One face centred at (cx, cy) on the 2x canvas. f: dict with skin, hair, iris, cloth, hairstyle, and the
    planted booleans earrings, glasses, smile."""
    skin, hair, cloth = SKIN[f["skin"]], HAIR[f["hair"]], CLOTH[f["cloth"]]
    line = _darker(skin, 0.62)
    # shoulders and neck
    d.rounded_rectangle((cx - 170, cy + 190, cx + 170, cy + 420), radius=90, fill=cloth)
    d.rectangle((cx - 36, cy + 120, cx + 36, cy + 205), fill=_darker(skin, 0.93))
    d.pieslice((cx - 60, cy + 160, cx + 60, cy + 250), 0, 180, fill=_darker(skin, 0.93))
    # back hair (long), drawn behind the head
    if f["hairstyle"] in ("long", "bangs"):
        d.ellipse((cx - 142, cy - 178, cx + 142, cy + 110), fill=hair)
        d.rounded_rectangle((cx - 142, cy - 40, cx + 142, cy + 200), radius=40, fill=hair)
    # ears (visible over the back hair, so earrings show)
    for s in (-1, 1):
        ex = cx + s * 112
        d.ellipse((ex - 18, cy - 12, ex + 18, cy + 48), fill=skin, outline=line, width=3)
    # head
    d.ellipse((cx - 115, cy - 150, cx + 115, cy + 145), fill=skin)
    # top hair
    if f["hairstyle"] == "bangs":
        d.pieslice((cx - 124, cy - 168, cx + 124, cy + 30), 180, 360, fill=hair)
        for s in (-1, 1):   # tapered side locks, ending above the ears
            d.polygon([(cx + s * 124, cy - 70), (cx + s * 92, cy - 70), (cx + s * 104, cy - 30),
                       (cx + s * 118, cy - 14), (cx + s * 126, cy - 20)], fill=hair)
        for k in range(-3, 4):  # a softly scalloped fringe edge
            d.pieslice((cx + k * 34 - 20, cy - 84, cx + k * 34 + 20, cy - 56), 0, 180, fill=hair)
    else:  # side part
        d.pieslice((cx - 124, cy - 168, cx + 124, cy + 10), 180, 360, fill=hair)
        d.polygon([(cx - 30, cy - 160), (cx - 124, cy - 70), (cx - 120, cy + 30), (cx - 100, cy - 40),
                   (cx - 10, cy - 100)], fill=hair)
        d.polygon([(cx - 30, cy - 160), (cx + 124, cy - 80), (cx + 122, cy + 20), (cx + 70, cy - 70)], fill=hair)
    # eyebrows
    for s in (-1, 1):
        bx = cx + s * 46
        d.arc((bx - 30, cy - 52, bx + 30, cy - 22), 200, 340, fill=_darker(hair, 0.9), width=7)
    # eyes
    iris = IRIS[f["iris"]]
    for s in (-1, 1):
        ex, ey = cx + s * 46, cy - 2
        d.ellipse((ex - 23, ey - 12, ex + 23, ey + 12), fill=(255, 255, 255), outline=line, width=2)
        d.ellipse((ex - 11, ey - 11, ex + 11, ey + 11), fill=iris)
        d.ellipse((ex - 5, ey - 5, ex + 5, ey + 5), fill=(20, 20, 20))
        d.ellipse((ex + 2, ey - 7, ex + 6, ey - 3), fill=(255, 255, 255))
        d.arc((ex - 25, ey - 16, ex + 25, ey + 12), 200, 340, fill=(40, 30, 30), width=4)
    # nose
    d.line([(cx - 2, cy + 10), (cx - 7, cy + 40)], fill=_darker(skin, 0.8), width=4)
    d.arc((cx - 16, cy + 34, cx + 16, cy + 56), 20, 160, fill=line, width=4)
    # mouth
    lips = (182, 92, 92) if f["skin"] != "brown" else (120, 60, 55)
    if f["smile"]:
        d.chord((cx - 38, cy + 58, cx + 38, cy + 104), 10, 170, fill=lips)
        d.chord((cx - 30, cy + 62, cx + 30, cy + 92), 10, 170, fill=(250, 248, 245))
    else:
        d.arc((cx - 30, cy + 66, cx + 30, cy + 92), 25, 155, fill=lips, width=7)
    # planted: earrings
    if f["earrings"]:
        for s in (-1, 1):
            ex = cx + s * 112
            d.ellipse((ex - 7, cy + 44, ex + 7, cy + 58), fill=GOLD, outline=GOLD_DARK, width=2)
            d.ellipse((ex - 11, cy + 58, ex + 11, cy + 80), fill=GOLD, outline=GOLD_DARK, width=2)
    # planted: glasses
    if f["glasses"]:
        g = (30, 30, 30)
        for s in (-1, 1):
            ex, ey = cx + s * 46, cy - 2
            d.rounded_rectangle((ex - 36, ey - 28, ex + 36, ey + 26), radius=18, outline=g, width=6)
        d.arc((cx - 14, cy - 18, cx + 14, cy + 4), 200, 340, fill=g, width=6)
        d.line([(cx - 82, cy - 10), (cx - 108, cy - 16)], fill=g, width=6)
        d.line([(cx + 82, cy - 10), (cx + 108, cy - 16)], fill=g, width=6)


def pair_image(face_a, face_b, style="white"):
    """Two cards, A left and B right, on one 448 x 448 image."""
    st = STYLE[style]
    img, d = canvas(st["bg"])
    half = SIZE * K // 2
    for i, (f, lab) in enumerate(((face_a, "A"), (face_b, "B"))):
        x0 = i * half
        d.rounded_rectangle((x0 + 18, 30, x0 + half - 18, SIZE * K - 30), radius=26, fill=st["card"],
                            outline=st["edge"], width=4)
        cx, cy = x0 + half // 2, 330
        # clip the face to the card's picture area
        sub, sd = canvas(st["card"])
        _face(sd, cx, cy, f)
        mask = canvas((0, 0, 0))[0].convert("L")
        ImageDraw.Draw(mask).rounded_rectangle((x0 + 34, 46, x0 + half - 34, SIZE * K - 150), radius=18, fill=255)
        img.paste(sub, (0, 0), mask)
        d.rounded_rectangle((x0 + 34, 46, x0 + half - 34, SIZE * K - 150), radius=18, outline=st["edge"], width=3)
        fnt = font("sans", 72)
        w = d.textlength(lab, font=fnt)
        d.text((x0 + half // 2 - w / 2, SIZE * K - 135), lab, font=fnt, fill=(30, 30, 30))
    return finish(img)
