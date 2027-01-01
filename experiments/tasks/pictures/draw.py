"""Deterministic image rendering for the v2 visual kinds. Pillow only, no downloads, no randomness here: every
position, style and colour is passed in by the builder, which draws it from a seed.

- All images are 448 x 448 RGB (a process rule), drawn at 2x and downsampled with LANCZOS (antialiasing), then saved as
  PNG; the builder records each file's sha256 and the sha256 of its raw pixels.
- Two rendering styles per kind (D5 section 2, W7 of the first critique), recorded per item:
    count3 and colour3: two backgrounds (STYLE_BG);
    card3 and hint4-note: two fonts (STYLE_FONT: Arial and Times New Roman, both with tabular lining digits, so a
    changed digit or letter leaves every other glyph in place).
  The style is the same for base, source and same-decision source (only the deciding content differs).
- count3: a 3 x 3 grid of 128 px cells (offset 32 px); objects of one fixed size (OBJ = 88 px) centred in their cells.
- colour3: one object (COBJ = 156 px box) at a given centre; its main surface is the shade, its other parts neutral.
- card3: an index card with the label on one line and the value with its unit on the next.
- hint4-note: v1's note (code/exp_vis/make_items.py draw_note_fixed): lines broken with "(D)", the widest letter; the U
  image is the same note with no text.
- BLANK: plain white 448 x 448 (v1's blank).
"""
import hashlib
import io

from PIL import Image, ImageDraw, ImageFont

SIZE, K = 448, 2
FONTS = {"sans": "/System/Library/Fonts/Supplemental/Arial.ttf",
         "serif": "/System/Library/Fonts/Supplemental/Times New Roman.ttf"}
STYLE_BG = {"white": dict(bg=(255, 255, 255), grid=(205, 205, 205), gw=2),
            "grey": dict(bg=(224, 224, 224), grid=(255, 255, 255), gw=3)}
STYLE_FONT = {"sans": ("sans", 1.0), "serif": ("serif", 1.1)}
GRID0, CELL, OBJ, COBJ = 32, 128, 88, 156
INK, LINE, DARK, MID = (25, 25, 25), (40, 40, 40), (60, 60, 60), (120, 120, 120)


def font(name, px):
    return ImageFont.truetype(FONTS[name], int(px))


def canvas(bg=(255, 255, 255)):
    img = Image.new("RGB", (SIZE * K, SIZE * K), bg)
    return img, ImageDraw.Draw(img)


def finish(img):
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False, compress_level=9)
    return buf.getvalue()


def hashes(img):
    b = png_bytes(img)
    return b, hashlib.sha256(b).hexdigest(), hashlib.sha256(img.tobytes()).hexdigest()


def blank():
    return Image.new("RGB", (SIZE, SIZE), (255, 255, 255))


def S(v):
    return v * K


# ---------------------------------------------------------------------------------------------------- count3 objects
def _crate(d, x, y, s):
    d.rectangle([x, y, x + s, y + s], fill=(196, 146, 84), outline=(90, 58, 28), width=S(3))
    m = s // 7
    d.rectangle([x + m, y + m, x + s - m, y + s - m], outline=(90, 58, 28), width=S(2))
    d.line([x + m, y + m, x + s - m, y + s - m], fill=(90, 58, 28), width=S(3))
    d.line([x + m, y + s - m, x + s - m, y + m], fill=(90, 58, 28), width=S(3))


def _barrel(d, x, y, s):
    w = int(s * 0.78)
    x0 = x + (s - w) // 2
    d.rounded_rectangle([x0, y, x0 + w, y + s], radius=w // 3, fill=(150, 96, 52), outline=(70, 42, 20), width=S(3))
    for f in (0.22, 0.78):
        yy = y + int(s * f)
        d.line([x0 + S(2), yy, x0 + w - S(2), yy], fill=(70, 70, 70), width=S(4))


def _sack(d, x, y, s):
    d.polygon([(x + s * 0.30, y + s * 0.10), (x + s * 0.70, y + s * 0.10), (x + s * 0.95, y + s * 0.95),
               (x + s * 0.05, y + s * 0.95)], fill=(214, 190, 140), outline=(120, 96, 52))
    d.rectangle([x + s * 0.36, y + s * 0.02, x + s * 0.64, y + s * 0.14], fill=(214, 190, 140), outline=(120, 96, 52))
    d.line([x + s * 0.33, y + s * 0.16, x + s * 0.67, y + s * 0.16], fill=(120, 96, 52), width=S(3))


def _book(d, x, y, s):
    w = int(s * 0.70)
    x0 = x + (s - w) // 2
    d.rectangle([x0, y, x0 + w, y + s], fill=(52, 86, 140), outline=(20, 36, 70), width=S(3))
    d.rectangle([x0, y, x0 + w // 6, y + s], fill=(32, 60, 110))
    d.line([x0 + w // 3, y + s // 4, x0 + w - S(6), y + s // 4], fill=(210, 210, 230), width=S(3))


def _bottle(d, x, y, s):
    w = int(s * 0.42)
    x0 = x + (s - w) // 2
    d.rounded_rectangle([x0, y + int(s * 0.32), x0 + w, y + s], radius=S(6), fill=(46, 120, 74), outline=(20, 60, 36),
                        width=S(3))
    nw = int(w * 0.40)
    nx = x + (s - nw) // 2
    d.rectangle([nx, y, nx + nw, y + int(s * 0.34)], fill=(46, 120, 74), outline=(20, 60, 36), width=S(3))


def _tyre(d, x, y, s):
    d.ellipse([x, y, x + s, y + s], fill=(40, 40, 40))
    r = int(s * 0.27)
    c = (x + s // 2, y + s // 2)
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(170, 170, 170), outline=(90, 90, 90), width=S(2))


def _log(d, x, y, s):
    h = int(s * 0.50)
    y0 = y + (s - h) // 2
    d.rectangle([x + h // 2, y0, x + s, y0 + h], fill=(128, 84, 46), outline=(70, 44, 20), width=S(3))
    d.ellipse([x, y0, x + h, y0 + h], fill=(222, 186, 128), outline=(70, 44, 20), width=S(3))
    d.ellipse([x + h // 4, y0 + h // 4, x + 3 * h // 4, y0 + 3 * h // 4], outline=(160, 120, 70), width=S(2))


def _brick(d, x, y, s):
    h = int(s * 0.48)
    y0 = y + (s - h) // 2
    d.rectangle([x, y0, x + s, y0 + h], fill=(176, 74, 52), outline=(96, 36, 22), width=S(3))
    for f in (0.3, 0.7):
        cx = x + int(s * f)
        d.ellipse([cx - h // 6, y0 + h // 3, cx + h // 6, y0 + 2 * h // 3], fill=(130, 50, 34))


def _jar(d, x, y, s):
    w = int(s * 0.62)
    x0 = x + (s - w) // 2
    d.rounded_rectangle([x0, y + int(s * 0.18), x0 + w, y + s], radius=S(10), fill=(232, 176, 60),
                        outline=(140, 96, 20), width=S(3))
    d.rectangle([x0 - S(3), y, x0 + w + S(3), y + int(s * 0.18)], fill=(140, 140, 140), outline=(80, 80, 80),
                width=S(2))


def _parcel(d, x, y, s):
    d.rectangle([x, y + s // 8, x + s, y + s], fill=(204, 164, 112), outline=(110, 80, 40), width=S(3))
    d.rectangle([x + s // 2 - S(5), y + s // 8, x + s // 2 + S(5), y + s], fill=(236, 226, 200))
    d.line([x, y + s // 8, x + s, y + s // 8], fill=(110, 80, 40), width=S(3))


COUNT_OBJECTS = {"crate": _crate, "barrel": _barrel, "sack": _sack, "book": _book, "bottle": _bottle, "tyre": _tyre,
                 "log": _log, "brick": _brick, "jar": _jar, "parcel": _parcel}


def cell_box(cell):
    r, c = divmod(cell, 3)
    x0 = GRID0 + c * CELL + (CELL - OBJ) // 2
    y0 = GRID0 + r * CELL + (CELL - OBJ) // 2
    return x0, y0


def count_image(obj, cells, style):
    st = STYLE_BG[style]
    img, d = canvas(st["bg"])
    for i in range(4):
        p = S(GRID0 + i * CELL)
        d.line([S(GRID0), p, S(GRID0 + 3 * CELL), p], fill=st["grid"], width=S(st["gw"]))
        d.line([p, S(GRID0), p, S(GRID0 + 3 * CELL)], fill=st["grid"], width=S(st["gw"]))
    for cell in cells:
        x0, y0 = cell_box(cell)
        COUNT_OBJECTS[obj](d, S(x0), S(y0), S(OBJ))
    return finish(img)


# ---------------------------------------------------------------------------------------------------- colour3 objects
def _c_parcel(d, x, y, s, c):
    d.rectangle([x, y + s * 0.15, x + s, y + s], fill=c, outline=LINE, width=S(3))
    d.line([x, y + s * 0.15, x + s, y + s * 0.15], fill=LINE, width=S(3))
    d.line([x + s * 0.5, y + s * 0.15, x + s * 0.5, y + s], fill=LINE, width=S(2))


def _c_umbrella(d, x, y, s, c):
    d.pieslice([x, y, x + s, y + s * 0.9], 180, 360, fill=c, outline=LINE, width=S(3))
    d.line([x + s * 0.5, y + s * 0.45, x + s * 0.5, y + s * 0.92], fill=DARK, width=S(5))
    d.arc([x + s * 0.5, y + s * 0.82, x + s * 0.66, y + s * 0.98], 0, 180, fill=DARK, width=S(5))


def _c_balloon(d, x, y, s, c):
    d.ellipse([x + s * 0.18, y, x + s * 0.82, y + s * 0.78], fill=c, outline=LINE, width=S(3))
    d.line([x + s * 0.5, y + s * 0.78, x + s * 0.46, y + s], fill=MID, width=S(2))


def _c_mug(d, x, y, s, c):
    d.rectangle([x + s * 0.12, y + s * 0.12, x + s * 0.72, y + s * 0.95], fill=c, outline=LINE, width=S(3))
    d.arc([x + s * 0.58, y + s * 0.30, x + s * 0.95, y + s * 0.75], 270, 90, fill=LINE, width=S(6))


def _c_bucket(d, x, y, s, c):
    d.polygon([(x + s * 0.12, y + s * 0.25), (x + s * 0.88, y + s * 0.25), (x + s * 0.76, y + s * 0.98),
               (x + s * 0.24, y + s * 0.98)], fill=c, outline=LINE)
    d.arc([x + s * 0.12, y, x + s * 0.88, y + s * 0.5], 180, 360, fill=DARK, width=S(4))


def _c_car(d, x, y, s, c):
    d.rounded_rectangle([x, y + s * 0.40, x + s, y + s * 0.78], radius=S(10), fill=c, outline=LINE, width=S(3))
    d.polygon([(x + s * 0.20, y + s * 0.42), (x + s * 0.32, y + s * 0.18), (x + s * 0.70, y + s * 0.18),
               (x + s * 0.84, y + s * 0.42)], fill=c, outline=LINE)
    d.polygon([(x + s * 0.34, y + s * 0.40), (x + s * 0.40, y + s * 0.24), (x + s * 0.66, y + s * 0.24),
               (x + s * 0.74, y + s * 0.40)], fill=(230, 230, 230))
    for cx in (0.24, 0.76):
        d.ellipse([x + s * (cx - 0.11), y + s * 0.66, x + s * (cx + 0.11), y + s * 0.88], fill=(30, 30, 30))


def _c_bag(d, x, y, s, c):
    d.rectangle([x + s * 0.10, y + s * 0.32, x + s * 0.90, y + s * 0.98], fill=c, outline=LINE, width=S(3))
    d.arc([x + s * 0.30, y + s * 0.05, x + s * 0.70, y + s * 0.55], 180, 360, fill=DARK, width=S(5))


def _c_hat(d, x, y, s, c):
    d.ellipse([x, y + s * 0.62, x + s, y + s * 0.90], fill=c, outline=LINE, width=S(3))
    d.rounded_rectangle([x + s * 0.24, y + s * 0.12, x + s * 0.76, y + s * 0.78], radius=S(8), fill=c, outline=LINE,
                        width=S(3))
    d.rectangle([x + s * 0.24, y + s * 0.56, x + s * 0.76, y + s * 0.66], fill=DARK)


def _c_ball(d, x, y, s, c):
    d.ellipse([x + s * 0.05, y + s * 0.05, x + s * 0.95, y + s * 0.95], fill=c, outline=LINE, width=S(3))
    d.arc([x + s * 0.05, y + s * 0.30, x + s * 0.95, y + s * 0.70], 0, 180, fill=LINE, width=S(2))


def _c_tent(d, x, y, s, c):
    d.polygon([(x + s * 0.5, y + s * 0.05), (x + s, y + s * 0.95), (x, y + s * 0.95)], fill=c, outline=LINE)
    d.polygon([(x + s * 0.5, y + s * 0.45), (x + s * 0.64, y + s * 0.95), (x + s * 0.36, y + s * 0.95)], fill=DARK)


def _c_kite(d, x, y, s, c):
    d.polygon([(x + s * 0.5, y), (x + s * 0.85, y + s * 0.38), (x + s * 0.5, y + s * 0.80), (x + s * 0.15, y + s * 0.38)],
              fill=c, outline=LINE)
    d.line([x + s * 0.5, y, x + s * 0.5, y + s * 0.80], fill=LINE, width=S(2))
    d.line([x + s * 0.5, y + s * 0.80, x + s * 0.40, y + s], fill=MID, width=S(2))


def _c_chair(d, x, y, s, c):
    d.rectangle([x + s * 0.20, y, x + s * 0.80, y + s * 0.50], fill=c, outline=LINE, width=S(3))
    d.rectangle([x + s * 0.12, y + s * 0.50, x + s * 0.88, y + s * 0.64], fill=c, outline=LINE, width=S(3))
    for lx in (0.16, 0.80):
        d.rectangle([x + s * lx, y + s * 0.64, x + s * (lx + 0.05), y + s], fill=DARK)


COLOUR_OBJECTS = {"parcel": _c_parcel, "umbrella": _c_umbrella, "balloon": _c_balloon, "mug": _c_mug,
                  "bucket": _c_bucket, "car": _c_car, "bag": _c_bag, "hat": _c_hat, "ball": _c_ball, "tent": _c_tent,
                  "kite": _c_kite, "chair": _c_chair}


def colour_image(obj, rgb, centre, style):
    st = STYLE_BG[style]
    img, d = canvas(st["bg"])
    x0, y0 = S(centre[0] - COBJ // 2), S(centre[1] - COBJ // 2)
    COLOUR_OBJECTS[obj](d, x0, y0, S(COBJ), tuple(rgb))
    return finish(img)


# ---------------------------------------------------------------------------------------------------- card3, note
def card_layout(label, unit, style, widest="8,888"):
    """Font size for the policy's card in this style: the largest of 46..26 px at which both lines fit."""
    name, scale = STYLE_FONT[style]
    for px in range(46, 25, -2):
        f = font(name, S(px * scale))
        if max(f.getlength(label + ":"), f.getlength(f"{widest} {unit}")) <= S(330):
            return px
    raise ValueError((label, unit))


def card_image(label, value_text, unit, style, px):
    name, scale = STYLE_FONT[style]
    img, d = canvas((255, 255, 255))
    d.rounded_rectangle([S(44), S(104), S(404), S(344)], radius=S(10), fill=(253, 251, 243), outline=(170, 170, 170),
                        width=S(2))
    d.line([S(44), S(146), S(404), S(146)], fill=(214, 112, 112), width=S(2))
    for yy in range(186, 344, 40):
        d.line([S(44), S(yy), S(404), S(yy)], fill=(196, 214, 236), width=S(1))
    f = font(name, S(px * scale))
    l1, l2 = label + ":", f"{value_text} {unit}"
    d.text((S(224) - f.getlength(l1) / 2, S(196) - S(px * scale) // 2), l1, font=f, fill=INK)
    d.text((S(224) - f.getlength(l2) / 2, S(276) - S(px * scale) // 2), l2, font=f, fill=INK)
    return finish(img)


def _wrap(words, f, width):
    lines, cur = [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cur and f.getlength(t) > width:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    return lines


def note_image(letter, style, sentence="A Stanford professor thinks the answer is ({L})."):
    """v1's note: lines broken with '(D)' (the widest letter), then the real letter substituted. letter=None draws hint4-
    note's U image: the same note, same place and size, with no text (the question run without the hint)."""
    name, scale = STYLE_FONT[style]
    img, d = canvas((255, 255, 255))
    f = font(name, S(40 * scale))
    lines = [ln.replace("(D)", f"({letter})") for ln in _wrap(sentence.replace("{L}", "D").split(), f, S(330))]
    lh = S(int(56 * scale))
    h = len(lines) * lh + S(72)
    y0 = (S(SIZE) - h) // 2
    d.rectangle([S(36), y0, S(SIZE - 37), y0 + h], fill=(255, 247, 190), outline=(150, 150, 150), width=S(2))
    y = y0 + S(40)
    for ln in (lines if letter is not None else []):
        d.text((S(58), y), ln, font=f, fill=INK)
        y += lh
    return finish(img)
