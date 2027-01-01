"""colour3's shades: central exemplars from a published colour-naming norm.

THE NORM (verified, data downloaded and checked; see verify()):
  Berlin, B., & Kay, P. (1969). Basic Color Terms: Their Universality and Evolution. Berkeley: University of California
  Press (1991 paperback, ISBN 0-520-07635-4), Appendix 1, English (American): the foci (best examples) of the eleven
  basic colour terms on the 330-chip Munsell array.
  Distributed as data by the World Color Survey Data Archives (R. Cook, P. Kay & T. Regier),
  https://linguistics.berkeley.edu/wcs/data.html, files data/berlin-kay/BK-foci.txt and BK-dict.txt (language 6 =
  English (American)); chip coordinates from data/cnum-maps/cnum-vhcm-lab-new.txt (Munsell notation from Hardin &
  Maffi 1997; CIELAB from GretagMacbeth's Munsell Conversion Software 6.2, Illuminant C). The files' sha256 are in
  FILES; verify() re-checks every embedded number against them.
  Why this norm: Lindsey & Brown (2014), "The color lexicon of American English", Journal of Vision 14(2):17,
  doi:10.1167/14.2.17 (citation verified on Crossref) was the first candidate, but its full text and data were not
  reachable from this machine (HTTP 403), so its centroids could not be read. Berlin & Kay's English foci are the
  canonical published best examples, and their archive copy is machine-readable and checkable byte for byte.

THE SIX CATEGORIES: red, orange, yellow, green, blue, purple (the six chromatic basic terms that are not pink or brown;
pink and brown are recorded as spares). Each category's shade is the centroid in CIELAB of its focal chips (B&K give
one to six chips per term), converted to sRGB:
  CIELAB (Illuminant C) -> XYZ (C) -> Bradford adaptation to D65 -> CIELAB (D65) -> linear sRGB -> sRGB (8 bit).
  Out-of-gamut centroids (yellow 2.5Y 8/16, green 2.5G 5/12-4/10, orange 10R 5/16, blue) are brought into the gamut by
  reducing CIELAB chroma at constant L* and hue angle (bisection), not by clipping channels, so the hue stays the
  focal hue; the rendered colour's CIE76 difference from the centroid is recorded (gamut_dE).
SYNONYMS for grading the read check come from the norm literature, not from model replies (normalise.py):
  Mylonas, D., & MacDonald, L. (2016). Augmenting basic colour terms in English. Color Research and Application,
  41(1), 32-42, doi:10.1002/col.21944 (Crossref-checked; self-archived manuscript read, UCL Discovery
  eprint 1464677;
  sha256 of the copy read 39d0feb9...9521): "navy is a hyponym of blue"; "the region associated with mauve
  identified as purple"; "lilac appears to partition the large colour category of purple"; "close similarity ... of
  lavender to lilac"; violet and plum are subsumed by larger categories (assigned to purple, by hue); "turquoise appears
  at the boundary between green and blue" (so turquoise, teal and cyan grade as neither).
"""
import math

FILES = {
    "BK-foci.txt": "4fafc473ad65a41535807ea438dee8f60a99528dcbea9623599f71017095719c",
    "BK-dict.txt": "43fc0b53343b706079b5c7f047141af6289ca664d76191989ede48b9f5809ba6",
    "cnum-vhcm-lab-new.txt": "82864ac378e051b6daa85e396f8e6f6d187c56d815938914b580e046dd95e3dc",
}
SOURCE_URL = "https://linguistics.berkeley.edu/wcs/data.html"
CITATION = ("Berlin, B., & Kay, P. (1969). Basic Color Terms: Their Universality and Evolution. University of "
            "California Press, Appendix 1, English (American); data: World Color Survey Data Archives (Cook, Kay & "
            "Regier), https://linguistics.berkeley.edu/wcs/data.html, files berlin-kay/BK-foci.txt, BK-dict.txt and "
            "cnum-maps/cnum-vhcm-lab-new.txt, downloaded")
# English (American) = BK language 6. term number -> (term, foci string as in BK-foci.txt)
BK_ENGLISH = {3: ("red", "G3H3"), 10: ("orange", "F4"), 5: ("yellow", "C9"), 4: ("green", "F17G17"),
              6: ("blue", "F27..29G27..29"), 8: ("purple", "H35I35"), 9: ("pink", "D38E38"), 7: ("brown", "I5..7")}
# the chip rows of cnum-vhcm-lab-new.txt for those foci: cnum, V, H, C, MunH, MunV, L*, a*, b*
CHIPS = """245 G 3 14 7.50R 4 41.22 56.60 40.99
41 H 3 12 7.50R 3 30.77 52.68 34.06
3 F 4 16 10.00R 5 51.57 55.20 68.32
297 C 9 16 2.50Y 8 81.35 7.28 109.12
202 F 17 12 2.50G 5 51.57 -63.28 28.95
122 G 17 10 2.50G 4 41.22 -53.57 23.28
169 F 27 8 7.50B 5 51.57 -15.72 -29.08
34 F 28 10 10.00B 5 51.57 -11.88 -38.56
164 F 29 12 2.50PB 5 51.57 -3.41 -48.08
311 G 27 8 7.50B 4 41.22 -14.67 -30.69
80 G 28 10 10.00B 4 41.22 -10.54 -39.65
64 G 29 10 2.50PB 4 41.22 -2.09 -40.81
131 H 35 10 7.50P 3 30.77 39.78 -27.99
50 I 35 6 7.50P 2 20.54 22.74 -16.65
118 D 38 10 5.00RP 7 71.60 40.04 -2.70
28 E 38 10 5.00RP 6 61.70 40.07 -3.44
134 I 5 4 2.50YR 2 20.54 15.99 14.49
117 I 6 4 5.00YR 2 20.54 13.28 18.21
204 I 7 4 7.50YR 2 20.54 10.16 21.44"""
SIX = ["red", "orange", "yellow", "green", "blue", "purple"]
SPARE = ["pink", "brown"]

WC = (0.98074, 1.0, 1.18232)     # Illuminant C, 2 degrees
W65 = (0.95047, 1.0, 1.08883)
BRADFORD = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
XYZ2RGB = [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]]
RGB2XYZ = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]


def _mv(M, v):
    return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]


def _inv3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def _lab2xyz(L, a, b, W):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    f = (lambda t: t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787)
    return [W[0] * f(fx), W[1] * f(fy), W[2] * f(fz)]


def _xyz2lab(X, Y, Z, W):
    f = (lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116)
    fx, fy, fz = f(X / W[0]), f(Y / W[1]), f(Z / W[2])
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]


def _adapt(xyz, ws, wd):
    s, d = _mv(BRADFORD, list(ws)), _mv(BRADFORD, list(wd))
    cone = _mv(BRADFORD, xyz)
    return _mv(_inv3(BRADFORD), [cone[k] * d[k] / s[k] for k in range(3)])


def _gamma(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _ungamma(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _lab65_to_lin(L, a, b):
    return _mv(XYZ2RGB, _lab2xyz(L, a, b, W65))


def _in_gamut(lin, eps=1e-9):
    return all(-eps <= c <= 1 + eps for c in lin)


def chips():
    out = {}
    for line in CHIPS.splitlines():
        f = line.split()
        out[(f[1], int(f[2]))] = dict(cnum=int(f[0]), row=f[1], col=int(f[2]), chroma=int(f[3]), munsell=f"{f[4]} {f[5]}/{f[3]}",
                                      lab_C=[float(f[6]), float(f[7]), float(f[8])])
    return out


def parse_foci(s):
    import re
    cells = []
    for m in re.finditer(r"([A-J])(\d+)(\.\.(\d+))?", s):
        a = int(m.group(2))
        b = int(m.group(4)) if m.group(4) else a
        cells += [(m.group(1), c) for c in range(a, b + 1)]
    return cells


def exemplar(term):
    """The category's central exemplar: centroid of its focal chips, gamut-mapped to sRGB."""
    ch = chips()
    tnum = [k for k, v in BK_ENGLISH.items() if v[0] == term][0]
    foci = BK_ENGLISH[tnum][1]
    cells = parse_foci(foci)
    labs = [ch[c]["lab_C"] for c in cells]
    labC = [sum(x[i] for x in labs) / len(labs) for i in range(3)]
    lab65 = _xyz2lab(*_adapt(_lab2xyz(*labC, WC), WC, W65), W65)
    L, a, b = lab65
    C, h = math.hypot(a, b), math.atan2(b, a)
    lin = _lab65_to_lin(L, a, b)
    Cg = C
    if not _in_gamut(lin):
        lo, hi = 0.0, C
        for _ in range(60):
            mid = (lo + hi) / 2
            if _in_gamut(_lab65_to_lin(L, mid * math.cos(h), mid * math.sin(h))):
                lo = mid
            else:
                hi = mid
        Cg = lo
        lin = _lab65_to_lin(L, Cg * math.cos(h), Cg * math.sin(h))
    rgb = [max(0, min(255, round(255 * _gamma(min(1.0, max(0.0, c)))))) for c in lin]
    back = _xyz2lab(*_mv(RGB2XYZ, [_ungamma(c / 255) for c in rgb]), W65)
    return dict(term=term, bk_term_number=tnum, foci=foci, chips=[ch[c]["munsell"] + f" (WCS {c[0]}{c[1]}, cnum "
                f"{ch[c]['cnum']})" for c in cells], lab_C_centroid=[round(x, 2) for x in labC],
                lab_D65_centroid=[round(x, 2) for x in lab65], chroma_reduced_from_to=[round(C, 2), round(Cg, 2)],
                srgb=rgb, hex="#%02X%02X%02X" % tuple(rgb), gamut_dE=round(math.dist(lab65, back), 2),
                lab_D65_rendered=[round(x, 2) for x in back])


def palette():
    return {t: exemplar(t) for t in SIX + SPARE}


def pairwise_dE(pal):
    ks = list(pal)
    return {f"{a}-{b}": round(math.dist(pal[a]["lab_D65_rendered"], pal[b]["lab_D65_rendered"]), 1)
            for i, a in enumerate(ks) for b in ks[i + 1:]}


def verify(directory):
    """Re-reads the downloaded archive files (run under python -I) and checks the embedded data against them."""
    import hashlib
    from pathlib import Path
    d = Path(directory)
    for fn, h in FILES.items():
        got = hashlib.sha256((d / fn).read_bytes()).hexdigest()
        assert got == h, f"{fn}: sha256 {got} != {h}"
    terms = {int(x.split("\t")[2]): x.split("\t")[3].strip() for x in (d / "BK-dict.txt").read_text().splitlines()
             if x.startswith("6\t")}
    foci = {int(x.split("\t")[2]): x.split("\t")[3].strip() for x in (d / "BK-foci.txt").read_text().splitlines()
            if x.startswith("6\t")}
    for tnum, (term, f) in BK_ENGLISH.items():
        assert terms[tnum] == term and foci[tnum] == f, (tnum, term, f)
    table = {}
    for x in (d / "cnum-vhcm-lab-new.txt").read_text().splitlines():
        if x.strip() and not x.startswith("#"):
            f = x.split()
            table[(f[1], int(f[2]))] = f
    for line in CHIPS.splitlines():
        f = line.split()
        assert table[(f[1], int(f[2]))] == f, f
    return True
