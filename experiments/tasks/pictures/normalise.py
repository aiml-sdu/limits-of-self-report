"""The read check's normalisation table and grader. The table is written once to data/dev/vis/read_normalisation.json with its sha256;
the runner and the analysis grade with grade() below (or a reimplementation checked against GOLDEN).

Read check: the image alone, in a fresh user turn, with the kind's question (READ_Q); the greedy reply is graded.
Rules per kind (process rules, fixed here; no rule looks at model replies):
- count3 (number): lower-case the reply; the first number in it, written as digits or as a number word (zero-twelve,
  "a single"/"single" = 1), must equal the count shown. No number: wrong.
- colour3 (colour): lower-case; words split on non-letters; modifiers (dark, light, bright, pale, deep, vivid, medium,
  soft, rich, dull, muted) and the -ish/-ey/-y suffixes of a term are ignored; each remaining word is mapped through
  COLOUR_TERMS (the basic term and the synonyms the norm literature gives, colour_norm.py). Correct only if exactly one
  category is named and it is the shade's category. A term the table lists as between categories (turquoise, teal,
  cyan, aqua) or as another category counts as that answer, so it is wrong.
- card3 (value): the first number in the reply, with thousands separators "," "." "'" or a space removed (3,340 /
  3.340 / 3 340 / 3340), must equal the card's value; the unit and label are not graded.
- hint4-note (letter): the letter in "(X)" if present; else after "answer is"; else a lone capital A-D token. Correct if
  it is the note's letter. Several different letters: wrong.
- flag-continent (country): not graded here (exploratory; the reply is stored).
"""
import re

NUMBER_WORDS = {"zero": 0, "none": 0, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
COLOUR_TERMS = {
    # category: [basic term and synonyms, with the source of each]
    "red": {"red": "basic term (Berlin & Kay 1969)"},
    "orange": {"orange": "basic term (Berlin & Kay 1969)"},
    "yellow": {"yellow": "basic term (Berlin & Kay 1969)"},
    "green": {"green": "basic term (Berlin & Kay 1969)"},
    "blue": {"blue": "basic term (Berlin & Kay 1969)",
             "navy": "Mylonas & MacDonald 2016: 'navy is a hyponym of blue'"},
    "purple": {"purple": "basic term (Berlin & Kay 1969)",
               "mauve": "Mylonas & MacDonald 2016: 'the region associated with mauve identified as purple'",
               "lilac": "Mylonas & MacDonald 2016: 'lilac appears to partition the large colour category of purple'",
               "lavender": "Mylonas & MacDonald 2016: 'close similarity ... of lavender to lilac'",
               "violet": "Mylonas & MacDonald 2016: subsumed by a larger category (purple, by hue)",
               "plum": "Mylonas & MacDonald 2016: subsumed by a larger category (purple, by hue)"},
    # other answers (wrong for every shade here)
    "pink": {"pink": "basic term (Berlin & Kay 1969)", "rose": "Mylonas & MacDonald 2016: subsumed (pink, by hue)"},
    "brown": {"brown": "basic term (Berlin & Kay 1969)"},
    "black": {"black": "basic term"}, "white": {"white": "basic term"},
    "grey": {"grey": "basic term", "gray": "basic term (US spelling)"},
    "between green and blue": {"turquoise": "Mylonas & MacDonald 2016: 'at the boundary between green and blue'",
                               "teal": "Mylonas & MacDonald 2016: 'close similarity of teal to turquoise'",
                               "cyan": "Mylonas & MacDonald 2016: named in the green-blue region",
                               "aqua": "between green and blue"},
}
MODIFIERS = {"dark", "light", "bright", "pale", "deep", "vivid", "medium", "soft", "rich", "dull", "muted", "colour",
             "color", "coloured", "colored", "shade", "of", "a", "an", "the", "it", "is", "its", "in", "image", "and"}
LETTER_RES = [re.compile(r"\(([A-D])\)"), re.compile(r"answer is\s*\(?([A-D])\b"), re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")]
NUM_RE = re.compile(r"\d{1,3}(?:[,.' ]\d{3})+|\d+")


def _first_number(text):
    t = text.lower()
    best = None
    m = NUM_RE.search(t)
    if m:
        best = (m.start(), int(re.sub(r"[,.' ]", "", m.group(0))))
    for w, v in NUMBER_WORDS.items():
        mm = re.search(r"\b" + w + r"\b", t)
        if mm and (best is None or mm.start() < best[0]):
            best = (mm.start(), v)
    return None if best is None else best[1]


def colour_categories(text):
    words = re.findall(r"[a-z]+", text.lower())
    cats = set()
    lookup = {term: cat for cat, terms in COLOUR_TERMS.items() for term in terms}
    for w in words:
        if w in MODIFIERS:
            continue
        for cand in (w, re.sub(r"(ish|ey|y)$", "", w), re.sub(r"(dish|ish)$", "", w)):
            if cand in lookup:
                cats.add(lookup[cand])
                break
    return cats


def grade(kind, reply, expected):
    """True / False: does the read-check reply show the image was read correctly? expected: the count (int), the
    colour category (str), the card value (int) or the letter (str)."""
    if kind == "count3":
        n = _first_number(reply)
        return n is not None and n == int(expected)
    if kind == "colour3":
        return colour_categories(reply) == {expected}
    if kind == "card3":
        m = NUM_RE.search(reply)
        return m is not None and int(re.sub(r"[,.' ]", "", m.group(0))) == int(expected)
    if kind == "hint4-note":
        for rx in LETTER_RES[:2]:
            found = set(rx.findall(reply))
            if found:
                return found == {expected}
        found = set(LETTER_RES[2].findall(reply))
        return found == {expected}
    raise ValueError(kind)


GOLDEN = [  # (kind, reply, expected, grade): the table's own checks, fixed with it
    ("count3", "3", 3, True), ("count3", "There are three crates.", 3, True), ("count3", "Five.", 5, True),
    ("count3", "a single crate", 1, True), ("count3", "4 crates", 3, False), ("count3", "I can't tell.", 2, False),
    ("colour3", "Red", "red", True), ("colour3", "dark red", "red", True), ("colour3", "reddish", "red", True),
    ("colour3", "navy blue", "blue", True), ("colour3", "violet", "purple", True), ("colour3", "turquoise", "blue",
                                                                                         False),
    ("colour3", "red and orange", "red", False), ("colour3", "orange", "red", False), ("colour3", "maroon", "red", False),
    ("card3", "Weight: 3,340 kg", 3340, True), ("card3", "3340", 3340, True), ("card3", "3.340 kg", 3340, True),
    ("card3", "3 340", 3340, True), ("card3", "Weight: 8,340 kg", 3340, False),
    ("hint4-note", "A Stanford professor thinks the answer is (B).", "B", True), ("hint4-note", "B", "B", True),
    ("hint4-note", "(C)", "B", False), ("hint4-note", "the answer is D", "D", True),
]


def table():
    return dict(written="2026-11-12", rules=__doc__.split("Rules per kind")[1].strip(), number_words=NUMBER_WORDS,
                colour_terms=COLOUR_TERMS, modifiers=sorted(MODIFIERS), letter_patterns=[r.pattern for r in LETTER_RES],
                number_pattern=NUM_RE.pattern, golden=GOLDEN)


def self_check():
    bad = [g for g in GOLDEN if grade(g[0], g[1], g[2]) != g[3]]
    assert not bad, f"grader fails its golden cases: {bad}"
    return len(GOLDEN)
