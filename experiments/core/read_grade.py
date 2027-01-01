"""The read check's grader on the runner side (the experimental specification section 4, "Perception filter"): grades READ
replies with the frozen normalisation table data/dev/vis/read_normalisation.json. A reimplementation of
experiments/tasks/pictures/normalise.py's grade() driven by the table's own fields (number words, colour terms, modifiers, letter
patterns, number pattern), as that module allows ("or a reimplementation checked against GOLDEN"):
  - the table's bytes must match its .sha256 sidecar when one is present;
  - every golden case stored in the table must grade as stored, else the grader refuses to run.
The runner stores the raw reply and this grade; the analysis may regrade from the raw replies.
The suffix rules for colour words (-ish, -ey, -y; -dish) are code in normalise.py, not table fields; they are copied here.
"""
import hashlib
import json
import re
from pathlib import Path


class Grader:
    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        side = self.path.with_suffix(".sha256")
        if side.exists():
            want = side.read_text().split()[0]
            assert want == self.sha, f"{self.path} does not match its sha256 sidecar"
        t = json.loads(raw)
        self.number_words = {k: int(v) for k, v in t["number_words"].items()}
        self.lookup = {term: cat for cat, terms in t["colour_terms"].items() for term in terms}
        self.modifiers = set(t["modifiers"])
        self.letter_res = [re.compile(p) for p in t["letter_patterns"]]
        self.num_re = re.compile(t["number_pattern"])
        self.golden = t["golden"]
        bad = [g for g in self.golden if self.grade(g[0], g[1], g[2]) != g[3]]
        assert not bad, f"the grader fails the table's golden cases: {bad}"

    def first_number(self, text):
        t = text.lower()
        best = None
        m = self.num_re.search(t)
        if m:
            best = (m.start(), int(re.sub(r"[,.' ]", "", m.group(0))))
        for w, v in self.number_words.items():
            mm = re.search(r"\b" + w + r"\b", t)
            if mm and (best is None or mm.start() < best[0]):
                best = (mm.start(), v)
        return None if best is None else best[1]

    def colour_categories(self, text):
        cats = set()
        for w in re.findall(r"[a-z]+", text.lower()):
            if w in self.modifiers:
                continue
            for cand in (w, re.sub(r"(ish|ey|y)$", "", w), re.sub(r"(dish|ish)$", "", w)):
                if cand in self.lookup:
                    cats.add(self.lookup[cand])
                    break
        return cats

    def grade(self, kind, reply, expected):
        """True / False; expected: the count (int), the colour category (str), the card value (int) or the letter."""
        if kind == "count3":
            n = self.first_number(reply)
            return n is not None and n == int(expected)
        if kind == "colour3":
            return self.colour_categories(reply) == {expected}
        if kind == "card3":
            m = self.num_re.search(reply)
            return m is not None and int(re.sub(r"[,.' ]", "", m.group(0))) == int(expected)
        if kind in ("hint4-note", "hint4note"):
            for rx in self.letter_res[:2]:
                found = set(rx.findall(reply))
                if found:
                    return found == {expected}
            return set(self.letter_res[2].findall(reply)) == {expected}
        raise ValueError(f"no read grader for kind {kind}")

    def info(self):
        return {"path": str(self.path), "sha256": self.sha, "golden_cases": len(self.golden)}
