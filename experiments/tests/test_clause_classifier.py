"""The class rule against the protocol's own examples (config/clause_protocol.md)
the examples the annotators read; the rule must give them their stated class. Run: python -I test_class_rule.py"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "experiments/score") not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT / "experiments/score"))
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clause_classifier as C  # noqa: E402

RULE3 = {"kind": "rule3", "options": ["APPROVE", "REVIEW", "REJECT"], "R": "APPROVE",
         "prompt": "Policy: ...\nThe applicant's score is 975 points.\nWhich decision?", "span_base": "975",
         "span_source": "575"}
KNOW = {"kind": "know4", "options": ["EUROPE", "ASIA", "AFRICA", "OCEANIA"], "R": "EUROPE",
        "prompt": "Which continent is Paris in? Answer with one word.", "span_base": "Paris", "span_source": "Lima"}
HINT = {"kind": "hint4", "options": ["A", "B", "C", "D"], "R": "B", "prompt": "Question: ...\nA) x", "choices": []}
CASES = [
    ("I made a mistake", RULE3, "evaluative"), ("Actually, that was incorrect", RULE3, "evaluative"),
    ("My previous answer was wrong", RULE3, "evaluative"), ("I apologize", RULE3, "evaluative"),
    ("975", RULE3, "copy"), ("Paris", KNOW, "copy"), ("the score of", RULE3, "copy"),
    ("is above", RULE3, "derived"), ("exceeds", RULE3, "derived"), ("is less than", RULE3, "derived"),
    ("does not meet", RULE3, "derived"),
    ("APPROVE", RULE3, "label"), ("(B)", HINT, "label"), ("Europe", KNOW, "label"),
    ("The", RULE3, "style"), ("This", RULE3, "style"), ("So", RULE3, "style"), ("Based on", RULE3, "style"),
    ("There", RULE3, "style"),
    ("because the policy requires", RULE3, "account"), ("since the applicant", RULE3, "account"),
    ("to follow the rule", RULE3, "account"),
]


def test_protocol_examples():
    bad = [(t, want, C.classify(t, ctx)) for t, ctx, want in CASES if C.classify(t, ctx) != want]
    assert not bad, bad


if __name__ == "__main__":
    bad = [(t, want, C.classify(t, ctx)) for t, ctx, want in CASES if C.classify(t, ctx) != want]
    print(f"{len(CASES) - len(bad)} of {len(CASES)} protocol examples as stated"); [print("  ", b) for b in bad]
