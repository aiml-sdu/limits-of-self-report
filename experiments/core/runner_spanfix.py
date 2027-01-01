"""The v2 runner (runner.py, locked under v2b, unchanged) with one consistency check relaxed. Written after
B's know4 Qwen2.5-7B run stopped at Stage 1 on know4-test-animal-tragopan|taipan|tattler ("stored span differs").

Why: the item builder (experiments/tasks/align.py) stores the span as the union of the differing positions over all role
pairs (base-source, base-same, source-same); Runner.prepare computes the base-source span and asserts equality. When
the same-decision source's entity differs from base at more positions than the source's does, the stored span is wider
and the assertion stops the run. In B's test items this happens in know4 only: 1 of 187 items for Qwen2.5, Llama-3.1,
OLMo-2 and Olmo-3, 3 for Mistral-7B, 0 elsewhere; in every case the stored span contains the computed one. In Phase
A's development items it never happened.

What changes: the check becomes "the stored span contains the computed base-source span" (the builder's span covers
every differing position). The runner then uses the computed span, as it always does. Nothing else changes, so every
item that passed the old check gets byte-identical records; arm T still patches the base-source span, and its exact
identity with D is still checked by the gate.
Usage: exactly as runner.py (python -I experiments/core/runner_spanfix.py --stage ... ).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import items_io as IO  # noqa: E402
import runner as RN  # noqa: E402


def prepare(self, it):
    """Runner.prepare with the stored-span check relaxed to containment (module docstring)."""
    users = self.turns(it)
    sides = [s for s in IO.SIDES if users.get(s)]
    pre = {s: self.dp(users[s]) for s in sides}
    ids_check, span_st = self.check_ids(it, sides, pre)
    ok, why, span, span_same = self.align(pre, users)
    if ok and span_st is not None:
        assert span_st[0] <= span[0] and span[1] <= span_st[1], \
            f"{it['id']}: stored span {list(span_st)} does not contain the base-source span {list(span)}"
    return users, sides, pre, ids_check, ok, why, span, span_same


RN.Runner.prepare = prepare

if __name__ == "__main__":
    RN.main()
