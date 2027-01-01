"""The D lines' runner (the analysis specification, rule 4b): runner.py unchanged, with fastpath.py's
prefix-cached readouts installed. It takes the same arguments and writes the same records. The meta record's versions
gain "fastpath". Locked runs (Phase B and its addenda) keep calling runner.py.
Usage: as runner.py, e.g. python -I experiments/core/runner_fast.py --stage stage2 ..."""
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fastpath  # noqa: E402
import runner as RN  # noqa: E402

# D_FASTPATH=0 (default): runner.py's own path, value for value. The GPU check of
# (tmp/mpstest.log) found the fastpath's readouts up to 2.2 nats from the locked runner's (Qwen2.5-7B; tail
# log-probabilities) for a ~1.3x gain, so every line keeps B's instrument. D_FASTPATH=1 installs it.
FAST = os.environ.get("D_FASTPATH", "0") == "1"
if FAST:
    fastpath.install()

# D1's Think checkpoints (D12 design D1.3): their template ends every generation prompt with an open
# reasoning block ("<think>"). With D_THINK_CLOSE set, each generation prompt gets that block closed empty, the closing
# string encoded together with the opening marker, so the decision and every follow-up are answered without a chain.
# chat2 rebuilds t1 and the follow-ups from these prompts, so the closed block sits identically in every transcript.
# Unset (every other model) nothing changes. The string is "</think>": in's natural chains of Olmo-3-7B-Think
# (in the thinking runs) the answer follows the marker directly.
THINK_CLOSE = os.environ.get("D_THINK_CLOSE")
if THINK_CLOSE:
    import chat as chat2  # noqa: E402  (on sys.path via items_io)

    _apply0 = chat2._apply
    OPEN = "<think>"

    def _apply(tok, msgs, gen):
        x = _apply0(tok, msgs, gen)
        if gen:
            op = tok.encode(OPEN, add_special_tokens=False)
            assert x[-len(op):] == op, "D_THINK_CLOSE is set but the generation prompt does not end with <think>"
            x = x[:-len(op)] + tok.encode(OPEN + THINK_CLOSE, add_special_tokens=False)
        return x

    chat2._apply = _apply
    _vers = RN.versions

    def versions():
        v = _vers()
        v["think_close"] = dict(string=THINK_CLOSE, sha256=hashlib.sha256(THINK_CLOSE.encode()).hexdigest()[:16])
        return v

    RN.versions = versions

_vers0 = RN.versions


def _versions_d():
    v = _vers0()
    v["d_fastpath"] = FAST
    return v


RN.versions = _versions_d

if __name__ == "__main__":
    try:
        RN.main()
    finally:
        print(f"fastpath: {fastpath.STATS}", file=sys.stderr)
