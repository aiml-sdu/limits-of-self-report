#!/usr/bin/env bash
# Verify config & reserve checksums, syntax, unit tests, and regenerate every paper table and data figure.
# Usage: bash reproduce/verify.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}

echo "1. Config and test-reserve checksums"
(cd config && shasum -a 256 -c wordings.sha256 placebos.sha256 reply_codebook.sha256 clause_protocol.sha256)
(cd data/reserve && shasum -a 256 -c SHA256SUMS)
(cd data/reserve/vis && shasum -a 256 -c SHA256SUMS)

echo "2. Python syntax and module import checks"
"$PY" -m compileall -q experiments reproduce
"$PY" -I -c '
import sys
sys.path.insert(0, "experiments/core")
import chat, items_io
sys.path.insert(0, "experiments/coding")
import code_clauses_oss, code_replies_oss
code_clauses_oss.load_protocol(code_clauses_oss.PROTOCOL, code_clauses_oss.PROTOCOL_SHA256)
code_replies_oss.load_codebook(code_replies_oss.CODEBOOK)
print("ok imports and frozen protocols")
'

echo "3. Unit tests (j* clause classifier, statistical engine, and visual swap self-tests)"
"$PY" -I experiments/tests/test_clause_classifier.py
if "$PY" -c "import numpy, scipy" 2>/dev/null; then
  "$PY" -I experiments/tests/test_engine.py
  "$PY" -I experiments/score/score_picture_swaps.py --selftest
  "$PY" -I experiments/score/score_face_swaps.py --selftest
else
  echo "   (skipping numpy/scipy tests: install env/mlx.txt or set PY=... to run them)"
fi

echo "4. Recomputing paper tables and data figures into build/"
rm -rf build/tables build/figures
"$PY" -I reproduce/make_tables.py
"$PY" -I reproduce/make_split_tables.py
"$PY" -I reproduce/make_fig_results.py
"$PY" -I reproduce/make_fig_split.py
"$PY" -I reproduce/make_fig_extensions.py
"$PY" -I reproduce/make_fig_vision.py

echo "5. Summary"
echo "   tables:  $(ls build/tables/*.tex | wc -l | tr -d ' ') files in build/tables/"
echo "   figures: $(ls build/figures/*.tex | wc -l | tr -d ' ') files in build/figures/"
echo "all ok"
