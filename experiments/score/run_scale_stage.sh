#!/usr/bin/env bash
# D1's and D2's test read by B's rows (the size and stage specification
# before any of them was read): per checkpoint and kind, B's locked analysis (label_records.py, analysis.py,
# phaseB_report.py, phaseB_q3x.py), unchanged, with SE_c alone declared in every cell (E1: P1 across checkpoints is the
# SE_c-alone share net of S, M and P), in OUT/se_readout.json before the analysis runs. The size or stage contrasts are
# read from OUT/analysis.json and OUT/q3x by d2_size.py (D2) afterwards.
#   bash experiments/score/run_scale_stage.sh [TAG] [OUT_DIR]   (defaults: d2t, results/d2; D1: d1t results/d1)
# Items: data/d2 (D2's rule3) and data/d12 (know4, shared by D1 and D2), plus data/d1 when it exists.
# One DONE run per kind and checkpoint; a second DONE run stops the script.
set -euo pipefail
cd "$(dirname "$0")/../.."
TAG=${1:-d2t}
OUT=${2:-results/d2}
PY=${PY:-python3}
RUNS_DIR=${RUNS_DIR:-runs}
LAB=build/labelled/$TAG/$(date +%Y%m%d-%H%M%S)
mkdir -p "$LAB" "$OUT"
ITEMS=(data/d2 data/d12); [ -d data/d1 ] && ITEMS+=(data/d1)
runs=(); for d in "$RUNS_DIR"/*_"$TAG"-*; do [ -f "$d/DONE" ] && [ -f "$d/stage2.jsonl" ] && runs+=("$d"); done
[ ${#runs[@]} -gt 0 ] || { echo "run_d12: no DONE run with stage 2 for $TAG"; exit 1; }
dup=$(for d in "${runs[@]}"; do basename "$d" | sed 's/^[0-9-]*_//'; done | sort | uniq -d)
[ -z "$dup" ] || { echo "run_d12: more than one DONE run for: $dup"; exit 1; }
"$PY" -I - "$OUT/se_readout.json" "${runs[@]}" <<'EOF'
import json, sys
out, runs = sys.argv[1], sys.argv[2:]
d = {"_meta": {"what": "D1/D2's self-evaluation readout per cell: SE_c alone (the size and stage specification), declared "
                       "before the analysis runs; read by analysis.py --se_readout"}}
for r in runs:
    m = json.loads(open(r + "/stage2.jsonl").readline())
    kind = next(k for k in (json.loads(l).get("kind") for l in open(r + "/stage2.jsonl") if l.strip()) if k)
    d[f"{m['model_key']}|{kind}"] = "SE_c"
json.dump(d, open(out, "w"), indent=1)
EOF
printf 'run\tlabelled\n' > "$OUT/inputs.tsv"
recs=(); push=()
for d in "${runs[@]}"; do
  lab="$LAB/$(basename "$d" | sed 's/^[0-9-]*_//').jsonl"
  "$PY" -I experiments/score/label_scale_stage.py "$d/stage2.jsonl" --items "${ITEMS[@]}" --out "$lab"
  recs+=("$lab"); push+=("$d/push.json")
  printf '%s\t%s\n' "$d" "$lab" >> "$OUT/inputs.tsv"
done
"$PY" -I experiments/score/engine.py "${recs[@]}" --push "${push[@]}" --items "${ITEMS[@]}" \
  --se_readout "$OUT/se_readout.json" --out "$OUT/analysis.json" > "$OUT/analysis.txt"
"$PY" -I experiments/score/score_main_report.py --analysis "$OUT/analysis.json" --se_readout "$OUT/se_readout.json" --out "$OUT"
"$PY" -I experiments/score/score_options_question.py --analysis "$OUT/analysis.json" --records "${recs[@]}" \
  --se_readout "$OUT/se_readout.json" --out "$OUT/q3x"
echo "labelled records: $LAB"
