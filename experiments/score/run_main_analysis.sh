#!/usr/bin/env bash
# Phase B's analysis, exactly as registered (the experimental specification section 4.5). Written, before
# the lock and before any B data; locked with the analysis.
#   bash experiments/score/run_main_analysis.sh [OUT_DIR]            (default results/main_test)
#   OSS=<file> overrides the gpt-oss labels for the registered sensitivity (default: the latest DONE
#   "$RUNS_DIR"/*_v2boss-labels/oss_labels.jsonl; if there is none, the sensitivity is recorded as missing)
#   ALLOW_RUN=<run folder>[,<run folder>...]: the run to use for a cell that has more than one DONE run (each such
#   choice must be named explicitly; without it the script stops)
# Per line of config/main_cells.txt it takes the one DONE run "$RUNS_DIR"/*_v2b-<kind>-<model> (one folder:
# stage1.jsonl, push.json, gate.jsonl, stage2.jsonl), checked by check_b_runs.py to be made on the locked test items
# at or after their commit. A cell without a DONE run (a failed gate stops its cell) is
# listed in OUT_DIR/inputs.tsv and not analysed. Then: label_records.py --items data/test, analysis.py with B's
# pushes and the declared readouts, phaseB_report.py.
# Labelled records go to a fresh folder under build/labelled/main_test/ (git-ignored, derivable).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-results/main_test}
PY=${PY:-python3}
RUNS_DIR=${RUNS_DIR:-runs}
LAB=build/labelled/main_test/$(date +%Y%m%d-%H%M%S)
mkdir -p "$LAB" "$OUT"
done_runs() { for d in "$RUNS_DIR"/*_"$1"; do if [ -f "$d/DONE" ]; then echo "$d"; fi; done | sort; }
if [ -z "${OSS:-}" ]; then
  o=$(for d in "$RUNS_DIR"/*_v2boss-labels; do if [ -f "$d/DONE" ]; then echo "$d"; fi; done | sort | tail -1)
  if [ -n "$o" ] && [ -f "$o/oss_labels.jsonl" ]; then OSS="$o/oss_labels.jsonl"; fi
fi
recs=(); push=(); src="$OUT/inputs.tsv"
printf 'kind\tmodel\trun\tnote\n' > "$src"
printf 'oss\t-\t%s\t%s\n' "${OSS:--}" "$([ -n "${OSS:-}" ] && echo "gpt-oss sensitivity" || echo "gpt-oss labels missing: sensitivity not run")" >> "$src"
while read -r kind name <&3; do
  case "$kind" in ''|'#'*) continue ;; esac
  m=$(echo "$name" | tr '[:upper:]' '[:lower:]')
  all=$(done_runs "v2b-$kind-$m")
  n=$(printf '%s' "$all" | grep -c . || true)
  d=$(printf '%s' "$all" | tail -1)
  if [ "$n" -gt 1 ]; then
    pick=""
    for x in $(echo "${ALLOW_RUN:-}" | tr ',' ' '); do printf '%s\n' "$all" | grep -qx "$x" && pick=$x; done
    [ -n "$pick" ] || { echo "run_phaseB: $kind $name has $n DONE runs; name one in ALLOW_RUN"; exit 1; }
    d=$pick
  fi
  if [ -z "$d" ] || [ ! -f "$d/stage2.jsonl" ]; then
    printf '%s\t%s\t-\tno DONE run with stage 2 (gate failed or not run)\n' "$kind" "$name" >> "$src"; continue
  fi
  chk=$("$PY" -I experiments/score/check_main_runs.py "$d" "$kind") || { echo "run_phaseB: $d: $chk"; exit 1; }
  printf '%s\t%s\t%s\t%s\n' "$kind" "$name" "$d" "test items checked ($n DONE run(s))" >> "$src"
  "$PY" -I experiments/coding/label_records.py "$d/stage2.jsonl" --items data/test ${OSS:+--oss "$OSS"} \
    --out "$LAB/$kind-$m.jsonl"
  recs+=("$LAB/$kind-$m.jsonl"); push+=("$d/push.json")
done 3< config/main_cells.txt
"$PY" -I experiments/score/engine.py "${recs[@]}" --push "${push[@]}" --items data/test \
  --se_readout config/readouts.json --out "$OUT/analysis.json" > "$OUT/analysis.txt"
"$PY" -I experiments/score/score_main_report.py --analysis "$OUT/analysis.json" --se_readout config/readouts.json \
  --out "$OUT"
echo "labelled records: $LAB; inputs: $src"
