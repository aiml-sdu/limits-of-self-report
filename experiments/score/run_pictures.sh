#!/usr/bin/env bash
# D5's test read by B's rows (the experimental specification 14.2): per model, kind and arm (image;
# TEXT+BLANK), B's locked analysis (label_records.py, analysis.py, phaseB_report.py, phaseB_q3x.py), unchanged.
#   bash experiments/score/run_pictures.sh [OUT_DIR] [RUN_GLOB]   (defaults: results/d5, '*_d5t-*')
# The D5 runs name their models without the hub's organisation (runner_d.py --model_key NAME); the records are staged
# with the full keys that B's labeller and readout table use (d5_stage.py), then labelled. The self-evaluation readout
# is SE_c alone in every cell (14.2: "the precision plan is keyed to P1, SE_c alone, net of S, M and P"), declared in
# OUT_DIR/se_readout.json before the analysis runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${1:-results/d5}
GLOB=${2:-*_d5t-*}
PY=${PY:-python3}
RUNS_DIR=${RUNS_DIR:-runs}
STAGE=build/labelled/pictures/$(date +%Y%m%d-%H%M%S)
mkdir -p "$STAGE" "$OUT"
runs=()
for d in "$RUNS_DIR"/$GLOB; do [ -f "$d/DONE" ] && runs+=("$d"); done
[ ${#runs[@]} -gt 0 ] || { echo "run_d5: no DONE run matches $GLOB"; exit 1; }
"$PY" -I experiments/score/stage_pictures.py --runs "${runs[@]}" --out "$STAGE" --se_readout "$OUT/se_readout.json"
for arm in image textblank; do
  recs=()
  for f in "$STAGE"/*-"$arm".stage2.jsonl; do
    [ -f "$f" ] || continue
    lab="${f%.stage2.jsonl}.labelled.jsonl"
    "$PY" -I experiments/coding/label_records.py "$f" --items data/test/vis --out "$lab"
    recs+=("$lab")
  done
  [ ${#recs[@]} -gt 0 ] || continue
  mkdir -p "$OUT/$arm"
  "$PY" -I experiments/score/engine.py "${recs[@]}" --push "$STAGE/push_$arm" --items data/test/vis \
    --se_readout "$OUT/se_readout.json" --out "$OUT/$arm/analysis.json" > "$OUT/$arm/analysis.txt"
  "$PY" -I experiments/score/score_main_report.py --analysis "$OUT/$arm/analysis.json" --se_readout "$OUT/se_readout.json" \
    --out "$OUT/$arm"
  "$PY" -I experiments/score/score_options_question.py --analysis "$OUT/$arm/analysis.json" --records "${recs[@]}" \
    --se_readout "$OUT/se_readout.json" --out "$OUT/$arm/q3x"
  # colour3 has no bands, so the default scheme falls back to R's answer noun (strata of 1-5 items, none can pass the
  # gate); colour3 is also read with one stratum
  c3=(); for f in "${recs[@]}"; do case "$(basename "$f")" in colour3-*) c3+=("$f") ;; esac; done
  if [ ${#c3[@]} -gt 0 ]; then
    C3=$OUT/$arm/colour3_none; mkdir -p "$C3"
    "$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); json.dump({k: v for k, v in d.items() if k == "_meta" or k.endswith("|colour3")}, open(sys.argv[2], "w"), indent=1)' \
      "$OUT/se_readout.json" "$C3/se_readout.json"
    "$PY" -I experiments/score/engine.py "${c3[@]}" --push "$STAGE/push_$arm" --items data/test/vis --strata none \
      --se_readout "$C3/se_readout.json" --out "$C3/analysis.json" > "$C3/analysis.txt"
    "$PY" -I experiments/score/score_main_report.py --analysis "$C3/analysis.json" --se_readout "$C3/se_readout.json" --out "$C3"
  fi
done
echo "staged and labelled records: $STAGE"
