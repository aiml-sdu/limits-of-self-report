"""Label one D1/D2 stage-2 file with B's locked labeller (experiments/coding/label_records.py, run unchanged; written
2026 for run_d12.sh). The labeller decodes each explanation with the model's own tokenizer, found through
extract_clauses.TOKDIR, which lists only the P-core models. For a D checkpoint this adds one entry before the labeller
runs: the record file's model key -> the folder of its pinned weights on the job (the run's model path), whose
tokenizer files sit under --tokenizers (copied from the job with the weights left out). Nothing else changes.
Usage: python -I experiments/score/label_scale_stage.py STAGE2.jsonl --items DIR... --out LABELLED.jsonl [--tokenizers DIR]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/coding"))
import extract_clauses  # noqa: E402
import label_records  # noqa: E402


def main(argv):
    meta = json.loads(open(argv[0]).readline())
    key, folder = meta["model_key"], Path(meta["model"]["path"]).name
    have = extract_clauses.TOKDIR.get(key)
    if have is not None and have != folder:
        raise SystemExit(f"d12_label: {key} maps to {have}, the run used {folder}")
    extract_clauses.TOKDIR[key] = folder
    label_records.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
