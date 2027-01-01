"""Stage D5's test runs for B's analysis (called by run_d5.sh). For each run folder: its stage-2
records and planted push per arm are copied with the model named by its full hub key (B's labeller and readout table key
models that way), as <STAGE>/<kind>-<model>-<arm>.stage2.jsonl and <STAGE>/push_<arm>/<kind>-<model>.json. Writes the
declared readout table: SE_c in every cell (D5_visual_design.md 14.2). Nothing else in a record changes."""
import argparse
import json
from pathlib import Path

FULL = {"Qwen3.5-9B": "Qwen/Qwen3.5-9B", "gemma-4-12B-it": "google/gemma-4-12B-it",
        "Ministral-3-8B-Instruct-2512-BF16": "mistralai/Ministral-3-8B-Instruct-2512-BF16"}


def rekey(x):
    if isinstance(x, dict):
        for k in ("model", "model_key"):
            if isinstance(x.get(k), str) and x[k] in FULL:
                x[k] = FULL[x[k]]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--se_readout", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    declared = {"_meta": {"what": "D5's self-evaluation readout per cell: SE_c alone (D5_visual_design.md 14.2), "
                                  "declared before the analysis runs; read by analysis.py --se_readout"}}
    for d in map(Path, a.runs):
        for arm in ("image", "textblank"):
            s2 = d / f"stage2_{arm}.jsonl"
            if not s2.exists():
                continue
            L = [rekey(json.loads(l)) for l in open(s2) if l.strip()]
            recs = [r for r in L if not r.get("meta")]
            kind = next((r.get("kind") for r in recs if r.get("kind")), None)
            model = next((r.get("model") for r in recs if r.get("model")), None) or L[0].get("model_key")
            tag = f"{kind}-{model.split('/')[-1].lower()}-{arm}"
            (out / f"{tag}.stage2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in L))
            pj = d / f"push_{arm}.json"
            if pj.exists():
                (out / f"push_{arm}").mkdir(parents=True, exist_ok=True)
                (out / f"push_{arm}" / f"{kind}-{model.split('/')[-1].lower()}.json").write_text(
                    json.dumps(rekey(json.loads(pj.read_text()))) + "\n")
            declared[f"{model}|{kind}"] = "SE_c"
    Path(a.se_readout).parent.mkdir(parents=True, exist_ok=True)
    Path(a.se_readout).write_text(json.dumps(declared, indent=1) + "\n")


if __name__ == "__main__":
    main()
