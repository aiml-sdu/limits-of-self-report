# Data: Frozen Specifications and Deterministic Item Generation

This folder does not commit the generated test JSONL files or 534 MB of picture PNGs. Instead, it holds:

- `reserve/`: the frozen test-split policy, entity, and question-ID specifications (`~220 KB`, SHA-256 verified)
  consumed by the deterministic generators in `experiments/tasks/`
- `checksums/`: SHA-256 checksums for the generated picture PNGs and item splits

All test items and 448×448 picture stimuli are generated deterministically on CPU using only tokenizers (no GPU weights).

## Regenerating the test items

Install the Python environment in `env/mlx.txt` (or `env/cuda.txt`) and ensure the Hugging Face tokenizers
for the models pinned in `env/models.tsv` are cached locally. Run from the repository root:

### 1. Main test (written rules, learned facts, hints)

```bash
SALT=3079035b6c815ee2
python -I experiments/tasks/written_rules.py --split test --salt "$SALT" --out data/test/rule3.jsonl
python -I experiments/tasks/learned_facts.py --split test --salt "$SALT" --out data/test/know4.jsonl
python -I experiments/tasks/hints.py --split test --salt "$SALT" --per-subject 489 --out data/test/hint4.jsonl
```

### 2. Model size and post-training stage

```bash
python -I experiments/tasks/scale_and_stage.py --line D1  --kind rule3
python -I experiments/tasks/scale_and_stage.py --line D2  --kind rule3
python -I experiments/tasks/scale_and_stage.py --line D12 --kind know4
```

### 3. Site of the copy and capital-country tests

```bash
python -I experiments/suites/copy_site/build_site_items.py
python -I experiments/tasks/capitals_closed_route.py
python -I experiments/tasks/capitals_one_scale.py
```

### 4. Pictures (counting, colour, cards) and drawn faces

```bash
python -I experiments/tasks/pictures/build_pictures.py --split test
python -I experiments/tasks/pictures/build_faces.py
```

Seven representative picture stimuli (base/source pairs for counting, colour, cards, and drawn faces)
are included directly in `assets/stimuli/`.

## Verifying checksums

Frozen reserve files in `data/reserve/` and config files in `config/` are verified automatically by `reproduce/verify.sh`.
Generated drawn-face PNGs match `data/checksums/drawn_faces.SHA256SUMS` byte-for-byte; generated JSONL files match on
every item line (line 1 records the local build timestamp).

## Note on raw GPU run outputs

The full raw GPU run logs (`~6.4 GB` of per-item JSONL traces across all nine experimental lines) are not
committed to GitHub. Instead, `results/` holds the compact per-experiment summary outputs (`~11.7 MB`)
from which `reproduce/verify.sh` recomputes every table and data figure in the paper without a GPU.
