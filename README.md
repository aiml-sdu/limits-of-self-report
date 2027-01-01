<div align="center">

# The Limits of Self-Report in Language Models

Toygar Tanyel · Phongsakon Mark Konrad · Serkan Ayvaz

<a href="https://aiml-sdu.github.io/limits-of-self-report-page/"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/project-page-dark.png"><img src=".github/project-page-light.png" alt="Project page: watch the paper explained in narrated videos" width="584"></picture></a>

[![Proofs](https://img.shields.io/badge/proofs-Lean%204-7e57c2.svg)](lean/)
[![Experiments](https://img.shields.io/badge/experiments-reproduce-00897b.svg)](experiments/)
[![Models](https://img.shields.io/badge/models-27%20pinned-3776ab.svg)](env/models.tsv)
[![License](https://img.shields.io/badge/license-Apache--2.0-2e7d32.svg)](LICENSE)

</div>

People can know more than they can tell, and tell more than they know. Language models can also do both.
We prove that without assumptions on how a reply is computed, no test that watches a model or edits its words
can tell whether a self-report reads internal states at the answer or recomputes from the words alone.
Copying the answer's internal states while keeping every word separates the two: verdicts follow the copied
states, explanations rebuild reasons from the words, and neither tells who wrote the answer.

![Figure 1: State copying and written-in answers](assets/fig_one.png)

## Repository

- [`lean/`](lean/): machine-checked Lean 4 proofs (with Mathlib) of every theorem, lemma, corollary and proposition in the paper
- [`experiments/`](experiments/): state-copying runners, deterministic task and picture generators, experiment suites, explanation coding, statistical scorers, and tests ([guide](experiments/README.md))
- [`config/`](config/): frozen question wordings, placebo sets, reply and clause codebooks, readout specifications, and their SHA-256 hashes
- [`data/`](data/): frozen test-split policy and entity specifications (`reserve/`, `~220 KB`), split checksums (`checksums/`), and deterministic item regeneration guide ([`data/README.md`](data/README.md))
- [`env/`](env/): pinned Python environments (`cuda.txt`, `mlx.txt`, `vllm.txt`) and the exact Hugging Face model revisions (`models.tsv`)
- [`results/`](results/): compact per-experiment summary outputs (`~11.5 MB`) behind every table and data figure
- [`reproduce/`](reproduce/): verification and table/figure regeneration scripts (`verify.sh`)
- [`assets/stimuli/`](assets/stimuli/): sample picture stimuli for the counting, colour, card, and drawn-face tasks

## Quick verification (no GPU)

Verify config and reserve checksums, run the unit tests, and regenerate every paper table and data figure from `results/` into `build/`:

```bash
bash reproduce/verify.sh
```

To run the `numpy`/`scipy` statistical engine and visual swap self-tests as well, point `PY` to an environment matching `env/mlx.txt` or `env/cuda.txt`:

```bash
PY=/path/to/python bash reproduce/verify.sh
```

## Verifying the Lean 4 proofs

```bash
cd lean
lake exe cache get      # once: download prebuilt Mathlib cache
./check.sh              # builds and checks all 121 theorems (no sorry, standard axioms only)
```

## Regenerating items and running experiments

All item sets and 448×448 picture stimuli are generated deterministically on CPU from `experiments/tasks/` and `data/reserve/`.
See [`data/README.md`](data/README.md) for exact generation commands and checksum verification, and [`experiments/README.md`](experiments/README.md) for the full map from paper sections and tables to scripts.

## Citation

```bibtex
@article{tanyel2027limits,
  title   = {The Limits of Self-Report in Language Models},
  author  = {Tanyel, Toygar and Konrad, Phongsakon Mark and Ayvaz, Serkan},
  journal = {arXiv preprint},
  year    = {2027}
}
```

## Licence

Apache-2.0. Underlying task data (such as MMLU for the hint items) and open model checkpoints retain their respective licences.
