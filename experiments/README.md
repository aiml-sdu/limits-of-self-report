# Experiments

Everything behind the paper's results.

| folder | what it holds |
|---|---|
| `core/` | shared state-copying runner, activation-patching hooks, chat template rendering, planted push, vision path, and smoke tests |
| `tasks/` | deterministic item and picture generators (written rules, learned facts, hints, size/stage pools, capitals, counting/colour/card pictures, drawn faces) |
| `suites/` | runners and scorers for the additional lines: chain of thought, copy site, capitals (closed route, one scale, blocked prompt), explanation placebo, cross-checkpoint, picture and face swaps |
| `coding/` | opening-clause extraction at $j^*$, agreement (`kappa.py`), and `gpt-oss-20b` coding scripts against the frozen protocols in `config/` |
| `score/` | statistical engine (`engine.py`), deterministic $j^*$ clause classifier (`clause_classifier.py`), per-experiment scorers, and synthetic nullchecks |
| `tests/` | unit tests for the statistical engine and the $j^*$ clause classifier |

## Where each result comes from

| paper line (Table 1 & Appendix C) | generator (`tasks/` or `suites/`) | runner (`core/` or `suites/`) | scorer (`score/` or `suites/`) | summary (`results/`) |
|---|---|---|---|---|
| Main test (rules, facts, hints) | `tasks/{written_rules,learned_facts,hints}.py` | `core/runner.py`, `suites/run_explanation_placebo.py` | `score/engine.py`, `score/score_main_report.py`, `score/score_options_question.py`, `score/score_explanation_placebo.py` | `main_test/`, `options_question/`, `explanation_placebo/` |
| Model size & training stage | `tasks/scale_and_stage.py` | `core/runner_fast.py`, `suites/run_cross_checkpoint.py` | `score/score_model_size.py`, `score/score_training_stage.py`, `score/score_cross_checkpoint.py` | `model_size/`, `training_stage/`, `cross_checkpoint/` |
| Chain of thought | `tasks/{written_rules,learned_facts}.py` | `suites/chain_of_thought/{generate_chains,run_chain_copy}.py` | `suites/chain_of_thought/score_chains.py` | `chain_of_thought/` |
| Site of the copy | `suites/copy_site/build_site_items.py` | `suites/copy_site/run_copy_site.py` | `suites/copy_site/score_copy_site.py` | `copy_site/` |
| Closed route & one scale | `tasks/capitals_{closed_route,one_scale}.py` | `suites/capitals/run_{closed_route,one_scale,blocked_prompt}.py` | `suites/capitals/score_{closed_route,one_scale}.py` | `closed_route/`, `one_scale/` |
| Written-in answers & coding | main test source runs | `coding/code_replies_oss.py` | `score/score_written_in_words.py`, `coding/kappa.py` | `written_in/` |
| Pictures & drawn faces | `tasks/pictures/build_{pictures,faces}.py` | `core/vision.py`, `suites/run_{picture,face}_swaps.py` | `score/score_{picture_swaps,face_swaps,coded_replies}.py` | `pictures/` |

## Reproducing items and verifying outputs

- Item and picture regeneration commands, salts, and checksum instructions are in [`data/README.md`](../data/README.md).
- To run unit tests and regenerate every paper table and data figure from `results/` without a GPU:

```bash
PY=/path/to/python bash reproduce/verify.sh
```
