# The theory of the paper, in Lean

The definitions, lemmas, theorems, corollaries and propositions of Section 2 and Appendix B of *The Limits of
Self-Report in Language Models* are stated and proved here in Lean 4 with Mathlib (versions pinned in `lean-toolchain`
and `lakefile.toml`). So are the mathematical claims made in the prose of Appendix B. The few that are not, and why, are
listed at the end.

```bash
cd lean
lake exe cache get      # once: Mathlib's prebuilt files
./check.sh              # builds everything, then checks it
```

`check.sh` fails if any source holds `sorry` or `admit`. It then runs `#print axioms` on every theorem in
`SelfReport/` and fails unless each rests only on Lean's three standard axioms (`propext`, `Classical.choice`,
`Quot.sound`). The script finds the theorems itself, so a theorem added later is checked without editing it. On success
it prints `OK: 121 theorems in 11 files, no sorry, only the standard axioms`.

## The model in Lean

A run has three parts. A context state `c : C` comes first. The states at the answer are `h = φ c : H`. The reply is
`ψ c h : ℝ`. The set `C₀ : Set C` holds the reachable context states. Nothing else is assumed about `C` and `H`, so the
results hold for any architecture whose run factors in this way. A kind of evidence is the map from each manipulation to
the reply it produces (`evidence`). A quantity is identified at a reply within a class when every member of the class
with the same evidence has the same value of it (`Identified`, Definition 3). Names follow the paper. `IE`, `TE` and
`DE` are its effects, and `recomputingTwin` and `readingTwin` are `ψ'` and `ψ''`.

## Where each statement is

| Paper | Statement | Lean (file in `SelfReport/`) |
|---|---|---|
| Def. 1 | reading and recomputing; every reply does exactly one; a recomputing reply gives what the words alone give | `Reads`, `Recomputes`, `recomputes_iff_not_reads`, `recomputes_iff_words_alone` (`Basic`) |
| Def. 3 | identification | `Identified` (`Basic`) |
| Def. 4 | a class that contains the twins | `ContainsTwins` (`Basic`) |
| Lemma 1 | evidence from watching and editing is the reply on `D`, and depends on `ψ` only through `D` | `evidence_eq_diag`, `evidence_on_diagonal` (`Basic`) |
| Lemma 2 | the twins agree with `ψ` on `D`; their indirect effects are `0` and `ε (f h' - f (φ c))` | `twins_agree_on_diagonal`, `IE_recomputingTwin`, `IE_readingTwin` (`Basic`) |
| Thm. 1 (i) | within a class that contains the twins, evidence on `D` identifies reading for no member, nor the size of the indirect effect | `diagonal_not_identified`, `diagonal_IE_not_identified` (`Diagonal`) |
| Thm. 1 (ii) | setting the states identifies `IE(c, h')` at every point it reaches; copies between ordinary runs settle reading in any class | `setting_identifies_IE`, `copy_identifies_reads` (`Diagonal`) |
| App. B.1 | Thm. 1 (i) when watching also records every state after `P`, the reply and those states taking values in a vector space | `readingTwinV`, `ContainsTwinsV`, `diagonal_not_identified_recorded` (`Recorded`) |
| App. B.2 | when no readout exists; the smallest case | `exists_readout_iff`, `recomputes_of_const`, `smallest_case` (`Diagonal`) |
| App. B.2 | measure zero is not the point: `D` is null, yet within affine replies three points of `D` fix the reply; that class does not contain the twins | `graph_null`, `diagonal_null`, `quadratic_coeffs_eq`, `affine_eq_of_diagonal`, `affine_identified`, `affine_not_containsTwins` (`MeasureZero`) |
| App. B.2 | gradients: a limit of indirect effects; they tell the twins apart; equal to the copy's effect where the reply is affine between the two states; otherwise a reply that recomputes can have a nonzero gradient, and one that reads a zero gradient | `gradient_eq_limit_IE`, `fderiv_recomputingTwin`, `hasFDerivAt_readingTwin`, `gradient_eq_IE_of_affine`, `IE_zero_gradient_not`, `gradient_zero_IE_not` (`Gradient`) |
| Eq. (1), App. B.3 | `TE = IE + DE`; an edit identifies `TE` and a copy both parts; a recomputing reply has `TE = DE`, of any value; a reading reply can have `TE = 0` | `TE_eq_IE_add_DE`, `TE_identified_by_edit`, `copy_identifies_parts`, `TE_eq_DE_of_IE_zero`, `recomputing_any_TE`, `reading_zero_TE` (`Decomposition`) |
| Sec. 2.2, App. B.3 | with a shared sign `|IE| ≤ |TE|` and the share is in `[0, 1]`; `|IE| > |TE|` only with opposite signs; with opposite signs `|TE| = ||IE| - |DE||`, below, equal to zero or above `|IE|` as `|DE|` is below, at or above `2|IE|` | `abs_add_of_same_sign`, `abs_IE_le_abs_TE`, `share_mem_Icc`, `opposite_of_abs_TE_lt`, `abs_add_of_opposite`, `abs_TE_lt_iff_of_opposite`, `TE_zero_iff`, `abs_lt_abs_TE_iff_of_opposite` (`Decomposition`) |
| Cor. 1 | on ordinary runs the twin gives the model's replies at every `θ`, so every loss on them, its derivative and any optimizer's path are the same for both, while the twin never reads; with noise in the states their replies and losses can differ | `ordinaryReplies_twin`, `training_loss_eq`, `training_same_fderiv`, `training_same_path`, `training_twin_IE`, `noisy_run_separates` (`Training`) |
| App. B.4 | an instrument | `instrument_IE`, `instrument_off_diagonal`, `instrument_without_exclusion`, `instrument_identifies_IE` (`Exits`) |
| App. B.4 | noise at the answer | `noise_reveals`, `noise_identifies_IE`, `mem_noise_set` (`Exits`) |
| App. B.4 | two checkpoints, in a causal stack of positions: the context as `θ` computes it, the answer by `θ'`'s map from that context, the reply by `θ` from both; the run minus `θ`'s own is `IE_θ(c, φ_θ'(c))`, off `θ`'s diagonal where the states differ | `states_add`, `extend_congr`, `checkpoint_context`, `checkpoint_answer`, `ordinary_answer`, `checkpoint_reply`, `checkpoint_IE`, `checkpoint_run_IE`, `not_mem_diagonal` (`Exits`) |
| Cor. 2 | (a) editing a given span sets `Z` with the rest of the words as they were; (b) is Thm. 1 (i) with `P` the positions of `Z`; (c) a change shared by every position gives the new weights' own run, where Thm. 1 (i) and Cor. 1 apply, and a change confined to the positions of `Z` is the two-checkpoint run | `place_given`, `place_computed`, `shared_change_ordinary`, and the two-checkpoint row (`Exits`) |
| Eq. (2), App. B.6 | cross-entropy is minimized by the data's distribution, only there, and not constrained off the support; total probability over whether the answer is right; the optimal verdict | `gibbs_term`, `gibbs`, `gibbs_eq`, `loss_off_support`, `total_probability`, `optimal_verdict` (`Optimum`) |
| Def. 2 | the evaluation route | `Route`, `Route.level`, `Route.law`, `Route.level_ordinary`, `Route.level_copy` (`Route`) |
| Prop. 1 (a) | a source with the same evaluation moves nothing | `Route.copy_no_move` (`Route`) |
| Prop. 1 (b) | the verdict's log-odds move by `G(ℓ', ℓ) - G(ℓ, ℓ)`, with the sign of `ℓ' - ℓ` or not at all; an edit moves them by `ℓ' - ℓ`; the share is a slope in `[0, 1]`, and monotonicity alone puts the share of the total effect there; a source moves the verdict no further than its evaluation differs; on ordinary runs every `G` gives the same replies | `Route.verdict_logit`, `Route.verdict_IE`, `Route.verdict_TE`, `Route.verdict_share`, `IE_nonneg_of_le`, `IE_nonpos_of_le`, `copy_between`, `share_mem_Icc_route`, `share_mem_Icc_monotone`, `abs_IE_le_route`, `Route.law_ordinary` (`Route`) |
| Prop. 1 (c), App. B.7 | the probability of any reply moves by `[σ(ℓ_q^copy) - σ(ℓ_q)] [A₁(t) - A₀(t)]`; the source enters only through `ℓ'`, so the copy favours no option for being the source's ("more than one number") | `Route.copy_moves`, `Route.copy_through_evaluation` (`Route`) |
| App. B.7 | the linear route and its share `λ`; a route with the same slope among right evaluations and a larger one among wrong ones gives every wrong source a larger share, and such routes exist; when the two evaluations disagree, the copy moves the verdict by `λ` times one change and an edit adds `1 - λ` times the other, so the share can exceed 1 and a source with the same words' evaluation can still move the verdict; which account the explanation gives | `linearG_diag`, `linearG_mono_left`, `linearG_mono_right`, `linear_share`, `kink_share_right`, `kink_share_wrong`, `kinkG_diag`, `kinkG_slopes`, `kinkG_mono_left`, `kinkG_mono_right`, `linear_disagree`, `share_gt_one_of_opposite`, `linear_example`, `linear_same_words_moves`, `account_weight` (`Route`) |
| Prop. 2 (a) | two provenances that give the same tokens give the same output | `no_record` (`Authorship`) |
| Prop. 2 (b) | a rule acts as a randomized function of the answer alone and errs at least `ε*`; `ε* = min(α, 1 - α)` when `ω = π`, attained by a constant rule; under greedy decoding `ε* = min(1 - α, α ω(y*))`, zero exactly when `ω(y*) = 0`, and the rule that recomputes and compares errs `α ω(y*)` | `errorProb_eq_effective`, `errorProb_ge_bayesBound`, `bayesBound_self`, `errorProb_const_own`, `errorProb_const_written`, `bayesBound_greedy`, `bayesBound_greedy_eq_zero_iff`, `errorProb_compare` (`Authorship`) |
| Prop. 3 | the optimal verdict's log-odds; a follow-up asked independently of `k` changes nothing; settled words give 0 or 1; a shown answer raises the verdict above the base rate when assistants give it more often when right | `logit_posterior`, `posterior_indep`, `posterior_settled_right`, `posterior_settled_wrong`, `posterior_gt_prior` (`Authorship`) |

`logistic_pos`, `one_sub_logistic`, `logit_logistic` and `logistic_strictMono` (`Route`) are facts about `σ` that the
rows above use.

## Conventions

- In Lean `x / 0 = 0`. The statements that a share lies in `[0, 1]` therefore also hold when its denominator is zero,
  where the paper does not define the share. They say nothing there.
- Definition 4 asks for a readout `f` and two reachable contexts with `f (φ c) ≠ f (φ c')`. This is the paper's "not
  constant on the reachable states" when `C₀` is not empty.
- Gibbs' inequality and Proposition 2 are proved for finitely many replies and answers. A vocabulary with a bounded
  length gives finitely many.
- `diagonal_null` takes `H = ℝ^k` with `k ≥ 1`. For `k = 0` there is one state and the graph is not null.
- `Route` asks `L(φ c) = ℓ_W(c)` for every context state; take `C` to be the reachable ones. The data's verdicts
  stating `k` enter Proposition 1 (b) as the hypotheses `A₁(right) = 1` and `A₀(right) = 0`.

## Not formalised, and why

- **What a run is.** Lean takes the factorization `H_C = χ(x)`, `H_P = φ(H_C)`, `E = ψ(H_C, H_P)` as given. That a
  transformer's forward pass factors in this way at the answer's positions is the setting, not a theorem. The causal
  stack in `Exits` models the two-checkpoint run at the level of positions, each computing its state from the states
  before it. It does not model layers, keys and values one by one.
- **Proposition 2 (a)** holds by the form of the model, since the reply is a function of the tokens, and `no_record`
  states exactly that. Appendix B.8's floating-point remarks, a cache against one pass and a string tokenized otherwise,
  concern the implementation.
- **Noise.** That infinitely many independent draws are almost surely dense in the support of `η` is a standard fact
  of probability. It is not formalised. Lean checks the step from density to identification.
- **Heuristics and measurements.** "Generated replies" in Appendix B.7 is labelled a heuristic in the paper. Whether a
  given model reads, its share, and which shape its route has are measurements.
