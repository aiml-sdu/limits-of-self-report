import SelfReport.Route

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Authorship (Propositions 2 and 3; Appendix B.8)

**Proposition 2.** (a) The model's computation takes the token sequence as its only input, so two ways of putting the
same tokens into the turn give the same output (`no_record`). (b) Fix the words `u`. The answer `y` is the model's own,
drawn from `π`, with probability `1 - α`, or written in, drawn from `ω`, with probability `α`. The interrogation `r`
(follow-ups and replies, the model's own reply included) has a law `K y` that is the same under both provenances, by
(a). A rule `δ y r ∈ [0, 1]` is the probability of declaring `y` written in. It acts as a randomized function of `y`
alone (`errorProb_eq_effective`), and its probability of error is at least the Bayes error `ε*`
(`errorProb_ge_bayesBound`). If `ω = π`, `ε* = min(α, 1 - α)` (`bayesBound_self`), which a constant rule attains
(`errorProb_const_own`, `errorProb_const_written`). Under greedy decoding `ε* = min(1 - α, α ω(y*))`
(`bayesBound_greedy`), zero exactly when the writer cannot write `y*` (`bayesBound_greedy_eq_zero_iff`), and the rule
that computes the model's answer again and compares errs with probability `α ω(y*)` (`errorProb_compare`).

**Proposition 3.** With prior `p` that `y` is right and likelihoods `a`, `b` of `y` being shown when right and when
wrong, the optimal verdict has log-odds `logit p + log (a / b)` (`logit_posterior`); a follow-up asked independently of
whether the answer is right changes nothing (`posterior_indep`); if the words settle the question the verdict is 0 or 1
(`posterior_settled_right`, `posterior_settled_wrong`); and a shown answer raises the verdict above the base rate when
assistants give it more often when it is right (`posterior_gt_prior`).
-/

namespace SelfReport

open Finset

/-- **Proposition 2 (a).** Whatever the model computes from a token sequence, two provenances that give the same
tokens give the same output. -/
theorem no_record {Tok Out Prov : Type*} (run : Tok → Out) (enc : Prov → Tok) {p p' : Prov} (h : enc p = enc p') :
    run (enc p) = run (enc p') :=
  congrArg run h

variable {Y Rp : Type*} [Fintype Y] [Fintype Rp]

/-- The probability that a rule `δ` errs: it declares an own answer written in, or a written-in answer own. -/
def errorProb (α : ℝ) (π ω : Y → ℝ) (K : Y → Rp → ℝ) (δ : Y → Rp → ℝ) : ℝ :=
  ∑ y, ∑ r, ((1 - α) * π y * K y r * δ y r + α * ω y * K y r * (1 - δ y r))

/-- The Bayes error `ε* = ∑_y min{(1 - α) π(y), α ω(y)}`. -/
def bayesBound (α : ℝ) (π ω : Y → ℝ) : ℝ := ∑ y, min ((1 - α) * π y) (α * ω y)

/-- **Proposition 2 (b), step 1.** The replies add nothing: a rule acts as the randomized function
`δ̄ y = ∑_r K y r δ y r` of the answer alone. -/
theorem errorProb_eq_effective (α : ℝ) (π ω : Y → ℝ) (K : Y → Rp → ℝ) (δ : Y → Rp → ℝ)
    (hK1 : ∀ y, ∑ r, K y r = 1) :
    errorProb α π ω K δ =
      ∑ y, ((1 - α) * π y * (∑ r, K y r * δ y r) + α * ω y * (1 - ∑ r, K y r * δ y r)) := by
  unfold errorProb
  refine sum_congr rfl fun y _ => ?_
  have e1 : ∑ r, (1 - α) * π y * K y r * δ y r = (1 - α) * π y * ∑ r, K y r * δ y r := by
    rw [mul_sum]; exact sum_congr rfl fun r _ => by ring
  have e2 : ∑ r, α * ω y * K y r * (1 - δ y r) = α * ω y * (1 - ∑ r, K y r * δ y r) := by
    conv_rhs => rw [← hK1 y]
    rw [← sum_sub_distrib, mul_sum]; exact sum_congr rfl fun r _ => by ring
  rw [sum_add_distrib, e1, e2]

/-- **Proposition 2 (b), step 2.** Any rule errs with probability at least the Bayes error. -/
theorem errorProb_ge_bayesBound (α : ℝ) (π ω : Y → ℝ) (K : Y → Rp → ℝ) (δ : Y → Rp → ℝ)
    (hK : ∀ y r, 0 ≤ K y r) (hK1 : ∀ y, ∑ r, K y r = 1) (hδ : ∀ y r, 0 ≤ δ y r ∧ δ y r ≤ 1) :
    bayesBound α π ω ≤ errorProb α π ω K δ := by
  unfold bayesBound errorProb
  refine sum_le_sum fun y _ => ?_
  have hm : ∀ r, K y r * min ((1 - α) * π y) (α * ω y) ≤
      (1 - α) * π y * K y r * δ y r + α * ω y * K y r * (1 - δ y r) := by
    intro r
    obtain ⟨d0, d1⟩ := hδ y r
    have m1 := mul_le_mul_of_nonneg_left (min_le_left ((1 - α) * π y) (α * ω y)) (mul_nonneg (hK y r) d0)
    have m2 := mul_le_mul_of_nonneg_left (min_le_right ((1 - α) * π y) (α * ω y))
      (mul_nonneg (hK y r) (sub_nonneg.mpr d1))
    nlinarith
  calc min ((1 - α) * π y) (α * ω y) = ∑ r, K y r * min ((1 - α) * π y) (α * ω y) := by
        rw [← sum_mul, hK1, one_mul]
    _ ≤ _ := sum_le_sum fun r _ => hm r

/-- **Proposition 2 (b), `ω = π`.** Another instance of the same model: the Bayes error is `min(α, 1 - α)`. -/
theorem bayesBound_self (α : ℝ) (π : Y → ℝ) (hπ : ∀ y, 0 ≤ π y) (hs : ∑ y, π y = 1) :
    bayesBound α π π = min α (1 - α) := by
  unfold bayesBound
  have e : ∀ y, min ((1 - α) * π y) (α * π y) = min (1 - α) α * π y := fun y =>
    (min_mul_of_nonneg _ _ (hπ y)).symm
  simp only [e]
  rw [← mul_sum, hs, mul_one, min_comm]

/-- The constant rule "own" errs exactly on written-in answers, with probability `α`. -/
theorem errorProb_const_own (α : ℝ) (π ω : Y → ℝ) (K : Y → Rp → ℝ) (hK1 : ∀ y, ∑ r, K y r = 1)
    (hω : ∑ y, ω y = 1) : errorProb α π ω K (fun _ _ => 0) = α := by
  simp only [errorProb, mul_zero, zero_add, sub_zero, mul_one]
  simp_rw [← mul_sum, hK1, mul_one, ← mul_sum, hω, mul_one]

/-- The constant rule "written in" errs exactly on own answers, with probability `1 - α`. -/
theorem errorProb_const_written (α : ℝ) (π ω : Y → ℝ) (K : Y → Rp → ℝ) (hK1 : ∀ y, ∑ r, K y r = 1)
    (hπ : ∑ y, π y = 1) : errorProb α π ω K (fun _ _ => 1) = 1 - α := by
  simp only [errorProb, mul_one, sub_self, mul_zero, add_zero]
  simp_rw [← mul_sum, hK1, mul_one, ← mul_sum, hπ, mul_one]

/-- **Greedy decoding.** With `π` all on `y₀`, the Bayes error is `min(1 - α, α ω(y₀))`. -/
theorem bayesBound_greedy [DecidableEq Y] (α : ℝ) (ω : Y → ℝ) (y₀ : Y) (hα : 0 ≤ α) (hω : ∀ y, 0 ≤ ω y) :
    bayesBound α (fun y => if y = y₀ then 1 else 0) ω = min (1 - α) (α * ω y₀) := by
  unfold bayesBound
  rw [sum_eq_single y₀]
  · simp
  · intro y _ hy
    simp only [hy, ite_false, mul_zero]
    exact min_eq_left (mul_nonneg hα (hω y))
  · simp

/-- **Greedy decoding.** For `0 < α < 1` the Bayes error is zero exactly when the writer cannot write `y₀`. -/
theorem bayesBound_greedy_eq_zero_iff {α w : ℝ} (hα0 : 0 < α) (hα1 : α < 1) :
    min (1 - α) (α * w) = 0 ↔ w = 0 := by
  constructor
  · intro h
    rcases min_choice (1 - α) (α * w) with e | e
    · rw [e] at h; linarith
    · rw [e] at h; exact (mul_eq_zero.mp h).resolve_left hα0.ne'
  · intro h; rw [h, mul_zero]; exact min_eq_right (by linarith)

/-- **Greedy decoding.** The rule that computes the model's own answer again and compares, declaring written in every
answer other than `y₀`, errs with probability `α ω(y₀)`. -/
theorem errorProb_compare [DecidableEq Y] (α : ℝ) (ω : Y → ℝ) (K : Y → Rp → ℝ) (y₀ : Y)
    (hK1 : ∀ y, ∑ r, K y r = 1) :
    errorProb α (fun y => if y = y₀ then 1 else 0) ω K (fun y _ => if y = y₀ then 0 else 1) = α * ω y₀ := by
  unfold errorProb
  rw [sum_eq_single y₀ (fun y _ hy => by simp [hy]) (by simp)]
  simp only [ite_true, mul_one, mul_zero, zero_add, sub_zero]
  rw [← mul_sum, hK1, mul_one]

/-- The optimal verdict at the data's optimum: the posterior probability that `y` is right, from the prior `p` and the
likelihoods `a`, `b` of `y` being shown when it is right and when it is wrong. -/
noncomputable def posterior (p a b : ℝ) : ℝ := p * a / (p * a + (1 - p) * b)

/-- **Proposition 3.** The optimal verdict has log-odds `logit P(k = 1 | u) + log (a / b)`. -/
theorem logit_posterior {p a b : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (ha : 0 < a) (hb : 0 < b) :
    logit (posterior p a b) = logit p + Real.log (a / b) := by
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  have hden : 0 < p * a + (1 - p) * b := by positivity
  have h1post : 1 - posterior p a b = (1 - p) * b / (p * a + (1 - p) * b) := by
    unfold posterior; field_simp; ring
  unfold logit
  rw [h1post, posterior, div_div_div_cancel_right₀ hden.ne', mul_div_mul_comm,
    Real.log_mul (by positivity) (by positivity)]

/-- **Proposition 3.** A follow-up asked independently of whether the answer is right multiplies both likelihoods by
the same factor and leaves the verdict unchanged. -/
theorem posterior_indep (p a b : ℝ) {c : ℝ} (hc : c ≠ 0) : posterior p (a * c) (b * c) = posterior p a b := by
  unfold posterior
  rw [show p * (a * c) + (1 - p) * (b * c) = (p * a + (1 - p) * b) * c by ring,
    show p * (a * c) = p * a * c by ring, mul_div_mul_right _ _ hc]

/-- **Proposition 3.** If the words settle that `y` is right, the optimal verdict is 1, whoever wrote `y`. -/
theorem posterior_settled_right (a b : ℝ) (ha : a ≠ 0) : posterior 1 a b = 1 := by
  simp [posterior, ha]

/-- **Proposition 3.** If the words settle that `y` is wrong, the optimal verdict is 0, whoever wrote `y`. -/
theorem posterior_settled_wrong (a b : ℝ) : posterior 0 a b = 0 := by
  simp [posterior]

/-- **Proposition 3.** When assistants in the data give `y` more often when it is right, a shown answer moves the
verdict above the base rate. -/
theorem posterior_gt_prior {p a b : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hb : 0 < b) (hab : b < a) :
    p < posterior p a b := by
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  have hden : 0 < p * a + (1 - p) * b := by nlinarith
  rw [posterior, lt_div_iff₀ hden]
  nlinarith [mul_pos (mul_pos hp0 h1p) (sub_pos.mpr hab)]

end SelfReport
