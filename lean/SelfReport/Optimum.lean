import Mathlib

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# The optimal reply (equation (2); Appendix B.6)

On a finite set of replies, the expected log loss under the data's distribution `p` is smallest at `g = p`
(Gibbs' inequality, `gibbs`), and only there (`gibbs_eq`). Off the support of the data the loss does not constrain
`g` (`loss_off_support`). By total probability over whether the answer is right, the data's distribution is the
mixture of equation (2) (`total_probability`), and if the data's verdicts state `k`, the optimal probability of
"right" is the probability that the answer is right (`optimal_verdict`).
-/

namespace SelfReport

open Real Finset

variable {T : Type*} [Fintype T]

/-- One term of Gibbs' inequality: `p (log g - log p) ≤ g - p`, from `log x ≤ x - 1`. -/
theorem gibbs_term {p g : ℝ} (hp : 0 ≤ p) (hg : 0 ≤ g) (hpos : 0 < p → 0 < g) :
    p * (log g - log p) ≤ g - p := by
  rcases hp.lt_or_eq with hp | hp
  · have hg' := hpos hp
    have h := log_le_sub_one_of_pos (div_pos hg' hp)
    rw [log_div hg'.ne' hp.ne'] at h
    calc p * (log g - log p) ≤ p * (g / p - 1) := mul_le_mul_of_nonneg_left h hp.le
      _ = g - p := by field_simp
  · subst hp; simp [hg]

/-- **Gibbs' inequality.** The expected log loss `-∑ p log g` is at least `-∑ p log p`, for any distribution `g` that
is positive wherever `p` is. -/
theorem gibbs (p g : T → ℝ) (hp : ∀ t, 0 ≤ p t) (hg : ∀ t, 0 ≤ g t) (hsp : ∑ t, p t = 1) (hsg : ∑ t, g t = 1)
    (hpos : ∀ t, 0 < p t → 0 < g t) : -∑ t, p t * log (p t) ≤ -∑ t, p t * log (g t) := by
  have h : ∑ t, p t * (log (g t) - log (p t)) ≤ ∑ t, (g t - p t) :=
    sum_le_sum fun t _ => gibbs_term (hp t) (hg t) (hpos t)
  rw [sum_sub_distrib, hsp, hsg, sub_self] at h
  simp only [mul_sub, sum_sub_distrib] at h
  linarith

/-- **Gibbs' inequality, the equality case.** The loss reaches its minimum only at `g = p`. -/
theorem gibbs_eq (p g : T → ℝ) (hp : ∀ t, 0 ≤ p t) (hg : ∀ t, 0 ≤ g t) (hsp : ∑ t, p t = 1) (hsg : ∑ t, g t = 1)
    (hpos : ∀ t, 0 < p t → 0 < g t) (heq : ∑ t, p t * log (g t) = ∑ t, p t * log (p t)) : g = p := by
  have hd : ∀ t, 0 ≤ (g t - p t) - p t * (log (g t) - log (p t)) :=
    fun t => sub_nonneg.mpr (gibbs_term (hp t) (hg t) (hpos t))
  have hsum : ∑ t, ((g t - p t) - p t * (log (g t) - log (p t))) = 0 := by
    simp only [sum_sub_distrib, mul_sub]
    rw [hsp, hsg, heq]; ring
  have hz := (sum_eq_zero_iff_of_nonneg fun t _ => hd t).mp hsum
  funext t
  have ht := hz t (mem_univ t)
  rcases (hp t).lt_or_eq with hpt | hpt
  · have hgt := hpos t hpt
    by_contra hne
    have hr : g t / p t ≠ 1 := fun h => hne ((div_eq_one_iff_eq hpt.ne').mp h)
    have hl := log_lt_sub_one_of_pos (div_pos hgt hpt) hr
    rw [log_div hgt.ne' hpt.ne'] at hl
    have hm := mul_lt_mul_of_pos_left hl hpt
    have he : p t * (g t / p t - 1) = g t - p t := by field_simp
    linarith
  · rw [← hpt] at ht ⊢
    simpa using ht

omit [Fintype T] in
/-- **Off the support.** The expected loss over contexts, weighted by the data, does not change when the reply
distribution changes only at contexts of weight zero. -/
theorem loss_off_support {X : Type*} [Fintype X] (wt : X → ℝ) (ℓ : X → (T → ℝ) → ℝ) (g g' : X → T → ℝ)
    (h : ∀ x, wt x ≠ 0 → g x = g' x) : ∑ x, wt x * ℓ x (g x) = ∑ x, wt x * ℓ x (g' x) := by
  refine sum_congr rfl fun x _ => ?_
  by_cases hx : wt x = 0
  · simp [hx]
  · rw [h x hx]

/-- **Equation (2), total probability.** For the data's joint law `J k t` of whether the answer is right and the
reply, given the words, the answer and the question, `P(t) = ∑ₖ P(k) P(t | k)`. -/
theorem total_probability (J : Bool → T → ℝ) (hJ : ∀ k t, 0 ≤ J k t) (t : T) :
    ∑ k, (∑ s, J k s) * (J k t / ∑ s, J k s) = ∑ k, J k t := by
  refine sum_congr rfl fun k _ => ?_
  by_cases h : ∑ s, J k s = 0
  · have : J k t = 0 := (sum_eq_zero_iff_of_nonneg fun s _ => hJ k s).mp h t (mem_univ t)
    simp [h, this]
  · field_simp

/-- **The optimal verdict.** If the data's verdicts state whether the answer is right, the optimal probability of the
reply "right" is the data's probability that the answer is right. -/
theorem optimal_verdict (J : Bool → T → ℝ) (right : T) (h₁ : J true right = ∑ s, J true s)
    (h₀ : J false right = 0) : ∑ k, J k right = ∑ s, J true s := by
  simp [h₁, h₀]

end SelfReport
