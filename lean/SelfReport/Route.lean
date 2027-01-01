import SelfReport.Decomposition

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# The evaluation route and what a copy moves (Definition 2, Proposition 1; Appendices B.6 and B.7)

A reply follows the evaluation route (`Route`) if it depends on the states at the answer only through the evaluation
`ℓ_P = L h` they hold, and its law is `σ(ℓ_q) A₁ + (1 - σ(ℓ_q)) A₀` with `ℓ_q = G(ℓ_P, ℓ_W)`.

Proposition 1: (a) a source with the same evaluation moves nothing (`copy_no_move`); (b) the verdict's log-odds move
by `G(ℓ', ℓ) - G(ℓ, ℓ)` (`verdict_IE`), an edit moves them by `ℓ' - ℓ` (`verdict_TE`), the move has the sign of
`ℓ' - ℓ` or is zero (`IE_nonneg_of_le`, `IE_nonpos_of_le`), lies between the two diagonal values (`copy_between`), and
its share is a slope in `[0, 1]` (`share_mem_Icc_route`); monotonicity alone puts the share of the total effect in
`[0, 1]` (`share_mem_Icc_monotone`); a source moves the verdict no further than its evaluation differs
(`abs_IE_le_route`); on ordinary runs the reply does not depend on `G` (`law_ordinary`); (c) the probability of any
reply moves by `[σ(ℓ_q^copy) - σ(ℓ_q)] [A₁ - A₀]` (`copy_moves`), and the source enters only through its evaluation
(`copy_through_evaluation`).

Appendix B.7: the linear route has share `λ` for every source (`linear_share`); when the two evaluations disagree, the
share can exceed 1 (`share_gt_one_of_opposite`, `linear_example`) and a source with the same words' evaluation can still
move the verdict (`linear_same_words_moves`), both derived without the agreement of the two evaluations
(`linear_disagree`); a route whose slope is constant among right evaluations and larger among wrong ones gives every
wrong source a larger share than every right one (`kink_share_right`, `kink_share_wrong`), and such routes exist
(`kinkG_diag`, `kinkG_mono_left`, `kinkG_mono_right`); under the copy the weight on the account of a wrong answer does not fall,
and rises unless `G(·, ℓ)` is constant on `[ℓ', ℓ]` (`account_weight`).
-/

namespace SelfReport

open Real

/-- The logistic function `σ`. -/
noncomputable def logistic (x : ℝ) : ℝ := 1 / (1 + exp (-x))

/-- The log-odds of a probability. -/
noncomputable def logit (p : ℝ) : ℝ := log (p / (1 - p))

theorem logistic_pos (x : ℝ) : 0 < logistic x := by unfold logistic; positivity

theorem one_sub_logistic (x : ℝ) : 1 - logistic x = exp (-x) / (1 + exp (-x)) := by
  unfold logistic; field_simp; ring

theorem logit_logistic (x : ℝ) : logit (logistic x) = x := by
  have h : logistic x / (1 - logistic x) = exp x := by
    rw [one_sub_logistic]; unfold logistic
    rw [div_div_div_cancel_right₀ (by positivity), exp_neg, one_div, inv_inv]
  rw [logit, h, log_exp]

theorem logistic_strictMono : StrictMono logistic := by
  intro a b hab
  unfold logistic
  exact one_div_lt_one_div_of_lt (by positivity) (by linarith [exp_lt_exp.mpr (neg_lt_neg hab)])

section Generic

variable {G : ℝ → ℝ → ℝ} {b ℓ ℓ' : ℝ}

/-- The copy's move has the sign of `ℓ' - ℓ`: nonnegative when `ℓ ≤ ℓ'`. -/
theorem IE_nonneg_of_le (h1 : ∀ y, Monotone fun x => G x y) (h : ℓ ≤ ℓ') : 0 ≤ G ℓ' ℓ - G ℓ ℓ :=
  sub_nonneg.mpr (h1 ℓ h)

/-- The copy's move has the sign of `ℓ' - ℓ`: nonpositive when `ℓ' ≤ ℓ`. -/
theorem IE_nonpos_of_le (h1 : ∀ y, Monotone fun x => G x y) (h : ℓ' ≤ ℓ) : G ℓ' ℓ - G ℓ ℓ ≤ 0 :=
  sub_nonpos.mpr (h1 ℓ h)

/-- `G(ℓ', ℓ)` lies between `G(ℓ, ℓ) = b + ℓ` and `G(ℓ', ℓ') = b + ℓ'`. -/
theorem copy_between (h1 : ∀ y, Monotone fun x => G x y) (h2 : ∀ x, Monotone (G x)) (hd : ∀ x, G x x = b + x) :
    min (b + ℓ) (b + ℓ') ≤ G ℓ' ℓ ∧ G ℓ' ℓ ≤ max (b + ℓ) (b + ℓ') := by
  rcases le_total ℓ ℓ' with h | h
  · have l := h1 ℓ h; have r := h2 ℓ' h
    simp only [hd] at l r
    exact ⟨min_le_left _ _ |>.trans l, r.trans (le_max_right _ _)⟩
  · have l := h2 ℓ' h; have r := h1 ℓ h
    simp only [hd] at l r
    exact ⟨min_le_right _ _ |>.trans l, r.trans (le_max_left _ _)⟩

/-- **Proposition 1 (b).** The share, the slope of `G` in its first argument between `ℓ` and `ℓ'`, lies in `[0, 1]`. -/
theorem share_mem_Icc_route (h1 : ∀ y, Monotone fun x => G x y) (h2 : ∀ x, Monotone (G x))
    (hd : ∀ x, G x x = b + x) : 0 ≤ (G ℓ' ℓ - G ℓ ℓ) / (ℓ' - ℓ) ∧ (G ℓ' ℓ - G ℓ ℓ) / (ℓ' - ℓ) ≤ 1 := by
  rcases lt_trichotomy ℓ ℓ' with h | h | h
  · have l := h1 ℓ h.le; have r := h2 ℓ' h.le
    simp only [hd] at l r ⊢
    have hp : 0 < ℓ' - ℓ := sub_pos.mpr h
    exact ⟨div_nonneg (by linarith) hp.le, (div_le_one hp).mpr (by linarith)⟩
  · simp [h]
  · have l := h1 ℓ h.le; have r := h2 ℓ' h.le
    simp only [hd] at l r ⊢
    have hn : ℓ' - ℓ < 0 := sub_neg.mpr h
    exact ⟨div_nonneg_of_nonpos (by linarith) hn.le, (div_le_one_of_neg hn).mpr (by linarith)⟩

/-- **Monotonicity alone.** For any `G` nondecreasing in each argument, the copy's share of the total effect,
`(G(ℓ', ℓ) - G(ℓ, ℓ)) / (G(ℓ', ℓ') - G(ℓ, ℓ))`, lies in `[0, 1]`; the unit slope on the diagonal only makes it a slope
of `G`. -/
theorem share_mem_Icc_monotone (h1 : ∀ y, Monotone fun x => G x y) (h2 : ∀ x, Monotone (G x)) :
    0 ≤ (G ℓ' ℓ - G ℓ ℓ) / (G ℓ' ℓ' - G ℓ ℓ) ∧ (G ℓ' ℓ - G ℓ ℓ) / (G ℓ' ℓ' - G ℓ ℓ) ≤ 1 := by
  rcases le_total ℓ ℓ' with h | h
  · have l : G ℓ ℓ ≤ G ℓ' ℓ := h1 ℓ h
    have r : G ℓ' ℓ ≤ G ℓ' ℓ' := h2 ℓ' h
    rcases (sub_nonneg.mpr (l.trans r)).lt_or_eq with hp | hp
    · exact ⟨div_nonneg (by linarith) hp.le, (div_le_one hp).mpr (by linarith)⟩
    · simp [← hp]
  · have l : G ℓ' ℓ ≤ G ℓ ℓ := h1 ℓ h
    have r : G ℓ' ℓ' ≤ G ℓ' ℓ := h2 ℓ' h
    rcases (sub_nonpos.mpr (r.trans l)).lt_or_eq with hn | hn
    · exact ⟨div_nonneg_of_nonpos (by linarith) hn.le, (div_le_one_of_neg hn).mpr (by linarith)⟩
    · simp [hn]

/-- A source moves the verdict no further than its evaluation differs from the base run's. -/
theorem abs_IE_le_route (h1 : ∀ y, Monotone fun x => G x y) (h2 : ∀ x, Monotone (G x))
    (hd : ∀ x, G x x = b + x) : |G ℓ' ℓ - G ℓ ℓ| ≤ |ℓ' - ℓ| := by
  rcases le_total ℓ ℓ' with h | h
  · have l := h1 ℓ h; have r := h2 ℓ' h
    simp only [hd] at l r ⊢
    rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith
  · have l := h1 ℓ h; have r := h2 ℓ' h
    simp only [hd] at l r ⊢
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith

end Generic

/-- **Definition 2 (The evaluation route).** The evaluation held at the answer is `L h`; the one computed from the
words is `ℓW c`; they agree on ordinary runs. The reply's law mixes the model's accounts of a right and of a wrong
answer, computed from the words, with weight `σ(G(ℓ_P, ℓ_W))`. -/
structure Route (C H T : Type*) where
  φ : C → H
  L : H → ℝ
  ℓW : C → ℝ
  consistent : ∀ c, L (φ c) = ℓW c
  G : ℝ → ℝ → ℝ
  b : ℝ
  mono_left : ∀ y, Monotone fun x => G x y
  mono_right : ∀ x, Monotone (G x)
  diag : ∀ x, G x x = b + x
  A₁ : C → T → ℝ
  A₀ : C → T → ℝ

namespace Route

variable {C H T : Type*} (R : Route C H T)

/-- `ℓ_q = G(ℓ_P, ℓ_W)` in a run with context state `c` and states `h` at the answer. -/
def level (c : C) (h : H) : ℝ := R.G (R.L h) (R.ℓW c)

/-- The reply's law. -/
noncomputable def law (c : C) (h : H) (t : T) : ℝ :=
  logistic (R.level c h) * R.A₁ c t + (1 - logistic (R.level c h)) * R.A₀ c t

theorem level_ordinary (c : C) : R.level c (R.φ c) = R.b + R.ℓW c := by
  simp [level, R.consistent, R.diag]

/-- The copy replaces `ℓ_P` with the source's evaluation and keeps `ℓ_W`. -/
theorem level_copy (c c' : C) : R.level c (R.φ c') = R.G (R.ℓW c') (R.ℓW c) := by
  simp [level, R.consistent]

/-- On ordinary runs the reply does not depend on `G`: every `G` the definition allows gives the same replies. -/
theorem law_ordinary (c : C) (t : T) :
    R.law c (R.φ c) t = logistic (R.b + R.ℓW c) * R.A₁ c t + (1 - logistic (R.b + R.ℓW c)) * R.A₀ c t := by
  simp [law, level_ordinary]

/-- **Proposition 1 (a).** If `ℓ' = ℓ`, the reply does not move. -/
theorem copy_no_move (c c' : C) (h : R.ℓW c' = R.ℓW c) : R.law c (R.φ c') = R.law c (R.φ c) := by
  funext t
  simp only [law, level_copy, h, R.diag]

/-- If the data's verdicts state `k`, the verdict's log-odds of "right" are `ℓ_q`. -/
theorem verdict_logit (right : T) (h₁ : ∀ c, R.A₁ c right = 1) (h₀ : ∀ c, R.A₀ c right = 0) (c : C) (h : H) :
    logit (R.law c h right) = R.level c h := by
  simp [law, h₁, h₀, logit_logistic]

/-- **Proposition 1 (b).** The copy moves the verdict's log-odds by `G(ℓ', ℓ) - G(ℓ, ℓ)`. -/
theorem verdict_IE (right : T) (h₁ : ∀ c, R.A₁ c right = 1) (h₀ : ∀ c, R.A₀ c right = 0) (c c' : C) :
    logit (R.law c (R.φ c') right) - logit (R.law c (R.φ c) right) =
      R.G (R.ℓW c') (R.ℓW c) - R.G (R.ℓW c) (R.ℓW c) := by
  rw [R.verdict_logit right h₁ h₀, R.verdict_logit right h₁ h₀, level_copy, level_copy]

/-- **Proposition 1 (b).** An edit from the base words to the source's moves the verdict by `ℓ' - ℓ`. -/
theorem verdict_TE (right : T) (h₁ : ∀ c, R.A₁ c right = 1) (h₀ : ∀ c, R.A₀ c right = 0) (c c' : C) :
    logit (R.law c' (R.φ c') right) - logit (R.law c (R.φ c) right) = R.ℓW c' - R.ℓW c := by
  rw [R.verdict_logit right h₁ h₀, R.verdict_logit right h₁ h₀, level_ordinary, level_ordinary]; ring

/-- **Proposition 1 (b).** The verdict's share `IE / TE` lies in `[0, 1]`. -/
theorem verdict_share (right : T) (h₁ : ∀ c, R.A₁ c right = 1) (h₀ : ∀ c, R.A₀ c right = 0) (c c' : C) :
    0 ≤ (logit (R.law c (R.φ c') right) - logit (R.law c (R.φ c) right)) /
        (logit (R.law c' (R.φ c') right) - logit (R.law c (R.φ c) right)) ∧
      (logit (R.law c (R.φ c') right) - logit (R.law c (R.φ c) right)) /
        (logit (R.law c' (R.φ c') right) - logit (R.law c (R.φ c) right)) ≤ 1 := by
  rw [R.verdict_IE right h₁ h₀, R.verdict_TE right h₁ h₀]
  exact share_mem_Icc_route R.mono_left R.mono_right R.diag

/-- **Proposition 1 (c).** The probability of any reply moves by `[σ(ℓ_q^copy) - σ(ℓ_q)] [A₁(t) - A₀(t)]`. -/
theorem copy_moves (c c' : C) (t : T) :
    R.law c (R.φ c') t - R.law c (R.φ c) t =
      (logistic (R.G (R.ℓW c') (R.ℓW c)) - logistic (R.G (R.ℓW c) (R.ℓW c))) * (R.A₁ c t - R.A₀ c t) := by
  simp only [law, level_copy]; ring

/-- **Proposition 1 (c).** The source enters only through its evaluation: two sources with the same evaluation give the
same reply under the copy. -/
theorem copy_through_evaluation (c c' c'' : C) (h : R.ℓW c' = R.ℓW c'') :
    R.law c (R.φ c') = R.law c (R.φ c'') := by
  funext t; simp only [law, level_copy, h]

end Route

/-- The linear route `G(ℓ_P, ℓ_W) = b + λ ℓ_P + (1 - λ) ℓ_W`. -/
def linearG (b lam : ℝ) : ℝ → ℝ → ℝ := fun x y => b + lam * x + (1 - lam) * y

theorem linearG_diag (b lam x : ℝ) : linearG b lam x x = b + x := by simp only [linearG]; ring

theorem linearG_mono_left {b lam : ℝ} (h : 0 ≤ lam) (y : ℝ) : Monotone fun x => linearG b lam x y :=
  fun _ _ hxy => by simp only [linearG]; nlinarith

theorem linearG_mono_right {b lam : ℝ} (h : lam ≤ 1) (x : ℝ) : Monotone (linearG b lam x) :=
  fun _ _ hxy => by simp only [linearG]; nlinarith

/-- **The linear route** has share `λ` for every source. -/
theorem linear_share (b lam : ℝ) {ℓ ℓ' : ℝ} (h : ℓ' ≠ ℓ) :
    (linearG b lam ℓ' ℓ - linearG b lam ℓ ℓ) / (ℓ' - ℓ) = lam := by
  have : ℓ' - ℓ ≠ 0 := sub_ne_zero.mpr h
  simp only [linearG]; field_simp; ring

/-- When the parts have strictly opposite signs and the direct one is the smaller, the share exceeds 1. -/
theorem share_gt_one_of_opposite {a d : ℝ} (h : a * d < 0) (hs : |d| < |a|) : 1 < a / (a + d) := by
  rcases mul_neg_iff.mp h with ⟨ha, hd⟩ | ⟨ha, hd⟩
  · rw [abs_of_neg hd, abs_of_pos ha] at hs
    exact (one_lt_div (by linarith)).mpr (by linarith)
  · rw [abs_of_pos hd, abs_of_neg ha] at hs
    exact (one_lt_div_of_neg (by linarith)).mpr (by linarith)

/-- **When the two evaluations disagree**, under the linear route the copy moves the verdict by `λ dP` and an edit by
`λ dP + (1 - λ) dW`; with `λ = 1/2`, `dP = 2` and `dW = -1` the share is 2. -/
theorem linear_example : (1 / 2 : ℝ) * 2 / ((1 / 2) * 2 + (1 - 1 / 2) * (-1)) = 2 := by norm_num

/-- A source whose words give the same evaluation (`dW = 0`) still moves the verdict under the copy if `λ ≠ 0`. -/
theorem linear_same_words_moves {lam dP : ℝ} (hl : lam ≠ 0) (hP : dP ≠ 0) : lam * dP + (1 - lam) * 0 ≠ 0 := by
  simpa using mul_ne_zero hl hP

/-- **When the two evaluations disagree.** Without `L(φ c) = ℓ_W(c)`, under the linear route the copy moves the
verdict by `λ` times the change in the evaluation held at the answer, and an edit adds `1 - λ` times the change in the
other. -/
theorem linear_disagree (b lam : ℝ) {C H : Type*} (φ : C → H) (L : H → ℝ) (ℓW : C → ℝ) (c c' : C) :
    linearG b lam (L (φ c')) (ℓW c) - linearG b lam (L (φ c)) (ℓW c) = lam * (L (φ c') - L (φ c)) ∧
      linearG b lam (L (φ c')) (ℓW c') - linearG b lam (L (φ c)) (ℓW c) =
        lam * (L (φ c') - L (φ c)) + (1 - lam) * (ℓW c' - ℓW c) := by
  constructor <;> simp only [linearG] <;> ring

/-- **The shape of the route.** If `G(·, ℓ)` has slope `λ` among right evaluations (`x ≥ 0`), every source whose answer
is also right moves the verdict by exactly the fraction `λ`. -/
theorem kink_share_right {G : ℝ → ℝ → ℝ} {lam ℓ ℓ'' : ℝ} (hR : ∀ x, 0 ≤ x → G x ℓ = G 0 ℓ + lam * x)
    (hℓ : 0 ≤ ℓ) (hℓ'' : 0 ≤ ℓ'') (hne : ℓ'' ≠ ℓ) : (G ℓ'' ℓ - G ℓ ℓ) / (ℓ'' - ℓ) = lam := by
  rw [hR ℓ'' hℓ'', hR ℓ hℓ]
  have : ℓ'' - ℓ ≠ 0 := sub_ne_zero.mpr hne
  field_simp; ring

/-- **The shape of the route.** If moreover `G(·, ℓ)` rises faster than `λ` among wrong evaluations (`x < 0`), every
source whose answer is wrong moves the verdict by a larger fraction than `λ`. -/
theorem kink_share_wrong {G : ℝ → ℝ → ℝ} {lam ℓ ℓ' : ℝ} (hR : ∀ x, 0 ≤ x → G x ℓ = G 0 ℓ + lam * x)
    (hW : ∀ x, x < 0 → lam * (-x) < G 0 ℓ - G x ℓ) (hℓ : 0 ≤ ℓ) (hℓ' : ℓ' < 0) :
    lam < (G ℓ' ℓ - G ℓ ℓ) / (ℓ' - ℓ) := by
  have hden : ℓ' - ℓ < 0 := by linarith
  rw [lt_div_iff_of_neg hden, hR ℓ hℓ]
  have := hW ℓ' hℓ'
  nlinarith

/-- A route with slope `λR` among right evaluations and `λW` among wrong ones:
`G(x, y) = b + y + h x - h y` with `h x = λR x` for `x ≥ 0` and `λW x` for `x < 0`. -/
noncomputable def kink (lR lW x : ℝ) : ℝ := if 0 ≤ x then lR * x else lW * x

noncomputable def kinkG (b lR lW : ℝ) : ℝ → ℝ → ℝ := fun x y => b + y + kink lR lW x - kink lR lW y

theorem kinkG_diag (b lR lW x : ℝ) : kinkG b lR lW x x = b + x := by simp only [kinkG]; ring

/-- The kinked route meets the hypotheses of `kink_share_right` and `kink_share_wrong` with `λ = λR` when `λR < λW`. -/
theorem kinkG_slopes (b lR lW ℓ : ℝ) :
    (∀ x, 0 ≤ x → kinkG b lR lW x ℓ = kinkG b lR lW 0 ℓ + lR * x) ∧
      (lR < lW → ∀ x, x < 0 → lR * (-x) < kinkG b lR lW 0 ℓ - kinkG b lR lW x ℓ) := by
  constructor
  · intro x hx
    have h1 : kink lR lW x = lR * x := by simp [kink, hx]
    have h0 : kink lR lW 0 = 0 := by simp [kink]
    simp only [kinkG, h1, h0]; ring
  · intro hlt x hx
    have h1 : kink lR lW x = lW * x := by simp [kink, not_le.mpr hx]
    have h0 : kink lR lW 0 = 0 := by simp [kink]
    simp only [kinkG, h1, h0]
    nlinarith

theorem kinkG_mono_left {b lR lW : ℝ} (hR : 0 ≤ lR) (hW : 0 ≤ lW) (y : ℝ) :
    Monotone fun x => kinkG b lR lW x y := by
  intro x x' hxx
  simp only [kinkG, kink]
  split_ifs <;> nlinarith

theorem kinkG_mono_right {b lR lW : ℝ} (hR : lR ≤ 1) (hW : lW ≤ 1) (x : ℝ) : Monotone (kinkG b lR lW x) := by
  intro y y' hyy
  simp only [kinkG, kink]
  split_ifs <;> nlinarith

/-- **Which account the explanation gives.** If `ℓ' ≤ ℓ`, the weight on the account of a wrong answer does not fall
under the copy, and it rises exactly unless `G(·, ℓ)` is constant on `[ℓ', ℓ]`. -/
theorem account_weight {G : ℝ → ℝ → ℝ} (h1 : ∀ y, Monotone fun x => G x y) {ℓ ℓ' : ℝ} (h : ℓ' ≤ ℓ) :
    1 - logistic (G ℓ ℓ) ≤ 1 - logistic (G ℓ' ℓ) ∧
      (1 - logistic (G ℓ ℓ) < 1 - logistic (G ℓ' ℓ) ↔ ¬ ∀ x ∈ Set.Icc ℓ' ℓ, G x ℓ = G ℓ ℓ) := by
  have hle : G ℓ' ℓ ≤ G ℓ ℓ := h1 ℓ h
  refine ⟨sub_le_sub_left (logistic_strictMono.monotone hle) 1, ?_⟩
  rw [sub_lt_sub_iff_left, logistic_strictMono.lt_iff_lt]
  constructor
  · intro hlt hc
    have := hc ℓ' ⟨le_refl _, h⟩
    linarith
  · intro hnc
    by_contra hnl
    have heq : G ℓ' ℓ = G ℓ ℓ := le_antisymm hle (not_lt.mp hnl)
    exact hnc fun x hx => le_antisymm (h1 ℓ hx.2) (heq.symm.le.trans (h1 ℓ hx.1))

end SelfReport
