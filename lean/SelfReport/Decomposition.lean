import SelfReport.Diagonal

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# The total effect and its two parts (equation (1); Appendix B.3)

Moving from words with context state `c` to words with context state `c'` changes the reply by
`TE = IE + DE` (`TE_eq_IE_add_DE`). An edit of the words identifies `TE` (`TE_identified_by_edit`). A reply that
recomputes has `TE = DE`, which can take any value (`recomputing_any_TE`), and a reply that reads can have `TE = 0`
(`reading_zero_TE`). Copies between ordinary runs identify both parts (`copy_identifies_parts`). The rest are the sign facts of Appendix B.3, item 3, for real numbers `a = IE` and `b = DE`.
-/

namespace SelfReport

variable {C H : Type*}

/-- The total effect of an edit of the words, from context state `c` to `c'`. -/
def TE (φ : C → H) (ψ : C → H → ℝ) (c c' : C) : ℝ := ψ c' (φ c') - ψ c (φ c)

/-- The direct effect: the reply's change when the words change and the states at the answer are kept. -/
def DE (φ : C → H) (ψ : C → H → ℝ) (c c' : C) : ℝ := ψ c' (φ c') - ψ c (φ c')

/-- **Equation (1).** `TE = IE + DE`. -/
theorem TE_eq_IE_add_DE (φ : C → H) (ψ : C → H → ℝ) (c c' : C) :
    TE φ ψ c c' = IE φ ψ c (φ c') + DE φ ψ c c' := by
  simp only [TE, IE, DE]; ring

/-- Both end points of `TE` lie on `D`, so an edit identifies it: replies that agree on `D` have the same `TE`. -/
theorem TE_identified_by_edit (φ : C → H) (C₀ : Set C) {ψ₁ ψ₂ : C → H → ℝ}
    (h : ∀ p ∈ diagonal φ C₀, ψ₁ p.1 p.2 = ψ₂ p.1 p.2) {c c' : C} (hc : c ∈ C₀) (hc' : c' ∈ C₀) :
    TE φ ψ₁ c c' = TE φ ψ₂ c c' := by
  simp only [TE, h (c, φ c) ⟨hc, rfl⟩, h (c', φ c') ⟨hc', rfl⟩]

/-- A reply with no indirect effect has `TE = DE`. -/
theorem TE_eq_DE_of_IE_zero (φ : C → H) (ψ : C → H → ℝ) (c c' : C) (h : IE φ ψ c (φ c') = 0) :
    TE φ ψ c c' = DE φ ψ c c' := by
  rw [TE_eq_IE_add_DE, h, zero_add]

/-- A reply that recomputes can have any total effect: for `c ≠ c'` and any `t` there is a reply with no indirect
effect anywhere and `TE = t`. -/
theorem recomputing_any_TE (φ : C → H) {c c' : C} (hcc : c ≠ c') (t : ℝ) :
    ∃ ψ : C → H → ℝ, (∀ a h', IE φ ψ a h' = 0) ∧ TE φ ψ c c' = t := by
  classical
  refine ⟨fun a _ => if a = c' then t else 0, fun a h' => by simp [IE], ?_⟩
  simp [TE, hcc]

/-- A reply that reads can have `TE = 0`: `ψ(c, h) = f h - f (φ c)` is zero on `D`, and its indirect effect is
`f (φ c') - f (φ c)`, nonzero whenever `f` separates the two states. -/
theorem reading_zero_TE (φ : C → H) (f : H → ℝ) (c c' : C) :
    TE φ (fun a h => f h - f (φ a)) c c' = 0 ∧
      IE φ (fun a h => f h - f (φ a)) c (φ c') = f (φ c') - f (φ c) := by
  constructor <;> simp [TE, IE]

/-- A copy identifies both parts: replies with the same copy evidence, which includes the ordinary runs, have the same
`IE` and `DE` for every reachable pair. -/
theorem copy_identifies_parts (φ : C → H) (C₀ : Set C) {ψ χ : C → H → ℝ}
    (hev : copyEvidence φ C₀ χ = copyEvidence φ C₀ ψ) {c c' : C} (hc : c ∈ C₀) (hc' : c' ∈ C₀) :
    IE φ χ c (φ c') = IE φ ψ c (φ c') ∧ DE φ χ c c' = DE φ ψ c c' := by
  have h1 := congrFun hev (⟨c, hc⟩, ⟨c', hc'⟩)
  have h2 := congrFun hev (⟨c', hc'⟩, ⟨c', hc'⟩)
  simp only [copyEvidence, Prod.mk.injEq] at h1 h2
  exact ⟨by simp only [IE, h1.1, h1.2], by simp only [DE, h1.1, h2.1]⟩

/-- If the two parts share a sign, `|TE| = |IE| + |DE|`. -/
theorem abs_add_of_same_sign {a b : ℝ} (h : 0 ≤ a * b) : |a + b| = |a| + |b| := by
  rcases mul_nonneg_iff.mp h with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · rw [abs_of_nonneg ha, abs_of_nonneg hb, abs_of_nonneg (add_nonneg ha hb)]
  · rw [abs_of_nonpos ha, abs_of_nonpos hb, abs_of_nonpos (add_nonpos ha hb)]; ring

/-- If the two parts share a sign, `|IE| ≤ |TE|`. -/
theorem abs_IE_le_abs_TE {a b : ℝ} (h : 0 ≤ a * b) : |a| ≤ |a + b| := by
  rw [abs_add_of_same_sign h]; exact le_add_of_nonneg_right (abs_nonneg b)

/-- **Section 2.2.** `|IE|` can exceed `|TE|` only when `IE` and `DE` have opposite signs. -/
theorem opposite_of_abs_TE_lt {a b : ℝ} (h : |a + b| < |a|) : a * b < 0 := by
  by_contra hn
  exact absurd (abs_IE_le_abs_TE (not_lt.mp hn)) (not_le.mpr h)

/-- With strictly opposite signs, `|TE| = ||IE| - |DE||`. -/
theorem abs_add_of_opposite {a b : ℝ} (h : a * b < 0) : |a + b| = |(|a| - |b|)| := by
  rcases mul_neg_iff.mp h with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · rw [abs_of_pos ha, abs_of_neg hb]; congr 1; ring
  · rw [abs_of_neg ha, abs_of_pos hb, ← abs_neg]; congr 1; ring

/-- With strictly opposite signs, `|TE| < |IE|` exactly when `|DE| < 2 |IE|`. -/
theorem abs_TE_lt_iff_of_opposite {a b : ℝ} (h : a * b < 0) : |a + b| < |a| ↔ |b| < 2 * |a| := by
  rcases mul_neg_iff.mp h with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · rw [abs_of_pos ha, abs_of_neg hb]
    constructor
    · intro h'; cases abs_cases (a + b) <;> linarith
    · intro h'; rw [abs_lt]; constructor <;> linarith
  · rw [abs_of_neg ha, abs_of_pos hb]
    constructor
    · intro h'; cases abs_cases (a + b) <;> linarith
    · intro h'; rw [abs_lt]; constructor <;> linarith

/-- With strictly opposite signs, `TE = 0` exactly when `DE = -IE`. -/
theorem TE_zero_iff {a b : ℝ} : a + b = 0 ↔ b = -a := by
  constructor <;> intro h <;> linarith

/-- With strictly opposite signs, `|IE| < |TE|` exactly when `2 |IE| < |DE|`, so `TE` then bounds `IE` in neither
direction. -/
theorem abs_lt_abs_TE_iff_of_opposite {a b : ℝ} (h : a * b < 0) : |a| < |a + b| ↔ 2 * |a| < |b| := by
  rcases mul_neg_iff.mp h with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · rw [abs_of_pos ha, abs_of_neg hb]
    constructor
    · intro h'; cases abs_cases (a + b) <;> linarith
    · intro h'; rw [abs_of_neg (by linarith : a + b < 0)]; linarith
  · rw [abs_of_neg ha, abs_of_pos hb]
    constructor
    · intro h'; cases abs_cases (a + b) <;> linarith
    · intro h'; rw [abs_of_pos (by linarith : 0 < a + b)]; linarith

/-- **The share.** When the two parts share a sign, `IE / TE` lies in `[0, 1]`. -/
theorem share_mem_Icc {a b : ℝ} (h : 0 ≤ a * b) : 0 ≤ a / (a + b) ∧ a / (a + b) ≤ 1 := by
  by_cases hab : a + b = 0
  · simp [hab]
  rcases mul_nonneg_iff.mp h with ⟨ha, hb⟩ | ⟨ha, hb⟩
  · have hpos : 0 < a + b := lt_of_le_of_ne (add_nonneg ha hb) (Ne.symm hab)
    exact ⟨div_nonneg ha hpos.le, (div_le_one hpos).mpr (by linarith)⟩
  · have hneg : a + b < 0 := lt_of_le_of_ne (add_nonpos ha hb) hab
    exact ⟨div_nonneg_of_nonpos ha hneg.le, (div_le_one_of_neg hneg).mpr (by linarith)⟩

end SelfReport
