import SelfReport.Basic

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Gradients (Appendix B.2)

A gradient of the reply with respect to the states at the answer is the limit of the indirect effect of a small step
(`gradient_eq_limit_IE`), so it asks for the reply off `D`. It tells the twins apart (`fderiv_recomputingTwin`,
`hasFDerivAt_readingTwin`). Along the difference between two runs' states it gives the copy's indirect effect where the
reply is affine on the segment between them (`gradient_eq_IE_of_affine`), and elsewhere either can vanish while the
other does not (`IE_zero_gradient_not`, `gradient_zero_IE_not`).
-/

namespace SelfReport

open Filter Topology

variable {C H : Type*} [NormedAddCommGroup H] [NormedSpace ℝ H]

/-- The recomputing twin has gradient zero in the states at the answer. -/
theorem fderiv_recomputingTwin (φ : C → H) (ψ : C → H → ℝ) (c : C) (h : H) :
    fderiv ℝ (recomputingTwin φ ψ c) h = 0 :=
  fderiv_const_apply (ψ c (φ c))

/-- The reading twin has gradient `ε ∇f`. -/
theorem hasFDerivAt_readingTwin (φ : C → H) (ψ : C → H → ℝ) (ε : ℝ) {f : H → ℝ} {L : H →L[ℝ] ℝ} (c : C) {h : H}
    (hf : HasFDerivAt f L h) : HasFDerivAt (readingTwin φ ψ ε f c) (ε • L) h := by
  exact ((hf.sub_const (f (φ c))).const_mul ε).const_add (ψ c (φ c))

/-- **The gradient is a limit of indirect effects.** If `ψ(c, ·)` has derivative `L` at `φ c`, then
`t⁻¹ IE(c, φ c + t v) → L v` as `t → 0`. -/
theorem gradient_eq_limit_IE (φ : C → H) (ψ : C → H → ℝ) (c : C) {L : H →L[ℝ] ℝ}
    (hψ : HasFDerivAt (ψ c) L (φ c)) (v : H) :
    Tendsto (fun t : ℝ => t⁻¹ * IE φ ψ c (φ c + t • v)) (𝓝[≠] 0) (𝓝 (L v)) := by
  have hpath : HasDerivAt (fun t : ℝ => φ c + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add (φ c)
  have hψ' : HasFDerivAt (ψ c) L (φ c + (0 : ℝ) • v) := by simpa using hψ
  have hg : HasDerivAt (fun t : ℝ => IE φ ψ c (φ c + t • v)) (L v) 0 := by
    have := (hψ'.comp_hasDerivAt (0 : ℝ) hpath).sub_const (ψ c (φ c))
    simpa [IE, Function.comp_def] using this
  have := (hasDerivAt_iff_tendsto_slope_zero.mp hg)
  simpa [IE] using this

/-- **Where the reply is affine between the two runs' states**, the gradient along their difference is the copy's
indirect effect. -/
theorem gradient_eq_IE_of_affine (φ : C → H) (ψ : C → H → ℝ) (c c' : C) {L : H →L[ℝ] ℝ}
    (hψ : HasFDerivAt (ψ c) L (φ c)) (s : ℝ)
    (haff : ∀ t ∈ Set.Icc (0 : ℝ) 1, ψ c (φ c + t • (φ c' - φ c)) = ψ c (φ c) + t * s) :
    L (φ c' - φ c) = IE φ ψ c (φ c') := by
  set v := φ c' - φ c
  have hpath : HasDerivAt (fun t : ℝ => φ c + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add (φ c)
  have hψ' : HasFDerivAt (ψ c) L (φ c + (0 : ℝ) • v) := by simpa using hψ
  have hg : HasDerivAt (fun t : ℝ => ψ c (φ c + t • v)) (L v) 0 := hψ'.comp_hasDerivAt (0 : ℝ) hpath
  have hlin : HasDerivWithinAt (fun t : ℝ => ψ c (φ c + t • v)) s (Set.Icc 0 1) 0 := by
    have hl : HasDerivAt (fun t : ℝ => ψ c (φ c) + t * s) s 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const s).const_add (ψ c (φ c))
    exact hl.hasDerivWithinAt.congr (fun t ht => haff t ht) (by simp)
  have huniq := (uniqueDiffOn_Icc (zero_lt_one' ℝ) 0 (Set.left_mem_Icc.mpr zero_le_one)).eq_deriv _
    hg.hasDerivWithinAt hlin
  have h1 := haff 1 (by simp)
  simp only [one_smul, one_mul, v, add_sub_cancel] at h1
  rw [huniq, IE, h1]
  ring

/-- **Elsewhere the two can part.** With `φ c = c`, reachable contexts `-1` and `1` and `ψ(c, h) = h²`, the reply
recomputes, yet its gradient along the difference of the two states, `-2 · 2`, is not zero. -/
theorem IE_zero_gradient_not :
    Recomputes id ({-1, 1} : Set ℝ) (fun _ h => h ^ 2) ∧ HasDerivAt (fun h : ℝ => h ^ 2) (-2) (-1) ∧
      (-2 : ℝ) * (1 - (-1)) ≠ 0 := by
  refine ⟨?_, by simpa using hasDerivAt_pow 2 (-1 : ℝ), by norm_num⟩
  intro c hc c' hc'
  rcases hc with rfl | rfl <;> rcases hc' with rfl | rfl <;> norm_num [IE]

/-- **And the other way.** With `φ c = c`, reachable contexts `0` and `1` and `ψ(c, h) = h³`, the reply reads, yet its
gradient at the state of the run at `0` is zero. -/
theorem gradient_zero_IE_not :
    Reads id ({0, 1} : Set ℝ) (fun _ h => h ^ 3) ∧ HasDerivAt (fun h : ℝ => h ^ 3) 0 0 := by
  refine ⟨⟨0, by simp, 1, by simp, by norm_num [IE]⟩, by simpa using hasDerivAt_pow 3 (0 : ℝ)⟩

end SelfReport
