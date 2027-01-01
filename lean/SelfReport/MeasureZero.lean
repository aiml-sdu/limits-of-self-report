import SelfReport.Basic

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Measure zero is not the point (Appendix B.2)

The diagonal is the graph of `φ`, a set of measure zero (`graph_null`, `diagonal_null`). Yet a set of measure zero can
fix a reply within a small enough class: with `φ c = c²` and affine replies `a + b c + d h`, the values on three
reachable points fix `a`, `b` and `d` (`quadratic_coeffs_eq`), so within that class the evidence on the diagonal
identifies everything, reading included (`affine_identified`). The class does not contain the twins
(`affine_not_containsTwins`), so Theorem 1 (i) rests on the class condition, not on the size of the diagonal.
-/

namespace SelfReport

open MeasureTheory

/-- The graph of any map is null for a product measure whose second factor has no atoms. -/
theorem graph_null {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] (μ : Measure α) (ν : Measure β)
    [SFinite ν] [NullSingletonClass ν] (φ : α → β) (hG : MeasurableSet {p : α × β | p.2 = φ p.1}) :
    μ.prod ν {p : α × β | p.2 = φ p.1} = 0 := by
  rw [Measure.prod_apply hG]
  have h : ∀ x, Prod.mk x ⁻¹' {p : α × β | p.2 = φ p.1} = {φ x} := by
    intro x; ext y; simp
  simp [h]

/-- With `C₀ ⊆ ℝ^m`, `H = ℝ^k` (`k ≥ 1`) and `φ` measurable, the diagonal has Lebesgue measure zero. -/
theorem diagonal_null (m k : ℕ) (φ : EuclideanSpace ℝ (Fin m) → EuclideanSpace ℝ (Fin (k + 1)))
    (hφ : Measurable φ) (C₀ : Set (EuclideanSpace ℝ (Fin m))) :
    (volume : Measure (EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin (k + 1)))) (diagonal φ C₀) = 0 := by
  have hG : MeasurableSet {p : EuclideanSpace ℝ (Fin m) × EuclideanSpace ℝ (Fin (k + 1)) | p.2 = φ p.1} :=
    measurableSet_eq_fun measurable_snd (hφ.comp measurable_fst)
  refine measure_mono_null (fun p hp => hp.2) ?_
  rw [Measure.volume_eq_prod]
  exact graph_null _ _ φ hG

/-- Three distinct points fix a quadratic: if `a + b c + d c² = a' + b' c + d' c²` at three distinct `c`, the
coefficients agree. -/
theorem quadratic_coeffs_eq {a b d a' b' d' c₁ c₂ c₃ : ℝ} (h12 : c₁ ≠ c₂) (h13 : c₁ ≠ c₃) (h23 : c₂ ≠ c₃)
    (e₁ : a + b * c₁ + d * c₁ ^ 2 = a' + b' * c₁ + d' * c₁ ^ 2)
    (e₂ : a + b * c₂ + d * c₂ ^ 2 = a' + b' * c₂ + d' * c₂ ^ 2)
    (e₃ : a + b * c₃ + d * c₃ ^ 2 = a' + b' * c₃ + d' * c₃ ^ 2) : a = a' ∧ b = b' ∧ d = d' := by
  have k₁ : (c₁ - c₂) * ((b - b') + (d - d') * (c₁ + c₂)) = 0 := by linear_combination e₁ - e₂
  have k₂ : (c₁ - c₃) * ((b - b') + (d - d') * (c₁ + c₃)) = 0 := by linear_combination e₁ - e₃
  have k₁' := (mul_eq_zero.mp k₁).resolve_left (sub_ne_zero.mpr h12)
  have k₂' := (mul_eq_zero.mp k₂).resolve_left (sub_ne_zero.mpr h13)
  have kd : (c₂ - c₃) * (d - d') = 0 := by linear_combination k₁' - k₂'
  have hd : d - d' = 0 := (mul_eq_zero.mp kd).resolve_left (sub_ne_zero.mpr h23)
  have hb : b - b' = 0 := by linear_combination k₁' - (c₁ + c₂) * hd
  refine ⟨?_, by linarith, by linarith⟩
  linear_combination e₁ - c₁ * hb - c₁ ^ 2 * hd

/-- The affine replies `ψ(c, h) = a + b c + d h`. -/
def affineReplies : Set (ℝ → ℝ → ℝ) := {ψ | ∃ a b d : ℝ, ψ = fun c h => a + b * c + d * h}

/-- **Within the affine class, three reachable points fix the reply.** With `φ c = c²`, two affine replies that agree
at three distinct points of the diagonal are equal. -/
theorem affine_eq_of_diagonal {ψ χ : ℝ → ℝ → ℝ} (hψ : ψ ∈ affineReplies) (hχ : χ ∈ affineReplies)
    {c₁ c₂ c₃ : ℝ} (h12 : c₁ ≠ c₂) (h13 : c₁ ≠ c₃) (h23 : c₂ ≠ c₃)
    (e : ∀ c ∈ ({c₁, c₂, c₃} : Set ℝ), χ c (c ^ 2) = ψ c (c ^ 2)) : χ = ψ := by
  obtain ⟨a, b, d, rfl⟩ := hψ
  obtain ⟨a', b', d', rfl⟩ := hχ
  have e₁ := e c₁ (by simp)
  have e₂ := e c₂ (by simp)
  have e₃ := e c₃ (by simp)
  simp only at e₁ e₂ e₃
  obtain ⟨rfl, rfl, rfl⟩ := quadratic_coeffs_eq h12 h13 h23 e₁ e₂ e₃
  rfl

/-- **Within the affine class, evidence on the diagonal identifies every quantity**, whether the reply reads
included, as soon as three distinct contexts are reachable. -/
theorem affine_identified {V : Type*} (C₀ : Set ℝ) {c₁ c₂ c₃ : ℝ} (h1 : c₁ ∈ C₀) (h2 : c₂ ∈ C₀) (h3 : c₃ ∈ C₀)
    (h12 : c₁ ≠ c₂) (h13 : c₁ ≠ c₃) (h23 : c₂ ≠ c₃) (q : (ℝ → ℝ → ℝ) → V) (ψ : ℝ → ℝ → ℝ)
    (hψ : ψ ∈ affineReplies) :
    Identified affineReplies (evidence (fun c : C₀ => (c : ℝ)) (fun c : C₀ => (c : ℝ) ^ 2)) q ψ := by
  intro χ hχ hev
  have e : ∀ c ∈ ({c₁, c₂, c₃} : Set ℝ), χ c (c ^ 2) = ψ c (c ^ 2) := by
    intro c hc
    have hcC : c ∈ C₀ := by
      rcases hc with rfl | rfl | rfl
      · exact h1
      · exact h2
      · exact h3
    exact congrFun hev ⟨c, hcC⟩
  rw [affine_eq_of_diagonal hψ hχ h12 h13 h23 e]

/-- **The affine class does not contain the twins.** The recomputing twin of `ψ(c, h) = h` is `c²`, which is not
affine in `(c, h)`. -/
theorem affine_not_containsTwins (C₀ : Set ℝ) : ¬ ContainsTwins (fun c : ℝ => c ^ 2) C₀ affineReplies := by
  rintro ⟨f, -, hK⟩
  have hmem : (fun (_ : ℝ) (h : ℝ) => h) ∈ affineReplies := ⟨0, 0, 1, by funext c h; ring⟩
  obtain ⟨⟨a, b, d, hab⟩, -⟩ := hK _ hmem
  have e : ∀ c h : ℝ, c ^ 2 = a + b * c + d * h := fun c h => congrFun (congrFun hab c) h
  have hd : d = 0 := by have := e 0 0; have := e 0 1; linarith
  have h0 := e 0 0
  have h1 := e 1 0
  have h2 := e (-1) 0
  simp only [hd] at h0 h1 h2
  linarith

end SelfReport
