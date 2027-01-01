import SelfReport.Diagonal

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Recording the states after the answer (Appendix B.1)

Watching a model can record, besides the reply, every state that the positions after the answer compute. The states
before and at the answer are the same for every reply function, since `φ` is shared, and the states after it are
functions of `(c, h)` as the reply is. So the reply and every recorded state join in one map `ψ : C → H → V` into a
real vector space `V`, from which a linear map `π : V → ℝ` reads the reply. Theorem 1 (i) holds for this evidence, with
the same proof and the readout `f` taking values in `V` (`diagonal_not_identified_recorded`).
-/

namespace SelfReport

variable {C H V : Type*} [AddCommGroup V] [Module ℝ V]

/-- The reading twin of a reply with recorded states: `ψ''(c, h) = ψ(c, φ c) + ε • (f h - f (φ c))`. -/
def readingTwinV (φ : C → H) (ψ : C → H → V) (ε : ℝ) (f : H → V) : C → H → V :=
  fun c h => ψ c (φ c) + ε • (f h - f (φ c))

/-- **Definition 4, with recorded states.** The readout `f` takes values in `V`, and the reply it gives is not constant
on the reachable states. -/
def ContainsTwinsV (φ : C → H) (C₀ : Set C) (π : V →ₗ[ℝ] ℝ) (K : Set (C → H → V)) : Prop :=
  ∃ f : H → V, (∃ c ∈ C₀, ∃ c' ∈ C₀, π (f (φ c)) ≠ π (f (φ c'))) ∧
    ∀ ψ ∈ K, recomputingTwin φ ψ ∈ K ∧ ∃ ε ≠ 0, readingTwinV φ ψ ε f ∈ K

/-- **Theorem 1 (i), with every state after the answer recorded.** Within a class that contains the twins, evidence
from ordinary runs and edits, now holding every recorded state as well as the reply, identifies for no member whether
the reply reads. -/
theorem diagonal_not_identified_recorded {M : Type*} (φ : C → H) (C₀ : Set C) (ctx : M → C) (st : M → H)
    (hctx : ∀ m, ctx m ∈ C₀) (hst : ∀ m, st m = φ (ctx m)) (π : V →ₗ[ℝ] ℝ) (K : Set (C → H → V))
    (hK : ContainsTwinsV φ C₀ π K) :
    ∀ ψ ∈ K, ¬ Identified K (evidence ctx st) (fun χ => Reads φ C₀ (fun a h => π (χ a h))) ψ := by
  obtain ⟨f, ⟨c, hc, c', hc', hf⟩, hK⟩ := hK
  intro ψ hψ hid
  obtain ⟨h₁, ε, hε, h₂⟩ := hK ψ hψ
  have agree₁ : ∀ p ∈ diagonal φ C₀, recomputingTwin φ ψ p.1 p.2 = ψ p.1 p.2 := by
    rintro ⟨a, h⟩ ⟨-, hh⟩; simp only at hh; subst hh; rfl
  have agree₂ : ∀ p ∈ diagonal φ C₀, readingTwinV φ ψ ε f p.1 p.2 = ψ p.1 p.2 := by
    rintro ⟨a, h⟩ ⟨-, hh⟩; simp only at hh; subst hh; simp [readingTwinV]
  have ev₁ := evidence_on_diagonal φ C₀ ctx st hctx hst agree₁
  have ev₂ := evidence_on_diagonal φ C₀ ctx st hctx hst agree₂
  have not_reads₁ : ¬ Reads φ C₀ (fun a h => π (recomputingTwin φ ψ a h)) := by
    rintro ⟨a, -, a', -, h⟩
    exact h (by simp [IE, recomputingTwin])
  have reads₂ : Reads φ C₀ (fun a h => π (readingTwinV φ ψ ε f a h)) := by
    refine ⟨c, hc, c', hc', ?_⟩
    have e : IE φ (fun a h => π (readingTwinV φ ψ ε f a h)) c (φ c') =
        ε * (π (f (φ c')) - π (f (φ c))) := by
      simp only [IE, readingTwinV, map_add, map_smul, map_sub, smul_eq_mul, sub_self, map_zero]
      ring
    rw [e]
    exact mul_ne_zero hε (sub_ne_zero.mpr (Ne.symm hf))
  have q₁ := hid _ h₁ ev₁
  have q₂ := hid _ h₂ ev₂
  simp only at q₁ q₂
  by_cases hr : Reads φ C₀ (fun a h => π (ψ a h))
  · exact not_reads₁ (q₁ ▸ hr)
  · exact hr (q₂ ▸ reads₂)

end SelfReport
