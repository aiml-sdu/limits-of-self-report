import Mathlib

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# The objects of the theory (Section 2 and Appendix B.1)

A run on a transcript computes the context state `c`, the states at the answer `h = φ c` and the reply `ψ c h`, a real
number. Context states form a type `C` and states at the answer a type `H`. The set `C₀` holds the context states that
inputs, or edits of the states before the answer, can reach.

This file holds the diagonal, the indirect effect, Definition 1 (reading), Definition 3 (identification),
Definition 4 (a class that contains the twins), Lemma 1 (evidence on the diagonal) and Lemma 2 (the twins). Evidence,
identification and the recomputing twin are stated for replies with values in any type `V`, so that they serve
`SelfReport.Recorded` as well.
-/

namespace SelfReport

variable {C H V : Type*}

/-- The diagonal `D = {(c, φ c) : c ∈ C₀}`, the pairs of states that ordinary runs visit. -/
def diagonal (φ : C → H) (C₀ : Set C) : Set (C × H) := {p | p.1 ∈ C₀ ∧ p.2 = φ p.1}

/-- The indirect effect of the states at the answer, `IE(c, h') = ψ(c, h') - ψ(c, φ c)`. -/
def IE (φ : C → H) (ψ : C → H → ℝ) (c : C) (h' : H) : ℝ := ψ c h' - ψ c (φ c)

/-- **Definition 1.** A reply *reads* the states at the answer if `IE(c, φ c') ≠ 0` for some reachable `c, c'`. -/
def Reads (φ : C → H) (C₀ : Set C) (ψ : C → H → ℝ) : Prop :=
  ∃ c ∈ C₀, ∃ c' ∈ C₀, IE φ ψ c (φ c') ≠ 0

/-- **Definition 1.** A reply *recomputes* the states at the answer if `IE(c, φ c') = 0` for all reachable `c, c'`. -/
def Recomputes (φ : C → H) (C₀ : Set C) (ψ : C → H → ℝ) : Prop :=
  ∀ c ∈ C₀, ∀ c' ∈ C₀, IE φ ψ c (φ c') = 0

/-- Every reply either reads or recomputes, and not both. -/
theorem recomputes_iff_not_reads (φ : C → H) (C₀ : Set C) (ψ : C → H → ℝ) :
    Recomputes φ C₀ ψ ↔ ¬ Reads φ C₀ ψ := by
  simp [Recomputes, Reads]

/-- A reply that recomputes gives, at every reachable state, what it gives from the words alone. -/
theorem recomputes_iff_words_alone (φ : C → H) (C₀ : Set C) (ψ : C → H → ℝ) :
    Recomputes φ C₀ ψ ↔ ∀ c ∈ C₀, ∀ c' ∈ C₀, ψ c (φ c') = ψ c (φ c) := by
  simp [Recomputes, IE, sub_eq_zero]

/-- The evidence of a kind of manipulation: the map that sends each manipulation `m` to the reply it produces. The
manipulation makes a run with context state `ctx m` and states at the answer `st m`. -/
def evidence {M : Type*} (ctx : M → C) (st : M → H) (ψ : C → H → V) : M → V := fun m => ψ (ctx m) (st m)

/-- **Lemma 1 (Evidence on the diagonal), first part.** In a run made by watching, or by editing the words or the
states before the answer, the states at the answer are computed from the context, so the reply is `ψ(c, φ c)`. -/
theorem evidence_eq_diag {M : Type*} (φ : C → H) (ctx : M → C) (st : M → H) (hst : ∀ m, st m = φ (ctx m))
    (ψ : C → H → V) (m : M) : evidence ctx st ψ m = ψ (ctx m) (φ (ctx m)) := by
  simp [evidence, hst]

/-- **Lemma 1 (Evidence on the diagonal).** Such evidence depends on `ψ` only through its values on `D`: two replies
that agree on `D` produce the same evidence. -/
theorem evidence_on_diagonal {M : Type*} (φ : C → H) (C₀ : Set C) (ctx : M → C) (st : M → H)
    (hctx : ∀ m, ctx m ∈ C₀) (hst : ∀ m, st m = φ (ctx m)) {ψ₁ ψ₂ : C → H → V}
    (h : ∀ p ∈ diagonal φ C₀, ψ₁ p.1 p.2 = ψ₂ p.1 p.2) :
    evidence ctx st ψ₁ = evidence ctx st ψ₂ := by
  funext m
  rw [evidence_eq_diag φ ctx st hst, evidence_eq_diag φ ctx st hst]
  exact h (ctx m, φ (ctx m)) ⟨hctx m, rfl⟩

/-- **Definition 3 (Identification).** A quantity `q` of reply functions is identified at `ψ` within the class `K` by
evidence `ev` if every member of `K` that produces the same evidence as `ψ` has the same value of `q`. -/
def Identified {E W : Type*} (K : Set (C → H → V)) (ev : (C → H → V) → E) (q : (C → H → V) → W)
    (ψ : C → H → V) : Prop :=
  ∀ χ ∈ K, ev χ = ev ψ → q χ = q ψ

/-- The recomputing twin `ψ'(c, h) = ψ(c, φ c)`. -/
def recomputingTwin (φ : C → H) (ψ : C → H → V) : C → H → V := fun c _ => ψ c (φ c)

/-- The reading twin `ψ''(c, h) = ψ(c, φ c) + ε (f h - f (φ c))`. -/
def readingTwin (φ : C → H) (ψ : C → H → ℝ) (ε : ℝ) (f : H → ℝ) : C → H → ℝ :=
  fun c h => ψ c (φ c) + ε * (f h - f (φ c))

/-- **Definition 4.** A class `K` contains the twins of its members if there is a readout `f`, not constant on the
reachable states, such that for every member the recomputing twin, and the reading twin for some `ε ≠ 0`, are in `K`. -/
def ContainsTwins (φ : C → H) (C₀ : Set C) (K : Set (C → H → ℝ)) : Prop :=
  ∃ f : H → ℝ, (∃ c ∈ C₀, ∃ c' ∈ C₀, f (φ c) ≠ f (φ c')) ∧
    ∀ ψ ∈ K, recomputingTwin φ ψ ∈ K ∧ ∃ ε ≠ 0, readingTwin φ ψ ε f ∈ K

/-- **Lemma 2 (Twins), on `D`.** The reply and its two twins agree at every point of the diagonal. -/
theorem twins_agree_on_diagonal (φ : C → H) (C₀ : Set C) (ψ : C → H → ℝ) (ε : ℝ) (f : H → ℝ) :
    ∀ p ∈ diagonal φ C₀, recomputingTwin φ ψ p.1 p.2 = ψ p.1 p.2 ∧ readingTwin φ ψ ε f p.1 p.2 = ψ p.1 p.2 := by
  rintro ⟨c, h⟩ ⟨-, hh⟩
  simp only at hh
  subst hh
  simp [recomputingTwin, readingTwin]

/-- **Lemma 2 (Twins).** The recomputing twin has no indirect effect anywhere. -/
theorem IE_recomputingTwin (φ : C → H) (ψ : C → H → ℝ) (c : C) (h' : H) :
    IE φ (recomputingTwin φ ψ) c h' = 0 := by
  simp [IE, recomputingTwin]

/-- **Lemma 2 (Twins).** The reading twin's indirect effect is `ε (f h' - f (φ c))`. -/
theorem IE_readingTwin (φ : C → H) (ψ : C → H → ℝ) (ε : ℝ) (f : H → ℝ) (c : C) (h' : H) :
    IE φ (readingTwin φ ψ ε f) c h' = ε * (f h' - f (φ c)) := by
  simp [IE, readingTwin]

end SelfReport
