import SelfReport.Basic

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Theorem 1, the diagonal (Section 2.2 and Appendix B.2)

Part (i): within a class that contains the twins, evidence from ordinary runs and edits identifies, for no member,
whether the reply reads (`diagonal_not_identified`), nor the size of its indirect effect (`diagonal_IE_not_identified`).
Part (ii): setting the states identifies the indirect effect at every point it reaches (`setting_identifies_IE`), and a
copy of the states of ordinary runs settles whether a reply reads, in any class (`copy_identifies_reads`).

Also the remarks of Appendix B.2: when no readout exists (`exists_readout_iff`, `recomputes_of_const`) and the
smallest case (`smallest_case`).
-/

namespace SelfReport

variable {C H : Type*}

/-- **Theorem 1 (i).** Let the manipulations `m : M` be ordinary runs and edits, each making a run with a reachable
context state and the states at the answer that context computes. Within a class that contains the twins, this evidence
identifies, for no member, whether the reply reads. -/
theorem diagonal_not_identified {M : Type*} (φ : C → H) (C₀ : Set C) (ctx : M → C) (st : M → H)
    (hctx : ∀ m, ctx m ∈ C₀) (hst : ∀ m, st m = φ (ctx m)) (K : Set (C → H → ℝ))
    (hK : ContainsTwins φ C₀ K) : ∀ ψ ∈ K, ¬ Identified K (evidence ctx st) (Reads φ C₀) ψ := by
  obtain ⟨f, ⟨c, hc, c', hc', hf⟩, hK⟩ := hK
  intro ψ hψ hid
  obtain ⟨h₁, ε, hε, h₂⟩ := hK ψ hψ
  have ev₁ : evidence ctx st (recomputingTwin φ ψ) = evidence ctx st ψ :=
    evidence_on_diagonal φ C₀ ctx st hctx hst fun p hp => (twins_agree_on_diagonal φ C₀ ψ ε f p hp).1
  have ev₂ : evidence ctx st (readingTwin φ ψ ε f) = evidence ctx st ψ :=
    evidence_on_diagonal φ C₀ ctx st hctx hst fun p hp => (twins_agree_on_diagonal φ C₀ ψ ε f p hp).2
  have not_reads₁ : ¬ Reads φ C₀ (recomputingTwin φ ψ) := by
    rintro ⟨a, -, a', -, h⟩
    exact h (IE_recomputingTwin φ ψ a (φ a'))
  have reads₂ : Reads φ C₀ (readingTwin φ ψ ε f) := by
    refine ⟨c, hc, c', hc', ?_⟩
    rw [IE_readingTwin]
    exact mul_ne_zero hε (sub_ne_zero.mpr (Ne.symm hf))
  by_cases hr : Reads φ C₀ ψ
  · exact not_reads₁ ((hid _ h₁ ev₁).symm ▸ hr)
  · exact hr ((hid _ h₂ ev₂) ▸ reads₂)

/-- **Theorem 1 (i), the size of the effect.** Within such a class, the same evidence does not fix the indirect effect
at the reachable pair the readout separates: some member with the same evidence has a different value there. -/
theorem diagonal_IE_not_identified {M : Type*} (φ : C → H) (C₀ : Set C) (ctx : M → C) (st : M → H)
    (hctx : ∀ m, ctx m ∈ C₀) (hst : ∀ m, st m = φ (ctx m)) (K : Set (C → H → ℝ))
    (hK : ContainsTwins φ C₀ K) :
    ∀ ψ ∈ K, ∃ c ∈ C₀, ∃ c' ∈ C₀, ∃ χ ∈ K, evidence ctx st χ = evidence ctx st ψ ∧
      IE φ χ c (φ c') ≠ IE φ ψ c (φ c') := by
  obtain ⟨f, ⟨c, hc, c', hc', hf⟩, hK⟩ := hK
  intro ψ hψ
  obtain ⟨h₁, ε, hε, h₂⟩ := hK ψ hψ
  refine ⟨c, hc, c', hc', ?_⟩
  have ev₁ : evidence ctx st (recomputingTwin φ ψ) = evidence ctx st ψ :=
    evidence_on_diagonal φ C₀ ctx st hctx hst fun p hp => (twins_agree_on_diagonal φ C₀ ψ ε f p hp).1
  have ev₂ : evidence ctx st (readingTwin φ ψ ε f) = evidence ctx st ψ :=
    evidence_on_diagonal φ C₀ ctx st hctx hst fun p hp => (twins_agree_on_diagonal φ C₀ ψ ε f p hp).2
  have hne : IE φ (recomputingTwin φ ψ) c (φ c') ≠ IE φ (readingTwin φ ψ ε f) c (φ c') := by
    rw [IE_recomputingTwin, IE_readingTwin]
    exact (mul_ne_zero hε (sub_ne_zero.mpr (Ne.symm hf))).symm
  by_cases h : IE φ (recomputingTwin φ ψ) c (φ c') = IE φ ψ c (φ c')
  · exact ⟨_, h₂, ev₂, fun h' => hne (h.trans h'.symm)⟩
  · exact ⟨_, h₁, ev₁, h⟩

/-- The evidence of setting the states at the points of a set `R` it reaches: at each `(c, h') ∈ R`, the reply with
the states set to `h'`, and the reply of the ordinary run with the same context state. -/
def settingEvidence (φ : C → H) (R : Set (C × H)) (ψ : C → H → ℝ) : R → ℝ × ℝ :=
  fun p => (ψ p.1.1 p.1.2, ψ p.1.1 (φ p.1.1))

/-- **Theorem 1 (ii).** Setting the states, with the context state and `ψ` held fixed, identifies `IE(c, h')` at every
point it reaches, in every class. -/
theorem setting_identifies_IE (φ : C → H) (R : Set (C × H)) (K : Set (C → H → ℝ)) {c : C} {h' : H}
    (hR : (c, h') ∈ R) (ψ : C → H → ℝ) : Identified K (settingEvidence φ R) (fun χ => IE φ χ c h') ψ := by
  intro χ _ hev
  have h := congrFun hev ⟨(c, h'), hR⟩
  simp only [settingEvidence, Prod.mk.injEq] at h
  simp only [IE, h.1, h.2]

/-- The evidence of copies between ordinary runs: for reachable `c, c'`, the reply of the run at `c` with the states at
the answer copied from the run at `c'`, and the reply of the run at `c` as it ran. -/
def copyEvidence (φ : C → H) (C₀ : Set C) (ψ : C → H → ℝ) : C₀ × C₀ → ℝ × ℝ :=
  fun p => (ψ p.1 (φ p.2), ψ p.1 (φ p.1))

/-- **Theorem 1 (ii).** Copying the states of ordinary runs reaches every `(c, φ c')`, so it settles whether a reply
reads, in every class. -/
theorem copy_identifies_reads (φ : C → H) (C₀ : Set C) (K : Set (C → H → ℝ)) (ψ : C → H → ℝ) :
    Identified K (copyEvidence φ C₀) (Reads φ C₀) ψ := by
  intro χ _ hev
  have key : ∀ c ∈ C₀, ∀ c' ∈ C₀, IE φ χ c (φ c') = IE φ ψ c (φ c') := by
    intro c hc c' hc'
    have h := congrFun hev (⟨c, hc⟩, ⟨c', hc'⟩)
    simp only [copyEvidence, Prod.mk.injEq] at h
    simp only [IE, h.1, h.2]
  apply propext
  constructor
  · rintro ⟨c, hc, c', hc', h⟩; exact ⟨c, hc, c', hc', (key c hc c' hc') ▸ h⟩
  · rintro ⟨c, hc, c', hc', h⟩; exact ⟨c, hc, c', hc', (key c hc c' hc').symm ▸ h⟩

/-- **When no readout exists.** A readout that tells reachable states apart exists exactly when two reachable contexts
produce different states at the answer. -/
theorem exists_readout_iff (φ : C → H) (C₀ : Set C) :
    (∃ f : H → ℝ, ∃ c ∈ C₀, ∃ c' ∈ C₀, f (φ c) ≠ f (φ c')) ↔ ∃ c ∈ C₀, ∃ c' ∈ C₀, φ c ≠ φ c' := by
  classical
  constructor
  · rintro ⟨f, c, hc, c', hc', hf⟩
    exact ⟨c, hc, c', hc', fun h => hf (h ▸ rfl)⟩
  · rintro ⟨c, hc, c', hc', h⟩
    refine ⟨fun x => if x = φ c then 1 else 0, c, hc, c', hc', ?_⟩
    simp [Ne.symm h]

/-- **When no readout exists**, every reply recomputes: there is nothing to read. -/
theorem recomputes_of_const (φ : C → H) (C₀ : Set C) (hφ : ∀ c ∈ C₀, ∀ c' ∈ C₀, φ c = φ c')
    (ψ : C → H → ℝ) : Recomputes φ C₀ ψ := by
  intro c hc c' hc'
  simp [IE, hφ c' hc' c hc]

/-- **The smallest case.** With `φ c = c`, the replies `h` and `c` agree on the diagonal; the second recomputes, and
the first reads as soon as two reachable contexts differ. -/
theorem smallest_case (C₀ : Set ℝ) :
    (∀ p ∈ diagonal id C₀, p.2 = p.1) ∧ Recomputes id C₀ (fun c _ => c) ∧
      (Reads id C₀ (fun _ h => h) ↔ ∃ c ∈ C₀, ∃ c' ∈ C₀, c ≠ c') := by
  refine ⟨fun p hp => hp.2, fun c _ c' _ => by simp [IE], ?_⟩
  simp only [Reads, IE, id]
  constructor
  · rintro ⟨c, hc, c', hc', h⟩; exact ⟨c', hc', c, hc, sub_ne_zero.mp h⟩
  · rintro ⟨c, hc, c', hc', h⟩; exact ⟨c', hc', c, hc, sub_ne_zero.mpr h⟩

end SelfReport
