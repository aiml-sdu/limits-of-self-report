import SelfReport.Decomposition

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Other ways off the diagonal (Appendix B.4)

**An instrument.** If the context state splits as `(c₁, c₂)`, `φ` depends on `c₂` and the reply reaches `c₂` only
through the states at the answer, two ordinary runs with the same `c₁` differ by the indirect effect at a point off
`D` (`instrument_IE`, `instrument_off_diagonal`), so ordinary runs identify it (`instrument_identifies_IE`). Without the
exclusion the difference also holds the direct effect (`instrument_without_exclusion`).

**Noise.** Two replies that are continuous in the states and agree at the realized states, dense in
`φ c + supp η`, agree on all of it (`noise_reveals`); when `0 ∈ supp η` this identifies the indirect effect there
(`noise_identifies_IE`).

**Two checkpoints.** In a causal stack, where the state at each position is computed by that position's weights from
the states before it, running the answer's positions with a later checkpoint `θ'` and every other position with `θ`
leaves the context as `θ` computes it (`checkpoint_context`), computes the answer's states by the map `θ'` applies to a
context (`checkpoint_answer`, `ordinary_answer`), and computes the reply by `θ` from both (`checkpoint_reply`). The run
therefore shows `IE_θ(c, φ_θ'(c))` for any readout of the reply's states (`checkpoint_run_IE`), at a point off `θ`'s
diagonal wherever the two checkpoints' states differ (`not_mem_diagonal`).

**Corollary 2.** (a) Editing a given span sets `Z` with the rest of the words as they were (`place_given`). (b) is
Theorem 1 (i) with `P` the positions of `Z` (`place_computed`). (c) A change of weights that
every position shares gives the new weights' own run (`shared_change_ordinary`), where Theorem 1 (i) and Corollary 1
apply; a change confined to the positions of `Z` is the two-checkpoint run above.
-/

namespace SelfReport

section Instrument

variable {C₁ C₂ H : Type*}

/-- A reply that reaches the second part of the context only through the states at the answer. -/
def excluded (ψbar : C₁ → H → ℝ) : C₁ × C₂ → H → ℝ := fun c h => ψbar c.1 h

/-- **An instrument.** Two ordinary runs that share `c₁` differ by the indirect effect of setting the first run's
states at the answer to the second's. -/
theorem instrument_IE (φ : C₁ × C₂ → H) (ψbar : C₁ → H → ℝ) (c₁ : C₁) (c₂ c₂' : C₂) :
    excluded ψbar (c₁, c₂') (φ (c₁, c₂')) - excluded ψbar (c₁, c₂) (φ (c₁, c₂)) =
      IE φ (excluded ψbar) (c₁, c₂) (φ (c₁, c₂')) := by
  simp [excluded, IE]

/-- That point lies off `D` whenever the two runs' states differ. -/
theorem instrument_off_diagonal (φ : C₁ × C₂ → H) (C₀ : Set (C₁ × C₂)) (c₁ : C₁) (c₂ c₂' : C₂)
    (h : φ (c₁, c₂') ≠ φ (c₁, c₂)) : ((c₁, c₂), φ (c₁, c₂')) ∉ diagonal φ C₀ :=
  fun hD => h hD.2

/-- Without the exclusion, the difference of the two ordinary runs is `IE + DE`; the exclusion makes `DE = 0`. -/
theorem instrument_without_exclusion (φ : C₁ × C₂ → H) (ψ : C₁ × C₂ → H → ℝ) (ψbar : C₁ → H → ℝ) (c₁ : C₁)
    (c₂ c₂' : C₂) :
    ψ (c₁, c₂') (φ (c₁, c₂')) - ψ (c₁, c₂) (φ (c₁, c₂)) =
      IE φ ψ (c₁, c₂) (φ (c₁, c₂')) + DE φ ψ (c₁, c₂) (c₁, c₂') ∧
    DE φ (excluded ψbar) (c₁, c₂) (c₁, c₂') = 0 := by
  constructor
  · simp [IE, DE]
  · simp [DE, excluded]

/-- **An instrument identifies the indirect effect.** Within the replies that satisfy the exclusion, evidence from
ordinary runs identifies the indirect effect at `((c₁, c₂), φ (c₁, c₂'))`. -/
theorem instrument_identifies_IE (φ : C₁ × C₂ → H) (C₀ : Set (C₁ × C₂)) {c₁ : C₁} {c₂ c₂' : C₂}
    (h : (c₁, c₂) ∈ C₀) (h' : (c₁, c₂') ∈ C₀) (ψ : C₁ × C₂ → H → ℝ) (hψ : ψ ∈ {χ | ∃ ψbar, χ = excluded ψbar}) :
    Identified {χ | ∃ ψbar, χ = excluded ψbar} (evidence (fun c : C₀ => (c : C₁ × C₂)) (fun c : C₀ => φ c))
      (fun χ => IE φ χ (c₁, c₂) (φ (c₁, c₂'))) ψ := by
  intro χ hχ hev
  obtain ⟨ψbar, rfl⟩ := hχ
  obtain ⟨ψbar', rfl⟩ := hψ
  simp only
  rw [← instrument_IE, ← instrument_IE]
  have e₁ := congrFun hev ⟨(c₁, c₂'), h'⟩
  have e₂ := congrFun hev ⟨(c₁, c₂), h⟩
  simp only [evidence] at e₁ e₂
  rw [e₁, e₂]

end Instrument

section Noise

variable {C H : Type*} [TopologicalSpace H]

/-- **Noise.** Replies continuous in the states that agree at the realized states agree wherever those are dense. -/
theorem noise_reveals (ψ₁ ψ₂ : C → H → ℝ) (c : C) {S R : Set H} (hRS : R ⊆ S) (hSR : S ⊆ closure R)
    (h₁ : ContinuousOn (ψ₁ c) S) (h₂ : ContinuousOn (ψ₂ c) S) (hR : Set.EqOn (ψ₁ c) (ψ₂ c) R) :
    Set.EqOn (ψ₁ c) (ψ₂ c) S :=
  hR.of_subset_closure h₁ h₂ hRS hSR

/-- **Noise.** When the set holds `φ c`, the indirect effect is identified at every state in it. -/
theorem noise_identifies_IE (φ : C → H) (ψ₁ ψ₂ : C → H → ℝ) (c : C) {S R : Set H} (hRS : R ⊆ S)
    (hSR : S ⊆ closure R) (h₁ : ContinuousOn (ψ₁ c) S) (h₂ : ContinuousOn (ψ₂ c) S)
    (hR : Set.EqOn (ψ₁ c) (ψ₂ c) R) (hφ : φ c ∈ S) : ∀ h ∈ S, IE φ ψ₁ c h = IE φ ψ₂ c h := by
  intro h hh
  have e := noise_reveals ψ₁ ψ₂ c hRS hSR h₁ h₂ hR
  simp only [IE, e hh, e hφ]

omit [TopologicalSpace H] in
/-- With `S = φ c + supp η`, `0 ∈ supp η` puts `φ c` in `S`. -/
theorem mem_noise_set [AddZeroClass H] (φ : C → H) (c : C) {E : Set H} (h0 : (0 : H) ∈ E) :
    φ c ∈ (fun e => φ c + e) '' E :=
  ⟨0, h0, add_zero _⟩

end Noise

section Checkpoints

variable {Θ S : Type*}

/-- The states of the first `i` positions of a causal stack: position `i` computes its state with the weights `w i`
from the states of the positions before it. The tokens are fixed and enter `step` through the position. -/
def states (step : Θ → ℕ → List S → S) (w : ℕ → Θ) : ℕ → List S
  | 0 => []
  | i + 1 => states step w i ++ [step (w i) i (states step w i)]

/-- Continuing from the states `pre` of the first `a` positions for `k` more positions with weights `w`. -/
def extend (step : Θ → ℕ → List S → S) (w : ℕ → Θ) (a : ℕ) (pre : List S) : ℕ → List S
  | 0 => pre
  | k + 1 => extend step w a pre k ++ [step (w (a + k)) (a + k) (extend step w a pre k)]

theorem states_add (step : Θ → ℕ → List S → S) (w : ℕ → Θ) (a k : ℕ) :
    states step w (a + k) = extend step w a (states step w a) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change states step w ((a + k) + 1) = _
    simp only [states, extend, ih]

/-- A continuation uses only the weights of the positions it computes. -/
theorem extend_congr (step : Θ → ℕ → List S → S) {w w' : ℕ → Θ} (a : ℕ) (pre : List S) (k : ℕ)
    (h : ∀ j, a ≤ j → j < a + k → w j = w' j) : extend step w a pre k = extend step w' a pre k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have ih' := ih fun j h1 h2 => h j h1 (by omega)
    simp only [extend, ih', h (a + k) (by omega) (by omega)]

/-- The weights of a cross-checkpoint run: `θ'` at the answer's positions `[a, b)`, `θ` elsewhere. -/
def mixed (θ θ' : Θ) (a b : ℕ) : ℕ → Θ := fun j => if a ≤ j ∧ j < b then θ' else θ

/-- **The context.** Its positions precede the answer, so they are computed as in `θ`'s own run. -/
theorem checkpoint_context (step : Θ → ℕ → List S → S) (θ θ' : Θ) (a b : ℕ) :
    states step (mixed θ θ' a b) a = states step (fun _ => θ) a := by
  have h1 := states_add step (mixed θ θ' a b) 0 a
  have h2 := states_add step (fun _ => θ) 0 a
  simp only [Nat.zero_add] at h1 h2
  rw [h1, h2]
  exact extend_congr step 0 [] a fun j _ hj => by simp [mixed]; omega

/-- **The answer.** Its positions run with `θ'` on the context computed with `θ`. -/
theorem checkpoint_answer (step : Θ → ℕ → List S → S) (θ θ' : Θ) {a b : ℕ} (hab : a ≤ b) :
    states step (mixed θ θ' a b) b = extend step (fun _ => θ') a (states step (fun _ => θ) a) (b - a) := by
  have h := states_add step (mixed θ θ' a b) a (b - a)
  rw [Nat.add_sub_cancel' hab] at h
  rw [h, checkpoint_context]
  exact extend_congr step a _ (b - a) fun j h1 h2 => by simp [mixed]; omega

/-- In `θ'`'s own run the answer's states are the same map applied to `θ'`'s context, so `checkpoint_answer` is
`φ_θ'` applied to `θ`'s context. -/
theorem ordinary_answer (step : Θ → ℕ → List S → S) (θ' : Θ) {a b : ℕ} (hab : a ≤ b) :
    states step (fun _ => θ') b = extend step (fun _ => θ') a (states step (fun _ => θ') a) (b - a) := by
  have h := states_add step (fun _ => θ') a (b - a)
  rwa [Nat.add_sub_cancel' hab] at h

/-- **The reply.** Its positions run with `θ` and read the context and the answer's states of this run. -/
theorem checkpoint_reply (step : Θ → ℕ → List S → S) (θ θ' : Θ) (a b k : ℕ) :
    states step (mixed θ θ' a b) (b + k) = extend step (fun _ => θ) b (states step (mixed θ θ' a b) b) k := by
  rw [states_add]
  exact extend_congr step b _ k fun j h1 _ => by simp [mixed]; omega

/-- **Two checkpoints.** The run visits `(c, φ_θ'(c))`, and against `θ`'s run on the same words it shows the indirect
effect `IE_θ(c, φ_θ'(c))`. -/
theorem checkpoint_IE {C H : Type*} (φθ φθ' : C → H) (ψθ : C → H → ℝ) (c : C) :
    ψθ c (φθ' c) - ψθ c (φθ c) = IE φθ ψθ c (φθ' c) := rfl

/-- **Two checkpoints, assembled.** For any readout `r` of the states after `k` reply positions, the cross-checkpoint
run minus `θ`'s own run is the indirect effect `IE_θ(c, φ_θ'(c))`, where `c` is `θ`'s context, `φ_θ` and `φ_θ'` are
the maps each checkpoint applies to a context at the answer's positions, and the reply is `θ`'s map from there on. -/
theorem checkpoint_run_IE (step : Θ → ℕ → List S → S) (θ θ' : Θ) {a b : ℕ} (hab : a ≤ b) (k : ℕ)
    (r : List S → ℝ) :
    r (states step (mixed θ θ' a b) (b + k)) - r (states step (fun _ => θ) (b + k)) =
      IE (fun c => extend step (fun _ => θ) a c (b - a)) (fun _ h => r (extend step (fun _ => θ) b h k))
        (states step (fun _ => θ) a) (extend step (fun _ => θ') a (states step (fun _ => θ) a) (b - a)) := by
  rw [checkpoint_reply, checkpoint_answer step θ θ' hab, states_add step (fun _ => θ) b k,
    ordinary_answer step θ hab]
  rfl

/-- A point whose states at the answer differ from those its context computes lies off the diagonal. -/
theorem not_mem_diagonal {C H : Type*} (φ : C → H) (C₀ : Set C) {c : C} {h : H} (hne : h ≠ φ c) :
    (c, h) ∉ diagonal φ C₀ :=
  fun hD => hne hD.2

/-- **Corollary 2 (c).** A change of weights that every position shares makes the new weights' own run. -/
theorem shared_change_ordinary (step : Θ → ℕ → List S → S) (θ θ' : Θ) (n : ℕ) :
    states step (mixed θ θ' 0 n) n = states step (fun _ => θ') n := by
  have h1 := states_add step (mixed θ θ' 0 n) 0 n
  have h2 := states_add step (fun _ => θ') 0 n
  simp only [Nat.zero_add] at h1 h2
  rw [h1, h2]
  exact extend_congr step 0 [] n fun j _ hj => by simp [mixed]; omega

end Checkpoints

/-- **Corollary 2 (a).** A given variable `Z` is a span of the words. Since the run is a function of the words, editing
the span to `z'` changes the reply by the effect of setting `Z` from its value to `z'` with the rest of the words as
they were. -/
theorem place_given {W Z : Type*} (reply : W → ℝ) (get : W → Z) (set : W → Z → W)
    (hset : ∀ w, set w (get w) = w) (w : W) (z' : Z) :
    reply (set w z') - reply w = reply (set w z') - reply (set w (get w)) := by
  rw [hset]

/-- **Corollary 2 (b).** A claim about a computed variable is a claim about the states at its positions, and Theorem 1 (i)
applies with `P` those positions. -/
alias place_computed := diagonal_not_identified

end SelfReport
