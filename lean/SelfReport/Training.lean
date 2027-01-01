import SelfReport.Basic

set_option linter.style.header false
set_option linter.style.longLine false

/-!
# Corollary 1, training (Appendix B.3)

Let the weights `θ` set the three maps. On every input `x` the model's reply on an ordinary run is
`ψ θ (χ θ x) (φ θ (χ θ x))`. A loss computed on ordinary runs is any function of the weights and of these replies. It
takes the same value for the model and for its recomputing twin at every `θ` (`training_loss_eq`), so the two losses
have the same derivative (`training_same_fderiv`) and any optimizer follows the same path for both
(`training_same_path`), while the twin never reads (`training_twin_IE`). If the states carry noise during training, the
runs leave `D` and the two can differ (`noisy_run_separates`).
-/

namespace SelfReport

variable {Θ X C H : Type*}

/-- The recomputing twin of a whole family of weights. -/
def twinFamily (φ : Θ → C → H) (ψ : Θ → C → H → ℝ) : Θ → C → H → ℝ := fun θ => recomputingTwin (φ θ) (ψ θ)

/-- The replies on ordinary runs: input `x` gives `ψ θ (χ θ x) (φ θ (χ θ x))`. -/
def ordinaryReplies (χ : Θ → X → C) (φ : Θ → C → H) (ψ : Θ → C → H → ℝ) (θ : Θ) : X → ℝ :=
  fun x => ψ θ (χ θ x) (φ θ (χ θ x))

/-- **Corollary 1, step 1.** On ordinary runs the twin gives the model's replies, at every `θ`. -/
theorem ordinaryReplies_twin (χ : Θ → X → C) (φ : Θ → C → H) (ψ : Θ → C → H → ℝ) :
    ordinaryReplies χ φ (twinFamily φ ψ) = ordinaryReplies χ φ ψ := rfl

/-- **Corollary 1, step 2.** A loss computed on ordinary runs, `ℒ θ r` for any `ℒ`, is one function of the weights
for the model and for the twin. -/
theorem training_loss_eq (χ : Θ → X → C) (φ : Θ → C → H) (ψ : Θ → C → H → ℝ) (ℒ : Θ → (X → ℝ) → ℝ) :
    (fun θ => ℒ θ (ordinaryReplies χ φ (twinFamily φ ψ) θ)) = fun θ => ℒ θ (ordinaryReplies χ φ ψ θ) := rfl

/-- **Corollary 1, step 2.** The two losses have the same derivative everywhere. -/
theorem training_same_fderiv [NormedAddCommGroup Θ] [NormedSpace ℝ Θ] (χ : Θ → X → C) (φ : Θ → C → H)
    (ψ : Θ → C → H → ℝ) (ℒ : Θ → (X → ℝ) → ℝ) :
    fderiv ℝ (fun θ => ℒ θ (ordinaryReplies χ φ (twinFamily φ ψ) θ)) =
      fderiv ℝ (fun θ => ℒ θ (ordinaryReplies χ φ ψ θ)) := rfl

/-- **Corollary 1, step 2.** Any optimizer that uses the loss, `step : (Θ → ℝ) → Θ → Θ`, follows the same path of
weights for both. -/
theorem training_same_path (χ : Θ → X → C) (φ : Θ → C → H) (ψ : Θ → C → H → ℝ) (ℒ : Θ → (X → ℝ) → ℝ)
    (step : (Θ → ℝ) → Θ → Θ) (θ₀ : Θ) (n : ℕ) :
    (step fun θ => ℒ θ (ordinaryReplies χ φ (twinFamily φ ψ) θ))^[n] θ₀ =
      (step fun θ => ℒ θ (ordinaryReplies χ φ ψ θ))^[n] θ₀ := rfl

/-- **Corollary 1, step 3.** The twin never reads, at any `θ`. -/
theorem training_twin_IE (φ : Θ → C → H) (ψ : Θ → C → H → ℝ) (θ : Θ) (c : C) (h' : H) :
    IE (φ θ) (twinFamily φ ψ θ) c h' = 0 :=
  IE_recomputingTwin (φ θ) (ψ θ) c h'

/-- **The exception.** With noise in the states during training, a run is `(c, φ c + η)`, off `D`, and the model and
its twin can give different replies there, and so different losses: here `ψ(c, h) = h`, `φ = 0`, `η = 1`, and the
squared error to `0`. -/
theorem noisy_run_separates :
    (fun (_ : ℝ) (h : ℝ) => h) 0 ((fun _ => (0 : ℝ)) 0 + 1) ^ 2 ≠
      recomputingTwin (fun _ => (0 : ℝ)) (fun (_ : ℝ) (h : ℝ) => h) 0 ((fun _ => (0 : ℝ)) 0 + 1) ^ 2 := by
  simp [recomputingTwin]

end SelfReport
