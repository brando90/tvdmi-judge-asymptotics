/-
  TVD-MI Judge Ensembles — Hierarchical Block-Precision BLUE, Soft-Thresholded
  HBP-SRB Stability, and Diversity-Information Scaling Law (12-25-2026)

  Machine-verifies Experiment 20 theoretical results (`21` theorems, zero `sorry`):
    Section A: Exact Hierarchical Block-Equicorrelated BLUE Optimality &
               Strict Dominance over Factor-EM and Hard 1/K_f Balancing (T6)
    Section B: Soft-Thresholded Empirical HBP-SRB Zero Cross-Family Leakage
               and Finite-Sample Stability (T7)
    Section C: Diversity-Information Two-Term Scaling Law, K_eff Saturation,
               Dark-Knowledge Floor, and Shared-Bias Observational Equivalence (T8)
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecificLimits.Basic
import TvdmiJudge.UnsupervisedRBSpec

open scoped BigOperators
open Filter

/-!
## Section A: Exact Hierarchical Block-Equicorrelated BLUE & Strict Dominance (T6)
-/

section HierarchicalBlue

/-- Sherman-Morrison exact block inverse on the constant family subspace:
    for block-equicorrelated residual covariance
    `Σ_{E,f}(i, j) = ψ * ((1 - ρ) * δ_{ij} + ρ)` with `ψ > 0` and `1 + (K_f - 1) * ρ > 0`,
    multiplying by the constant vector `1 / (ψ * (1 + (K_f - 1) * ρ))` recovers `1`
    at every coordinate `i : Fin K_f`. -/
theorem block_equicorr_sherman_morrison_mul_ones {K_f : ℕ}
    (ψ ρ : ℝ) (hψ : 0 < ψ) (hden : 0 < 1 + ((K_f : ℝ) - 1) * ρ) (i : Fin K_f) :
    ∑ j : Fin K_f,
      (ψ * ((if i = j then (1 : ℝ) - ρ else 0) + ρ)) *
        (1 / (ψ * (1 + ((K_f : ℝ) - 1) * ρ))) = 1 := by
  rw [← Finset.sum_mul]
  have hsum : ∑ j : Fin K_f, (ψ * ((if i = j then (1 : ℝ) - ρ else 0) + ρ)) =
      ψ * (1 + ((K_f : ℝ) - 1) * ρ) := by
    rw [← Finset.mul_sum, Finset.sum_add_distrib]
    have hdelta : ∑ j : Fin K_f, (if i = j then (1 : ℝ) - ρ else 0) = 1 - ρ := by
      simp
    have hconst : ∑ _j : Fin K_f, ρ = (K_f : ℝ) * ρ := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [hdelta, hconst]
    ring
  rw [hsum]
  have hne : ψ * (1 + ((K_f : ℝ) - 1) * ρ) ≠ 0 := ne_of_gt (mul_pos hψ hden)
  field_simp [hne]

/-- Exact variance of the within-family average under block-equicorrelated residual
    covariance `Σ_{E,f} = ψ * ((1 - ρ) I + ρ 11^T)` equals `ψ * (1 + (K_f - 1) * ρ) / K_f`. -/
theorem block_equicorr_effective_variance {K_f : ℕ} (hK : 1 ≤ K_f) (ψ ρ : ℝ) :
    (1 / (K_f : ℝ)) ^ 2 *
      ∑ i : Fin K_f, ∑ j : Fin K_f,
        (ψ * ((if i = j then (1 : ℝ) - ρ else 0) + ρ)) =
      ψ * (1 + ((K_f : ℝ) - 1) * ρ) / (K_f : ℝ) := by
  have hKpos : (0 : ℝ) < (K_f : ℝ) := by exact_mod_cast hK
  have hKne : (K_f : ℝ) ≠ 0 := ne_of_gt hKpos
  have hrow : ∀ i : Fin K_f,
      ∑ j : Fin K_f, (ψ * ((if i = j then (1 : ℝ) - ρ else 0) + ρ)) =
        ψ * (1 + ((K_f : ℝ) - 1) * ρ) := by
    intro i
    rw [← Finset.mul_sum, Finset.sum_add_distrib]
    have hdelta : ∑ j : Fin K_f, (if i = j then (1 : ℝ) - ρ else 0) = 1 - ρ := by
      simp
    have hconst : ∑ _j : Fin K_f, ρ = (K_f : ℝ) * ρ := by
      simp [Finset.sum_const, nsmul_eq_mul]
    rw [hdelta, hconst]
    ring
  simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hKne]

/-- Exact Gauss-Markov / Cauchy-Schwarz BLUE lower bound across `F` independent families:
    for any unbiased family weights `∑ f, u f * a f = 1` with effective variances `V f > 0`,
    `(∑ f, a f ^ 2 / V f) * (∑ f, u f ^ 2 * V f) ≥ 1`. -/
theorem hierarchical_blue_gauss_markov_optimality {F : ℕ}
    (a u V : Fin F → ℝ) (hV : ∀ f, 0 < V f)
    (hunb : ∑ f : Fin F, u f * a f = 1) :
    1 ≤ (∑ f : Fin F, a f ^ 2 / V f) * (∑ f : Fin F, u f ^ 2 * V f) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin F))
    (fun f => a f / Real.sqrt (V f)) (fun f => u f * Real.sqrt (V f))
  have hlhs : ∑ f : Fin F, (a f / Real.sqrt (V f)) * (u f * Real.sqrt (V f)) = 1 := by
    have hterm : ∀ f : Fin F,
        (a f / Real.sqrt (V f)) * (u f * Real.sqrt (V f)) = u f * a f := by
      intro f
      have hsq : Real.sqrt (V f) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hV f))
      field_simp [hsq]
    simp_rw [hterm]
    exact hunb
  have hrhs1 : ∑ f : Fin F, (a f / Real.sqrt (V f)) ^ 2 = ∑ f : Fin F, a f ^ 2 / V f := by
    refine Finset.sum_congr rfl ?_
    intro f _
    rw [div_pow, Real.sq_sqrt (le_of_lt (hV f))]
  have hrhs2 : ∑ f : Fin F, (u f * Real.sqrt (V f)) ^ 2 = ∑ f : Fin F, u f ^ 2 * V f := by
    refine Finset.sum_congr rfl ?_
    intro f _
    rw [mul_pow, Real.sq_sqrt (le_of_lt (hV f))]
  rw [hlhs, one_pow, hrhs1, hrhs2] at hcs
  exact hcs

/-- The Hierarchical Block-Precision BLUE family weights
    `u* f = (a f / V f) / (∑ g, a g ^ 2 / V g)` (corresponding to per-judge weights
    `w* j ∝ a_f / (ψ_f * (1 + (K_f - 1) * ρ_f))`) are unbiased and attain the exact
    Gauss-Markov variance lower bound `(∑ g, a g ^ 2 / V g)⁻¹`. -/
theorem hierarchical_blue_attains_lower_bound {F : ℕ}
    (a V : Fin F → ℝ) (hV : ∀ f, 0 < V f)
    (hI : 0 < ∑ g : Fin F, a g ^ 2 / V g) :
    let I := ∑ g : Fin F, a g ^ 2 / V g
    let uStar := fun f : Fin F => (a f / V f) / I
    (∑ f : Fin F, uStar f * a f = 1) ∧
      (∑ f : Fin F, uStar f ^ 2 * V f = I⁻¹) := by
  dsimp only
  set I := ∑ g : Fin F, a g ^ 2 / V g with hI_def
  have hIne : I ≠ 0 := ne_of_gt hI
  constructor
  · have hterm : ∀ f : Fin F, ((a f / V f) / I) * a f = (a f ^ 2 / V f) / I := by
      intro f; ring
    simp_rw [hterm, ← Finset.sum_div]
    exact div_self hIne
  · have hterm : ∀ f : Fin F, ((a f / V f) / I) ^ 2 * V f = (a f ^ 2 / V f) / I ^ 2 := by
      intro f
      have hVne : V f ≠ 0 := ne_of_gt (hV f)
      field_simp [hVne, hIne]
    simp_rw [hterm, ← Finset.sum_div]
    rw [← hI_def]
    field_simp [hIne]

/-- BLUE dominates independent-residual `Factor-EM` (`w_j ∝ a_f / ψ_f`) for any
    hierarchical panel: `Var(Z_BLUE) ≤ Var(Z_ind)`. -/
theorem blue_dominates_independent_em {F : ℕ}
    (a ψ V : Fin F → ℝ) (K : Fin F → ℝ)
    (hV : ∀ f, 0 < V f) (hI : 0 < ∑ g : Fin F, a g ^ 2 / V g)
    (hD : 0 < ∑ g : Fin F, K g * a g ^ 2 / ψ g) :
    let I := ∑ g : Fin F, a g ^ 2 / V g
    let D := ∑ g : Fin F, K g * a g ^ 2 / ψ g
    let uInd := fun f : Fin F => (K f * a f / ψ f) / D
    I⁻¹ ≤ ∑ f : Fin F, uInd f ^ 2 * V f := by
  dsimp only
  set I := ∑ g : Fin F, a g ^ 2 / V g
  set D := ∑ g : Fin F, K g * a g ^ 2 / ψ g
  set uInd := fun f : Fin F => (K f * a f / ψ f) / D
  have hDne : D ≠ 0 := ne_of_gt hD
  have hunb : ∑ f : Fin F, uInd f * a f = 1 := by
    have hterm : ∀ f : Fin F, uInd f * a f = (K f * a f ^ 2 / ψ f) / D := by
      intro f; simp only [uInd]; ring
    simp_rw [hterm, ← Finset.sum_div]
    exact div_self hDne
  have hcs := hierarchical_blue_gauss_markov_optimality a uInd V hV hunb
  rw [inv_le_iff_one_le_mul₀' hI]
  exact hcs

/-- Strict dominance of BLUE over independent-residual `Factor-EM` on two active families:
    whenever effective redundancy masses `m₁ ≠ m₂` (`m_f = 1 + (K_f - 1) ρ_f > 0`),
    `Var(Z_BLUE) < Var(Z_ind)` strictly, with explicit positive Cauchy-Schwarz gap. -/
theorem blue_strictly_dominates_independent_em_two_family
    (a₁ a₂ ψ₁ ψ₂ K₁ K₂ m₁ m₂ : ℝ)
    (ha₁ : a₁ ≠ 0) (ha₂ : a₂ ≠ 0)
    (hψ₁ : 0 < ψ₁) (hψ₂ : 0 < ψ₂)
    (hK₁ : 0 < K₁) (hK₂ : 0 < K₂)
    (hm₁ : 0 < m₁) (hm₂ : 0 < m₂) (hne : m₁ ≠ m₂) :
    let V₁ := ψ₁ * m₁ / K₁
    let V₂ := ψ₂ * m₂ / K₂
    let I := a₁ ^ 2 / V₁ + a₂ ^ 2 / V₂
    let D := K₁ * a₁ ^ 2 / ψ₁ + K₂ * a₂ ^ 2 / ψ₂
    let varInd := ((K₁ * a₁ / ψ₁) / D) ^ 2 * V₁ + ((K₂ * a₂ / ψ₂) / D) ^ 2 * V₂
    I⁻¹ < varInd := by
  dsimp only
  set V₁ := ψ₁ * m₁ / K₁
  set V₂ := ψ₂ * m₂ / K₂
  set I := a₁ ^ 2 / V₁ + a₂ ^ 2 / V₂
  set D := K₁ * a₁ ^ 2 / ψ₁ + K₂ * a₂ ^ 2 / ψ₂
  have hV₁ : 0 < V₁ := div_pos (mul_pos hψ₁ hm₁) hK₁
  have hV₂ : 0 < V₂ := div_pos (mul_pos hψ₂ hm₂) hK₂
  have hI : 0 < I := add_pos (div_pos (sq_pos_of_ne_zero ha₁) hV₁)
    (div_pos (sq_pos_of_ne_zero ha₂) hV₂)
  have hD : 0 < D := add_pos (div_pos (mul_pos hK₁ (sq_pos_of_ne_zero ha₁)) hψ₁)
    (div_pos (mul_pos hK₂ (sq_pos_of_ne_zero ha₂)) hψ₂)
  rw [inv_lt_iff_one_lt_mul₀' hI]
  have hDne : D ≠ 0 := ne_of_gt hD
  have hV₁ne : V₁ ≠ 0 := ne_of_gt hV₁
  have hV₂ne : V₂ ≠ 0 := ne_of_gt hV₂
  have hψ₁ne : ψ₁ ≠ 0 := ne_of_gt hψ₁
  have hψ₂ne : ψ₂ ≠ 0 := ne_of_gt hψ₂
  have hK₁ne : K₁ ≠ 0 := ne_of_gt hK₁
  have hK₂ne : K₂ ≠ 0 := ne_of_gt hK₂
  have hm₁ne : m₁ ≠ 0 := ne_of_gt hm₁
  have hm₂ne : m₂ ≠ 0 := ne_of_gt hm₂
  have hgap : 0 < (K₁ * a₁ ^ 2 / ψ₁) * (K₂ * a₂ ^ 2 / ψ₂) * (m₁ - m₂) ^ 2 / (m₁ * m₂ * D ^ 2) := by
    refine div_pos ?_ (mul_pos (mul_pos hm₁ hm₂) (sq_pos_of_ne_zero hDne))
    refine mul_pos (mul_pos ?_ ?_) (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))
    · exact div_pos (mul_pos hK₁ (sq_pos_of_ne_zero ha₁)) hψ₁
    · exact div_pos (mul_pos hK₂ (sq_pos_of_ne_zero ha₂)) hψ₂
  have hid : I * (((K₁ * a₁ / ψ₁) / D) ^ 2 * V₁ + ((K₂ * a₂ / ψ₂) / D) ^ 2 * V₂) - 1 =
      (K₁ * a₁ ^ 2 / ψ₁) * (K₂ * a₂ ^ 2 / ψ₂) * (m₁ - m₂) ^ 2 / (m₁ * m₂ * D ^ 2) := by
    simp only [I, D, V₁, V₂]
    field_simp [hDne, hψ₁ne, hψ₂ne, hK₁ne, hK₂ne, hm₁ne, hm₂ne]
    ring
  linarith

/-- BLUE dominates hard `1 / K_f` oracle family balancing (`w_j ∝ a_f / (ψ_f K_f)`)
    for any hierarchical panel: `Var(Z_BLUE) ≤ Var(Z_bal)`. -/
theorem blue_dominates_oracle_family_bal {F : ℕ}
    (a ψ V : Fin F → ℝ) (hV : ∀ f, 0 < V f)
    (hI : 0 < ∑ g : Fin F, a g ^ 2 / V g)
    (hB : 0 < ∑ g : Fin F, a g ^ 2 / ψ g) :
    let I := ∑ g : Fin F, a g ^ 2 / V g
    let B := ∑ g : Fin F, a g ^ 2 / ψ g
    let uBal := fun f : Fin F => (a f / ψ f) / B
    I⁻¹ ≤ ∑ f : Fin F, uBal f ^ 2 * V f := by
  dsimp only
  set I := ∑ g : Fin F, a g ^ 2 / V g
  set B := ∑ g : Fin F, a g ^ 2 / ψ g
  set uBal := fun f : Fin F => (a f / ψ f) / B
  have hBne : B ≠ 0 := ne_of_gt hB
  have hunb : ∑ f : Fin F, uBal f * a f = 1 := by
    have hterm : ∀ f : Fin F, uBal f * a f = (a f ^ 2 / ψ f) / B := by
      intro f; simp only [uBal]; ring
    simp_rw [hterm, ← Finset.sum_div]
    exact div_self hBne
  have hcs := hierarchical_blue_gauss_markov_optimality a uBal V hV hunb
  rw [inv_le_iff_one_le_mul₀' hI]
  exact hcs

/-- Strict dominance of BLUE over hard `1 / K_f` family balancing on two active families:
    whenever `m₁ / K₁ ≠ m₂ / K₂` (e.g., unequal family sizes with `ρ_f < 1`),
    `Var(Z_BLUE) < Var(Z_bal)` strictly, explaining clean-panel efficiency gains. -/
theorem blue_strictly_dominates_oracle_bal_two_family
    (a₁ a₂ ψ₁ ψ₂ K₁ K₂ m₁ m₂ : ℝ)
    (ha₁ : a₁ ≠ 0) (ha₂ : a₂ ≠ 0)
    (hψ₁ : 0 < ψ₁) (hψ₂ : 0 < ψ₂)
    (hK₁ : 0 < K₁) (hK₂ : 0 < K₂)
    (hm₁ : 0 < m₁) (hm₂ : 0 < m₂)
    (hne : m₁ / K₁ ≠ m₂ / K₂) :
    let V₁ := ψ₁ * m₁ / K₁
    let V₂ := ψ₂ * m₂ / K₂
    let I := a₁ ^ 2 / V₁ + a₂ ^ 2 / V₂
    let B := a₁ ^ 2 / ψ₁ + a₂ ^ 2 / ψ₂
    let varBal := ((a₁ / ψ₁) / B) ^ 2 * V₁ + ((a₂ / ψ₂) / B) ^ 2 * V₂
    I⁻¹ < varBal := by
  dsimp only
  set V₁ := ψ₁ * m₁ / K₁
  set V₂ := ψ₂ * m₂ / K₂
  set I := a₁ ^ 2 / V₁ + a₂ ^ 2 / V₂
  set B := a₁ ^ 2 / ψ₁ + a₂ ^ 2 / ψ₂
  have hV₁ : 0 < V₁ := div_pos (mul_pos hψ₁ hm₁) hK₁
  have hV₂ : 0 < V₂ := div_pos (mul_pos hψ₂ hm₂) hK₂
  have hI : 0 < I := add_pos (div_pos (sq_pos_of_ne_zero ha₁) hV₁)
    (div_pos (sq_pos_of_ne_zero ha₂) hV₂)
  have hB : 0 < B := add_pos (div_pos (sq_pos_of_ne_zero ha₁) hψ₁)
    (div_pos (sq_pos_of_ne_zero ha₂) hψ₂)
  rw [inv_lt_iff_one_lt_mul₀' hI]
  have hBne : B ≠ 0 := ne_of_gt hB
  have hψ₁ne : ψ₁ ≠ 0 := ne_of_gt hψ₁
  have hψ₂ne : ψ₂ ≠ 0 := ne_of_gt hψ₂
  have hK₁ne : K₁ ≠ 0 := ne_of_gt hK₁
  have hK₂ne : K₂ ≠ 0 := ne_of_gt hK₂
  have hm₁ne : m₁ ≠ 0 := ne_of_gt hm₁
  have hm₂ne : m₂ ≠ 0 := ne_of_gt hm₂
  have hgap : 0 < (a₁ ^ 2 / ψ₁) * (a₂ ^ 2 / ψ₂) * (m₁ * K₂ - m₂ * K₁) ^ 2 /
      (m₁ * m₂ * K₁ * K₂ * B ^ 2) := by
    have hdiff : m₁ * K₂ - m₂ * K₁ ≠ 0 := by
      intro h0
      apply hne
      rw [div_eq_div_iff hK₁ne hK₂ne]
      linarith
    refine div_pos ?_ (mul_pos (mul_pos (mul_pos (mul_pos hm₁ hm₂) hK₁) hK₂)
      (sq_pos_of_ne_zero hBne))
    refine mul_pos (mul_pos ?_ ?_) (sq_pos_of_ne_zero hdiff)
    · exact div_pos (sq_pos_of_ne_zero ha₁) hψ₁
    · exact div_pos (sq_pos_of_ne_zero ha₂) hψ₂
  have hid : I * (((a₁ / ψ₁) / B) ^ 2 * V₁ + ((a₂ / ψ₂) / B) ^ 2 * V₂) - 1 =
      (a₁ ^ 2 / ψ₁) * (a₂ ^ 2 / ψ₂) * (m₁ * K₂ - m₂ * K₁) ^ 2 /
        (m₁ * m₂ * K₁ * K₂ * B ^ 2) := by
    simp only [I, B, V₁, V₂]
    field_simp [hBne, hψ₁ne, hψ₂ne, hK₁ne, hK₂ne, hm₁ne, hm₂ne]
    ring
  linarith

/-- Exact regime interpolation of the effective redundancy mass `m(K_f, ρ) = 1 + (K_f - 1) ρ`:
    `ρ = 0` yields `1` (independent `Factor-EM`), `ρ = 1` yields `K_f` (exact `1/K_f` clone
    balancing), and family precision `K_f / (ψ * (1 + (K_f - 1) ρ))` is antitone in `ρ`. -/
theorem blue_regime_interpolation (K_f ψ ρ₁ ρ₂ : ℝ)
    (hK : 1 ≤ K_f) (hψ : 0 < ψ) (hρ₁ : 0 ≤ ρ₁) (hρle : ρ₁ ≤ ρ₂) :
    (1 + (K_f - 1) * (0 : ℝ) = 1) ∧
    (1 + (K_f - 1) * (1 : ℝ) = K_f) ∧
    (K_f / (ψ * (1 + (K_f - 1) * ρ₂)) ≤ K_f / (ψ * (1 + (K_f - 1) * ρ₁))) := by
  refine ⟨by ring, by ring, ?_⟩
  have hKpos : 0 < K_f := by linarith
  have hKsub : 0 ≤ K_f - 1 := by linarith
  have hden1 : 0 < ψ * (1 + (K_f - 1) * ρ₁) := by
    refine mul_pos hψ ?_
    nlinarith
  have hdenle : ψ * (1 + (K_f - 1) * ρ₁) ≤ ψ * (1 + (K_f - 1) * ρ₂) := by
    have h1 : (K_f - 1) * ρ₁ ≤ (K_f - 1) * ρ₂ := mul_le_mul_of_nonneg_left hρle hKsub
    nlinarith
  exact div_le_div_of_nonneg_left (le_of_lt hKpos) hden1 hdenle

end HierarchicalBlue

/-!
## Section B: Soft-Thresholded Empirical HBP-SRB Stability & Zero Cross-Family Leakage (T7)
-/

section SoftThresholdedHBP

/-- Normalized soft-thresholding operator `T_λ(r) = max(|r| - λ, 0) / (1 - λ)` used in
    `HBP-SRB` to suppress cross-family sample noise while preserving clone mass `T_λ(±1) = 1`. -/
noncomputable def softThr (lam r : ℝ) : ℝ :=
  max (|r| - lam) 0 / (1 - lam)

theorem softThr_nonneg (lam r : ℝ) (hlam : lam < 1) :
    0 ≤ softThr lam r := by
  unfold softThr
  exact div_nonneg (le_max_right _ _) (by linarith)

theorem softThr_zero_of_le (lam r : ℝ) (hr : |r| ≤ lam) :
    softThr lam r = 0 := by
  unfold softThr
  have hle : |r| - lam ≤ 0 := by linarith
  rw [max_eq_right hle, zero_div]

theorem softThr_one (lam r : ℝ) (hlam : lam < 1) (hr : |r| = 1) :
    softThr lam r = 1 := by
  unfold softThr
  rw [hr]
  have hpos : 0 < 1 - lam := by linarith
  rw [max_eq_left (le_of_lt hpos), div_self (ne_of_gt hpos)]

theorem softThr_le_abs (lam r : ℝ) (hlam0 : 0 ≤ lam) (hlam1 : lam < 1) (hr : |r| ≤ 1) :
    softThr lam r ≤ |r| := by
  unfold softThr
  have hpos : 0 < 1 - lam := by linarith
  rw [div_le_iff₀ hpos]
  rcases le_or_gt (|r| - lam) 0 with hle | hgt
  · rw [max_eq_right hle]
    exact mul_nonneg (abs_nonneg r) (le_of_lt hpos)
  · rw [max_eq_left (le_of_lt hgt)]
    nlinarith

/-- Exact `1 / (1 - λ)`-Lipschitz continuity of the normalized soft-thresholding operator. -/
theorem softThr_lipschitz (lam x y : ℝ) (hlam : lam < 1) :
    |softThr lam x - softThr lam y| ≤ |x - y| / (1 - lam) := by
  unfold softThr
  have hpos : 0 < 1 - lam := by linarith
  rw [← sub_div, abs_div, abs_of_pos hpos]
  refine div_le_div_of_nonneg_right ?_ (le_of_lt hpos)
  have h1 : |max (|x| - lam) 0 - max (|y| - lam) 0| ≤ |(|x| - lam) - (|y| - lam)| := by
    rw [abs_le]
    constructor
    · have ha : |y| - lam - (|x| - lam) ≤ |(|x| - lam) - (|y| - lam)| := by
        rw [← neg_sub]; exact neg_le_abs _
      have hb : 0 ≤ |(|x| - lam) - (|y| - lam)| := abs_nonneg _
      have hmax : max (|y| - lam) 0 ≤ max (|x| - lam) 0 + |(|x| - lam) - (|y| - lam)| := by
        refine max_le ?_ ?_
        · linarith [le_max_left (|x| - lam) 0]
        · linarith [le_max_right (|x| - lam) 0]
      linarith
    · have ha : |x| - lam - (|y| - lam) ≤ |(|x| - lam) - (|y| - lam)| := le_abs_self _
      have hb : 0 ≤ |(|x| - lam) - (|y| - lam)| := abs_nonneg _
      have hmax : max (|x| - lam) 0 ≤ max (|y| - lam) 0 + |(|x| - lam) - (|y| - lam)| := by
        refine max_le ?_ ?_
        · linarith [le_max_left (|y| - lam) 0]
        · linarith [le_max_right (|y| - lam) 0]
      linarith
  have h2 : |(|x| - lam) - (|y| - lam)| = |(|x| - |y|)| := by
    congr 1; ring
  have h3 : |(|x| - |y|)| ≤ |x - y| := abs_abs_sub_abs_le_abs_sub x y
  linarith

/-- Exact zero cross-family leakage: whenever all cross-family empirical residual correlations
    lie below the universal threshold `λ`, the empirical soft-thresholded redundancy mass
    depends ONLY on within-family judges `S_f` (zero `K - K_f` leakage). -/
theorem softThr_mass_zero_cross_leakage {K F : ℕ} (fam : Fin K → Fin F)
    (Rhat : Fin K → Fin K → ℝ) (lam : ℝ) (j : Fin K)
    (hcross : ∀ j' : Fin K, fam j' ≠ fam j → |Rhat j j'| ≤ lam) :
    1 + ∑ j' ∈ Finset.univ.erase j, softThr lam (Rhat j j') =
      1 + ∑ j' ∈ (Finset.univ.filter (fun j' : Fin K => fam j' = fam j)).erase j,
        softThr lam (Rhat j j') := by
  congr 1
  symm
  refine Finset.sum_subset ?_ ?_
  · intro x hx
    exact Finset.mem_erase.mpr ⟨(Finset.mem_erase.mp hx).1, Finset.mem_univ x⟩
  · intro x hx hnot
    have hxne : x ≠ j := (Finset.mem_erase.mp hx).1
    have hfam : fam x ≠ fam j := by
      intro heq
      apply hnot
      exact Finset.mem_erase.mpr ⟨hxne, Finset.mem_filter.mpr ⟨Finset.mem_univ x, heq⟩⟩
    exact softThr_zero_of_le lam (Rhat j x) (hcross x hfam)

/-- Finite-sample stability of soft-thresholded empirical mass under zero cross-family
    leakage: the perturbation bound `(K_f - 1) * ε_R / (1 - λ)` depends ONLY on the local
    family size `K_f`, NOT on total panel size `K`. -/
theorem softThr_mass_lipschitz_within_family {K F : ℕ} (fam : Fin K → Fin F)
    (Rhat R : Fin K → Fin K → ℝ) (lam ε_R : ℝ) (hlam : lam < 1) (j : Fin K)
    (hcross_hat : ∀ j' : Fin K, fam j' ≠ fam j → |Rhat j j'| ≤ lam)
    (hcross_true : ∀ j' : Fin K, fam j' ≠ fam j → |R j j'| ≤ lam)
    (hwithin : ∀ j' : Fin K, fam j' = fam j → |Rhat j j' - R j j'| ≤ ε_R) :
    let S_f := Finset.univ.filter (fun j' : Fin K => fam j' = fam j)
    |(1 + ∑ j' ∈ Finset.univ.erase j, softThr lam (Rhat j j')) -
      (1 + ∑ j' ∈ Finset.univ.erase j, softThr lam (R j j'))| ≤
        ((S_f.card : ℝ) - 1) * ε_R / (1 - lam) := by
  dsimp only
  set S_f := Finset.univ.filter (fun j' : Fin K => fam j' = fam j)
  rw [softThr_mass_zero_cross_leakage fam Rhat lam j hcross_hat,
      softThr_mass_zero_cross_leakage fam R lam j hcross_true]
  have hj_mem : j ∈ S_f := by simp [S_f]
  have hcard_pos : 1 ≤ S_f.card := Finset.one_le_card.mpr ⟨j, hj_mem⟩
  have hcard_erase : ((S_f.erase j).card : ℝ) = (S_f.card : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem hj_mem, Nat.cast_sub hcard_pos, Nat.cast_one]
  have hsub : (1 + ∑ j' ∈ S_f.erase j, softThr lam (Rhat j j')) -
      (1 + ∑ j' ∈ S_f.erase j, softThr lam (R j j')) =
      ∑ j' ∈ S_f.erase j, (softThr lam (Rhat j j') - softThr lam (R j j')) := by
    rw [add_sub_add_left_eq_sub, Finset.sum_sub_distrib]
  rw [hsub]
  have hpos : 0 < 1 - lam := by linarith
  calc |∑ j' ∈ S_f.erase j, (softThr lam (Rhat j j') - softThr lam (R j j'))|
      ≤ ∑ j' ∈ S_f.erase j, |softThr lam (Rhat j j') - softThr lam (R j j')| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j' ∈ S_f.erase j, (ε_R / (1 - lam)) := by
          refine Finset.sum_le_sum ?_
          intro j' hj'
          have hfam : fam j' = fam j := (Finset.mem_filter.mp (Finset.mem_of_mem_erase hj')).2
          have hlip := softThr_lipschitz lam (Rhat j j') (R j j') hlam
          have hbound : |Rhat j j' - R j j'| / (1 - lam) ≤ ε_R / (1 - lam) :=
            div_le_div_of_nonneg_right (hwithin j' hfam) (le_of_lt hpos)
          linarith
    _ = ((S_f.erase j).card : ℝ) * (ε_R / (1 - lam)) := by
          rw [Finset.sum_const, nsmul_eq_mul]
    _ = ((S_f.card : ℝ) - 1) * ε_R / (1 - lam) := by
          rw [hcard_erase, mul_div_assoc]

end SoftThresholdedHBP

/-!
## Section C: Diversity-Information Two-Term Law & Unidentifiable Shared-Bias Equivalence (T8)
-/

section DiversityInformationLaw

/-- Two-term Diversity-Information MSE law `MSE(K) = F + (σ² - F) / K`:
    for `0 ≤ F ≤ σ²`, error is bounded below by `F`, non-increasing in `K ≥ 1`,
    and converges to `F` as `K → ∞`. -/
theorem two_term_mse_antitone_and_tendsto (F σ2 : ℝ) (hF : F ≤ σ2) :
    (∀ K : ℕ, 1 ≤ K → F ≤ F + (σ2 - F) / (K : ℝ)) ∧
    (∀ K₁ K₂ : ℕ, 1 ≤ K₁ → K₁ ≤ K₂ →
      F + (σ2 - F) / (K₂ : ℝ) ≤ F + (σ2 - F) / (K₁ : ℝ)) ∧
    Tendsto (fun K : ℕ => F + (σ2 - F) / (K : ℝ)) atTop (nhds F) := by
  refine ⟨?_, ?_, ?_⟩
  · intro K hK
    have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
    have hnum : 0 ≤ σ2 - F := by linarith
    linarith [div_nonneg hnum (le_of_lt hKpos)]
  · intro K₁ K₂ hK₁ hle
    have hK₁pos : (0 : ℝ) < (K₁ : ℝ) := by exact_mod_cast hK₁
    have hKle : (K₁ : ℝ) ≤ (K₂ : ℝ) := by exact_mod_cast hle
    have hnum : 0 ≤ σ2 - F := by linarith
    linarith [div_le_div_of_nonneg_left hnum hK₁pos hKle]
  · have hlim : Tendsto (fun K : ℕ => (σ2 - F) / (K : ℝ)) atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop
    simpa [add_zero] using tendsto_const_nhds.add hlim

/-- Effective independent panel size `K_eff(K) = σ² / (F + (σ² - F) / K)` saturates at
    `σ² / F` for every `K ≥ 1` whenever `0 < F ≤ σ²`, and converges to `σ² / F`. -/
theorem keff_saturation_bound_and_tendsto (F σ2 : ℝ) (hF0 : 0 < F) (hF : F ≤ σ2) :
    (∀ K : ℕ, 1 ≤ K → σ2 / (F + (σ2 - F) / (K : ℝ)) ≤ σ2 / F) ∧
    Tendsto (fun K : ℕ => σ2 / (F + (σ2 - F) / (K : ℝ))) atTop (nhds (σ2 / F)) := by
  have hσ0 : 0 ≤ σ2 := le_trans (le_of_lt hF0) hF
  constructor
  · intro K hK
    have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
    have hge : F ≤ F + (σ2 - F) / (K : ℝ) := by
      linarith [div_nonneg (show 0 ≤ σ2 - F by linarith) (le_of_lt hKpos)]
    exact div_le_div_of_nonneg_left hσ0 hF0 hge
  · have hden : Tendsto (fun K : ℕ => F + (σ2 - F) / (K : ℝ)) atTop (nhds F) :=
      (two_term_mse_antitone_and_tendsto F σ2 hF).2.2
    exact tendsto_const_nhds.div hden (ne_of_gt hF0)

/-- Dark-knowledge orthogonal floor: if the target decomposes as `g_vis + g_dark` on `Fin N`
    with `g_dark` orthogonal to `g_hat - g_vis` (every judge is blind to `g_dark`), then
    any aggregator incurs squared error at least `∑ i, g_dark i ^ 2`. -/
theorem dark_knowledge_orthogonal_lower_bound {N : ℕ}
    (g_hat g_vis g_dark : Fin N → ℝ)
    (horth : ∑ i : Fin N, (g_hat i - g_vis i) * g_dark i = 0) :
    ∑ i : Fin N, g_dark i ^ 2 ≤ ∑ i : Fin N, (g_hat i - (g_vis i + g_dark i)) ^ 2 := by
  have hexp : ∑ i : Fin N, (g_hat i - (g_vis i + g_dark i)) ^ 2 =
      (∑ i : Fin N, (g_hat i - g_vis i) ^ 2) -
        2 * (∑ i : Fin N, (g_hat i - g_vis i) * g_dark i) +
      (∑ i : Fin N, g_dark i ^ 2) := by
    have hterm : ∀ i : Fin N,
        (g_hat i - (g_vis i + g_dark i)) ^ 2 =
          (g_hat i - g_vis i) ^ 2 - 2 * ((g_hat i - g_vis i) * g_dark i) + g_dark i ^ 2 := by
      intro i; ring
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hexp, horth, mul_zero, sub_zero]
  have hnn : 0 ≤ ∑ i : Fin N, (g_hat i - g_vis i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  linarith

/-- Exact observational equivalence (non-identifiability of shared-bias floor from judge
    agreement alone): for any `σ_sh > 0`, `σ_e ≥ 0`, and `ω ∈ (0, 1]`, World A (zero shared
    bias, `F_A = 0`) and World B (shared bias `F_B = ω * σ_sh^2 > 0`) produce IDENTICAL
    per-judge variance and IDENTICAL pairwise inter-judge covariance. -/
theorem shared_bias_observational_equivalence (σ_sh σ_e ω : ℝ)
    (hsh : 0 < σ_sh) (hω0 : 0 < ω) (hω1 : ω ≤ 1) :
    let aA := σ_sh
    let bA := (0 : ℝ)
    let aB := Real.sqrt (1 - ω) * σ_sh
    let bB := Real.sqrt ω * σ_sh
    (aA ^ 2 + bA ^ 2 = aB ^ 2 + bB ^ 2) ∧
    (aA ^ 2 + bA ^ 2 + σ_e ^ 2 = aB ^ 2 + bB ^ 2 + σ_e ^ 2) ∧
    (bA ^ 2 = 0) ∧
    (0 < bB ^ 2) := by
  dsimp only
  have hcov : σ_sh ^ 2 + (0 : ℝ) ^ 2 =
      (Real.sqrt (1 - ω) * σ_sh) ^ 2 + (Real.sqrt ω * σ_sh) ^ 2 := by
    rw [mul_pow, mul_pow, Real.sq_sqrt (by linarith), Real.sq_sqrt (le_of_lt hω0)]
    ring
  refine ⟨hcov, by linarith, by ring, ?_⟩
  rw [mul_pow, Real.sq_sqrt (le_of_lt hω0)]
  exact mul_pos hω0 (sq_pos_of_ne_zero (ne_of_gt hsh))

/-- Anchor calibration rate: estimating an unidentifiable floor from `m` gold anchors
    reduces estimation variance as `σ_F^2 / m → 0`. -/
theorem anchor_floor_estimation_rate (σF2 : ℝ) :
    Tendsto (fun m : ℕ => σF2 / (m : ℝ)) atTop (nhds 0) :=
  tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop

end DiversityInformationLaw
