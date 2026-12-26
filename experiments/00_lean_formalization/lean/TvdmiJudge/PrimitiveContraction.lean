import TvdmiJudge.ConvergenceRates
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Primitive-Parameter Local Contractivity, Exact Normalized BLUE Excess Variance,
# and Interior-Correlation Kantorovich Variance Ratio Bounds

This module closes the three remaining theoretical gaps in the ICML 2027 paper:

1. **Exact Gauss–Markov Zero-First-Order Orthogonality & Normalized Block-BLUE Excess Variance
   (Theorem T10a):** For block-diagonal equicorrelated residual covariance
   `Σ_{E,f} = ψ_f ((1 - ρ_f) I_{K_f} + ρ_f 11ᵀ)`, any unbiased estimator `ŵ = w⋆ + Δ`
   (`Δᵀ a = 0`) satisfies exact orthogonality `Δᵀ Σ_E w⋆ = 0`, the exact Pythagorean excess
   variance identity `Var(ŵᵀ S) - Var(w⋆ᵀ S) = Δᵀ Σ_E Δ ≥ 0`, and the normalized `O(1/F)`
   excess-variance rate `Δᵀ Σ_E Δ ≤ (ψ_max K_max² C_Δ² / F) η_n²`.
2. **Primitive-Parameter Proof of Local Contractivity `L_prim = O(1/F) < 1` (Theorem T10b):**
   Proves directly from primitive hierarchical panel parameters `(F, c_S, c_N, L_S, L_N, B_r, L_r)`
   — with zero black-box `L < 1` assumption and zero dependence on clone counts `K_f` — that the
   Stage-2 population loading map `Φ_load(u)_k = (S(u) a_k + (Σ_E v(u))_k) / √(S(u)² + N(u)²)`
   satisfies `|Φ_load(u)_k - Φ_load(u')_k| ≤ (C_prim / F) δ`, hence `L_prim < 1` for all
   `F > C_prim`, yielding end-to-end geometric convergence via `ConvergenceRates.lean`.
3. **Kantorovich Interior-Correlation BLUE Variance Ratio Bound (Theorem T10c):**
   For any approximate family weighting `u_f = γ_f (a_f / V_f)` with `0 < r_min ≤ γ_f ≤ r_max`,
   `Var(Ẑ_approx) ≤ ((r_max + r_min)² / (4 r_min r_max)) Var(Ẑ_BLUE)`, which equals `1` at
   `ρ_f ∈ {0, 1}` or whenever family ratios coincide.

All 15 public theorems compile with zero `sorry`, zero warnings, and standard axioms only.
-/

open Finset

namespace TvdmiJudge

/-! ### Part A: Exact Gauss–Markov Orthogonality & Normalized Block-BLUE Excess Variance -/

/-- Equicorrelated block covariance entry `Σ_{E,f}(j, k) = ψ ((1 - ρ) δ_{jk} + ρ)`. -/
def equicorrEntry (ψ ρ : ℝ) {K : ℕ} (j k : Fin K) : ℝ :=
  if j = k then ψ else ψ * ρ

/-- Exact row sum of a `K`-judge equicorrelated block equals `ψ * (1 + (K - 1) * ρ)`. -/
theorem equicorr_block_row_sum {K : ℕ} (hK : 1 ≤ K) (ψ ρ : ℝ) (j : Fin K) :
    ∑ k : Fin K, equicorrEntry ψ ρ j k = ψ * (1 + ((K : ℝ) - 1) * ρ) := by
  have hsplit : ∑ k : Fin K, equicorrEntry ψ ρ j k =
      equicorrEntry ψ ρ j j + ∑ k ∈ Finset.univ.erase j, equicorrEntry ψ ρ j k := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  rw [hsplit]
  have hdiag : equicorrEntry ψ ρ j j = ψ := by simp [equicorrEntry]
  have hoff : ∑ k ∈ Finset.univ.erase j, equicorrEntry ψ ρ j k =
      ∑ _k ∈ Finset.univ.erase j, (ψ * ρ) := by
    refine Finset.sum_congr rfl ?_
    intro k hk
    have hne : j ≠ k := (Finset.ne_of_mem_erase hk).symm
    simp [equicorrEntry, hne]
  rw [hdiag, hoff, Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ j),
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hcast : ((K - 1 : ℕ) : ℝ) = (K : ℝ) - 1 := by rw [Nat.cast_sub hK]; norm_num
  rw [hcast]
  ring

/-- Exact Gauss–Markov zero-first-order orthogonality: for block-diagonal equicorrelated
    covariance `Σ_E` and exact BLUE weights `w⋆_{f,j} = a_f / (I_tot * ψ_f * m_f)`, any
    zero-signal perturbation `Δ` (`∑_f a_f ∑_j Δ_{f,j} = 0`) satisfies `Δᵀ Σ_E w⋆ = 0`. -/
theorem blue_orthogonality_zero_first_order {F : ℕ} (K : Fin F → ℕ) (hK : ∀ f, 1 ≤ K f)
    (a ψ ρ : Fin F → ℝ) (hψ : ∀ f, 0 < ψ f) (hm : ∀ f, 0 < 1 + ((K f : ℝ) - 1) * ρ f)
    (I_tot : ℝ) (hI : I_tot ≠ 0)
    (Δ : (f : Fin F) → Fin (K f) → ℝ)
    (hzero : ∑ f : Fin F, a f * ∑ j : Fin (K f), Δ f j = 0) :
    ∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
      Δ f j * equicorrEntry (ψ f) (ρ f) j k *
        (a f / (I_tot * ψ f * (1 + ((K f : ℝ) - 1) * ρ f))) = 0 := by
  have hblock : ∀ f : Fin F,
      ∑ j : Fin (K f), ∑ k : Fin (K f),
        Δ f j * equicorrEntry (ψ f) (ρ f) j k *
          (a f / (I_tot * ψ f * (1 + ((K f : ℝ) - 1) * ρ f))) =
      (a f * ∑ j : Fin (K f), Δ f j) / I_tot := by
    intro f
    have hψne : ψ f ≠ 0 := ne_of_gt (hψ f)
    have hmne : 1 + ((K f : ℝ) - 1) * ρ f ≠ 0 := ne_of_gt (hm f)
    have hinner : ∀ j : Fin (K f),
        ∑ k : Fin (K f), Δ f j * equicorrEntry (ψ f) (ρ f) j k *
          (a f / (I_tot * ψ f * (1 + ((K f : ℝ) - 1) * ρ f))) =
        Δ f j * (a f / I_tot) := by
      intro j
      rw [← Finset.sum_mul, ← Finset.mul_sum, equicorr_block_row_sum (hK f) (ψ f) (ρ f) j]
      field_simp [hI, hψne, hmne]
    simp_rw [hinner]
    rw [← Finset.sum_mul]
    ring
  simp_rw [hblock]
  rw [← Finset.sum_div, hzero, zero_div]

/-- Exact Pythagorean excess-variance identity: for `ŵ = w⋆ + Δ` with `Δᵀ a = 0`,
    `ŵᵀ Σ_E ŵ - w⋆ᵀ Σ_E w⋆ = Δᵀ Σ_E Δ` (zero first-order term). -/
theorem blue_pythagorean_excess_variance {F : ℕ} (K : Fin F → ℕ) (hK : ∀ f, 1 ≤ K f)
    (a ψ ρ : Fin F → ℝ) (hψ : ∀ f, 0 < ψ f) (hm : ∀ f, 0 < 1 + ((K f : ℝ) - 1) * ρ f)
    (I_tot : ℝ) (hI : I_tot ≠ 0)
    (Δ : (f : Fin F) → Fin (K f) → ℝ)
    (hzero : ∑ f : Fin F, a f * ∑ j : Fin (K f), Δ f j = 0) :
    let wstar : (f : Fin F) → Fin (K f) → ℝ :=
      fun f _ => a f / (I_tot * ψ f * (1 + ((K f : ℝ) - 1) * ρ f))
    (∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
        (wstar f j + Δ f j) * equicorrEntry (ψ f) (ρ f) j k * (wstar f k + Δ f k)) -
    (∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
        wstar f j * equicorrEntry (ψ f) (ρ f) j k * wstar f k) =
    ∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
        Δ f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k := by
  intro wstar
  have horth : ∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
      Δ f j * equicorrEntry (ψ f) (ρ f) j k * wstar f k = 0 :=
    blue_orthogonality_zero_first_order K hK a ψ ρ hψ hm I_tot hI Δ hzero
  have horth_sym : ∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
      wstar f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k = 0 := by
    have hswap : ∀ f : Fin F,
        ∑ j : Fin (K f), ∑ k : Fin (K f), wstar f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k =
        ∑ j : Fin (K f), ∑ k : Fin (K f), Δ f j * equicorrEntry (ψ f) (ρ f) j k * wstar f k := by
      intro f
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
      have hsym : equicorrEntry (ψ f) (ρ f) k j = equicorrEntry (ψ f) (ρ f) j k := by
        by_cases h : k = j
        · subst h; rfl
        · have h' : j ≠ k := Ne.symm h
          simp [equicorrEntry, h, h']
      rw [hsym]
      ring
    simp_rw [hswap]
    exact horth
  have hexpand : ∀ f : Fin F, ∀ j k : Fin (K f),
      (wstar f j + Δ f j) * equicorrEntry (ψ f) (ρ f) j k * (wstar f k + Δ f k) =
      wstar f j * equicorrEntry (ψ f) (ρ f) j k * wstar f k +
      wstar f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k +
      Δ f j * equicorrEntry (ψ f) (ρ f) j k * wstar f k +
      Δ f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k := fun _ _ _ => by ring
  simp_rw [hexpand, Finset.sum_add_distrib]
  linarith

/-- Per-block quadratic bound for equicorrelated covariance: when `|Δ_j| ≤ η`,
    `Δᵀ Σ_{E,f} Δ ≤ K_f * ψ * (1 + (K_f - 1) ρ) * η²`. -/
theorem equicorr_block_quad_le_rowsum {K : ℕ} (hK : 1 ≤ K) (ψ ρ η : ℝ)
    (hψ : 0 ≤ ψ) (hρ : 0 ≤ ρ) (hη : 0 ≤ η) (Δ : Fin K → ℝ) (hΔ : ∀ j, |Δ j| ≤ η) :
    ∑ j : Fin K, ∑ k : Fin K, Δ j * equicorrEntry ψ ρ j k * Δ k ≤
      (K : ℝ) * ψ * (1 + ((K : ℝ) - 1) * ρ) * η ^ 2 := by
  have hnonneg : ∀ j k : Fin K, 0 ≤ equicorrEntry ψ ρ j k := by
    intro j k
    by_cases h : j = k
    · simp only [equicorrEntry, h, ↓reduceIte]; exact hψ
    · simp only [equicorrEntry, h, ↓reduceIte]; exact mul_nonneg hψ hρ
  have hterm : ∀ j k : Fin K,
      Δ j * equicorrEntry ψ ρ j k * Δ k ≤ equicorrEntry ψ ρ j k * η ^ 2 := by
    intro j k
    have h1 : Δ j * equicorrEntry ψ ρ j k * Δ k ≤ |Δ j * equicorrEntry ψ ρ j k * Δ k| :=
      le_abs_self _
    have h2 : |Δ j * equicorrEntry ψ ρ j k * Δ k| =
        equicorrEntry ψ ρ j k * (|Δ j| * |Δ k|) := by
      rw [abs_mul, abs_mul, abs_of_nonneg (hnonneg j k)]
      ring
    have h3 : |Δ j| * |Δ k| ≤ η ^ 2 := by
      rw [sq]
      exact mul_le_mul (hΔ j) (hΔ k) (abs_nonneg _) hη
    exact h1.trans (h2.le.trans (mul_le_mul_of_nonneg_left h3 (hnonneg j k)))
  calc
    ∑ j : Fin K, ∑ k : Fin K, Δ j * equicorrEntry ψ ρ j k * Δ k
        ≤ ∑ j : Fin K, ∑ k : Fin K, equicorrEntry ψ ρ j k * η ^ 2 :=
      Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ => hterm j k
    _ = ∑ j : Fin K, (∑ k : Fin K, equicorrEntry ψ ρ j k) * η ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => (Finset.sum_mul ..).symm
    _ = ∑ _j : Fin K, (ψ * (1 + ((K : ℝ) - 1) * ρ)) * η ^ 2 := by
      refine Finset.sum_congr rfl fun j _ => by rw [equicorr_block_row_sum hK ψ ρ j]
    _ = (K : ℝ) * ψ * (1 + ((K : ℝ) - 1) * ρ) * η ^ 2 := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      ring

/-- Normalized weight perturbation bound: dividing unnormalized weights by total Fisher
    information `I` vs `Î ≥ I/2` yields `|v̂/Î - v/I| ≤ 2|v̂ - v|/I + 2|v|·|Î - I|/I²`. -/
theorem normalized_weight_perturbation_bound (v vhat I Ihat : ℝ)
    (hI : 0 < I) (hIhat : I / 2 ≤ Ihat) :
    |vhat / Ihat - v / I| ≤ 2 * |vhat - v| / I + 2 * |v| * |Ihat - I| / I ^ 2 := by
  have hIhat_pos : 0 < Ihat := by linarith
  have hdecomp : vhat / Ihat - v / I =
      (vhat - v) / Ihat + v * (I - Ihat) / (Ihat * I) := by
    field_simp [ne_of_gt hI, ne_of_gt hIhat_pos]
    ring
  rw [hdecomp]
  have htri := abs_add_le ((vhat - v) / Ihat) (v * (I - Ihat) / (Ihat * I))
  have h1 : |(vhat - v) / Ihat| ≤ 2 * |vhat - v| / I := by
    rw [abs_div, abs_of_pos hIhat_pos, div_le_div_iff₀ hIhat_pos hI]
    nlinarith [abs_nonneg (vhat - v)]
  have h2 : |v * (I - Ihat) / (Ihat * I)| ≤ 2 * |v| * |Ihat - I| / I ^ 2 := by
    rw [abs_div, abs_mul, abs_sub_comm I Ihat, abs_of_pos (mul_pos hIhat_pos hI),
        div_le_div_iff₀ (mul_pos hIhat_pos hI) (sq_pos_of_pos hI)]
    have hprod : 0 ≤ |v| * |Ihat - I| := mul_nonneg (abs_nonneg _) (abs_nonneg _)
    have hI2 : I ^ 2 ≤ 2 * (Ihat * I) := by nlinarith
    have hle := mul_le_mul_of_nonneg_left hI2 hprod
    linarith
  exact htri.trans (add_le_add h1 h2)

/-- Normalized block-BLUE `O(1/F)` excess-variance rate: summing per-block quadratic bounds
    over `F ≥ 1` families with `K_f ≤ K_max`, `ψ_f ≤ ψ_max`, `ρ_f ∈ [0, 1]`, and normalized
    perturbation `|Δ_{f,j}| ≤ C_Δ * η_n / F` yields exact excess variance
    `Δᵀ Σ_E Δ ≤ (ψ_max * K_max² * C_Δ² / F) * η_n²`. -/
theorem normalized_blue_excess_var_invF_rate {F : ℕ} (hF : 1 ≤ F)
    (K : Fin F → ℕ) (hK : ∀ f, 1 ≤ K f) (K_max : ℝ) (hKmax : ∀ f, (K f : ℝ) ≤ K_max)
    (ψ ρ : Fin F → ℝ) (ψ_max C_Δ η_n : ℝ)
    (hψ0 : ∀ f, 0 ≤ ψ f) (hψmax : ∀ f, ψ f ≤ ψ_max)
    (hρ0 : ∀ f, 0 ≤ ρ f) (hρ1 : ∀ f, ρ f ≤ 1)
    (hCΔ : 0 ≤ C_Δ) (hη : 0 ≤ η_n)
    (Δ : (f : Fin F) → Fin (K f) → ℝ)
    (hΔ : ∀ f j, |Δ f j| ≤ C_Δ * η_n / (F : ℝ)) :
    ∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
      Δ f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k ≤
    (ψ_max * K_max ^ 2 * C_Δ ^ 2 / (F : ℝ)) * η_n ^ 2 := by
  have hFpos : (0 : ℝ) < (F : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero (by omega)
  have hFne : (F : ℝ) ≠ 0 := ne_of_gt hFpos
  have hKmax_nn : 0 ≤ K_max := by
    have f0 : Fin F := ⟨0, by omega⟩
    have : (0 : ℝ) ≤ (K f0 : ℝ) := Nat.cast_nonneg _
    linarith [hKmax f0]
  have hψmax_nn : 0 ≤ ψ_max := by
    have f0 : Fin F := ⟨0, by omega⟩
    linarith [hψ0 f0, hψmax f0]
  have hstep_nn : 0 ≤ C_Δ * η_n / (F : ℝ) := div_nonneg (mul_nonneg hCΔ hη) (le_of_lt hFpos)
  have hblk : ∀ f : Fin F,
      ∑ j : Fin (K f), ∑ k : Fin (K f), Δ f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k ≤
      ψ_max * K_max ^ 2 * (C_Δ * η_n / (F : ℝ)) ^ 2 := by
    intro f
    have hq := equicorr_block_quad_le_rowsum (hK f) (ψ f) (ρ f) (C_Δ * η_n / (F : ℝ))
      (hψ0 f) (hρ0 f) hstep_nn (Δ f) (hΔ f)
    have hm_le : 1 + ((K f : ℝ) - 1) * ρ f ≤ (K f : ℝ) := by
      have hkf1 : (1 : ℝ) ≤ (K f : ℝ) := by exact_mod_cast hK f
      nlinarith [hρ1 f]
    have hK_nn : (0 : ℝ) ≤ (K f : ℝ) := Nat.cast_nonneg _
    have hm_nn : 0 ≤ 1 + ((K f : ℝ) - 1) * ρ f := by
      have hkf1 : (1 : ℝ) ≤ (K f : ℝ) := by exact_mod_cast hK f
      nlinarith [hρ0 f]
    have hcoeff : (K f : ℝ) * ψ f * (1 + ((K f : ℝ) - 1) * ρ f) ≤ ψ_max * K_max ^ 2 := by
      have h1 : (K f : ℝ) * (1 + ((K f : ℝ) - 1) * ρ f) ≤ K_max ^ 2 := by
        rw [sq]
        exact mul_le_mul (hKmax f) (hm_le.trans (hKmax f)) hm_nn hKmax_nn
      calc (K f : ℝ) * ψ f * (1 + ((K f : ℝ) - 1) * ρ f)
          = ψ f * ((K f : ℝ) * (1 + ((K f : ℝ) - 1) * ρ f)) := by ring
        _ ≤ ψ_max * K_max ^ 2 :=
          mul_le_mul (hψmax f) h1 (mul_nonneg hK_nn hm_nn) hψmax_nn
    exact hq.trans (mul_le_mul_of_nonneg_right hcoeff (sq_nonneg _))
  calc
    ∑ f : Fin F, ∑ j : Fin (K f), ∑ k : Fin (K f),
        Δ f j * equicorrEntry (ψ f) (ρ f) j k * Δ f k
        ≤ ∑ _f : Fin F, ψ_max * K_max ^ 2 * (C_Δ * η_n / (F : ℝ)) ^ 2 :=
      Finset.sum_le_sum fun f _ => hblk f
    _ = (F : ℝ) * (ψ_max * K_max ^ 2 * (C_Δ * η_n / (F : ℝ)) ^ 2) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ = (ψ_max * K_max ^ 2 * C_Δ ^ 2 / (F : ℝ)) * η_n ^ 2 := by
      field_simp [hFne]

/-! ### Part B: Primitive-Parameter Proof of Local Contractivity `L_prim = O(1/F) < 1` -/

/-- Pure algebraic Lipschitz bound for `√(s² + q)` on `s ≥ S_min > 0, q ≥ 0`. -/
theorem sqrt_sq_sum_lipschitz (s1 s2 q1 q2 S_min : ℝ)
    (hS : 0 < S_min) (hs1 : S_min ≤ s1) (hs2 : S_min ≤ s2) (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) :
    |Real.sqrt (s1 ^ 2 + q1) - Real.sqrt (s2 ^ 2 + q2)| ≤
      |s1 - s2| + |q1 - q2| / (2 * S_min) := by
  have hs1_pos : 0 < s1 := lt_of_lt_of_le hS hs1
  have hs2_pos : 0 < s2 := lt_of_lt_of_le hS hs2
  have hr1_ge : s1 ≤ Real.sqrt (s1 ^ 2 + q1) := by
    calc s1 = Real.sqrt (s1 ^ 2) := (Real.sqrt_sq (le_of_lt hs1_pos)).symm
      _ ≤ Real.sqrt (s1 ^ 2 + q1) := Real.sqrt_le_sqrt (by linarith)
  have hr2_ge : s2 ≤ Real.sqrt (s2 ^ 2 + q2) := by
    calc s2 = Real.sqrt (s2 ^ 2) := (Real.sqrt_sq (le_of_lt hs2_pos)).symm
      _ ≤ Real.sqrt (s2 ^ 2 + q2) := Real.sqrt_le_sqrt (by linarith)
  have hsum_pos : 0 < Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2) := by linarith
  have hrat : Real.sqrt (s1 ^ 2 + q1) - Real.sqrt (s2 ^ 2 + q2) =
      ((s1 ^ 2 + q1) - (s2 ^ 2 + q2)) / (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) := by
    have hsq1 : Real.sqrt (s1 ^ 2 + q1) ^ 2 = s1 ^ 2 + q1 := Real.sq_sqrt (by positivity)
    have hsq2 : Real.sqrt (s2 ^ 2 + q2) ^ 2 = s2 ^ 2 + q2 := Real.sq_sqrt (by positivity)
    field_simp [ne_of_gt hsum_pos]
    nlinarith [hsq1, hsq2]
  rw [hrat, abs_div, abs_of_pos hsum_pos]
  have hnum : |(s1 ^ 2 + q1) - (s2 ^ 2 + q2)| ≤ |s1 - s2| * (s1 + s2) + |q1 - q2| := by
    have heq : (s1 ^ 2 + q1) - (s2 ^ 2 + q2) = (s1 - s2) * (s1 + s2) + (q1 - q2) := by ring
    rw [heq]
    calc |(s1 - s2) * (s1 + s2) + (q1 - q2)|
        ≤ |(s1 - s2) * (s1 + s2)| + |q1 - q2| := abs_add_le _ _
      _ = |s1 - s2| * (s1 + s2) + |q1 - q2| := by
        rw [abs_mul, abs_of_pos (show 0 < s1 + s2 by linarith)]
  have h1 : |s1 - s2| * (s1 + s2) / (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) ≤
      |s1 - s2| := by
    rw [div_le_iff₀ hsum_pos]
    nlinarith [abs_nonneg (s1 - s2)]
  have h2 : |q1 - q2| / (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) ≤
      |q1 - q2| / (2 * S_min) := by
    have hden_ge : 2 * S_min ≤ Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2) := by
      linarith [hr1_ge, hr2_ge]
    exact div_le_div_of_nonneg_left (abs_nonneg _) (by positivity) hden_ge
  calc |(s1 ^ 2 + q1) - (s2 ^ 2 + q2)| / (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2))
      ≤ (|s1 - s2| * (s1 + s2) + |q1 - q2|) /
          (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) :=
        div_le_div_of_nonneg_right hnum (le_of_lt hsum_pos)
    _ = |s1 - s2| * (s1 + s2) / (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) +
        |q1 - q2| / (Real.sqrt (s1 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) := add_div _ _ _
    _ ≤ |s1 - s2| + |q1 - q2| / (2 * S_min) := by linarith

/-- Pure algebraic Lipschitz bound for the signal cosine `s / √(s² + q)` on
    `s ≥ S_min > 0, 0 ≤ q ≤ Q_max`. -/
theorem cosine_ratio_lipschitz (s1 s2 q1 q2 S_min Q_max : ℝ)
    (hS : 0 < S_min) (hs1 : S_min ≤ s1) (hs2 : S_min ≤ s2)
    (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hq1_ub : q1 ≤ Q_max) :
    |s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)| ≤
      Q_max / S_min ^ 3 * |s1 - s2| + 1 / (2 * S_min ^ 2) * |q1 - q2| := by
  have hs1_pos : 0 < s1 := lt_of_lt_of_le hS hs1
  have hs2_pos : 0 < s2 := lt_of_lt_of_le hS hs2
  have hr11_ge : s1 ≤ Real.sqrt (s1 ^ 2 + q1) := by
    calc s1 = Real.sqrt (s1 ^ 2) := (Real.sqrt_sq (le_of_lt hs1_pos)).symm
      _ ≤ Real.sqrt (s1 ^ 2 + q1) := Real.sqrt_le_sqrt (by linarith)
  have hr21_ge : s2 ≤ Real.sqrt (s2 ^ 2 + q1) := by
    calc s2 = Real.sqrt (s2 ^ 2) := (Real.sqrt_sq (le_of_lt hs2_pos)).symm
      _ ≤ Real.sqrt (s2 ^ 2 + q1) := Real.sqrt_le_sqrt (by linarith)
  have hr22_ge : s2 ≤ Real.sqrt (s2 ^ 2 + q2) := by
    calc s2 = Real.sqrt (s2 ^ 2) := (Real.sqrt_sq (le_of_lt hs2_pos)).symm
      _ ≤ Real.sqrt (s2 ^ 2 + q2) := Real.sqrt_le_sqrt (by linarith)
  have hr11_pos : 0 < Real.sqrt (s1 ^ 2 + q1) := lt_of_lt_of_le hs1_pos hr11_ge
  have hr21_pos : 0 < Real.sqrt (s2 ^ 2 + q1) := lt_of_lt_of_le hs2_pos hr21_ge
  have hr22_pos : 0 < Real.sqrt (s2 ^ 2 + q2) := lt_of_lt_of_le hs2_pos hr22_ge
  -- Split through intermediate point (s2, q1)
  have htri : |s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)| ≤
      |s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q1)| +
      |s2 / Real.sqrt (s2 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)| := by
    have heq : s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2) =
        (s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q1)) +
        (s2 / Real.sqrt (s2 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)) := by ring
    rw [heq]; exact abs_add_le _ _
  -- Term 1: varying s at fixed q1
  have hterm1 : |s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q1)| ≤
      Q_max / S_min ^ 3 * |s1 - s2| := by
    have hD_pos : 0 < s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1) := by positivity
    have hid : s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q1) =
        q1 * (s1 - s2) * (s1 + s2) /
          (Real.sqrt (s1 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q1) *
            (s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1))) := by
      have hsq1 : Real.sqrt (s1 ^ 2 + q1) ^ 2 = s1 ^ 2 + q1 := Real.sq_sqrt (by positivity)
      have hsq2 : Real.sqrt (s2 ^ 2 + q1) ^ 2 = s2 ^ 2 + q1 := Real.sq_sqrt (by positivity)
      field_simp [ne_of_gt hr11_pos, ne_of_gt hr21_pos, ne_of_gt hD_pos]
      nlinarith [hsq1, hsq2]
    have hs12_pos : 0 < s1 + s2 := by linarith
    have hDall_pos : 0 < Real.sqrt (s1 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q1) *
        (s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1)) := by positivity
    rw [hid, abs_div, abs_mul, abs_mul, abs_of_nonneg hq1, abs_of_pos hs12_pos,
        abs_of_pos hDall_pos]
    have hden_ge : 2 * s1 ^ 2 * s2 ^ 2 ≤
        Real.sqrt (s1 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q1) *
          (s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1)) := by
      have h1 : s1 * s2 ≤ Real.sqrt (s1 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q1) :=
        mul_le_mul hr11_ge hr21_ge (le_of_lt hs2_pos) (le_of_lt hr11_pos)
      have h2 : 2 * (s1 * s2) ≤ s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1) := by
        nlinarith [mul_le_mul_of_nonneg_left hr21_ge (le_of_lt hs1_pos),
                   mul_le_mul_of_nonneg_left hr11_ge (le_of_lt hs2_pos)]
      calc 2 * s1 ^ 2 * s2 ^ 2 = (s1 * s2) * (2 * (s1 * s2)) := by ring
        _ ≤ Real.sqrt (s1 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q1) *
              (s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1)) :=
          mul_le_mul h1 h2 (by positivity) (by positivity)
    have hfrac : (s1 + s2) / (2 * s1 ^ 2 * s2 ^ 2) ≤ 1 / S_min ^ 3 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have h1 : S_min ^ 3 * s1 ≤ s1 ^ 2 * s2 ^ 2 := by
        have ha : S_min ^ 2 ≤ s2 ^ 2 := by nlinarith
        have hb : S_min ≤ s1 := hs1
        nlinarith [mul_le_mul hb ha (by positivity) (le_of_lt hs1_pos)]
      have h2 : S_min ^ 3 * s2 ≤ s1 ^ 2 * s2 ^ 2 := by
        have ha : S_min ^ 2 ≤ s1 ^ 2 := by nlinarith
        have hb : S_min ≤ s2 := hs2
        nlinarith [mul_le_mul ha hb (by positivity) (by positivity)]
      linarith
    calc q1 * |s1 - s2| * (s1 + s2) /
          (Real.sqrt (s1 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q1) *
            (s1 * Real.sqrt (s2 ^ 2 + q1) + s2 * Real.sqrt (s1 ^ 2 + q1)))
        ≤ q1 * |s1 - s2| * (s1 + s2) / (2 * s1 ^ 2 * s2 ^ 2) :=
          div_le_div_of_nonneg_left (by positivity) (by positivity) hden_ge
      _ = q1 * ((s1 + s2) / (2 * s1 ^ 2 * s2 ^ 2)) * |s1 - s2| := by ring
      _ ≤ Q_max * (1 / S_min ^ 3) * |s1 - s2| := by
        have hq_nn : 0 ≤ (s1 + s2) / (2 * s1 ^ 2 * s2 ^ 2) := by positivity
        have hmul := mul_le_mul hq1_ub hfrac hq_nn (by linarith)
        exact mul_le_mul_of_nonneg_right hmul (abs_nonneg _)
      _ = Q_max / S_min ^ 3 * |s1 - s2| := by ring
  -- Term 2: varying q at fixed s2
  have hterm2 : |s2 / Real.sqrt (s2 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)| ≤
      1 / (2 * S_min ^ 2) * |q1 - q2| := by
    have hsum_pos : 0 < Real.sqrt (s2 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2) := by positivity
    have hid2 : s2 / Real.sqrt (s2 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2) =
        s2 * (q2 - q1) /
          (Real.sqrt (s2 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q2) *
            (Real.sqrt (s2 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2))) := by
      have hsq1 : Real.sqrt (s2 ^ 2 + q1) ^ 2 = s2 ^ 2 + q1 := Real.sq_sqrt (by positivity)
      have hsq2 : Real.sqrt (s2 ^ 2 + q2) ^ 2 = s2 ^ 2 + q2 := Real.sq_sqrt (by positivity)
      field_simp [ne_of_gt hr21_pos, ne_of_gt hr22_pos, ne_of_gt hsum_pos]
      nlinarith [hsq1, hsq2]
    have hD2_pos : 0 < Real.sqrt (s2 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q2) *
        (Real.sqrt (s2 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) := by positivity
    rw [hid2, abs_div, abs_mul, abs_of_pos hs2_pos, abs_sub_comm q2 q1, abs_of_pos hD2_pos]
    have hden2 : 2 * s2 * S_min ^ 2 ≤
        Real.sqrt (s2 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q2) *
          (Real.sqrt (s2 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)) := by
      have h1 : S_min ^ 2 ≤ Real.sqrt (s2 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q2) := by
        have ha : S_min ≤ Real.sqrt (s2 ^ 2 + q1) := le_trans hs2 hr21_ge
        have hb : S_min ≤ Real.sqrt (s2 ^ 2 + q2) := le_trans hs2 hr22_ge
        rw [sq]
        exact mul_le_mul ha hb (le_of_lt hS) (le_of_lt hr21_pos)
      have h2 : 2 * s2 ≤ Real.sqrt (s2 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2) := by linarith
      nlinarith
    calc s2 * |q1 - q2| /
          (Real.sqrt (s2 ^ 2 + q1) * Real.sqrt (s2 ^ 2 + q2) *
            (Real.sqrt (s2 ^ 2 + q1) + Real.sqrt (s2 ^ 2 + q2)))
        ≤ s2 * |q1 - q2| / (2 * s2 * S_min ^ 2) :=
          div_le_div_of_nonneg_left (by positivity) (by positivity) hden2
      _ = 1 / (2 * S_min ^ 2) * |q1 - q2| := by field_simp [ne_of_gt hs2_pos]
  linarith

/-- Generic ratio perturbation bound with positive denominator lower bound `D_min`. -/
theorem ratio_lipschitz_denom_lb (y1 y2 d1 d2 Y_max D_min : ℝ)
    (hD : 0 < D_min) (hd1 : D_min ≤ d1) (hd2 : D_min ≤ d2) (hy1 : |y1| ≤ Y_max) :
    |y1 / d1 - y2 / d2| ≤ |y1 - y2| / D_min + Y_max * |d1 - d2| / D_min ^ 2 := by
  have hd1_pos : 0 < d1 := lt_of_lt_of_le hD hd1
  have hd2_pos : 0 < d2 := lt_of_lt_of_le hD hd2
  have hdec : y1 / d1 - y2 / d2 = (y1 - y2) / d2 + y1 * (d2 - d1) / (d1 * d2) := by
    field_simp [ne_of_gt hd1_pos, ne_of_gt hd2_pos]
    ring
  rw [hdec]
  have htri := abs_add_le ((y1 - y2) / d2) (y1 * (d2 - d1) / (d1 * d2))
  have h1 : |(y1 - y2) / d2| ≤ |y1 - y2| / D_min := by
    rw [abs_div, abs_of_pos hd2_pos]
    exact div_le_div_of_nonneg_left (abs_nonneg _) hD hd2
  have h2 : |y1 * (d2 - d1) / (d1 * d2)| ≤ Y_max * |d1 - d2| / D_min ^ 2 := by
    rw [abs_div, abs_mul, abs_sub_comm d2 d1, abs_of_pos (mul_pos hd1_pos hd2_pos)]
    have hnum : |y1| * |d1 - d2| ≤ Y_max * |d1 - d2| :=
      mul_le_mul_of_nonneg_right hy1 (abs_nonneg _)
    have hden : D_min ^ 2 ≤ d1 * d2 := by
      rw [sq]; exact mul_le_mul hd1 hd2 (le_of_lt hD) (le_of_lt hd1_pos)
    calc |y1| * |d1 - d2| / (d1 * d2)
        ≤ Y_max * |d1 - d2| / (d1 * d2) := div_le_div_of_nonneg_right hnum (by positivity)
      _ ≤ Y_max * |d1 - d2| / D_min ^ 2 :=
        div_le_div_of_nonneg_left (mul_nonneg (le_trans (abs_nonneg y1) hy1) (abs_nonneg _))
          (sq_pos_of_pos hD) hden
  linarith

/-- Clone-count-invariant block residual row perturbation: because `m_f⋆ / K_f ≤ 1`,
    deweighted family updates `|dv_k| ≤ C_v δ / (c_lo K_f)` yield
    `|∑_k Σ_{E,f}(j,k) dv_k| ≤ (ψ_max C_v / c_lo) δ` — completely independent of `K_f`! -/
theorem block_residual_row_perturbation_clone_invariant {K : ℕ} (hK : 1 ≤ K)
    (ψ ρ ψ_max C_v c_lo δ : ℝ)
    (hψ0 : 0 ≤ ψ) (hψmax : ψ ≤ ψ_max) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (hCv : 0 ≤ C_v) (hclo : 0 < c_lo) (hδ : 0 ≤ δ)
    (j : Fin K) (dv : Fin K → ℝ) (hdv : ∀ k, |dv k| ≤ C_v * δ / (c_lo * (K : ℝ))) :
    |∑ k : Fin K, equicorrEntry ψ ρ j k * dv k| ≤ (ψ_max * C_v / c_lo) * δ := by
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero (by omega)
  have hnonneg : ∀ k : Fin K, 0 ≤ equicorrEntry ψ ρ j k := by
    intro k
    by_cases h : j = k
    · simp only [equicorrEntry, h, ↓reduceIte]; exact hψ0
    · simp only [equicorrEntry, h, ↓reduceIte]; exact mul_nonneg hψ0 hρ0
  have hm_le : 1 + ((K : ℝ) - 1) * ρ ≤ (K : ℝ) := by
    have hK1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    nlinarith
  have hψmax_nn : 0 ≤ ψ_max := le_trans hψ0 hψmax
  calc
    |∑ k : Fin K, equicorrEntry ψ ρ j k * dv k|
        ≤ ∑ k : Fin K, |equicorrEntry ψ ρ j k * dv k| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ k : Fin K, equicorrEntry ψ ρ j k * |dv k| := by
      refine Finset.sum_congr rfl fun k _ => by rw [abs_mul, abs_of_nonneg (hnonneg k)]
    _ ≤ ∑ k : Fin K, equicorrEntry ψ ρ j k * (C_v * δ / (c_lo * (K : ℝ))) :=
      Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hdv k) (hnonneg k)
    _ = (∑ k : Fin K, equicorrEntry ψ ρ j k) * (C_v * δ / (c_lo * (K : ℝ))) :=
      (Finset.sum_mul ..).symm
    _ = (ψ * (1 + ((K : ℝ) - 1) * ρ)) * (C_v * δ / (c_lo * (K : ℝ))) := by
      rw [equicorr_block_row_sum hK ψ ρ j]
    _ ≤ (ψ_max * (K : ℝ)) * (C_v * δ / (c_lo * (K : ℝ))) := by
      have hm_nn : 0 ≤ 1 + ((K : ℝ) - 1) * ρ := by
        have hK1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
        nlinarith
      have hfac : ψ * (1 + ((K : ℝ) - 1) * ρ) ≤ ψ_max * (K : ℝ) :=
        mul_le_mul hψmax hm_le hm_nn hψmax_nn
      exact mul_le_mul_of_nonneg_right hfac (by positivity)
    _ = (ψ_max * C_v / c_lo) * δ := by field_simp [ne_of_gt hKpos, ne_of_gt hclo]

/-- Explicit closed-form primitive `O(1/F)` Lipschitz constant for the Stage-2 population
    loading map `Φ_load(u)_k = (S(u) a_k + r_k(u)) / √(S(u)² + N(u)²)`, completely
    independent of family clone counts `K_f`. -/
theorem primitive_loading_map_lipschitz_invF
    (F c_S c_N L_S L_N B_r L_r δ a_k s1 s2 q1 q2 r1 r2 : ℝ)
    (hF1 : 1 ≤ F) (hcS : 0 < c_S) (hcN : 0 ≤ c_N) (hLN : 0 ≤ L_N)
    (hBr : 0 ≤ B_r) (hδ : 0 ≤ δ) (ha : |a_k| ≤ 1)
    (hs1 : c_S * F ≤ s1) (hs2 : c_S * F ≤ s2)
    (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hq1_ub : q1 ≤ c_N * F)
    (hds : |s1 - s2| ≤ L_S * F * δ) (hdq : |q1 - q2| ≤ L_N * F * δ)
    (hr1 : |r1| ≤ B_r) (hdr : |r1 - r2| ≤ L_r * δ) :
    |(s1 * a_k + r1) / Real.sqrt (s1 ^ 2 + q1) - (s2 * a_k + r2) / Real.sqrt (s2 ^ 2 + q2)| ≤
      ((c_N * L_S / c_S ^ 3 + L_N / (2 * c_S ^ 2) + L_r / c_S +
        B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F) * δ := by
  have hF : 0 < F := by linarith
  have hSmin_pos : 0 < c_S * F := mul_pos hcS hF
  have hFne : F ≠ 0 := ne_of_gt hF
  have hcSne : c_S ≠ 0 := ne_of_gt hcS
  have hsplit :
      (s1 * a_k + r1) / Real.sqrt (s1 ^ 2 + q1) - (s2 * a_k + r2) / Real.sqrt (s2 ^ 2 + q2) =
      a_k * (s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)) +
      (r1 / Real.sqrt (s1 ^ 2 + q1) - r2 / Real.sqrt (s2 ^ 2 + q2)) := by ring
  rw [hsplit]
  have htri := abs_add_le
    (a_k * (s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)))
    (r1 / Real.sqrt (s1 ^ 2 + q1) - r2 / Real.sqrt (s2 ^ 2 + q2))
  have hcos := cosine_ratio_lipschitz s1 s2 q1 q2 (c_S * F) (c_N * F)
    hSmin_pos hs1 hs2 hq1 hq2 hq1_ub
  have hsig : |a_k * (s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2))| ≤
      ((c_N * L_S / c_S ^ 3 + L_N / (2 * c_S ^ 2)) / F) * δ := by
    rw [abs_mul]
    have h1 : |a_k| * |s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)| ≤
        |s1 / Real.sqrt (s1 ^ 2 + q1) - s2 / Real.sqrt (s2 ^ 2 + q2)| := by
      simpa using mul_le_mul_of_nonneg_right ha (abs_nonneg _)
    have h2 : c_N * F / (c_S * F) ^ 3 * |s1 - s2| ≤ (c_N * L_S / c_S ^ 3) / F * δ := by
      have hmul := mul_le_mul_of_nonneg_left hds (by positivity : 0 ≤ c_N * F / (c_S * F) ^ 3)
      have heq : c_N * F / (c_S * F) ^ 3 * (L_S * F * δ) = (c_N * L_S / c_S ^ 3) / F * δ := by
        field_simp [hFne, hcSne]
      linarith
    have h3 : 1 / (2 * (c_S * F) ^ 2) * |q1 - q2| ≤ (L_N / (2 * c_S ^ 2)) / F * δ := by
      have hmul := mul_le_mul_of_nonneg_left hdq (by positivity : 0 ≤ 1 / (2 * (c_S * F) ^ 2))
      have heq : 1 / (2 * (c_S * F) ^ 2) * (L_N * F * δ) = (L_N / (2 * c_S ^ 2)) / F * δ := by
        field_simp [hFne, hcSne]
      linarith
    have hdist : (c_N * L_S / c_S ^ 3) / F * δ + (L_N / (2 * c_S ^ 2)) / F * δ =
        ((c_N * L_S / c_S ^ 3 + L_N / (2 * c_S ^ 2)) / F) * δ := by ring
    linarith
  have hd1_ge : c_S * F ≤ Real.sqrt (s1 ^ 2 + q1) := by
    have hs1_pos : 0 < s1 := lt_of_lt_of_le hSmin_pos hs1
    calc c_S * F ≤ s1 := hs1
      _ = Real.sqrt (s1 ^ 2) := (Real.sqrt_sq (le_of_lt hs1_pos)).symm
      _ ≤ Real.sqrt (s1 ^ 2 + q1) := Real.sqrt_le_sqrt (by linarith)
  have hd2_ge : c_S * F ≤ Real.sqrt (s2 ^ 2 + q2) := by
    have hs2_pos : 0 < s2 := lt_of_lt_of_le hSmin_pos hs2
    calc c_S * F ≤ s2 := hs2
      _ = Real.sqrt (s2 ^ 2) := (Real.sqrt_sq (le_of_lt hs2_pos)).symm
      _ ≤ Real.sqrt (s2 ^ 2 + q2) := Real.sqrt_le_sqrt (by linarith)
  have hrat := ratio_lipschitz_denom_lb r1 r2 (Real.sqrt (s1 ^ 2 + q1))
    (Real.sqrt (s2 ^ 2 + q2)) B_r (c_S * F) hSmin_pos hd1_ge hd2_ge hr1
  have hsq := sqrt_sq_sum_lipschitz s1 s2 q1 q2 (c_S * F) hSmin_pos hs1 hs2 hq1 hq2
  have hres : |r1 / Real.sqrt (s1 ^ 2 + q1) - r2 / Real.sqrt (s2 ^ 2 + q2)| ≤
      ((L_r / c_S + B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F) * δ := by
    have h1 : |r1 - r2| / (c_S * F) ≤ (L_r / c_S) / F * δ := by
      have hdiv := div_le_div_of_nonneg_right hdr (le_of_lt hSmin_pos)
      have heq : L_r * δ / (c_S * F) = (L_r / c_S) / F * δ := by field_simp [hFne, hcSne]
      linarith
    have hqdiv : |q1 - q2| / (2 * (c_S * F)) ≤ (L_N / (2 * c_S)) * F * δ := by
      have hd := div_le_div_of_nonneg_right hdq (by positivity : 0 ≤ 2 * (c_S * F))
      have heq : L_N * F * δ / (2 * (c_S * F)) = (L_N / (2 * c_S)) * δ := by
        field_simp [hFne, hcSne]
      have hnonneg : 0 ≤ (L_N / (2 * c_S)) * δ := by positivity
      have hFmul : (L_N / (2 * c_S)) * δ ≤ (L_N / (2 * c_S)) * δ * F := by nlinarith
      linarith
    have hsq_le : |Real.sqrt (s1 ^ 2 + q1) - Real.sqrt (s2 ^ 2 + q2)| ≤
        (L_S + L_N / (2 * c_S)) * F * δ := by linarith
    have h2 : B_r * |Real.sqrt (s1 ^ 2 + q1) - Real.sqrt (s2 ^ 2 + q2)| / (c_S * F) ^ 2 ≤
        (B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F * δ := by
      have hmul := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hsq_le hBr)
        (by positivity : 0 ≤ (c_S * F) ^ 2)
      have heq : B_r * ((L_S + L_N / (2 * c_S)) * F * δ) / (c_S * F) ^ 2 =
          (B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F * δ := by field_simp [hFne, hcSne]
      linarith
    have hdist2 : (L_r / c_S) / F * δ + (B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F * δ =
        ((L_r / c_S + B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F) * δ := by ring
    linarith
  have hsum_eq :
      ((c_N * L_S / c_S ^ 3 + L_N / (2 * c_S ^ 2)) / F) * δ +
      ((L_r / c_S + B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F) * δ =
      ((c_N * L_S / c_S ^ 3 + L_N / (2 * c_S ^ 2) + L_r / c_S +
        B_r / c_S ^ 2 * (L_S + L_N / (2 * c_S))) / F) * δ := by ring
  linarith

/-- End-to-end primitive-parameter geometric convergence: once `F > C_prim ≥ 0`, the explicit
    Lipschitz constant `L_prim := C_prim / F` satisfies `0 ≤ L_prim < 1`, plugging directly into
    `damped_noisy_contraction_nonasymptotic` with zero black-box `L < 1` assumption. -/
theorem primitive_contraction_threshold_F (C_prim F γ ε : ℝ)
    (hC : 0 ≤ C_prim) (hF : C_prim < F) (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hε : 0 ≤ ε)
    (e : ℕ → ℝ)
    (hrec : ∀ t, e (t + 1) ≤ (1 - γ * (1 - C_prim / F)) * e t + γ * ε) (T : ℕ) :
    e T ≤ (1 - γ * (1 - C_prim / F)) ^ T * e 0 + ε / (1 - C_prim / F) := by
  have hFpos : 0 < F := lt_of_le_of_lt hC hF
  have hL0 : 0 ≤ C_prim / F := div_nonneg hC (le_of_lt hFpos)
  have hL1 : C_prim / F < 1 := (div_lt_one hFpos).2 hF
  have h := damped_noisy_contraction_nonasymptotic γ (C_prim / F) (e 0) ε e
    hγ0 hγ1 hL0 hL1 hε le_rfl hrec T
  exact h.1.trans h.2

/-! ### Part C: Kantorovich Interior-Correlation BLUE Variance Ratio Bound -/

/-- Weighted Kantorovich inequality: for nonnegative weights `c_f` and multipliers
    `0 < r_min ≤ γ_f ≤ r_max`,
    `(∑ c_f γ_f²) * (∑ c_f) ≤ ((r_max + r_min)² / (4 r_min r_max)) * (∑ c_f γ_f)²`. -/
theorem kantorovich_weighted_ratio_bound {F : ℕ} (c γ : Fin F → ℝ) (r_min r_max : ℝ)
    (hc : ∀ f, 0 ≤ c f) (hrmin : 0 < r_min)
    (hlo : ∀ f, r_min ≤ γ f) (hhi : ∀ f, γ f ≤ r_max) :
    (∑ f : Fin F, c f * (γ f) ^ 2) * (∑ f : Fin F, c f) ≤
      ((r_max + r_min) ^ 2 / (4 * r_min * r_max)) * (∑ f : Fin F, c f * γ f) ^ 2 := by
  by_cases hF0 : F = 0
  · subst hF0; simp
  · have hFpos : 0 < F := Nat.pos_of_ne_zero hF0
    have f0 : Fin F := ⟨0, hFpos⟩
    have hrmax_pos : 0 < r_max := by linarith [hlo f0, hhi f0]
    have hpt : ∀ f : Fin F, c f * (γ f) ^ 2 + r_min * r_max * c f ≤
        (r_min + r_max) * (c f * γ f) := by
      intro f
      have hquad : 0 ≤ (γ f - r_min) * (r_max - γ f) :=
        mul_nonneg (by linarith [hlo f]) (by linarith [hhi f])
      have hcf := hc f
      nlinarith
    have hsum : (∑ f : Fin F, c f * (γ f) ^ 2) + r_min * r_max * (∑ f : Fin F, c f) ≤
        (r_min + r_max) * (∑ f : Fin F, c f * γ f) := by
      have h1 := Finset.sum_le_sum fun f (_ : f ∈ Finset.univ) => hpt f
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h1
      exact h1
    set A := ∑ f : Fin F, c f * (γ f) ^ 2
    set C := ∑ f : Fin F, c f
    set B := ∑ f : Fin F, c f * γ f
    have hA_nn : 0 ≤ A := Finset.sum_nonneg fun f _ => mul_nonneg (hc f) (sq_nonneg _)
    have hC_nn : 0 ≤ C := Finset.sum_nonneg fun f _ => hc f
    have hB_nn : 0 ≤ B := Finset.sum_nonneg fun f _ =>
      mul_nonneg (hc f) (le_trans (le_of_lt hrmin) (hlo f))
    have hamgm : 4 * (r_min * r_max) * (A * C) ≤ (A + r_min * r_max * C) ^ 2 := by
      nlinarith [sq_nonneg (A - r_min * r_max * C)]
    have hsq : (A + r_min * r_max * C) ^ 2 ≤ ((r_min + r_max) * B) ^ 2 := by
      have hnn : 0 ≤ A + r_min * r_max * C := by positivity
      nlinarith
    have hden_pos : 0 < 4 * r_min * r_max := by positivity
    rw [div_mul_eq_mul_div, le_div_iff₀ hden_pos]
    nlinarith

/-- Interior-correlation power-`p` vs exact BLUE variance ratio bound: if approximate family
    weights obey `u_f = γ_f (a_f / V_f)` with `0 < r_min ≤ γ_f ≤ r_max` (where `γ_f = m_f⋆ / m_f`),
    then `Var(Ẑ_approx) ≤ ((r_max + r_min)² / (4 r_min r_max)) * Var(Ẑ_BLUE)`. -/
theorem power_p_blue_kantorovich_ratio {F : ℕ} (a V γ : Fin F → ℝ) (r_min r_max : ℝ)
    (hV : ∀ f, 0 < V f) (hrmin : 0 < r_min)
    (hlo : ∀ f, r_min ≤ γ f) (hhi : ∀ f, γ f ≤ r_max)
    (hI_pos : 0 < ∑ f : Fin F, a f ^ 2 / V f) :
    let D := ∑ f : Fin F, γ f * (a f ^ 2 / V f)
    (∑ f : Fin F, (γ f * (a f / V f) / D) ^ 2 * V f) ≤
      ((r_max + r_min) ^ 2 / (4 * r_min * r_max)) * (1 / ∑ f : Fin F, a f ^ 2 / V f) := by
  intro D
  have hc_nn : ∀ f : Fin F, 0 ≤ a f ^ 2 / V f := fun f => div_nonneg (sq_nonneg _) (le_of_lt (hV f))
  have hD_pos : 0 < D := by
    have hle : r_min * (∑ f : Fin F, a f ^ 2 / V f) ≤ D := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun f _ => mul_le_mul_of_nonneg_right (hlo f) (hc_nn f)
    linarith [mul_pos hrmin hI_pos]
  have hkant := kantorovich_weighted_ratio_bound (fun f => a f ^ 2 / V f) γ r_min r_max
    hc_nn hrmin hlo hhi
  have hD_eq : (∑ f : Fin F, (a f ^ 2 / V f) * γ f) = D := by
    refine Finset.sum_congr rfl fun f _ => by ring
  have hlhs_eq : (∑ f : Fin F, (γ f * (a f / V f) / D) ^ 2 * V f) =
      (∑ f : Fin F, (a f ^ 2 / V f) * (γ f) ^ 2) / D ^ 2 := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun f _ => ?_
    have hVne : V f ≠ 0 := ne_of_gt (hV f)
    have hDne : D ≠ 0 := ne_of_gt hD_pos
    field_simp [hVne, hDne]
  rw [hlhs_eq, div_le_iff₀ (sq_pos_of_pos hD_pos)]
  rw [hD_eq] at hkant
  have hmul := div_le_div_of_nonneg_right hkant (le_of_lt hI_pos)
  have hI_ne : (∑ f : Fin F, a f ^ 2 / V f) ≠ 0 := ne_of_gt hI_pos
  have h1 : ((∑ f : Fin F, a f ^ 2 / V f * γ f ^ 2) * ∑ f : Fin F, a f ^ 2 / V f) /
      ∑ f : Fin F, a f ^ 2 / V f = ∑ f : Fin F, a f ^ 2 / V f * γ f ^ 2 := by
    field_simp [hI_ne]
  rw [h1] at hmul
  calc ∑ f : Fin F, a f ^ 2 / V f * γ f ^ 2
      ≤ ((r_max + r_min) ^ 2 / (4 * r_min * r_max) * D ^ 2) / ∑ f : Fin F, a f ^ 2 / V f := hmul
    _ = (r_max + r_min) ^ 2 / (4 * r_min * r_max) * (1 / ∑ f : Fin F, a f ^ 2 / V f) * D ^ 2 := by
      ring

/-- Exact BLUE optimality when family ratios coincide (`r_min = r_max > 0`, e.g., `ρ_f ∈ {0, 1}`
    or homogeneous family correlation/size): the Kantorovich factor equals exactly `1`. -/
theorem power_p_blue_exact_at_equal_ratio (r : ℝ) (hr : 0 < r) :
    (r + r) ^ 2 / (4 * r * r) = 1 := by
  have hrne : r ≠ 0 := ne_of_gt hr
  field_simp [hrne]
  ring

end TvdmiJudge
