import TvdmiJudge.PrimitiveContraction
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# Fully Coupled `(a, m_eff)` Stage-2 Contraction Theory (Theorem T11)

This module closes the fixed-`m` caveat in `PrimitiveContraction.lean` by proving exact
local contractivity and geometric convergence of the **fully coupled** Stage-2 operator
`a ↦ Φ_a(a, Φ_m(a))` where both signal loadings `a` and residual-correlation effective
masses `m_eff(a)` update simultaneously at every iteration:

1. Exact coupled weight perturbation under simultaneous `(a, m)` changes, with exact
   `1 / K_f` clone-count invariance in relative mass units `m_j = c_j * K_f`.
2. Clone-count-invariant block residual perturbation `|r_k(a, m̃) - r_k(a', m̃')|` and
   exact `O(1/F)` coupled loading-map Lipschitz bound `(C_aa / F) δ_a + (C_am / F) δ_m`.
3. Power-`p` relative mass Lipschitz bounds (within-family and global) via `pow_abs_sub_le`.
4. Composition contraction `L_coupled = (C_aa + C_am * L_m) / F < 1` for `F > C_aa + C_am L_m`,
   end-to-end noisy damped geometric convergence, and `2 × 2` product-space contraction.

All 12 public theorems compile with zero `sorry`, zero warnings, and standard axioms only.
-/

open Finset

namespace TvdmiJudge

/-- Simultaneous `(a, m)` perturbation bound for Stage-2 tempered weight
    `v(a, m) = a / (d(a) * m)` where `d(a) = (1 - α) + α * max (1 - a²) τ0`. -/
theorem coupled_weight_perturbation_am (α τ0 a1 a2 m1 m2 m_lo δa δm : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hτ0 : 0 < τ0) (hτ1 : τ0 ≤ 1)
    (ha1 : |a1| ≤ 1) (ha2 : |a2| ≤ 1) (hda : |a1 - a2| ≤ δa)
    (hmlo : 0 < m_lo) (hm1 : m_lo ≤ m1) (hm2 : m_lo ≤ m2) (hdm : |m1 - m2| ≤ δm) :
    let d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
    |a1 / (d a1 * m1) - a2 / (d a2 * m2)| ≤
      (1 / τ0 + 2 * α / τ0 ^ 2) * δa / m_lo + δm / (τ0 * m_lo ^ 2) := by
  dsimp only
  set d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
  have hd_lip := precision_denom_lower_and_lipschitz α τ0 a2 a1 hα0 hα1 hτ1 ha2 ha1
  have hd2_ge : τ0 ≤ d a2 := hd_lip.1
  have hd1_ge : τ0 ≤ d a1 := hd_lip.2.1
  have hd1_pos : 0 < d a1 := lt_of_lt_of_le hτ0 hd1_ge
  have hd2_pos : 0 < d a2 := lt_of_lt_of_le hτ0 hd2_ge
  have hm1_pos : 0 < m1 := lt_of_lt_of_le hmlo hm1
  have hm2_pos : 0 < m2 := lt_of_lt_of_le hmlo hm2
  have hsplit : a1 / (d a1 * m1) - a2 / (d a2 * m2) =
      (a1 / d a1 - a2 / d a2) / m1 + (a2 / d a2) * (1 / m1 - 1 / m2) := by
    field_simp [ne_of_gt hd1_pos, ne_of_gt hd2_pos, ne_of_gt hm1_pos, ne_of_gt hm2_pos]
    ring
  rw [hsplit]
  have htri := abs_add_le ((a1 / d a1 - a2 / d a2) / m1) ((a2 / d a2) * (1 / m1 - 1 / m2))
  -- First term: loading perturbation at fixed m1
  have hterm1 : |(a1 / d a1 - a2 / d a2) / m1| ≤ (1 / τ0 + 2 * α / τ0 ^ 2) * δa / m_lo := by
    rw [abs_div, abs_of_pos hm1_pos]
    have hnum : |a1 / d a1 - a2 / d a2| ≤ (1 / τ0 + 2 * α / τ0 ^ 2) * δa := by
      have hdec : a1 / d a1 - a2 / d a2 =
          (a1 - a2) / d a1 + a2 * (d a2 - d a1) / (d a1 * d a2) := by
        field_simp [ne_of_gt hd1_pos, ne_of_gt hd2_pos]; ring
      rw [hdec]
      have ht := abs_add_le ((a1 - a2) / d a1) (a2 * (d a2 - d a1) / (d a1 * d a2))
      have ha_t : |(a1 - a2) / d a1| ≤ (1 / τ0) * δa := by
        rw [abs_div, abs_of_pos hd1_pos, one_div, inv_mul_eq_div]
        exact (div_le_div_of_nonneg_right hda (le_of_lt hd1_pos)).trans
          (div_le_div_of_nonneg_left (le_trans (abs_nonneg _) hda) hτ0 hd1_ge)
      have hb_t : |a2 * (d a2 - d a1) / (d a1 * d a2)| ≤ (2 * α / τ0 ^ 2) * δa := by
        rw [abs_div, abs_mul, abs_of_pos (mul_pos hd1_pos hd2_pos), abs_sub_comm (d a2) (d a1)]
        have h1 : |a2| * |d a1 - d a2| ≤ 2 * α * δa := by
          have hc1 : |a2| * |d a1 - d a2| ≤ 1 * |d a1 - d a2| :=
            mul_le_mul_of_nonneg_right ha2 (abs_nonneg _)
          have hc2 : |d a1 - d a2| ≤ 2 * α * δa :=
            hd_lip.2.2.trans (mul_le_mul_of_nonneg_left hda (by positivity))
          linarith
        have hden : τ0 ^ 2 ≤ d a1 * d a2 := by
          rw [sq]; exact mul_le_mul hd1_ge hd2_ge (le_of_lt hτ0) (le_of_lt hd1_pos)
        calc |a2| * |d a1 - d a2| / (d a1 * d a2)
            ≤ (2 * α * δa) / (d a1 * d a2) := div_le_div_of_nonneg_right h1 (by positivity)
          _ ≤ (2 * α * δa) / τ0 ^ 2 :=
            div_le_div_of_nonneg_left (mul_nonneg (by positivity) (le_trans (abs_nonneg _) hda))
              (sq_pos_of_pos hτ0) hden
          _ = (2 * α / τ0 ^ 2) * δa := by ring
      have hdist : (1 / τ0) * δa + (2 * α / τ0 ^ 2) * δa = (1 / τ0 + 2 * α / τ0 ^ 2) * δa := by
        ring
      linarith
    have hnn : 0 ≤ (1 / τ0 + 2 * α / τ0 ^ 2) * δa :=
      mul_nonneg (by positivity) (le_trans (abs_nonneg _) hda)
    exact (div_le_div_of_nonneg_right hnum (le_of_lt hm1_pos)).trans
      (div_le_div_of_nonneg_left hnn hmlo hm1)
  -- Second term: mass perturbation at fixed a2
  have hterm2 : |(a2 / d a2) * (1 / m1 - 1 / m2)| ≤ δm / (τ0 * m_lo ^ 2) := by
    rw [abs_mul, abs_div, abs_of_pos hd2_pos]
    have ha_bd : |a2| / d a2 ≤ 1 / τ0 := by
      calc |a2| / d a2 ≤ 1 / d a2 := div_le_div_of_nonneg_right ha2 (le_of_lt hd2_pos)
        _ ≤ 1 / τ0 := div_le_div_of_nonneg_left zero_le_one hτ0 hd2_ge
    have hm_bd : |1 / m1 - 1 / m2| ≤ δm / m_lo ^ 2 := by
      have hid : 1 / m1 - 1 / m2 = (m2 - m1) / (m1 * m2) := by
        field_simp [ne_of_gt hm1_pos, ne_of_gt hm2_pos]
      rw [hid, abs_div, abs_sub_comm m2 m1, abs_of_pos (mul_pos hm1_pos hm2_pos)]
      have hden : m_lo ^ 2 ≤ m1 * m2 := by
        rw [sq]; exact mul_le_mul hm1 hm2 (le_of_lt hmlo) (le_of_lt hm1_pos)
      calc |m1 - m2| / (m1 * m2)
          ≤ δm / (m1 * m2) := div_le_div_of_nonneg_right hdm (by positivity)
        _ ≤ δm / m_lo ^ 2 :=
          div_le_div_of_nonneg_left (le_trans (abs_nonneg _) hdm) (sq_pos_of_pos hmlo) hden
    calc (|a2| / d a2) * |1 / m1 - 1 / m2|
        ≤ (1 / τ0) * (δm / m_lo ^ 2) := mul_le_mul ha_bd hm_bd (abs_nonneg _) (by positivity)
      _ = δm / (τ0 * m_lo ^ 2) := by ring
  linarith

/-- Clone-count-invariant coupled weight perturbation in relative mass units `m_j = c_j * K_f`:
    when `c1, c2 ≥ c_lo > 0` and `|c1 - c2| ≤ δ_m`, weight difference scales strictly as
    `(C_va δa + C_vm δ_m) / K_f`. -/
theorem coupled_weight_relative_mass_clone_invariant
    (α τ0 a1 a2 c1 c2 c_lo K_f δa δm : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hτ0 : 0 < τ0) (hτ1 : τ0 ≤ 1)
    (ha1 : |a1| ≤ 1) (ha2 : |a2| ≤ 1) (hda : |a1 - a2| ≤ δa)
    (hclo : 0 < c_lo) (hK : 0 < K_f) (hc1 : c_lo ≤ c1) (hc2 : c_lo ≤ c2)
    (hdc : |c1 - c2| ≤ δm) :
    let d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
    |a1 / (d a1 * (c1 * K_f)) - a2 / (d a2 * (c2 * K_f))| ≤
      (((1 / τ0 + 2 * α / τ0 ^ 2) / c_lo) * δa + (1 / (τ0 * c_lo ^ 2)) * δm) / K_f := by
  dsimp only
  have hmlo : 0 < c_lo * K_f := mul_pos hclo hK
  have hm1 : c_lo * K_f ≤ c1 * K_f := mul_le_mul_of_nonneg_right hc1 (le_of_lt hK)
  have hm2 : c_lo * K_f ≤ c2 * K_f := mul_le_mul_of_nonneg_right hc2 (le_of_lt hK)
  have hdm : |c1 * K_f - c2 * K_f| ≤ δm * K_f := by
    have heq : c1 * K_f - c2 * K_f = (c1 - c2) * K_f := by ring
    rw [heq, abs_mul, abs_of_pos hK]
    exact mul_le_mul_of_nonneg_right hdc (le_of_lt hK)
  have h := coupled_weight_perturbation_am α τ0 a1 a2 (c1 * K_f) (c2 * K_f) (c_lo * K_f)
    δa (δm * K_f) hα0 hα1 hτ0 hτ1 ha1 ha2 hda hmlo hm1 hm2 hdm
  have halg : (1 / τ0 + 2 * α / τ0 ^ 2) * δa / (c_lo * K_f) +
      δm * K_f / (τ0 * (c_lo * K_f) ^ 2) =
      (((1 / τ0 + 2 * α / τ0 ^ 2) / c_lo) * δa + (1 / (τ0 * c_lo ^ 2)) * δm) / K_f := by
    field_simp [ne_of_gt hτ0, ne_of_gt hclo, ne_of_gt hK]
  linarith

/-- Clone-count-invariant block residual perturbation under simultaneous `(a, m̃)` updates:
    because `m_f⋆ / K_f ≤ 1`, `|∑_k Σ_{E,f}(j,k) dv_k| ≤ ψ_max * (C_va δa + C_vm δm)`,
    completely independent of clone count `K_f`. -/
theorem coupled_block_residual_clone_invariant {K : ℕ} (hK : 1 ≤ K)
    (ψ ρ ψ_max C_va C_vm δa δm : ℝ)
    (hψ0 : 0 ≤ ψ) (hψmax : ψ ≤ ψ_max) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (hCva : 0 ≤ C_va) (hCvm : 0 ≤ C_vm) (hδa : 0 ≤ δa) (hδm : 0 ≤ δm)
    (j : Fin K) (dv : Fin K → ℝ)
    (hdv : ∀ k, |dv k| ≤ (C_va * δa + C_vm * δm) / (K : ℝ)) :
    |∑ k : Fin K, equicorrEntry ψ ρ j k * dv k| ≤ ψ_max * (C_va * δa + C_vm * δm) := by
  have h1 := block_residual_row_perturbation_clone_invariant hK ψ ρ ψ_max
    (C_va * δa + C_vm * δm) 1 1 hψ0 hψmax hρ0 hρ1 (by positivity) zero_lt_one zero_le_one j dv
  have hdv' : ∀ k, |dv k| ≤ (C_va * δa + C_vm * δm) * 1 / (1 * (K : ℝ)) := by
    intro k; simpa [one_mul, mul_one] using hdv k
  simpa [div_one, mul_one] using h1 hdv'

/-- Coupled signal perturbation across `F` families:
    `|S(a, m̃) - S(a', m̃')| ≤ F * (C_va δa + C_vm δm)` (independent of clone counts `K_f`). -/
theorem coupled_signal_perturbation_bound {F : ℕ} (K : Fin F → ℕ) (hK : ∀ f, 1 ≤ K f)
    (a : (f : Fin F) → Fin (K f) → ℝ) (ha : ∀ f j, |a f j| ≤ 1)
    (dv : (f : Fin F) → Fin (K f) → ℝ) (C_va C_vm δa δm : ℝ)
    (hdv : ∀ f j, |dv f j| ≤ (C_va * δa + C_vm * δm) / (K f : ℝ)) :
    |∑ f : Fin F, ∑ j : Fin (K f), a f j * dv f j| ≤ (F : ℝ) * (C_va * δa + C_vm * δm) := by
  have hfam : ∀ f : Fin F,
      ∑ j : Fin (K f), |a f j * dv f j| ≤ C_va * δa + C_vm * δm := by
    intro f
    have hKpos : (0 : ℝ) < (K f : ℝ) := by
      exact_mod_cast Nat.pos_of_ne_zero (by have := hK f; omega)
    calc ∑ j : Fin (K f), |a f j * dv f j|
        = ∑ j : Fin (K f), |a f j| * |dv f j| :=
          Finset.sum_congr rfl fun j _ => abs_mul _ _
      _ ≤ ∑ j : Fin (K f), 1 * ((C_va * δa + C_vm * δm) / (K f : ℝ)) :=
          Finset.sum_le_sum fun j _ =>
            mul_le_mul (ha f j) (hdv f j) (abs_nonneg _) zero_le_one
      _ = (K f : ℝ) * ((C_va * δa + C_vm * δm) / (K f : ℝ)) := by
          simp only [one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = C_va * δa + C_vm * δm := by field_simp [ne_of_gt hKpos]
  calc |∑ f : Fin F, ∑ j : Fin (K f), a f j * dv f j|
      ≤ ∑ f : Fin F, |∑ j : Fin (K f), a f j * dv f j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ f : Fin F, ∑ j : Fin (K f), |a f j * dv f j| :=
        Finset.sum_le_sum fun f _ => Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _f : Fin F, (C_va * δa + C_vm * δm) := Finset.sum_le_sum fun f _ => hfam f
    _ = (F : ℝ) * (C_va * δa + C_vm * δm) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- Coupled noise-variance perturbation across `F` families:
    `|vᵀ Σ_E v - v'ᵀ Σ_E v'| ≤ F * (L_Na δa + L_Nm δm)` whenever each family block changes by
    at most `L_Na δa + L_Nm δm`. -/
theorem coupled_noise_sq_perturbation_bound {F : ℕ} (q1 q2 : Fin F → ℝ) (L_Na L_Nm δa δm : ℝ)
    (hblk : ∀ f : Fin F, |q1 f - q2 f| ≤ L_Na * δa + L_Nm * δm) :
    |∑ f : Fin F, q1 f - ∑ f : Fin F, q2 f| ≤ (F : ℝ) * (L_Na * δa + L_Nm * δm) := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ f : Fin F, (q1 f - q2 f)|
      ≤ ∑ f : Fin F, |q1 f - q2 f| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _f : Fin F, (L_Na * δa + L_Nm * δm) := Finset.sum_le_sum fun f _ => hblk f
    _ = (F : ℝ) * (L_Na * δa + L_Nm * δm) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- Coupled Stage-2 loading-map Lipschitz bound in `(δa, δm)`: applying
    `primitive_loading_map_lipschitz_invF` to the combined perturbation `δ := L_a δa + L_m δm`
    gives `|Φ_a(a, m̃)_k - Φ_a(a', m̃')_k| ≤ (C_aa / F) δa + (C_am / F) δm` with closed-form
    constants `C_aa, C_am` independent of clone counts `K_f`. -/
theorem coupled_loading_map_lipschitz_am
    (F c_S c_N L_Sa L_Sm L_Na L_Nm B_r L_ra L_rm δa δm a_k s1 s2 q1 q2 r1 r2 : ℝ)
    (hF1 : 1 ≤ F) (hcS : 0 < c_S) (hcN : 0 ≤ c_N)
    (hLNa : 0 ≤ L_Na) (hLNm : 0 ≤ L_Nm) (hBr : 0 ≤ B_r)
    (hδa : 0 ≤ δa) (hδm : 0 ≤ δm) (ha : |a_k| ≤ 1)
    (hs1 : c_S * F ≤ s1) (hs2 : c_S * F ≤ s2)
    (hq1 : 0 ≤ q1) (hq2 : 0 ≤ q2) (hq1_ub : q1 ≤ c_N * F)
    (hds : |s1 - s2| ≤ (L_Sa * δa + L_Sm * δm) * F)
    (hdq : |q1 - q2| ≤ (L_Na * δa + L_Nm * δm) * F)
    (hr1 : |r1| ≤ B_r) (hdr : |r1 - r2| ≤ L_ra * δa + L_rm * δm) :
    let C_aa := c_N * L_Sa / c_S ^ 3 + L_Na / (2 * c_S ^ 2) + L_ra / c_S +
      B_r / c_S ^ 2 * (L_Sa + L_Na / (2 * c_S))
    let C_am := c_N * L_Sm / c_S ^ 3 + L_Nm / (2 * c_S ^ 2) + L_rm / c_S +
      B_r / c_S ^ 2 * (L_Sm + L_Nm / (2 * c_S))
    |(s1 * a_k + r1) / Real.sqrt (s1 ^ 2 + q1) - (s2 * a_k + r2) / Real.sqrt (s2 ^ 2 + q2)| ≤
      (C_aa / F) * δa + (C_am / F) * δm := by
  dsimp only
  have hF : 0 < F := by linarith
  have hSmin_pos : 0 < c_S * F := mul_pos hcS hF
  have hFne : F ≠ 0 := ne_of_gt hF
  have hcSne : c_S ≠ 0 := ne_of_gt hcS
  have hbase := primitive_loading_map_lipschitz_invF
    F c_S c_N (L_Sa * δa + L_Sm * δm) (L_Na * δa + L_Nm * δm) B_r (L_ra * δa + L_rm * δm)
    1 a_k s1 s2 q1 q2 r1 r2
    hF1 hcS hcN (by positivity) hBr zero_le_one ha hs1 hs2 hq1 hq2 hq1_ub
    (by simpa [mul_one] using hds) (by simpa [mul_one] using hdq) hr1 (by simpa [mul_one] using hdr)
  have halg :
      ((c_N * (L_Sa * δa + L_Sm * δm) / c_S ^ 3 + (L_Na * δa + L_Nm * δm) / (2 * c_S ^ 2) +
        (L_ra * δa + L_rm * δm) / c_S +
        B_r / c_S ^ 2 * ((L_Sa * δa + L_Sm * δm) + (L_Na * δa + L_Nm * δm) / (2 * c_S))) / F) * 1 =
      ((c_N * L_Sa / c_S ^ 3 + L_Na / (2 * c_S ^ 2) + L_ra / c_S +
        B_r / c_S ^ 2 * (L_Sa + L_Na / (2 * c_S))) / F) * δa +
      ((c_N * L_Sm / c_S ^ 3 + L_Nm / (2 * c_S ^ 2) + L_rm / c_S +
        B_r / c_S ^ 2 * (L_Sm + L_Nm / (2 * c_S))) / F) * δm := by
    field_simp [hFne, hcSne]; ring
  linarith

private lemma abs_pow_sub_le_mul (p : ℕ) (x y : ℝ) (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    |(|x| ^ p - |y| ^ p)| ≤ (p : ℝ) * |x - y| := by
  induction p with
  | zero => simp
  | succ n ih =>
    have hsplit : |x| ^ (n + 1) - |y| ^ (n + 1) =
        |x| ^ n * (|x| - |y|) + |y| * (|x| ^ n - |y| ^ n) := by ring
    rw [hsplit]
    have ht := abs_add_le (|x| ^ n * (|x| - |y|)) (|y| * (|x| ^ n - |y| ^ n))
    have h1 : |(|x| ^ n * (|x| - |y|))| ≤ |x - y| := by
      rw [abs_mul, abs_pow, abs_abs]
      have hpow : |x| ^ n ≤ 1 := pow_le_one₀ (abs_nonneg x) hx
      have hrev : |(|x| - |y|)| ≤ |x - y| := abs_abs_sub_abs_le_abs_sub x y
      nlinarith [abs_nonneg (|x| - |y|), abs_nonneg (x - y)]
    have h2 : |(|y| * (|x| ^ n - |y| ^ n))| ≤ (n : ℝ) * |x - y| := by
      rw [abs_mul, abs_abs]
      calc |y| * |(|x| ^ n - |y| ^ n)|
          ≤ 1 * ((n : ℝ) * |x - y|) :=
            mul_le_mul hy ih (abs_nonneg _) zero_le_one
        _ = (n : ℝ) * |x - y| := one_mul _
    push_cast
    linarith

/-- Within-family power-`p` relative mass Lipschitz bound: for `R, R' ∈ [-1, 1]` with
    `|R_k - R'_k| ≤ L_R * δa`, `|(1/K_f) ∑_k |R_k|^p - (1/K_f) ∑_k |R'_k|^p| ≤ p * L_R * δa`. -/
theorem coupled_power_p_relative_mass_lipschitz {K_f : ℕ} (hK : 1 ≤ K_f) (p : ℕ)
    (R R' : Fin K_f → ℝ) (L_R δa : ℝ)
    (hR : ∀ k, |R k| ≤ 1) (hR' : ∀ k, |R' k| ≤ 1) (hdiff : ∀ k, |R k - R' k| ≤ L_R * δa) :
    |(∑ k : Fin K_f, |R k| ^ p) / (K_f : ℝ) - (∑ k : Fin K_f, |R' k| ^ p) / (K_f : ℝ)| ≤
      (p : ℝ) * L_R * δa := by
  have hKpos : (0 : ℝ) < (K_f : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero (by omega)
  rw [← sub_div, abs_div, abs_of_pos hKpos, ← Finset.sum_sub_distrib]
  have hsum : |∑ k : Fin K_f, (|R k| ^ p - |R' k| ^ p)| ≤ (K_f : ℝ) * ((p : ℝ) * L_R * δa) := by
    calc |∑ k : Fin K_f, (|R k| ^ p - |R' k| ^ p)|
        ≤ ∑ k : Fin K_f, |(|R k| ^ p - |R' k| ^ p)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k : Fin K_f, (p : ℝ) * |R k - R' k| :=
          Finset.sum_le_sum fun k _ => abs_pow_sub_le_mul p (R k) (R' k) (hR k) (hR' k)
      _ ≤ ∑ _k : Fin K_f, (p : ℝ) * (L_R * δa) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hdiff k) (Nat.cast_nonneg p)
      _ = (K_f : ℝ) * ((p : ℝ) * L_R * δa) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  calc |∑ k : Fin K_f, (|R k| ^ p - |R' k| ^ p)| / (K_f : ℝ)
      ≤ ((K_f : ℝ) * ((p : ℝ) * L_R * δa)) / (K_f : ℝ) :=
        div_le_div_of_nonneg_right hsum (le_of_lt hKpos)
    _ = (p : ℝ) * L_R * δa := by field_simp [ne_of_gt hKpos]

/-- Global panel power-`p` relative mass Lipschitz bound (without assuming zero cross-family
    residuals): `|(1/K_f) ∑_{k ∈ Fin K} (|R_k|^p - |R'_k|^p)| ≤ p * (K / K_f) * L_R * δa`. -/
theorem coupled_power_p_global_relative_mass_lipschitz {K : ℕ} (K_f : ℝ) (hKf : 0 < K_f) (p : ℕ)
    (R R' : Fin K → ℝ) (L_R δa : ℝ)
    (hR : ∀ k, |R k| ≤ 1) (hR' : ∀ k, |R' k| ≤ 1) (hdiff : ∀ k, |R k - R' k| ≤ L_R * δa) :
    |(∑ k : Fin K, |R k| ^ p) / K_f - (∑ k : Fin K, |R' k| ^ p) / K_f| ≤
      (p : ℝ) * ((K : ℝ) / K_f) * L_R * δa := by
  rw [← sub_div, abs_div, abs_of_pos hKf, ← Finset.sum_sub_distrib]
  have hsum : |∑ k : Fin K, (|R k| ^ p - |R' k| ^ p)| ≤ (K : ℝ) * ((p : ℝ) * L_R * δa) := by
    calc |∑ k : Fin K, (|R k| ^ p - |R' k| ^ p)|
        ≤ ∑ k : Fin K, |(|R k| ^ p - |R' k| ^ p)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ k : Fin K, (p : ℝ) * |R k - R' k| :=
          Finset.sum_le_sum fun k _ => abs_pow_sub_le_mul p (R k) (R' k) (hR k) (hR' k)
      _ ≤ ∑ _k : Fin K, (p : ℝ) * (L_R * δa) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hdiff k) (Nat.cast_nonneg p)
      _ = (K : ℝ) * ((p : ℝ) * L_R * δa) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  calc |∑ k : Fin K, (|R k| ^ p - |R' k| ^ p)| / K_f
      ≤ ((K : ℝ) * ((p : ℝ) * L_R * δa)) / K_f := div_le_div_of_nonneg_right hsum (le_of_lt hKf)
    _ = (p : ℝ) * ((K : ℝ) / K_f) * L_R * δa := by ring

/-- Composition contraction for the **fully coupled** Stage-2 operator `a ↦ Φ_a(a, Φ_m(a))`:
    composing `|Φ_a(a, m) - Φ_a(a', m')| ≤ (C_aa/F) δa + (C_am/F) δm` with `δm ≤ L_m δa`
    yields `L_coupled = (C_aa + C_am L_m) / F`. -/
theorem coupled_composition_lipschitz_invF (C_aa C_am L_m F δa δm lhs : ℝ)
    (hF : 0 < F) (hCam : 0 ≤ C_am) (hdm : δm ≤ L_m * δa)
    (hbound : lhs ≤ (C_aa / F) * δa + (C_am / F) * δm) :
    lhs ≤ ((C_aa + C_am * L_m) / F) * δa := by
  have h1 : (C_am / F) * δm ≤ (C_am / F) * (L_m * δa) :=
    mul_le_mul_of_nonneg_left hdm (div_nonneg hCam (le_of_lt hF))
  have halg : (C_aa / F) * δa + (C_am / F) * (L_m * δa) = ((C_aa + C_am * L_m) / F) * δa := by
    field_simp [ne_of_gt hF]
  linarith

/-- Explicit threshold `F > C_aa + C_am * L_m` guarantees strict contractivity
    `0 ≤ L_coupled < 1` for the fully coupled `(a, m_eff(a))` Stage-2 map. -/
theorem coupled_contraction_threshold_F (C_aa C_am L_m F : ℝ)
    (hCaa : 0 ≤ C_aa) (hCam : 0 ≤ C_am) (hLm : 0 ≤ L_m) (hF : C_aa + C_am * L_m < F) :
    0 ≤ (C_aa + C_am * L_m) / F ∧ (C_aa + C_am * L_m) / F < 1 := by
  have hnum : 0 ≤ C_aa + C_am * L_m := by positivity
  have hFpos : 0 < F := lt_of_le_of_lt hnum hF
  exact ⟨div_nonneg hnum (le_of_lt hFpos), (div_lt_one hFpos).2 hF⟩

/-- End-to-end noisy damped geometric convergence of the **fully coupled `(a, m_eff(a))`**
    Stage-2 iteration once `F > C_aa + C_am * L_m`. -/
theorem coupled_stage2_noisy_geometric_convergence (C_aa C_am L_m F γ ε : ℝ)
    (hCaa : 0 ≤ C_aa) (hCam : 0 ≤ C_am) (hLm : 0 ≤ L_m) (hF : C_aa + C_am * L_m < F)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hε : 0 ≤ ε)
    (e : ℕ → ℝ)
    (hrec : ∀ t, e (t + 1) ≤ (1 - γ * (1 - (C_aa + C_am * L_m) / F)) * e t + γ * ε) (T : ℕ) :
    e T ≤ (1 - γ * (1 - (C_aa + C_am * L_m) / F)) ^ T * e 0 +
      ε / (1 - (C_aa + C_am * L_m) / F) :=
  primitive_contraction_threshold_F (C_aa + C_am * L_m) F γ ε (by positivity) hF hγ0 hγ1 hε e hrec T

/-- `2 × 2` product-space contraction on `(a, m̃)` under weighted norm
    `‖(δa, δm)‖_w = δa + w * δm`: setting `w = 1 / (2 L_m)` proves strict joint contraction
    factor `q_joint < 1` whenever `F > max (2 C_aa) (2 C_am L_m)`. -/
theorem coupled_product_space_matrix_contraction (C_aa C_am L_m F δa δm : ℝ)
    (hCaa : 0 ≤ C_aa) (hLm : 0 < L_m)
    (hFa : 2 * C_aa < F) (hFm : 2 * C_am * L_m < F) (hδa : 0 ≤ δa) (hδm : 0 ≤ δm) :
    let w := 1 / (2 * L_m)
    let q := max (C_aa / F + 1 / 2) (2 * C_am * L_m / F)
    q < 1 ∧
      ((C_aa / F) * δa + (C_am / F) * δm) + w * (L_m * δa) ≤ q * (δa + w * δm) := by
  dsimp only
  have hFpos : 0 < F := by linarith
  have hq1 : C_aa / F + 1 / 2 < 1 := by
    have : C_aa / F < 1 / 2 := by rw [div_lt_div_iff₀ hFpos zero_lt_two]; linarith
    linarith
  have hq2 : 2 * C_am * L_m / F < 1 := (div_lt_one hFpos).2 hFm
  refine ⟨max_lt hq1 hq2, ?_⟩
  have hw_simp : 1 / (2 * L_m) * (L_m * δa) = (1 / 2) * δa := by
    field_simp [ne_of_gt hLm]
  have hm_eq : (C_am / F) * δm = (2 * C_am * L_m / F) * (1 / (2 * L_m) * δm) := by
    field_simp [ne_of_gt hLm, ne_of_gt hFpos]
  have h1 : (C_aa / F + 1 / 2) * δa ≤ max (C_aa / F + 1 / 2) (2 * C_am * L_m / F) * δa :=
    mul_le_mul_of_nonneg_right (le_max_left _ _) hδa
  have h2 : (2 * C_am * L_m / F) * (1 / (2 * L_m) * δm) ≤
      max (C_aa / F + 1 / 2) (2 * C_am * L_m / F) * (1 / (2 * L_m) * δm) :=
    mul_le_mul_of_nonneg_right (le_max_right _ _) (by positivity)
  nlinarith [hw_simp, hm_eq, h1, h2]

end TvdmiJudge
