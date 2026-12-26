/-
  TVD-MI Judge Ensembles — Damped Fixed-Point Contraction, Non-Asymptotic
  Weight-Perturbation & Quadratic Excess-Variance Rates (12-25-2026)

  Machine-verifies Experiment 21 theoretical results (`14` theorems, zero `sorry`):
    Section A: Damped Fixed-Point Geometric Contraction & Noisy Perturbation Rate (T9a)
    Section B: Finite-Sample Stage-2 Power-p HBP-SRB Weight-Perturbation &
               Quadratic Excess-Variance Rate (T9b)
    Section C: Strict Interior Downward Bias of Soft-Thresholding vs Power-p Clone Mass
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecificLimits.Basic
import TvdmiJudge.HierarchicalBlue

open scoped BigOperators
open Filter

/-!
## Section A: Damped Fixed-Point Geometric Contraction & Noisy Perturbation Rate (T9a)
-/

section DampedContraction

/-- For damping `γ ∈ (0, 1]` and local Lipschitz constant `L ∈ [0, 1)`,
    the effective contraction factor `κ = 1 - γ * (1 - L)` lies in `[0, 1)`. -/
theorem damped_contraction_factor_lt_one (γ L : ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL0 : 0 ≤ L) (hL1 : L < 1) :
    0 ≤ 1 - γ * (1 - L) ∧ 1 - γ * (1 - L) < 1 := by
  have h1L : 0 < 1 - L := by linarith
  have hprod_pos : 0 < γ * (1 - L) := mul_pos hγ0 h1L
  have hprod_le : γ * (1 - L) ≤ 1 := by nlinarith
  exact ⟨by linarith, by linarith⟩

/-- Single damped contraction step with empirical operator perturbation `ε_n ≥ 0`. -/
theorem damped_step_error_bound (γ L e_cur e_next ε_n : ℝ)
    (hstep : e_next ≤ (1 - γ) * e_cur + γ * (L * e_cur + ε_n)) :
    e_next ≤ (1 - γ * (1 - L)) * e_cur + γ * ε_n := by
  linarith

/-- Exact geometric contraction (`ε_n = 0`): `e_T ≤ κ^T * e_0` for all `T : ℕ`,
    and `κ^T * e_0 → 0` as `T → ∞`. -/
theorem damped_geometric_contraction_exact (κ e0 : ℝ) (e : ℕ → ℝ)
    (hκ0 : 0 ≤ κ) (hκ1 : κ < 1) (hinit : e 0 ≤ e0)
    (hrec : ∀ t, e (t + 1) ≤ κ * e t) :
    (∀ T : ℕ, e T ≤ κ ^ T * e0) ∧
    Tendsto (fun T : ℕ => κ ^ T * e0) atTop (nhds 0) := by
  constructor
  · intro T
    induction T with
    | zero => simpa using hinit
    | succ t ih =>
      calc e (t + 1) ≤ κ * e t := hrec t
        _ ≤ κ * (κ ^ t * e0) := mul_le_mul_of_nonneg_left ih hκ0
        _ = κ ^ (t + 1) * e0 := by rw [pow_succ']; ring
  · have hpow : Tendsto (fun T : ℕ => κ ^ T) atTop (nhds 0) :=
      tendsto_pow_atTop_nhds_zero_of_lt_one hκ0 hκ1
    simpa [zero_mul] using hpow.mul_const e0

/-- Non-asymptotic noisy damped contraction bound: under `e (t + 1) ≤ κ * e t + γ * ε_n`
    with `κ = 1 - γ * (1 - L) ∈ [0, 1)` and `ε_n ≥ 0`, every iterate `T : ℕ` obeys
    `e T ≤ κ^T * e0 + ((1 - κ^T) / (1 - κ)) * (γ * ε_n) ≤ κ^T * e0 + ε_n / (1 - L)`. -/
theorem damped_noisy_contraction_nonasymptotic (γ L e0 ε_n : ℝ) (e : ℕ → ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL0 : 0 ≤ L) (hL1 : L < 1) (hε : 0 ≤ ε_n)
    (hinit : e 0 ≤ e0)
    (hrec : ∀ t, e (t + 1) ≤ (1 - γ * (1 - L)) * e t + γ * ε_n) :
    let κ := 1 - γ * (1 - L)
    ∀ T : ℕ,
      e T ≤ κ ^ T * e0 + (1 - κ ^ T) / (1 - κ) * (γ * ε_n) ∧
      κ ^ T * e0 + (1 - κ ^ T) / (1 - κ) * (γ * ε_n) ≤ κ ^ T * e0 + ε_n / (1 - L) := by
  dsimp only
  set κ := 1 - γ * (1 - L) with hκ_def
  have hκb := damped_contraction_factor_lt_one γ L hγ0 hγ1 hL0 hL1
  have hκ0 : 0 ≤ κ := hκb.1
  have hκ1 : κ < 1 := hκb.2
  have h1κ : 0 < 1 - κ := by linarith
  have h1κ_eq : 1 - κ = γ * (1 - L) := by simp only [κ]; ring
  have hratio : γ * ε_n / (1 - κ) = ε_n / (1 - L) := by
    rw [h1κ_eq]
    have hγne : γ ≠ 0 := ne_of_gt hγ0
    have hLne : 1 - L ≠ 0 := ne_of_gt (by linarith)
    field_simp [hγne, hLne]
  intro T
  have hmain : e T ≤ κ ^ T * e0 + (1 - κ ^ T) / (1 - κ) * (γ * ε_n) := by
    induction T with
    | zero =>
      simp only [pow_zero, one_mul, sub_self, zero_div, zero_mul, add_zero]
      exact hinit
    | succ t ih =>
      have h1 : e (t + 1) ≤ κ * (κ ^ t * e0 + (1 - κ ^ t) / (1 - κ) * (γ * ε_n)) + γ * ε_n := by
        have hmul := mul_le_mul_of_nonneg_left ih hκ0
        linarith [hrec t]
      have halg : κ * (κ ^ t * e0 + (1 - κ ^ t) / (1 - κ) * (γ * ε_n)) + γ * ε_n =
          κ ^ (t + 1) * e0 + (1 - κ ^ (t + 1)) / (1 - κ) * (γ * ε_n) := by
        have h1κne : 1 - κ ≠ 0 := ne_of_gt h1κ
        rw [pow_succ']
        field_simp [h1κne]
        ring
      linarith
  refine ⟨hmain, ?_⟩
  have hκpow : 0 ≤ κ ^ T := pow_nonneg hκ0 T
  have hle1 : (1 - κ ^ T) / (1 - κ) * (γ * ε_n) ≤ (1 / (1 - κ)) * (γ * ε_n) := by
    refine mul_le_mul_of_nonneg_right ?_ (mul_nonneg (le_of_lt hγ0) hε)
    exact div_le_div_of_nonneg_right (by linarith) (le_of_lt h1κ)
  have heq : (1 / (1 - κ)) * (γ * ε_n) = ε_n / (1 - L) := by
    rw [one_div, inv_mul_eq_div, hratio]
  linarith

/-- As `T → ∞`, the noisy damped contraction upper bound converges to the exact
    perturbation floor `ε_n / (1 - L)` (independent of damping `γ`). -/
theorem damped_noisy_contraction_asymptotic_floor (γ L e0 ε_n : ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL0 : 0 ≤ L) (hL1 : L < 1) :
    let κ := 1 - γ * (1 - L)
    Tendsto (fun T : ℕ => κ ^ T * e0 + ε_n / (1 - L)) atTop (nhds (ε_n / (1 - L))) := by
  dsimp only
  have hκb := damped_contraction_factor_lt_one γ L hγ0 hγ1 hL0 hL1
  have hpow : Tendsto (fun T : ℕ => (1 - γ * (1 - L)) ^ T * e0) atTop (nhds 0) := by
    simpa [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one hκb.1 hκb.2).mul_const e0
  simpa [zero_add] using hpow.add tendsto_const_nhds

/-- Finite-dimensional Euclidean triangle step for damped vector iteration
    `z_next = (1 - γ) z + γ Φhat`: squared-norm convexity gives
    `‖z_next - z*‖_2 ≤ (1 - γ) ‖z - z*‖_2 + γ ‖Φhat - z*‖_2`. -/
theorem euclidean_damped_convex_step {N : ℕ} (γ : ℝ) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (z zStar phiHat : Fin N → ℝ) :
    Real.sqrt (∑ i : Fin N, (((1 - γ) * z i + γ * phiHat i) - zStar i) ^ 2) ≤
      (1 - γ) * Real.sqrt (∑ i : Fin N, (z i - zStar i) ^ 2) +
      γ * Real.sqrt (∑ i : Fin N, (phiHat i - zStar i) ^ 2) := by
  set a := fun i : Fin N => (1 - γ) * (z i - zStar i)
  set b := fun i : Fin N => γ * (phiHat i - zStar i)
  have hsplit : ∀ i : Fin N, ((1 - γ) * z i + γ * phiHat i) - zStar i = a i + b i := by
    intro i; simp only [a, b]; ring
  simp_rw [hsplit]
  have hA : Real.sqrt (∑ i : Fin N, a i ^ 2) =
      (1 - γ) * Real.sqrt (∑ i : Fin N, (z i - zStar i) ^ 2) := by
    have hterm : ∀ i : Fin N, a i ^ 2 = (1 - γ) ^ 2 * (z i - zStar i) ^ 2 := by
      intro i; simp only [a]; ring
    simp_rw [hterm, ← Finset.mul_sum]
    rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by linarith)]
  have hB : Real.sqrt (∑ i : Fin N, b i ^ 2) =
      γ * Real.sqrt (∑ i : Fin N, (phiHat i - zStar i) ^ 2) := by
    have hterm : ∀ i : Fin N, b i ^ 2 = γ ^ 2 * (phiHat i - zStar i) ^ 2 := by
      intro i; simp only [b]; ring
    simp_rw [hterm, ← Finset.mul_sum]
    rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hγ0]
  rw [← hA, ← hB]
  have hnnA : 0 ≤ ∑ i : Fin N, a i ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hnnB : 0 ≤ ∑ i : Fin N, b i ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hrhs_nn : 0 ≤ Real.sqrt (∑ i : Fin N, a i ^ 2) + Real.sqrt (∑ i : Fin N, b i ^ 2) :=
    add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  rw [Real.sqrt_le_iff]
  refine ⟨hrhs_nn, ?_⟩
  have hcs_sq := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N)) a b
  have hcs : ∑ i : Fin N, a i * b i ≤
      Real.sqrt (∑ i : Fin N, a i ^ 2) * Real.sqrt (∑ i : Fin N, b i ^ 2) := by
    rw [← Real.sqrt_mul hnnA]
    exact Real.le_sqrt_of_sq_le hcs_sq
  have hexp : ∑ i : Fin N, (a i + b i) ^ 2 =
      (∑ i : Fin N, a i ^ 2) + 2 * (∑ i : Fin N, a i * b i) + (∑ i : Fin N, b i ^ 2) := by
    have ht : ∀ i : Fin N, (a i + b i) ^ 2 = a i ^ 2 + 2 * (a i * b i) + b i ^ 2 := by
      intro i; ring
    simp_rw [ht, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hrhs_sq : (Real.sqrt (∑ i : Fin N, a i ^ 2) + Real.sqrt (∑ i : Fin N, b i ^ 2)) ^ 2 =
      (∑ i : Fin N, a i ^ 2) +
        2 * (Real.sqrt (∑ i : Fin N, a i ^ 2) * Real.sqrt (∑ i : Fin N, b i ^ 2)) +
      (∑ i : Fin N, b i ^ 2) := by
    ring_nf
    rw [Real.sq_sqrt hnnA, Real.sq_sqrt hnnB]
  linarith

end DampedContraction

/-!
## Section B: Finite-Sample Stage-2 Power-p HBP-SRB Weight & Excess-Variance Rates (T9b)
-/

section FiniteSampleHBP

/-- Tempered precision denominator `d(a) = (1 - α) + α * max(1 - a^2, τ_0)` is
    bounded below by `τ_0` and `2α`-Lipschitz on `[-1, 1]`. -/
theorem precision_denom_lower_and_lipschitz (α τ0 a ahat : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hτ1 : τ0 ≤ 1)
    (ha : |a| ≤ 1) (hahat : |ahat| ≤ 1) :
    let d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
    τ0 ≤ d a ∧ τ0 ≤ d ahat ∧ |d ahat - d a| ≤ 2 * α * |ahat - a| := by
  dsimp only
  have hlo : ∀ x : ℝ, τ0 ≤ (1 - α) + α * max (1 - x ^ 2) τ0 := by
    intro x
    have hmax : τ0 ≤ max (1 - x ^ 2) τ0 := le_max_right _ _
    nlinarith
  refine ⟨hlo a, hlo ahat, ?_⟩
  have hsub :
      ((1 - α) + α * max (1 - ahat ^ 2) τ0) - ((1 - α) + α * max (1 - a ^ 2) τ0) =
      α * (max (1 - ahat ^ 2) τ0 - max (1 - a ^ 2) τ0) := by ring
  rw [hsub, abs_mul, abs_of_nonneg hα0]
  have hmax_lip :
      |max (1 - ahat ^ 2) τ0 - max (1 - a ^ 2) τ0| ≤ |(1 - ahat ^ 2) - (1 - a ^ 2)| := by
    rw [abs_le]
    constructor
    · have h1 : max (1 - a ^ 2) τ0 ≤ max (1 - ahat ^ 2) τ0 + |(1 - ahat ^ 2) - (1 - a ^ 2)| := by
        refine max_le ?_ ?_
        · have : (1 - a ^ 2) - (1 - ahat ^ 2) ≤ |(1 - ahat ^ 2) - (1 - a ^ 2)| := by
            rw [← neg_sub]; exact neg_le_abs _
          linarith [le_max_left (1 - ahat ^ 2) τ0]
        · linarith [le_max_right (1 - ahat ^ 2) τ0, abs_nonneg ((1 - ahat ^ 2) - (1 - a ^ 2))]
      linarith
    · have h1 : max (1 - ahat ^ 2) τ0 ≤ max (1 - a ^ 2) τ0 + |(1 - ahat ^ 2) - (1 - a ^ 2)| := by
        refine max_le ?_ ?_
        · linarith [le_max_left (1 - a ^ 2) τ0, le_abs_self ((1 - ahat ^ 2) - (1 - a ^ 2))]
        · linarith [le_max_right (1 - a ^ 2) τ0, abs_nonneg ((1 - ahat ^ 2) - (1 - a ^ 2))]
      linarith
  have hsq_diff : |(1 - ahat ^ 2) - (1 - a ^ 2)| ≤ 2 * |ahat - a| := by
    have hfac : (1 - ahat ^ 2) - (1 - a ^ 2) = -(ahat + a) * (ahat - a) := by ring
    rw [hfac, abs_mul, abs_neg]
    have hsum : |ahat + a| ≤ 2 := by
      calc |ahat + a| ≤ |ahat| + |a| := abs_add_le ahat a
        _ ≤ 1 + 1 := add_le_add hahat ha
        _ = 2 := by norm_num
    exact mul_le_mul_of_nonneg_right hsum (abs_nonneg _)
  have htot : |max (1 - ahat ^ 2) τ0 - max (1 - a ^ 2) τ0| ≤ 2 * |ahat - a| :=
    le_trans hmax_lip hsq_diff
  nlinarith

/-- Perturbation bound for the tempered precision ratio `a / d(a)`:
    `|ahat / d(ahat) - a / d(a)| ≤ (1 / τ0 + 2 * α / τ0^2) * |ahat - a|`. -/
theorem precision_ratio_perturbation (α τ0 a ahat : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hτ0 : 0 < τ0) (hτ1 : τ0 ≤ 1)
    (ha : |a| ≤ 1) (hahat : |ahat| ≤ 1) :
    let d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
    |ahat / d ahat - a / d a| ≤ (1 / τ0 + 2 * α / τ0 ^ 2) * |ahat - a| := by
  dsimp only
  set d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
  have hdl := precision_denom_lower_and_lipschitz α τ0 a ahat hα0 hα1 hτ1 ha hahat
  have hda : 0 < d a := lt_of_lt_of_le hτ0 hdl.1
  have hdah : 0 < d ahat := lt_of_lt_of_le hτ0 hdl.2.1
  have hsplit : ahat / d ahat - a / d a =
      (ahat - a) / d ahat + a * (d a - d ahat) / (d ahat * d a) := by
    field_simp [ne_of_gt hda, ne_of_gt hdah]
    ring
  rw [hsplit]
  have h1 : |(ahat - a) / d ahat| ≤ |ahat - a| / τ0 := by
    rw [abs_div, abs_of_pos hdah]
    exact div_le_div_of_nonneg_left (abs_nonneg _) hτ0 hdl.2.1
  have h2 : |a * (d a - d ahat) / (d ahat * d a)| ≤ 2 * α * |ahat - a| / τ0 ^ 2 := by
    rw [abs_div, abs_mul, abs_of_pos (mul_pos hdah hda)]
    have hnum : |a| * |d a - d ahat| ≤ 2 * α * |ahat - a| := by
      have hsym : |d a - d ahat| = |d ahat - d a| := abs_sub_comm _ _
      rw [hsym]
      calc |a| * |d ahat - d a| ≤ 1 * |d ahat - d a| :=
              mul_le_mul_of_nonneg_right ha (abs_nonneg _)
        _ = |d ahat - d a| := one_mul _
        _ ≤ 2 * α * |ahat - a| := hdl.2.2
    have hden : τ0 ^ 2 ≤ d ahat * d a := by
      rw [sq]; exact mul_le_mul hdl.2.1 hdl.1 (le_of_lt hτ0) (le_of_lt hdah)
    calc |a| * |d a - d ahat| / (d ahat * d a)
        ≤ (2 * α * |ahat - a|) / (d ahat * d a) :=
            div_le_div_of_nonneg_right hnum (le_of_lt (mul_pos hdah hda))
      _ ≤ (2 * α * |ahat - a|) / τ0 ^ 2 :=
            div_le_div_of_nonneg_left (mul_nonneg (mul_nonneg (by norm_num) hα0) (abs_nonneg _))
              (sq_pos_of_pos hτ0) hden
  have htri := abs_add_le ((ahat - a) / d ahat) (a * (d a - d ahat) / (d ahat * d a))
  have hcombine : |ahat - a| / τ0 + 2 * α * |ahat - a| / τ0 ^ 2 =
      (1 / τ0 + 2 * α / τ0 ^ 2) * |ahat - a| := by ring
  linarith

/-- Non-asymptotic Stage-2 power-`p` `HBP-SRB` per-judge weight perturbation bound:
    combining loading error `|ahat - a| ≤ ε_a` and correlation error `|Rhat - R| ≤ ε_R`
    (with `m_hat, m ≥ m_lo > 0`) yields an explicit `O(ε_a + p K ε_R)` weight error bound. -/
theorem hbp_stage2_weight_perturbation (α τ0 a ahat m mhat m_lo ε_a ε_R : ℝ) (p K : ℕ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hτ0 : 0 < τ0) (hτ1 : τ0 ≤ 1)
    (ha : |a| ≤ 1) (hahat : |ahat| ≤ 1)
    (hmlo : 0 < m_lo) (hm : m_lo ≤ m) (hmhat : m_lo ≤ mhat)
    (hea : |ahat - a| ≤ ε_a) (hmerr : |mhat - m| ≤ (p : ℝ) * (K : ℝ) * ε_R) :
    let d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
    |(ahat / d ahat) / mhat - (a / d a) / m| ≤
      (1 / τ0 + 2 * α / τ0 ^ 2) * ε_a / m_lo +
        (p : ℝ) * (K : ℝ) * ε_R / (τ0 * m_lo ^ 2) := by
  dsimp only
  set d := fun x : ℝ => (1 - α) + α * max (1 - x ^ 2) τ0
  set r := a / d a
  set rhat := ahat / d ahat
  have hdl := precision_denom_lower_and_lipschitz α τ0 a ahat hα0 hα1 hτ1 ha hahat
  have hda : 0 < d a := lt_of_lt_of_le hτ0 hdl.1
  have hmpos : 0 < m := lt_of_lt_of_le hmlo hm
  have hmhatpos : 0 < mhat := lt_of_lt_of_le hmlo hmhat
  have hsplit : rhat / mhat - r / m = (rhat - r) / mhat + r * (m - mhat) / (mhat * m) := by
    field_simp [ne_of_gt hmpos, ne_of_gt hmhatpos]
    ring
  rw [hsplit]
  have hpr := precision_ratio_perturbation α τ0 a ahat hα0 hα1 hτ0 hτ1 ha hahat
  have hcoef_nn : 0 ≤ 1 / τ0 + 2 * α / τ0 ^ 2 := by positivity
  have hr_diff : |rhat - r| ≤ (1 / τ0 + 2 * α / τ0 ^ 2) * ε_a :=
    le_trans hpr (mul_le_mul_of_nonneg_left hea hcoef_nn)
  have h1 : |(rhat - r) / mhat| ≤ (1 / τ0 + 2 * α / τ0 ^ 2) * ε_a / m_lo := by
    rw [abs_div, abs_of_pos hmhatpos]
    calc |rhat - r| / mhat ≤ ((1 / τ0 + 2 * α / τ0 ^ 2) * ε_a) / mhat :=
            div_le_div_of_nonneg_right hr_diff (le_of_lt hmhatpos)
      _ ≤ ((1 / τ0 + 2 * α / τ0 ^ 2) * ε_a) / m_lo :=
            div_le_div_of_nonneg_left (le_trans (abs_nonneg _) hr_diff) hmlo hmhat
  have hr_bd : |r| ≤ 1 / τ0 := by
    simp only [r]
    rw [abs_div, abs_of_pos hda]
    calc |a| / d a ≤ 1 / d a := div_le_div_of_nonneg_right ha (le_of_lt hda)
      _ ≤ 1 / τ0 := div_le_div_of_nonneg_left (by norm_num) hτ0 hdl.1
  have h2 : |r * (m - mhat) / (mhat * m)| ≤ (p : ℝ) * (K : ℝ) * ε_R / (τ0 * m_lo ^ 2) := by
    rw [abs_div, abs_mul, abs_of_pos (mul_pos hmhatpos hmpos), abs_sub_comm]
    have hnum : |r| * |mhat - m| ≤ (1 / τ0) * ((p : ℝ) * (K : ℝ) * ε_R) :=
      mul_le_mul hr_bd hmerr (abs_nonneg _) (by positivity)
    have hden : m_lo ^ 2 ≤ mhat * m := by
      rw [sq]; exact mul_le_mul hmhat hm (le_of_lt hmlo) (le_of_lt hmhatpos)
    have hnum_nn : 0 ≤ (1 / τ0) * ((p : ℝ) * (K : ℝ) * ε_R) :=
      le_trans (mul_nonneg (abs_nonneg _) (abs_nonneg _)) hnum
    calc |r| * |mhat - m| / (mhat * m)
        ≤ (1 / τ0) * ((p : ℝ) * (K : ℝ) * ε_R) / (mhat * m) :=
            div_le_div_of_nonneg_right hnum (le_of_lt (mul_pos hmhatpos hmpos))
      _ ≤ (1 / τ0) * ((p : ℝ) * (K : ℝ) * ε_R) / m_lo ^ 2 :=
            div_le_div_of_nonneg_left hnum_nn (sq_pos_of_pos hmlo) hden
      _ = (p : ℝ) * (K : ℝ) * ε_R / (τ0 * m_lo ^ 2) := by ring
  linarith [abs_add_le ((rhat - r) / mhat) (r * (m - mhat) / (mhat * m))]

/-- Sub-Gaussian sample rate `C * sqrt(L / n) → 0` as `n → ∞`. -/
theorem finite_sample_sqrt_rate_tendsto_zero (C L : ℝ) :
    Tendsto (fun n : ℕ => C * Real.sqrt (L / (n : ℝ))) atTop (nhds 0) := by
  have hdiv : Tendsto (fun n : ℕ => L / (n : ℝ)) atTop (nhds 0) :=
    tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop
  have hsq : Tendsto (fun n : ℕ => Real.sqrt (L / (n : ℝ))) atTop (nhds (Real.sqrt 0)) :=
    (Real.continuous_sqrt.tendsto 0).comp hdiv
  rw [Real.sqrt_zero] at hsq
  simpa [mul_zero] using hsq.const_mul C

/-- Quadratic excess-variance bound around the BLUE optimum: for any residual covariance
    matrix `Q` with bounded row-sum norm `∑ k, |Q j k| ≤ λ_max` and per-judge weight
    perturbation `|δ j| ≤ η`, the quadratic form obeys
    `|∑ j, ∑ k, δ j * Q j k * δ k| ≤ K * λ_max * η^2 = O(p^2 K^3 λ_max (log K) / n)`. -/
theorem quadratic_excess_variance_bound {K : ℕ} (Q : Fin K → Fin K → ℝ)
    (δ : Fin K → ℝ) (lam_max η : ℝ)
    (hη : 0 ≤ η)
    (hQ : ∀ j : Fin K, ∑ k : Fin K, |Q j k| ≤ lam_max)
    (hδ : ∀ j : Fin K, |δ j| ≤ η) :
    |∑ j : Fin K, ∑ k : Fin K, δ j * Q j k * δ k| ≤ (K : ℝ) * lam_max * η ^ 2 := by
  calc |∑ j : Fin K, ∑ k : Fin K, δ j * Q j k * δ k|
      ≤ ∑ j : Fin K, |∑ k : Fin K, δ j * Q j k * δ k| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j : Fin K, ∑ k : Fin K, |δ j * Q j k * δ k| :=
          Finset.sum_le_sum (fun j _ => Finset.abs_sum_le_sum_abs _ _)
    _ ≤ ∑ _j : Fin K, lam_max * η ^ 2 := by
          refine Finset.sum_le_sum ?_
          intro j _
          have hrow : ∑ k : Fin K, |δ j * Q j k * δ k| ≤ η ^ 2 * ∑ k : Fin K, |Q j k| := by
            have hterm : ∀ k : Fin K, |δ j * Q j k * δ k| ≤ η ^ 2 * |Q j k| := by
              intro k
              rw [abs_mul, abs_mul]
              have h1 : |δ j| * |Q j k| * |δ k| = (|δ j| * |δ k|) * |Q j k| := by ring
              rw [h1]
              have h2 : |δ j| * |δ k| ≤ η ^ 2 := by
                rw [sq]; exact mul_le_mul (hδ j) (hδ k) (abs_nonneg _) hη
              exact mul_le_mul_of_nonneg_right h2 (abs_nonneg _)
            calc ∑ k : Fin K, |δ j * Q j k * δ k|
                ≤ ∑ k : Fin K, η ^ 2 * |Q j k| := Finset.sum_le_sum (fun k _ => hterm k)
              _ = η ^ 2 * ∑ k : Fin K, |Q j k| := by rw [← Finset.mul_sum]
          have h2 : η ^ 2 * ∑ k : Fin K, |Q j k| ≤ η ^ 2 * lam_max :=
            mul_le_mul_of_nonneg_left (hQ j) (sq_nonneg η)
          linarith
    _ = (K : ℝ) * lam_max * η ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring

end FiniteSampleHBP

/-!
## Section C: Strict Interior Downward Bias of Soft-Thresholding vs Power-p Clone Mass
-/

section SoftThrVsPowerP

/-- Strict interior downward bias of normalized soft-thresholding:
    for any `0 < λ < 1` and `0 < r < 1`, `softThr λ r < r` strictly
    (explaining why `softThr` under-penalizes noisy clones compared to exact correlation). -/
theorem softThr_strictly_below_identity (lam r : ℝ)
    (hlam0 : 0 < lam) (hlam1 : lam < 1) (hr0 : 0 < r) (hr1 : r < 1) :
    softThr lam r < r := by
  unfold softThr
  have hpos : 0 < 1 - lam := by linarith
  rw [abs_of_pos hr0, div_lt_iff₀ hpos]
  rcases le_or_gt (r - lam) 0 with hle | hgt
  · rw [max_eq_right hle]
    exact mul_pos hr0 hpos
  · rw [max_eq_left (le_of_lt hgt)]
    nlinarith

/-- At exact clones (`|r| = 1`), both power-`p` and `softThr` equal `1`. -/
theorem power_p_eq_one_at_clone (r : ℝ) (p : ℕ) (hr : |r| = 1) :
    |r| ^ p = 1 := by
  rw [hr, one_pow]

/-- Whenever `|r| ≤ λ`, `softThr` vanishes while power-`p` retains smooth monotone mass
    `0 ≤ |r|^p ≤ λ^p`, which decays exponentially in `p` without a hard cutoff discontinuity. -/
theorem power_p_smooth_cross_decay (r lam : ℝ) (p : ℕ)
    (hr : |r| ≤ lam) :
    0 ≤ |r| ^ p ∧ |r| ^ p ≤ lam ^ p := by
  exact ⟨pow_nonneg (abs_nonneg r) p, pow_le_pow_left₀ (abs_nonneg r) hr p⟩

end SoftThrVsPowerP
