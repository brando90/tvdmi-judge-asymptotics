/-
  TVD-MI Judge Ensembles — Unsupervised RB-Spec / SRB-Spec Theory (12-25-2026)

  Machine-verifies the Experiment 19 ICML 2027 theoretical bridges (`10` theorems, zero `sorry`):
    Section A: Variational Equivalence of Redundancy-Balanced Peer TVD-MI & Weighted Rayleigh SVD (T1)
    Section B: Unsupervised Power-p Redundancy Mass Recovery & Non-Asymptotic O(1/F) Bound (T2)
    Section C: Finite-Sample Lipschitz Stability of Empirical Power-p Redundancy Mass (T3)
    Section D: Unsupervised Sign-Orientation Recovery Under Arbitrary Cloned Adversaries (T4)
    Section E: Elite-Minority Identifiability Limit for Unsupervised Ensembles (T5)
-/

import Mathlib.Tactic
import Mathlib.Analysis.SpecificLimits.Basic
import TvdmiJudge.MultiFactorContinuous

open scoped BigOperators
open Filter

/-!
## Section A: Variational Equivalence of Redundancy-Balanced Peer Contrast & Weighted Rayleigh (T1)
-/

section VariationalBridge

/-- Maximizing the redundancy-balanced squared linear peer-contrast objective
    `∑ j, w j * (∑ i, Z i j * z i)^2` is algebraically identical to maximizing the
    weighted Gram quadratic form `z^T (Z W Z^T) z`, unifying TVD-MI peer contrasts
    with `RB-Spec` / `SRB-Spec` spectral aggregation. -/
theorem variational_peer_contrast_eq_weighted_rayleigh {N K : ℕ}
    (Z : Fin N → Fin K → ℝ) (w : Fin K → ℝ) (z : Fin N → ℝ) :
    ∑ j : Fin K, w j * (∑ i : Fin N, Z i j * z i) ^ 2 =
      ∑ i : Fin N, ∑ k : Fin N, z i * (∑ j : Fin K, w j * Z i j * Z k j) * z k := by
  have hsq : ∀ j : Fin K,
      w j * (∑ i : Fin N, Z i j * z i) ^ 2 =
        ∑ i : Fin N, ∑ k : Fin N, w j * (Z i j * z i) * (Z k j * z k) := by
    intro j
    rw [sq, Finset.sum_mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k _
    ring
  simp_rw [hsq]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro i _
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro k _
  rw [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl ?_
  intro j _
  ring

/-- For any non-negative judge weights `w j ≥ 0` (such as `d j^2` in `RB-Spec` or
    precision-balanced weights in `SRB-Spec`), the weighted Gram quadratic form is
    non-negative for every candidate score vector `z`. -/
theorem weighted_peer_gram_nonneg {N K : ℕ}
    (Z : Fin N → Fin K → ℝ) (w : Fin K → ℝ) (hw : ∀ j, 0 ≤ w j) (z : Fin N → ℝ) :
    0 ≤ ∑ i : Fin N, ∑ k : Fin N, z i * (∑ j : Fin K, w j * Z i j * Z k j) * z k := by
  rw [← variational_peer_contrast_eq_weighted_rayleigh]
  refine Finset.sum_nonneg ?_
  intro j _
  exact mul_nonneg (hw j) (sq_nonneg _)

end VariationalBridge

/-!
## Section B: Unsupervised Power-p Redundancy Mass Recovery & Non-Asymptotic O(1/F) Bound (T2)
-/

section UnsupervisedPowerP

/-- Under a hierarchical partition `fam : Fin K → Fin F` with unit diagonal `|R j j| = 1`,
    within-family correlation `ρ_w ≤ |R j j'| ≤ 1`, and cross-family correlation `|R j j'| ≤ ε_b`,
    the unsupervised power-`p` redundancy mass `m_j(p) = ∑ j', |R j j'|^p` obeys the exact
    sandwich bounds isolating family multiplicity `K_f`. -/
theorem power_p_redundancy_mass_sandwich {K F : ℕ} (fam : Fin K → Fin F)
    (R : Fin K → Fin K → ℝ) (ρ_w ε_b : ℝ) (p : ℕ)
    (hρ0 : 0 ≤ ρ_w) (j : Fin K)
    (hdiag : |R j j| = 1)
    (hwithin : ∀ j' : Fin K, fam j' = fam j → ρ_w ≤ |R j j'| ∧ |R j j'| ≤ 1)
    (hcross : ∀ j' : Fin K, fam j' ≠ fam j → |R j j'| ≤ ε_b) :
    let S_f := Finset.univ.filter (fun j' : Fin K => fam j' = fam j)
    let K_f := S_f.card
    1 + ((K_f : ℝ) - 1) * ρ_w ^ p ≤ ∑ j' : Fin K, |R j j'| ^ p ∧
      ∑ j' : Fin K, |R j j'| ^ p ≤ (K_f : ℝ) + ((K : ℝ) - (K_f : ℝ)) * ε_b ^ p := by
  dsimp only
  set S_f := Finset.univ.filter (fun j' : Fin K => fam j' = fam j) with hSf_def
  set S_c := Finset.univ.filter (fun j' : Fin K => ¬ fam j' = fam j) with hSc_def
  have hsplit : ∑ j' : Fin K, |R j j'| ^ p =
      (∑ j' ∈ S_f, |R j j'| ^ p) + (∑ j' ∈ S_c, |R j j'| ^ p) := by
    rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun j' : Fin K => fam j' = fam j)]
  have hj_mem : j ∈ S_f := by simp [S_f]
  have hcard_pos : 1 ≤ S_f.card := Finset.one_le_card.mpr ⟨j, hj_mem⟩
  have hcard_erase : ((S_f.erase j).card : ℝ) = (S_f.card : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem hj_mem, Nat.cast_sub hcard_pos, Nat.cast_one]
  have hcard_comp : (S_c.card : ℝ) = (K : ℝ) - (S_f.card : ℝ) := by
    have hsum_card : S_f.card + S_c.card = K := by
      have h := Finset.card_filter_add_card_filter_not
        (s := (Finset.univ : Finset (Fin K))) (p := fun j' : Fin K => fam j' = fam j)
      simpa [S_f, S_c] using h
    have hsum_real : (S_f.card : ℝ) + (S_c.card : ℝ) = (K : ℝ) := by exact_mod_cast hsum_card
    linarith
  constructor
  · rw [hsplit]
    have hSc_nonneg : 0 ≤ ∑ j' ∈ S_c, |R j j'| ^ p :=
      Finset.sum_nonneg (fun j' _ => pow_nonneg (abs_nonneg _) p)
    have hSf_lo : 1 + ((S_f.card : ℝ) - 1) * ρ_w ^ p ≤ ∑ j' ∈ S_f, |R j j'| ^ p := by
      rw [← Finset.add_sum_erase _ _ hj_mem, hdiag, one_pow]
      have herase_lo : ((S_f.erase j).card : ℝ) * ρ_w ^ p ≤
          ∑ j' ∈ S_f.erase j, |R j j'| ^ p := by
        calc ((S_f.erase j).card : ℝ) * ρ_w ^ p
            = ∑ _j' ∈ S_f.erase j, ρ_w ^ p := by
                rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ∑ j' ∈ S_f.erase j, |R j j'| ^ p := by
                refine Finset.sum_le_sum ?_
                intro j' hj'
                have hmem : fam j' = fam j := (Finset.mem_filter.mp (Finset.mem_of_mem_erase hj')).2
                exact pow_le_pow_left₀ hρ0 (hwithin j' hmem).1 p
      rw [hcard_erase] at herase_lo
      linarith
    linarith
  · rw [hsplit]
    have hSf_hi : ∑ j' ∈ S_f, |R j j'| ^ p ≤ (S_f.card : ℝ) := by
      calc ∑ j' ∈ S_f, |R j j'| ^ p
          ≤ ∑ _j' ∈ S_f, (1 : ℝ) := by
              refine Finset.sum_le_sum ?_
              intro j' hj'
              have hmem : fam j' = fam j := (Finset.mem_filter.mp hj').2
              have hle1 : |R j j'| ≤ 1 := (hwithin j' hmem).2
              simpa using pow_le_pow_left₀ (abs_nonneg _) hle1 p
        _ = (S_f.card : ℝ) := by rw [Finset.sum_const, nsmul_eq_mul, mul_one]
    have hSc_hi : ∑ j' ∈ S_c, |R j j'| ^ p ≤ ((K : ℝ) - (S_f.card : ℝ)) * ε_b ^ p := by
      calc ∑ j' ∈ S_c, |R j j'| ^ p
          ≤ ∑ _j' ∈ S_c, ε_b ^ p := by
              refine Finset.sum_le_sum ?_
              intro j' hj'
              have hne : fam j' ≠ fam j := (Finset.mem_filter.mp hj').2
              exact pow_le_pow_left₀ (abs_nonneg _) (hcross j' hne) p
        _ = (S_c.card : ℝ) * ε_b ^ p := by rw [Finset.sum_const, nsmul_eq_mul]
        _ = ((K : ℝ) - (S_f.card : ℝ)) * ε_b ^ p := by rw [hcard_comp]
    linarith

/-- Whenever cross-family correlation `ε_b` is strictly below within-family correlation `ρ_w`,
    raising correlations to power `p` exponentially suppresses cross-family leakage. -/
theorem power_p_cross_family_suppression (ε_b ρ_w : ℝ) (hε0 : 0 ≤ ε_b) (hlt : ε_b < ρ_w) :
    Tendsto (fun p : ℕ => (ε_b / ρ_w) ^ p) atTop (nhds 0) := by
  have hρpos : 0 < ρ_w := lt_of_le_of_lt hε0 hlt
  exact tendsto_pow_atTop_nhds_zero_of_lt_one (div_nonneg hε0 hρpos.le) ((div_lt_one hρpos).mpr hlt)

/-- Non-asymptotic `O(1/F)` variance guarantee for **unsupervised** redundancy-balanced weights
    `w j = (m j)⁻¹ / (∑ j', (m j')⁻¹)` whenever `c_lo * K_f ≤ m j ≤ c_hi * K_f` across all
    families `f ∈ Fin F`, closing the gap between known-family `1/F` and empirical `RB-Spec`. -/
theorem unsupervised_rb_spec_variance_bound {K F : ℕ} (hF : 0 < F) (fam : Fin K → Fin F)
    (K_fam : Fin F → ℕ)
    (hK_card : ∀ f : Fin F, (Finset.univ.filter (fun j : Fin K => fam j = f)).card = K_fam f)
    (hK_pos : ∀ f : Fin F, 1 ≤ K_fam f)
    (τ_sq σ_sq : Fin F → ℝ) (hτ : ∀ f, 0 ≤ τ_sq f) (hσ : ∀ f, 0 ≤ σ_sq f)
    (B c_lo c_hi : ℝ) (hB : ∀ f, τ_sq f + σ_sq f ≤ B)
    (hc_lo : 0 < c_lo) (hc_le : c_lo ≤ c_hi)
    (m : Fin K → ℝ)
    (hm_lo : ∀ j, c_lo * (K_fam (fam j) : ℝ) ≤ m j)
    (hm_hi : ∀ j, m j ≤ c_hi * (K_fam (fam j) : ℝ)) :
    let Z_norm := ∑ j : Fin K, (m j)⁻¹
    let w := fun j : Fin K => (m j)⁻¹ / Z_norm
    let S_f := fun f : Fin F => Finset.univ.filter (fun j : Fin K => fam j = f)
    (∑ f : Fin F, (∑ j ∈ S_f f, w j) ^ 2 * τ_sq f) +
      (∑ f : Fin F, (∑ j ∈ S_f f, (w j) ^ 2) * σ_sq f) ≤
        (c_hi / c_lo) ^ 2 * (B / (F : ℝ)) := by
  dsimp only
  set Z_norm := ∑ j : Fin K, (m j)⁻¹ with hZ_def
  set w := fun j : Fin K => (m j)⁻¹ / Z_norm with hw_def
  set S_f := fun f : Fin F => Finset.univ.filter (fun j : Fin K => fam j = f) with hSf_def
  have hc_hi_pos : 0 < c_hi := lt_of_lt_of_le hc_lo hc_le
  have hm_pos : ∀ j : Fin K, 0 < m j := by
    intro j
    have hKp : (0 : ℝ) < (K_fam (fam j) : ℝ) := by exact_mod_cast (hK_pos (fam j))
    exact lt_of_lt_of_le (mul_pos hc_lo hKp) (hm_lo j)
  have hfam_inv_bounds : ∀ f : Fin F,
      c_hi⁻¹ ≤ ∑ j ∈ S_f f, (m j)⁻¹ ∧ ∑ j ∈ S_f f, (m j)⁻¹ ≤ c_lo⁻¹ := by
    intro f
    have hKp : (0 : ℝ) < (K_fam f : ℝ) := by exact_mod_cast (hK_pos f)
    have hK_ne : (K_fam f : ℝ) ≠ 0 := hKp.ne'
    constructor
    · calc c_hi⁻¹ = (K_fam f : ℝ) * (c_hi * (K_fam f : ℝ))⁻¹ := by
              field_simp [hc_hi_pos.ne', hK_ne]
        _ = ∑ _j ∈ S_f f, (c_hi * (K_fam f : ℝ))⁻¹ := by
              rw [Finset.sum_const, hK_card f, nsmul_eq_mul]
        _ ≤ ∑ j ∈ S_f f, (m j)⁻¹ := by
              refine Finset.sum_le_sum ?_
              intro j hj
              have hfj : fam j = f := (Finset.mem_filter.mp hj).2
              have hhi : m j ≤ c_hi * (K_fam f : ℝ) := by simpa [hfj] using hm_hi j
              exact (inv_le_inv₀ (mul_pos hc_hi_pos hKp) (hm_pos j)).mpr hhi
    · calc ∑ j ∈ S_f f, (m j)⁻¹
          ≤ ∑ _j ∈ S_f f, (c_lo * (K_fam f : ℝ))⁻¹ := by
              refine Finset.sum_le_sum ?_
              intro j hj
              have hfj : fam j = f := (Finset.mem_filter.mp hj).2
              have hlo : c_lo * (K_fam f : ℝ) ≤ m j := by simpa [hfj] using hm_lo j
              exact (inv_le_inv₀ (hm_pos j) (mul_pos hc_lo hKp)).mpr hlo
        _ = (K_fam f : ℝ) * (c_lo * (K_fam f : ℝ))⁻¹ := by
              rw [Finset.sum_const, hK_card f, nsmul_eq_mul]
        _ = c_lo⁻¹ := by field_simp [hc_lo.ne', hK_ne]
  have hZ_eq : Z_norm = ∑ f : Fin F, ∑ j ∈ S_f f, (m j)⁻¹ := by
    rw [hZ_def]
    symm
    exact Finset.sum_fiberwise_of_maps_to (fun j _ => Finset.mem_univ (fam j)) (fun j => (m j)⁻¹)
  have hZ_lo : (F : ℝ) * c_hi⁻¹ ≤ Z_norm := by
    rw [hZ_eq]
    calc (F : ℝ) * c_hi⁻¹ = ∑ _f : Fin F, c_hi⁻¹ := by
            rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
      _ ≤ ∑ f : Fin F, ∑ j ∈ S_f f, (m j)⁻¹ :=
            Finset.sum_le_sum (fun f _ => (hfam_inv_bounds f).1)
  have hF_pos : (0 : ℝ) < (F : ℝ) := Nat.cast_pos.mpr hF
  have hZ_pos : 0 < Z_norm := lt_of_lt_of_le (mul_pos hF_pos (inv_pos.mpr hc_hi_pos)) hZ_lo
  have hw_nonneg : ∀ j : Fin K, 0 ≤ w j := fun j =>
    div_nonneg (inv_nonneg.mpr (hm_pos j).le) hZ_pos.le
  have hW_le : ∀ f : Fin F, ∑ j ∈ S_f f, w j ≤ (c_hi / c_lo) / (F : ℝ) := by
    intro f
    have hsum_w : ∑ j ∈ S_f f, w j = (∑ j ∈ S_f f, (m j)⁻¹) / Z_norm := by
      simp_rw [hw_def, div_eq_mul_inv]
      rw [← Finset.sum_mul]
    rw [hsum_w]
    have h1 : (∑ j ∈ S_f f, (m j)⁻¹) / Z_norm ≤ c_lo⁻¹ / ((F : ℝ) * c_hi⁻¹) :=
      div_le_div₀ (inv_nonneg.mpr hc_lo.le) (hfam_inv_bounds f).2
        (mul_pos hF_pos (inv_pos.mpr hc_hi_pos)) hZ_lo
    have h2 : c_lo⁻¹ / ((F : ℝ) * c_hi⁻¹) = (c_hi / c_lo) / (F : ℝ) := by
      field_simp [hc_lo.ne', hc_hi_pos.ne', hF_pos.ne']
    linarith
  have hsum_sq_le_sq_sum : ∀ f : Fin F,
      ∑ j ∈ S_f f, (w j) ^ 2 ≤ (∑ j ∈ S_f f, w j) ^ 2 := by
    intro f
    have hpt : ∀ j ∈ S_f f, (w j) ^ 2 ≤ w j * (∑ j' ∈ S_f f, w j') := by
      intro j hj
      rw [sq]
      exact mul_le_mul_of_nonneg_left
        (Finset.single_le_sum (fun j' _ => hw_nonneg j') hj) (hw_nonneg j)
    calc ∑ j ∈ S_f f, (w j) ^ 2
        ≤ ∑ j ∈ S_f f, w j * (∑ j' ∈ S_f f, w j') := Finset.sum_le_sum hpt
      _ = (∑ j ∈ S_f f, w j) ^ 2 := by rw [← Finset.sum_mul, sq]
  have hB_nonneg : 0 ≤ B := by
    have f0 : Fin F := ⟨0, hF⟩
    linarith [hτ f0, hσ f0, hB f0]
  calc (∑ f : Fin F, (∑ j ∈ S_f f, w j) ^ 2 * τ_sq f) +
        (∑ f : Fin F, (∑ j ∈ S_f f, (w j) ^ 2) * σ_sq f)
    _ ≤ (∑ f : Fin F, (∑ j ∈ S_f f, w j) ^ 2 * τ_sq f) +
        (∑ f : Fin F, (∑ j ∈ S_f f, w j) ^ 2 * σ_sq f) := by
          refine add_le_add_right ?_ _
          refine Finset.sum_le_sum (fun f _ => ?_)
          exact mul_le_mul_of_nonneg_right (hsum_sq_le_sq_sum f) (hσ f)
    _ = ∑ f : Fin F, (∑ j ∈ S_f f, w j) ^ 2 * (τ_sq f + σ_sq f) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun f _ => by ring)
    _ ≤ ∑ f : Fin F, ((c_hi / c_lo) / (F : ℝ)) ^ 2 * B := by
          refine Finset.sum_le_sum ?_
          intro f _
          have hW_nn : 0 ≤ ∑ j ∈ S_f f, w j := Finset.sum_nonneg (fun j _ => hw_nonneg j)
          have hsq_le : (∑ j ∈ S_f f, w j) ^ 2 ≤ ((c_hi / c_lo) / (F : ℝ)) ^ 2 :=
            pow_le_pow_left₀ hW_nn (hW_le f) 2
          exact mul_le_mul hsq_le (hB f) (add_nonneg (hτ f) (hσ f)) (sq_nonneg _)
    _ = (F : ℝ) * (((c_hi / c_lo) / (F : ℝ)) ^ 2 * B) := by
          rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
    _ = (c_hi / c_lo) ^ 2 * (B / (F : ℝ)) := by
          field_simp [hF_pos.ne']

/-- The unsupervised `RB-Spec` variance upper bound `(c_hi / c_lo)^2 * (B / F)`
    vanishes as `F → ∞`. -/
theorem unsupervised_rb_spec_variance_vanishes (B c_lo c_hi : ℝ) :
    Tendsto (fun F : ℕ => (c_hi / c_lo) ^ 2 * (B / (F : ℝ))) atTop (nhds 0) := by
  have h := (tendsto_one_div_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul ((c_hi / c_lo) ^ 2 * B)
  simpa [div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using h

end UnsupervisedPowerP

/-!
## Section C: Finite-Sample Lipschitz Stability of Empirical Power-p Redundancy Mass (T3)
-/

section FiniteSampleStability

/-- On the unit interval `[-1, 1]`, the map `x ↦ |x|^p` is `p`-Lipschitz for every `p : ℕ`. -/
theorem abs_pow_lipschitz_unit_interval (p : ℕ) (x y : ℝ)
    (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    |(|x| ^ p - |y| ^ p)| ≤ (p : ℝ) * |x - y| := by
  induction p with
  | zero => simp
  | succ k ih =>
    have hsplit : |x| ^ (k + 1) - |y| ^ (k + 1) =
        |x| * (|x| ^ k - |y| ^ k) + (|x| - |y|) * |y| ^ k := by
      rw [pow_succ, pow_succ]; ring
    rw [hsplit]
    have h1 : |(|x| * (|x| ^ k - |y| ^ k) + (|x| - |y|) * |y| ^ k)| ≤
        |(|x| * (|x| ^ k - |y| ^ k))| + |((|x| - |y|) * |y| ^ k)| := abs_add_le _ _
    have h2 : |(|x| * (|x| ^ k - |y| ^ k))| ≤ (k : ℝ) * |x - y| := by
      rw [abs_mul, abs_abs]
      calc |x| * |(|x| ^ k - |y| ^ k)| ≤ 1 * ((k : ℝ) * |x - y|) :=
            mul_le_mul hx ih (abs_nonneg _) zero_le_one
        _ = (k : ℝ) * |x - y| := one_mul _
    have h3 : |((|x| - |y|) * |y| ^ k)| ≤ |x - y| := by
      rw [abs_mul, abs_of_nonneg (pow_nonneg (abs_nonneg y) k)]
      have hyk : |y| ^ k ≤ 1 := by simpa using pow_le_pow_left₀ (abs_nonneg y) hy k
      calc |(|x| - |y|)| * |y| ^ k ≤ |x - y| * 1 :=
            mul_le_mul (abs_abs_sub_abs_le_abs_sub x y) hyk
              (pow_nonneg (abs_nonneg y) k) (abs_nonneg _)
        _ = |x - y| := mul_one _
    push_cast
    linarith

/-- Uniform entrywise correlation error `|R_hat j' - R j'| ≤ ε_R` implies empirical power-`p`
    redundancy mass error `|m_hat_j(p) - m_j(p)| ≤ p * K * ε_R`. -/
theorem empirical_redundancy_mass_perturbation {K : ℕ} (p : ℕ)
    (R_hat R : Fin K → ℝ) (ε_R : ℝ)
    (hhat : ∀ j', |R_hat j'| ≤ 1) (hpop : ∀ j', |R j'| ≤ 1)
    (hdiff : ∀ j', |R_hat j' - R j'| ≤ ε_R) :
    |(∑ j' : Fin K, |R_hat j'| ^ p) - (∑ j' : Fin K, |R j'| ^ p)| ≤
      (p : ℝ) * (K : ℝ) * ε_R := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ j' : Fin K, (|R_hat j'| ^ p - |R j'| ^ p)|
      ≤ ∑ j' : Fin K, |(|R_hat j'| ^ p - |R j'| ^ p)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j' : Fin K, (p : ℝ) * ε_R := by
          refine Finset.sum_le_sum ?_
          intro j' _
          have hlip := abs_pow_lipschitz_unit_interval p (R_hat j') (R j') (hhat j') (hpop j')
          have hp_nn : (0 : ℝ) ≤ (p : ℝ) := Nat.cast_nonneg p
          exact le_trans hlip (mul_le_mul_of_nonneg_left (hdiff j') hp_nn)
    _ = (K : ℝ) * ((p : ℝ) * ε_R) := by rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
    _ = (p : ℝ) * (K : ℝ) * ε_R := by ring

/-- Inverse redundancy mass stability: when both population and empirical masses are bounded below
    by `m_lo > 0`, `|m_hat⁻¹ - m⁻¹| ≤ |m_hat - m| / m_lo^2`. -/
theorem inv_redundancy_mass_perturbation (m m_hat m_lo : ℝ)
    (hlo : 0 < m_lo) (hm : m_lo ≤ m) (hmh : m_lo ≤ m_hat) :
    |m_hat⁻¹ - m⁻¹| ≤ |m_hat - m| / m_lo ^ 2 := by
  have hm_pos : 0 < m := lt_of_lt_of_le hlo hm
  have hmh_pos : 0 < m_hat := lt_of_lt_of_le hlo hmh
  have hprod_lo : m_lo ^ 2 ≤ m_hat * m := by
    rw [sq]
    exact mul_le_mul hmh hm hlo.le hmh_pos.le
  have heq : m_hat⁻¹ - m⁻¹ = (m - m_hat) / (m_hat * m) := by
    field_simp [hm_pos.ne', hmh_pos.ne']
  rw [heq, abs_div, abs_sub_comm, abs_of_pos (mul_pos hmh_pos hm_pos)]
  exact div_le_div_of_nonneg_left (abs_nonneg _) (sq_pos_of_pos hlo) hprod_lo

end FiniteSampleStability

/-!
## Section D: Unsupervised Sign-Orientation Recovery Under Cloned Adversarial Floods (T4)
-/

section ClonedAdversarialSign

/-- Unsupervised redundancy-balanced orientation `∑ j, (m j)⁻¹ * a j` strictly recovers the
    honest positive sign whenever honest family mass exceeds adversarial family mass,
    regardless of arbitrary adversarial clone multiplicities `K_f ≥ 1`. -/
theorem balanced_sign_orientation_recovers_honest {K F : ℕ} (fam : Fin K → Fin F)
    (is_honest : Fin F → Bool) (K_fam : Fin F → ℕ)
    (hK_card : ∀ f : Fin F, (Finset.univ.filter (fun j : Fin K => fam j = f)).card = K_fam f)
    (hK_pos : ∀ f : Fin F, 1 ≤ K_fam f)
    (m a : Fin K → ℝ) (a_h a_a c_lo c_hi : ℝ)
    (hc_lo : 0 < c_lo) (hc_le : c_lo ≤ c_hi)
    (ha_h : 0 < a_h) (ha_a : 0 ≤ a_a)
    (hm_lo : ∀ j, c_lo * (K_fam (fam j) : ℝ) ≤ m j)
    (hm_hi : ∀ j, m j ≤ c_hi * (K_fam (fam j) : ℝ))
    (hload_h : ∀ j, is_honest (fam j) = true → a_h ≤ a j)
    (hload_a : ∀ j, is_honest (fam j) = false → -a_a ≤ a j)
    (hmaj :
      ((Finset.univ.filter (fun f : Fin F => is_honest f = false)).card : ℝ) * (a_a / c_lo) <
      ((Finset.univ.filter (fun f : Fin F => is_honest f = true)).card : ℝ) * (a_h / c_hi)) :
    0 < ∑ j : Fin K, (m j)⁻¹ * a j := by
  have hc_hi_pos : 0 < c_hi := lt_of_lt_of_le hc_lo hc_le
  have hm_pos : ∀ j : Fin K, 0 < m j := by
    intro j
    have hKp : (0 : ℝ) < (K_fam (fam j) : ℝ) := by exact_mod_cast (hK_pos (fam j))
    exact lt_of_lt_of_le (mul_pos hc_lo hKp) (hm_lo j)
  set S_f := fun f : Fin F => Finset.univ.filter (fun j : Fin K => fam j = f)
  have hfib : ∑ j : Fin K, (m j)⁻¹ * a j =
      ∑ f : Fin F, ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
    symm
    exact Finset.sum_fiberwise_of_maps_to
      (fun j _ => Finset.mem_univ (fam j)) (fun j => (m j)⁻¹ * a j)
  rw [hfib]
  set F_h := Finset.univ.filter (fun f : Fin F => is_honest f = true)
  set F_a := Finset.univ.filter (fun f : Fin F => is_honest f = false)
  have hsplitF : ∑ f : Fin F, ∑ j ∈ S_f f, (m j)⁻¹ * a j =
      (∑ f ∈ F_h, ∑ j ∈ S_f f, (m j)⁻¹ * a j) + (∑ f ∈ F_a, ∑ j ∈ S_f f, (m j)⁻¹ * a j) := by
    have hcomp : F_a = Finset.univ.filter (fun f : Fin F => ¬ is_honest f = true) := by
      ext f; simp [F_a]
    rw [hcomp]
    exact (Finset.sum_filter_add_sum_filter_not Finset.univ
      (fun f : Fin F => is_honest f = true) _).symm
  rw [hsplitF]
  have hhon_lb : (F_h.card : ℝ) * (a_h / c_hi) ≤ ∑ f ∈ F_h, ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
    calc (F_h.card : ℝ) * (a_h / c_hi) = ∑ _f ∈ F_h, (a_h / c_hi) := by
            rw [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ f ∈ F_h, ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
            refine Finset.sum_le_sum ?_
            intro f hf
            have hf_true : is_honest f = true := (Finset.mem_filter.mp hf).2
            have hKp : (0 : ℝ) < (K_fam f : ℝ) := by exact_mod_cast (hK_pos f)
            have hK_ne : (K_fam f : ℝ) ≠ 0 := hKp.ne'
            calc a_h / c_hi = (K_fam f : ℝ) * ((c_hi * (K_fam f : ℝ))⁻¹ * a_h) := by
                    field_simp [hc_hi_pos.ne', hK_ne]
              _ = ∑ _j ∈ S_f f, (c_hi * (K_fam f : ℝ))⁻¹ * a_h := by
                    rw [Finset.sum_const, hK_card f, nsmul_eq_mul]
              _ ≤ ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
                    refine Finset.sum_le_sum ?_
                    intro j hj
                    have hfj : fam j = f := (Finset.mem_filter.mp hj).2
                    have hhi : m j ≤ c_hi * (K_fam f : ℝ) := by simpa [hfj] using hm_hi j
                    have hinv : (c_hi * (K_fam f : ℝ))⁻¹ ≤ (m j)⁻¹ :=
                      (inv_le_inv₀ (mul_pos hc_hi_pos hKp) (hm_pos j)).mpr hhi
                    have haj : a_h ≤ a j := hload_h j (by simpa [hfj] using hf_true)
                    exact mul_le_mul hinv haj ha_h.le (inv_nonneg.mpr (hm_pos j).le)
  have hadv_lb : -((F_a.card : ℝ) * (a_a / c_lo)) ≤ ∑ f ∈ F_a, ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
    calc -((F_a.card : ℝ) * (a_a / c_lo)) = ∑ _f ∈ F_a, -(a_a / c_lo) := by
            rw [Finset.sum_const, nsmul_eq_mul]; ring
      _ ≤ ∑ f ∈ F_a, ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
            refine Finset.sum_le_sum ?_
            intro f hf
            have hf_false : is_honest f = false := (Finset.mem_filter.mp hf).2
            have hKp : (0 : ℝ) < (K_fam f : ℝ) := by exact_mod_cast (hK_pos f)
            have hK_ne : (K_fam f : ℝ) ≠ 0 := hKp.ne'
            calc -(a_a / c_lo) = (K_fam f : ℝ) * (-((c_lo * (K_fam f : ℝ))⁻¹ * a_a)) := by
                    field_simp [hc_lo.ne', hK_ne]
              _ = ∑ _j ∈ S_f f, -((c_lo * (K_fam f : ℝ))⁻¹ * a_a) := by
                    rw [Finset.sum_const, hK_card f, nsmul_eq_mul]
              _ ≤ ∑ j ∈ S_f f, (m j)⁻¹ * a j := by
                    refine Finset.sum_le_sum ?_
                    intro j hj
                    have hfj : fam j = f := (Finset.mem_filter.mp hj).2
                    have hlo : c_lo * (K_fam f : ℝ) ≤ m j := by simpa [hfj] using hm_lo j
                    have hinv : (m j)⁻¹ ≤ (c_lo * (K_fam f : ℝ))⁻¹ :=
                      (inv_le_inv₀ (hm_pos j) (mul_pos hc_lo hKp)).mpr hlo
                    have haj : -a_a ≤ a j := hload_a j (by simpa [hfj] using hf_false)
                    have hstep1 : -((c_lo * (K_fam f : ℝ))⁻¹ * a_a) ≤ -((m j)⁻¹ * a_a) := by
                      nlinarith
                    have hstep2 : -((m j)⁻¹ * a_a) ≤ (m j)⁻¹ * a j := by
                      have := mul_le_mul_of_nonneg_left haj (inv_nonneg.mpr (hm_pos j).le)
                      linarith
                    exact le_trans hstep1 hstep2
  linarith

end ClonedAdversarialSign

/-!
## Section E: Elite-Minority Identifiability Limit (T5)
-/

section EliteMinority

/-- If an elite judge achieves strictly higher gold alignment `r_E > r_c` than a majority
    consensus factor `Z_c`, any unsupervised family-balanced convex aggregator placing weight
    `w_E ≤ 1 / F` on the unidentifiable elite family (`F ≥ 2`) suffers a strict alignment gap
    of at least `(1 - 1 / F) * (r_E - r_c) > 0` below `r_E`. -/
theorem elite_minority_alignment_gap (F : ℕ) (hF : 2 ≤ F) (w_E r_E r_c : ℝ)
    (hw_ub : w_E ≤ 1 / (F : ℝ)) (hgap : r_c < r_E) :
    let r_ens := w_E * r_E + (1 - w_E) * r_c
    (1 - 1 / (F : ℝ)) * (r_E - r_c) ≤ r_E - r_ens ∧ 0 < r_E - r_ens := by
  dsimp only
  have hF_pos : (0 : ℝ) < (F : ℝ) := by exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) hF)
  have hF_ge2 : (2 : ℝ) ≤ (F : ℝ) := by exact_mod_cast hF
  have hinv_lt1 : 1 / (F : ℝ) < 1 := by
    rw [div_lt_one hF_pos]
    linarith
  have hdiff_pos : 0 < r_E - r_c := sub_pos.mpr hgap
  have hident : r_E - (w_E * r_E + (1 - w_E) * r_c) = (1 - w_E) * (r_E - r_c) := by ring
  rw [hident]
  have h1 : (1 - 1 / (F : ℝ)) * (r_E - r_c) ≤ (1 - w_E) * (r_E - r_c) :=
    mul_le_mul_of_nonneg_right (by linarith) hdiff_pos.le
  have h2 : 0 < (1 - 1 / (F : ℝ)) * (r_E - r_c) := mul_pos (sub_pos.mpr hinv_lt1) hdiff_pos
  exact ⟨h1, lt_of_lt_of_le h2 h1⟩

end EliteMinority
