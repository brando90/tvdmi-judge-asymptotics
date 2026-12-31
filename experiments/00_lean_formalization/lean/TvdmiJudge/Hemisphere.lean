import TvdmiJudge.SphereContractionAndSign

/-! A radial error bound on the closed hemisphere. The input inequality relates
the undamped update to a fixed target. It is independent of the separate
interval enclosures for the coefficient map in Experiments 26 and 27. -/

namespace TvdmiJudge

/-- Normalizing a convex mixture of two unit vectors improves its alignment
with a unit target whenever the mixture has positive alignment. Thus the
squared chordal error contracts on the entire closed target hemisphere. -/
theorem hemisphere_damped_step {N : ℕ}
    (γ L : ℝ) (hg : 0 < γ) (hg1 : γ ≤ 1) (hL : 0 ≤ L) (hL1 : L < 1)
    (z y t : Fin N → ℝ)
    (hz : ∑ i, z i ^ 2 = 1) (hy : ∑ i, y i ^ 2 = 1) (ht : ∑ i, t i ^ 2 = 1)
    (hcap : ∑ i, (z i - t i) ^ 2 ≤ 2)
    (hrad : ∑ i, (y i - t i) ^ 2 ≤ L ^ 2 * ∑ i, (z i - t i) ^ 2) :
    let u := fun i => (1 - γ) * z i + γ * y i
    let r := Real.sqrt (∑ i, u i ^ 2)
    let q := 1 - γ + γ * L ^ 2
    0 < r ∧ (∑ i, (u i / r) ^ 2) = 1 ∧ q < 1 ∧
      (∑ i, (u i / r - t i) ^ 2) ≤ q * ∑ i, (z i - t i) ^ 2 := by
  intro u r q
  have hq : q < 1 := by
    have h : L ^ 2 < 1 := by nlinarith
    unfold q
    nlinarith
  have hq0 : 0 ≤ q := add_nonneg (by linarith) (by positivity)
  have align : 1 - q * (∑ i, (z i - t i) ^ 2) / 2 ≤ ∑ i, u i * t i :=
    (unit_sphere_damped_inner_lower_bound γ L hg.le hg1 hL hL1.le z y t hz hy ht hrad).1
  have pos : 0 < ∑ i, u i * t i := by
    linarith [mul_le_mul_of_nonneg_left hcap hq0]
  have hr : 0 < r := lt_of_lt_of_le pos (unit_sphere_radial_projection_lipschitz u t ht pos).1
  have r2 : r ^ 2 = ∑ i, u i ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have hr1 : r ≤ 1 := by
    have h : ∑ i, u i ^ 2 ≤ ∑ i, ((1 - γ) * z i ^ 2 + γ * y i ^ 2) := by
      refine Finset.sum_le_sum fun i _ => ?_
      dsimp [u]
      nlinarith [mul_nonneg (mul_nonneg hg.le (sub_nonneg.mpr hg1)) (sq_nonneg (z i - y i))]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hz, hy] at h
    nlinarith
  have hn : ∑ i, (u i / r) ^ 2 = 1 := by
    simp_rw [div_pow]
    rw [← Finset.sum_div, ← r2, div_self (by positivity)]
  refine ⟨hr, hn, hq, ?_⟩
  have ha : (∑ i, u i * t i) ≤ ∑ i, (u i / r) * t i := by
    simp_rw [div_mul_eq_mul_div]
    rw [← Finset.sum_div]
    exact le_div_iff₀ hr |>.mpr (mul_le_of_le_one_right pos.le hr1)
  simp_rw [show ∀ i, (u i / r - t i) ^ 2 =
      (u i / r) ^ 2 - 2 * (u i / r * t i) + t i ^ 2 by intro i; ring]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hn, ht]
  linarith

/-- Nonzero initial error at the hemisphere boundary, with a constant proposal. -/
theorem hemisphere_boundary_witness :
    ∃ z y t : Fin 2 → ℝ, (∑ i, z i ^ 2) = 1 ∧ (∑ i, y i ^ 2) = 1 ∧
      (∑ i, t i ^ 2) = 1 ∧ (∑ i, (z i - t i) ^ 2) = 2 ∧
      (∑ i, (y i - t i) ^ 2) ≤ (1/2 : ℝ) ^ 2 * ∑ i, (z i - t i) ^ 2 ∧
      0 < (1/2 : ℝ) ∧ (1/2 : ℝ) < 1 := by
  refine ⟨![0, 1], ![1, 0], ![1, 0], ?_⟩
  norm_num [Fin.sum_univ_two]

end TvdmiJudge
