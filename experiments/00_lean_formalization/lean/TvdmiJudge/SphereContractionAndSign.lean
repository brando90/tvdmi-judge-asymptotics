/-
  TVD-MI Judge Ensembles — Variational Linear Bridge, Sphere-Projected Damped
  Contraction, and Spectral Sign-Orientation Characterization (12-29-2026)

  Machine-verifies Experiment 25 theoretical closures (`12` theorems, zero `sorry`):
    Section A: Variational TVD-MI Lower-Bound Bridge from Bounded Linear Peer Contrasts (C1)
    Section B: Sphere-Projected (Post-Standardization) Damped Contraction &
               Forward-Invariant Trust Ball (C4)
    Section C: Spectral Sign-Orientation Sufficient Condition, 4-Judge Boundary
               Characterization, and Anchor-Oriented Immunity (C2)
-/

import Mathlib.Tactic
import TvdmiJudge.CoupledContraction

open scoped BigOperators
open Filter

namespace TvdmiJudge

/-!
## Section A: Variational TVD-MI Lower-Bound Bridge from Bounded Linear Peer Contrasts
-/

section VariationalLinearBridge

/-- Any `[-1, 1]`-bounded peer critic `S` has linear joint-vs-product contrast bounded by
    twice the finite-alphabet Total Variation distance (`(1/2) |Δ_lin(S)| ≤ TV(p, q)`),
    bridging linear peer-contrast moments directly to the `sup`-norm TVD-MI functional. -/
theorem bounded_peer_contrast_le_two_tvd {α : Type*} [Fintype α]
    (p q S : α → ℝ) (hpq : ∑ x, p x = ∑ x, q x)
    (hS : ∀ x, |S x| ≤ 1) :
    |(∑ x, p x * S x) - (∑ x, q x * S x)| ≤ ∑ x, |p x - q x| := by
  have hS_bounds : ∀ x, -1 ≤ S x ∧ S x ≤ 1 := fun x => abs_le.mp (hS x)
  have h_plus_in : ∀ x, 0 ≤ (1 + S x) / 2 ∧ (1 + S x) / 2 ≤ 1 := by
    intro x; constructor <;> linarith [(hS_bounds x).1, (hS_bounds x).2]
  have h_minus_in : ∀ x, 0 ≤ (1 - S x) / 2 ∧ (1 - S x) / 2 ≤ 1 := by
    intro x; constructor <;> linarith [(hS_bounds x).1, (hS_bounds x).2]
  have h_up := finite_tvd_variational_le p q (fun x => (1 + S x) / 2) hpq h_plus_in
  have h_dn := finite_tvd_variational_le p q (fun x => (1 - S x) / 2) hpq h_minus_in
  have hid_plus :
      (∑ x, p x * ((1 + S x) / 2)) - (∑ x, q x * ((1 + S x) / 2)) =
        ((∑ x, p x) - (∑ x, q x)) / 2 + ((∑ x, p x * S x) - (∑ x, q x * S x)) / 2 := by
    have h1 : ∀ f : α → ℝ,
        ∑ x, f x * ((1 + S x) / 2) = (∑ x, f x) / 2 + (∑ x, f x * S x) / 2 := by
      intro f
      simp_rw [show ∀ x, f x * ((1 + S x) / 2) =
        f x * (1 / 2) + (f x * S x) * (1 / 2) by intro x; ring]
      rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
      ring
    rw [h1 p, h1 q]; ring
  have hid_minus :
      (∑ x, p x * ((1 - S x) / 2)) - (∑ x, q x * ((1 - S x) / 2)) =
        ((∑ x, p x) - (∑ x, q x)) / 2 - ((∑ x, p x * S x) - (∑ x, q x * S x)) / 2 := by
    have h1 : ∀ f : α → ℝ,
        ∑ x, f x * ((1 - S x) / 2) = (∑ x, f x) / 2 - (∑ x, f x * S x) / 2 := by
      intro f
      simp_rw [show ∀ x, f x * ((1 - S x) / 2) =
        f x * (1 / 2) - (f x * S x) * (1 / 2) by intro x; ring]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
      ring
    rw [h1 p, h1 q]; ring
  rw [hid_plus, hpq, sub_self, zero_div, zero_add] at h_up
  rw [hid_minus, hpq, sub_self, zero_div, zero_sub] at h_dn
  rw [abs_le]
  exact ⟨by linarith, by linarith⟩

/-- The `±1` Scheffé peer critic `S*(x) = 2 * 1{p x ≥ q x} - 1` satisfies `|S*(x)| = 1`
    and attains exact equality `(1/2) Δ_lin(S*) = TV(p, q)`. -/
theorem bounded_peer_contrast_scheffe_attains_two_tvd {α : Type*} [Fintype α]
    (p q : α → ℝ) (hpq : ∑ x, p x = ∑ x, q x) :
    let S_star : α → ℝ := fun x => if p x ≥ q x then 1 else -1
    (∀ x, |S_star x| = 1) ∧
      (1 / 2 : ℝ) * ((∑ x, p x * S_star x) - (∑ x, q x * S_star x)) =
        (1 / 2 : ℝ) * ∑ x, |p x - q x| := by
  classical
  dsimp only
  have hsch := finite_tvd_variational_eq p q hpq
  set h_star : α → ℝ := fun x => if p x ≥ q x then 1 else 0
  set S_star : α → ℝ := fun x => if p x ≥ q x then 1 else -1
  have hrel : ∀ x, S_star x = 2 * h_star x - 1 := by
    intro x
    by_cases hle : q x ≤ p x
    · simp [S_star, h_star, hle]; norm_num
    · simp [S_star, h_star, hle]
  constructor
  · intro x
    by_cases hle : q x ≤ p x <;> simp [hle]
  · have hlin :
        (∑ x, p x * S_star x) - (∑ x, q x * S_star x) =
          2 * ((∑ x, p x * h_star x) - (∑ x, q x * h_star x)) := by
      simp_rw [hrel]
      have h1 : ∀ f : α → ℝ, ∑ x, f x * (2 * h_star x - 1) =
          2 * (∑ x, f x * h_star x) - ∑ x, f x := by
        intro f
        simp_rw [show ∀ x, f x * (2 * h_star x - 1) = 2 * (f x * h_star x) - f x by intro x; ring]
        rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [h1 p, h1 q, hpq]; ring
    rw [hlin]
    linarith [hsch.2]

/-- Weighted squared linear peer-contrast panel objective (Theorem T1 surrogate) is
    uniformly bounded above by `4 * W_sum * TV(p, q)^2` for `[-1, 1]`-bounded critics. -/
theorem weighted_gram_rayleigh_le_four_tvd_sq {α : Type*} [Fintype α] {K : ℕ}
    (p q : α → ℝ) (S : Fin K → α → ℝ) (w : Fin K → ℝ) (W_sum : ℝ)
    (hpq : ∑ x, p x = ∑ x, q x)
    (hS : ∀ j x, |S j x| ≤ 1)
    (hw_nn : ∀ j, 0 ≤ w j) (hw_sum : ∑ j, w j ≤ W_sum) :
    let tv := (1 / 2 : ℝ) * ∑ x, |p x - q x|
    ∑ j : Fin K, w j * ((∑ x, p x * S j x) - (∑ x, q x * S j x)) ^ 2 ≤
      4 * W_sum * tv ^ 2 := by
  dsimp only
  set tv := (1 / 2 : ℝ) * ∑ x, |p x - q x|
  have htv_nn : 0 ≤ 2 * tv := by
    have hsum_nn : 0 ≤ ∑ x, |p x - q x| := Finset.sum_nonneg (fun x _ => abs_nonneg _)
    simp only [tv]
    linarith
  have hterm : ∀ j : Fin K,
      ((∑ x, p x * S j x) - (∑ x, q x * S j x)) ^ 2 ≤ (2 * tv) ^ 2 := by
    intro j
    have hb := bounded_peer_contrast_le_two_tvd p q (S j) hpq (hS j)
    have hb2 : |(∑ x, p x * S j x) - (∑ x, q x * S j x)| ≤ 2 * tv := by
      simp only [tv]; linarith
    have hsq : |(∑ x, p x * S j x) - (∑ x, q x * S j x)| ^ 2 ≤ (2 * tv) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) hb2 2
    rwa [sq_abs] at hsq
  calc ∑ j : Fin K, w j * ((∑ x, p x * S j x) - (∑ x, q x * S j x)) ^ 2
      ≤ ∑ j : Fin K, w j * (2 * tv) ^ 2 := by
        refine Finset.sum_le_sum ?_
        intro j _
        exact mul_le_mul_of_nonneg_left (hterm j) (hw_nn j)
    _ = (∑ j : Fin K, w j) * (4 * tv ^ 2) := by
        rw [← Finset.sum_mul]; ring
    _ ≤ W_sum * (4 * tv ^ 2) :=
        mul_le_mul_of_nonneg_right hw_sum (by positivity)
    _ = 4 * W_sum * tv ^ 2 := by ring

end VariationalLinearBridge

/-!
## Section B: Sphere-Projected (Post-Standardization) Damped Contraction & Trust Ball
-/

section SphereProjectedContraction

/-- Exact opposite-family audit chordal witness: for orthogonal unit vectors (`z ⊥ z*`)
    at `γ = 1/2` with constant map `Φ(z) = z*`, unnormalized damping gives squared distance
    `1/2`, whereas sphere re-standardization gives `2 - √2 > 1/2` (still `< 2`). -/
theorem codex_midpoint_sphere_renorm_witness :
    (1 / 2 : ℝ) < 2 - Real.sqrt 2 ∧ 2 - Real.sqrt 2 < 2 := by
  have hlt : Real.sqrt 2 < 3 / 2 := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  have hpos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  exact ⟨by linarith, by linarith⟩

/-- Exact Riemannian / radial-projection Lipschitz bound onto the unit sphere:
    for any unit target `∑ i, zStar i^2 = 1` and vector `u` with positive alignment
    `α = ∑ i, u i * zStar i > 0`, `r = √(∑ i, u i^2)` satisfies `α ≤ r` and
    `‖u / r - zStar‖_2 ≤ ‖u - zStar‖_2 / α`. -/
theorem unit_sphere_radial_projection_lipschitz {N : ℕ}
    (u zStar : Fin N → ℝ)
    (hz : ∑ i : Fin N, zStar i ^ 2 = 1)
    (hα : 0 < ∑ i : Fin N, u i * zStar i) :
    let α := ∑ i : Fin N, u i * zStar i
    let r := Real.sqrt (∑ i : Fin N, u i ^ 2)
    α ≤ r ∧
      Real.sqrt (∑ i : Fin N, (u i / r - zStar i) ^ 2) ≤
        Real.sqrt (∑ i : Fin N, (u i - zStar i) ^ 2) / α := by
  dsimp only
  set α := ∑ i : Fin N, u i * zStar i
  set r_sq := ∑ i : Fin N, u i ^ 2
  set r := Real.sqrt r_sq
  have hr_sq_nn : 0 ≤ r_sq := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hcs_sq : α ^ 2 ≤ r_sq := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin N)) u zStar
    simpa [α, r_sq, hz] using h
  have hα_le_r : α ≤ r := by
    have h1 := Real.le_sqrt_of_sq_le hcs_sq
    simpa [r] using h1
  have hr_pos : 0 < r := lt_of_lt_of_le hα hα_le_r
  have hr_ne : r ≠ 0 := ne_of_gt hr_pos
  have hr_sq_eq : r ^ 2 = r_sq := Real.sq_sqrt hr_sq_nn
  refine ⟨hα_le_r, ?_⟩
  have hrhs_nn : 0 ≤ Real.sqrt (∑ i : Fin N, (u i - zStar i) ^ 2) / α :=
    div_nonneg (Real.sqrt_nonneg _) (le_of_lt hα)
  rw [Real.sqrt_le_iff]
  refine ⟨hrhs_nn, ?_⟩
  have hproj_sq : ∑ i : Fin N, (u i / r - zStar i) ^ 2 = 2 * (r - α) / r := by
    have hexp : ∀ i : Fin N, (u i / r - zStar i) ^ 2 =
        u i ^ 2 * (1 / r ^ 2) - (2 / r) * (u i * zStar i) + zStar i ^ 2 := by
      intro i; field_simp [hr_ne]; ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.sum_mul, ← Finset.mul_sum]
    rw [hz]
    change r_sq * (1 / r ^ 2) - (2 / r) * α + 1 = 2 * (r - α) / r
    rw [← hr_sq_eq]
    field_simp [hr_ne]
    ring
  have hrat : 2 * (r - α) / r = 2 * (r_sq - α ^ 2) / (r * (r + α)) := by
    have hrpa : r + α ≠ 0 := ne_of_gt (add_pos hr_pos hα)
    rw [← hr_sq_eq]
    field_simp [hr_ne, hrpa]
    ring
  have heucl_sq : ∑ i : Fin N, (u i - zStar i) ^ 2 = (r_sq - α ^ 2) + (1 - α) ^ 2 := by
    have hexp : ∀ i : Fin N,
        (u i - zStar i) ^ 2 = u i ^ 2 - 2 * (u i * zStar i) + zStar i ^ 2 := by
      intro i; ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hz]
    change r_sq - 2 * α + 1 = (r_sq - α ^ 2) + (1 - α) ^ 2
    ring
  have hdiff_nn : 0 ≤ ∑ i : Fin N, (u i - zStar i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hrhs_sq :
      (Real.sqrt (∑ i : Fin N, (u i - zStar i) ^ 2) / α) ^ 2 =
        (∑ i : Fin N, (u i - zStar i) ^ 2) / α ^ 2 := by
    rw [div_pow, Real.sq_sqrt hdiff_nn]
  rw [hproj_sq, hrat, hrhs_sq]
  have hnum_le : 2 * (r_sq - α ^ 2) ≤ 2 * (∑ i : Fin N, (u i - zStar i) ^ 2) := by
    rw [heucl_sq]; nlinarith [sq_nonneg (1 - α)]
  have hden_ge : 2 * α ^ 2 ≤ r * (r + α) := by nlinarith [hα_le_r, hα]
  have hnum_nn : 0 ≤ 2 * (r_sq - α ^ 2) := by linarith [hcs_sq]
  calc 2 * (r_sq - α ^ 2) / (r * (r + α))
      ≤ 2 * (r_sq - α ^ 2) / (2 * α ^ 2) :=
        div_le_div_of_nonneg_left hnum_nn (by positivity) hden_ge
    _ ≤ (2 * ∑ i : Fin N, (u i - zStar i) ^ 2) / (2 * α ^ 2) :=
        div_le_div_of_nonneg_right hnum_le (by positivity)
    _ = (∑ i : Fin N, (u i - zStar i) ^ 2) / α ^ 2 := by
        have hα2 : α ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hα)
        field_simp [hα2]

/-- Alignment lower bound for the damped iterate `u = (1 - γ) z + γ Φ(z)` between unit
    vectors: when `‖Φ(z) - z*‖² ≤ L² ‖z - z*‖²` (`L ≤ 1`), `⟨u, z*⟩ ≥ 1 - ‖z - z*‖² / 2`. -/
theorem unit_sphere_damped_inner_lower_bound {N : ℕ}
    (γ L : ℝ) (hγ0 : 0 ≤ γ) (_hγ1 : γ ≤ 1) (_hL0 : 0 ≤ L) (hL1 : L ≤ 1)
    (z phi zStar : Fin N → ℝ)
    (hz : ∑ i : Fin N, z i ^ 2 = 1)
    (hphi : ∑ i : Fin N, phi i ^ 2 = 1)
    (hzs : ∑ i : Fin N, zStar i ^ 2 = 1)
    (hcon : ∑ i : Fin N, (phi i - zStar i) ^ 2 ≤
      L ^ 2 * ∑ i : Fin N, (z i - zStar i) ^ 2) :
    let e_sq := ∑ i : Fin N, (z i - zStar i) ^ 2
    1 - ((1 - γ) + γ * L ^ 2) * e_sq / 2 ≤
      ∑ i : Fin N, ((1 - γ) * z i + γ * phi i) * zStar i ∧
    1 - e_sq / 2 ≤
      ∑ i : Fin N, ((1 - γ) * z i + γ * phi i) * zStar i := by
  dsimp only
  set e_sq := ∑ i : Fin N, (z i - zStar i) ^ 2
  set p_sq := ∑ i : Fin N, (phi i - zStar i) ^ 2
  have he_nn : 0 ≤ e_sq := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hid_z : ∑ i : Fin N, z i * zStar i = 1 - e_sq / 2 := by
    have h : e_sq = (∑ i, z i ^ 2) - 2 * (∑ i, z i * zStar i) + (∑ i, zStar i ^ 2) := by
      simp only [e_sq]
      simp_rw [show ∀ i : Fin N,
          (z i - zStar i) ^ 2 = z i ^ 2 - 2 * (z i * zStar i) + zStar i ^ 2 by
        intro i; ring]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hz, hzs] at h; linarith
  have hid_p : ∑ i : Fin N, phi i * zStar i = 1 - p_sq / 2 := by
    have h : p_sq = (∑ i, phi i ^ 2) - 2 * (∑ i, phi i * zStar i) + (∑ i, zStar i ^ 2) := by
      simp only [p_sq]
      simp_rw [show ∀ i : Fin N,
          (phi i - zStar i) ^ 2 = phi i ^ 2 - 2 * (phi i * zStar i) + zStar i ^ 2 by
        intro i; ring]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hphi, hzs] at h; linarith
  have hlin : ∑ i : Fin N, ((1 - γ) * z i + γ * phi i) * zStar i =
      (1 - γ) * (∑ i, z i * zStar i) + γ * (∑ i, phi i * zStar i) := by
    simp_rw [show ∀ i : Fin N, ((1 - γ) * z i + γ * phi i) * zStar i =
        (1 - γ) * (z i * zStar i) + γ * (phi i * zStar i) by intro i; ring]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  rw [hlin, hid_z, hid_p]
  have hL2 : L ^ 2 ≤ 1 := by nlinarith
  have h1 : γ * p_sq ≤ γ * (L ^ 2 * e_sq) := mul_le_mul_of_nonneg_left hcon hγ0
  have hγL2 : γ * L ^ 2 ≤ γ := by
    have hm := mul_le_mul_of_nonneg_left hL2 hγ0
    linarith
  have h2 : ((1 - γ) + γ * L ^ 2) * e_sq ≤ e_sq := by
    have hc : (1 - γ) + γ * L ^ 2 ≤ 1 := by linarith
    simpa [one_mul] using mul_le_mul_of_nonneg_right hc he_nn
  exact ⟨by linarith, by linarith⟩

/-- End-to-end single-step contraction AND trust-ball forward invariance of the
    sphere-standardized damped Stage-2 operator `z_next = u / ‖u‖_2` (`u = (1 - γ)z + γ Φ(z)`):
    whenever `e_max^2 < 2 γ (1 - L)`, `κ_S = (1 - γ(1 - L)) / (1 - e_max^2 / 2) ∈ [0, 1)`
    and `‖z - z*‖_2 ≤ e_max ⟹ ‖z_next - z*‖_2 ≤ κ_S ‖z - z*‖_2 ≤ e_max`. -/
theorem sphere_projected_damped_step_contraction {N : ℕ}
    (γ L e_max : ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL0 : 0 ≤ L) (hL1 : L < 1)
    (_he0 : 0 ≤ e_max) (hball : e_max ^ 2 < 2 * γ * (1 - L))
    (z phi zStar : Fin N → ℝ)
    (hz : ∑ i : Fin N, z i ^ 2 = 1)
    (hphi : ∑ i : Fin N, phi i ^ 2 = 1)
    (hzs : ∑ i : Fin N, zStar i ^ 2 = 1)
    (hcon : Real.sqrt (∑ i : Fin N, (phi i - zStar i) ^ 2) ≤
      L * Real.sqrt (∑ i : Fin N, (z i - zStar i) ^ 2))
    (hin : Real.sqrt (∑ i : Fin N, (z i - zStar i) ^ 2) ≤ e_max) :
    let u : Fin N → ℝ := fun i => (1 - γ) * z i + γ * phi i
    let r := Real.sqrt (∑ i : Fin N, u i ^ 2)
    let κ_S := (1 - γ * (1 - L)) / (1 - e_max ^ 2 / 2)
    (0 ≤ κ_S ∧ κ_S < 1) ∧
      Real.sqrt (∑ i : Fin N, (u i / r - zStar i) ^ 2) ≤
        κ_S * Real.sqrt (∑ i : Fin N, (z i - zStar i) ^ 2) ∧
      Real.sqrt (∑ i : Fin N, (u i / r - zStar i) ^ 2) ≤ e_max := by
  dsimp only
  set u : Fin N → ℝ := fun i => (1 - γ) * z i + γ * phi i
  set e := Real.sqrt (∑ i : Fin N, (z i - zStar i) ^ 2)
  set κ_S := (1 - γ * (1 - L)) / (1 - e_max ^ 2 / 2)
  have he_nn : 0 ≤ e := Real.sqrt_nonneg _
  have he_sq_nn : 0 ≤ ∑ i : Fin N, (z i - zStar i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hp_sq_nn : 0 ≤ ∑ i : Fin N, (phi i - zStar i) ^ 2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hden_max : 1 - γ * (1 - L) < 1 - e_max ^ 2 / 2 := by linarith
  have hnum_nn : 0 ≤ 1 - γ * (1 - L) := (damped_contraction_factor_lt_one γ L hγ0 hγ1 hL0 hL1).1
  have hden_pos : 0 < 1 - e_max ^ 2 / 2 := lt_of_le_of_lt hnum_nn hden_max
  have hκ0 : 0 ≤ κ_S := div_nonneg hnum_nn (le_of_lt hden_pos)
  have hκ1 : κ_S < 1 := (div_lt_one hden_pos).mpr hden_max
  have hcon_sq : ∑ i : Fin N, (phi i - zStar i) ^ 2 ≤
      L ^ 2 * ∑ i : Fin N, (z i - zStar i) ^ 2 := by
    have hsq : (Real.sqrt (∑ i : Fin N, (phi i - zStar i) ^ 2)) ^ 2 ≤ (L * e) ^ 2 :=
      pow_le_pow_left₀ (Real.sqrt_nonneg _) hcon 2
    rwa [Real.sq_sqrt hp_sq_nn, mul_pow, Real.sq_sqrt he_sq_nn] at hsq
  have he_sq_le : ∑ i : Fin N, (z i - zStar i) ^ 2 ≤ e_max ^ 2 := by
    have hsq : e ^ 2 ≤ e_max ^ 2 := pow_le_pow_left₀ he_nn hin 2
    rwa [Real.sq_sqrt he_sq_nn] at hsq
  have hinner := (unit_sphere_damped_inner_lower_bound γ L (le_of_lt hγ0) hγ1 hL0 (le_of_lt hL1)
    z phi zStar hz hphi hzs hcon_sq).2
  have hα_ge : 1 - e_max ^ 2 / 2 ≤ ∑ i : Fin N, u i * zStar i := by linarith
  have hα_pos : 0 < ∑ i : Fin N, u i * zStar i := lt_of_lt_of_le hden_pos hα_ge
  have hlip := (unit_sphere_radial_projection_lipschitz u zStar hzs hα_pos).2
  have heucl := euclidean_damped_convex_step γ (le_of_lt hγ0) hγ1 z zStar phi
  have hu_le : Real.sqrt (∑ i : Fin N, (u i - zStar i) ^ 2) ≤ (1 - γ * (1 - L)) * e := by
    have hmul : γ * Real.sqrt (∑ i : Fin N, (phi i - zStar i) ^ 2) ≤ γ * (L * e) :=
      mul_le_mul_of_nonneg_left hcon (le_of_lt hγ0)
    linarith
  have hstep :
      Real.sqrt (∑ i : Fin N, (u i / Real.sqrt (∑ k : Fin N, u k ^ 2) - zStar i) ^ 2) ≤
        κ_S * e := by
    calc Real.sqrt (∑ i : Fin N, (u i / Real.sqrt (∑ k : Fin N, u k ^ 2) - zStar i) ^ 2)
        ≤ Real.sqrt (∑ i : Fin N, (u i - zStar i) ^ 2) / (∑ i : Fin N, u i * zStar i) := hlip
      _ ≤ ((1 - γ * (1 - L)) * e) / (∑ i : Fin N, u i * zStar i) :=
          div_le_div_of_nonneg_right hu_le (le_of_lt hα_pos)
      _ ≤ ((1 - γ * (1 - L)) * e) / (1 - e_max ^ 2 / 2) :=
          div_le_div_of_nonneg_left (mul_nonneg hnum_nn he_nn) hden_pos hα_ge
      _ = κ_S * e := by simp only [κ_S]; ring
  have hinv :
      Real.sqrt (∑ i : Fin N, (u i / Real.sqrt (∑ k : Fin N, u k ^ 2) - zStar i) ^ 2) ≤ e_max := by
    calc Real.sqrt (∑ i : Fin N, (u i / Real.sqrt (∑ k : Fin N, u k ^ 2) - zStar i) ^ 2)
        ≤ κ_S * e := hstep
      _ ≤ 1 * e_max := mul_le_mul (le_of_lt hκ1) hin he_nn zero_le_one
      _ = e_max := one_mul _
  exact ⟨⟨hκ0, hκ1⟩, hstep, hinv⟩

/-- Multi-step post-standardization geometric convergence and global trust-ball invariance:
    for `e_max^2 < 2 γ (1 - L)` and initial error `e 0 ≤ e_max`, every sphere-projected
    iterate satisfies `e T ≤ e_max`, `e T ≤ κ_S^T * e 0`, and `κ_S^T * e_max → 0`. -/
theorem sphere_projected_damped_geometric_convergence
    (γ L e_max : ℝ) (e : ℕ → ℝ)
    (hγ0 : 0 < γ) (hγ1 : γ ≤ 1) (hL0 : 0 ≤ L) (hL1 : L < 1)
    (_he0 : 0 ≤ e_max) (hball : e_max ^ 2 < 2 * γ * (1 - L))
    (h_nn : ∀ t, 0 ≤ e t)
    (hinit : e 0 ≤ e_max)
    (hrec : ∀ t, e t ≤ e_max →
      e (t + 1) ≤ ((1 - γ * (1 - L)) / (1 - e_max ^ 2 / 2)) * e t) :
    let κ_S := (1 - γ * (1 - L)) / (1 - e_max ^ 2 / 2)
    (∀ T : ℕ, e T ≤ e_max ∧ e T ≤ κ_S ^ T * e 0) ∧
      Tendsto (fun T : ℕ => κ_S ^ T * e_max) atTop (nhds 0) := by
  dsimp only
  set κ_S := (1 - γ * (1 - L)) / (1 - e_max ^ 2 / 2)
  have hden_max : 1 - γ * (1 - L) < 1 - e_max ^ 2 / 2 := by linarith
  have hnum_nn : 0 ≤ 1 - γ * (1 - L) := (damped_contraction_factor_lt_one γ L hγ0 hγ1 hL0 hL1).1
  have hden_pos : 0 < 1 - e_max ^ 2 / 2 := lt_of_le_of_lt hnum_nn hden_max
  have hκ0 : 0 ≤ κ_S := div_nonneg hnum_nn (le_of_lt hden_pos)
  have hκ1 : κ_S < 1 := (div_lt_one hden_pos).mpr hden_max
  constructor
  · intro T
    induction T with
    | zero =>
      simp only [pow_zero, one_mul]
      exact ⟨hinit, le_refl _⟩
    | succ t ih =>
      have hstep := hrec t ih.1
      have h1 : e (t + 1) ≤ e_max := by
        calc e (t + 1) ≤ κ_S * e t := hstep
          _ ≤ 1 * e_max := mul_le_mul (le_of_lt hκ1) ih.1 (h_nn t) zero_le_one
          _ = e_max := one_mul _
      have h2 : e (t + 1) ≤ κ_S ^ (t + 1) * e 0 := by
        calc e (t + 1) ≤ κ_S * e t := hstep
          _ ≤ κ_S * (κ_S ^ t * e 0) := mul_le_mul_of_nonneg_left ih.2 hκ0
          _ = κ_S ^ (t + 1) * e 0 := by rw [pow_succ']; ring
      exact ⟨h1, h2⟩
  · simpa [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one hκ0 hκ1).mul_const e_max

end SphereProjectedContraction

/-!
## Section C: Spectral Sign-Orientation Sufficient Condition & 4-Judge Boundary
-/

section SpectralSignCharacterization

/-- Sufficient condition certifying Algorithm 1's heuristic spectral sign orientation:
    let `b_j = a_j / √m_j` (`B = ‖b‖_2 > 0`) and `d_j = 1 / √m_j` (`D = ‖d‖_2`), so
    `⟨b, d⟩ = ∑_j a_j / m_j` is the Theorem-T4 weighted loading sum. If the top singular
    vector `u` satisfies Davis–Kahan chordal proximity `‖u - s (b / B)‖_2 ≤ ε_DK`
    (`s ∈ {-1, 1}`, `ε_DK < 1`), orienting `0 ≤ ⟨u, d⟩ = ∑_j v_{0,j}` under
    `ε_DK * B * D < ∑_j b_j * d_j` forces `s = 1` and guarantees strict positive alignment
    `0 < (1 - ε_DK) * B ≤ ⟨b, u⟩ = a^T v_0`. -/
theorem spectral_sign_orientation_certified {K : ℕ}
    (b u d : Fin K → ℝ) (s ε_DK : ℝ)
    (hs : s = 1 ∨ s = -1)
    (_hε1 : ε_DK < 1)
    (hB : 0 < Real.sqrt (∑ j : Fin K, b j ^ 2))
    (h_orient : 0 ≤ ∑ j : Fin K, u j * d j)
    (h_dk : Real.sqrt (∑ j : Fin K,
      (u j - s * (b j / Real.sqrt (∑ k : Fin K, b k ^ 2))) ^ 2) ≤ ε_DK)
    (h_margin : ε_DK * Real.sqrt (∑ j : Fin K, b j ^ 2) * Real.sqrt (∑ j : Fin K, d j ^ 2) <
      ∑ j : Fin K, b j * d j) :
    s = 1 ∧
      (1 - ε_DK) * Real.sqrt (∑ j : Fin K, b j ^ 2) ≤ ∑ j : Fin K, b j * u j := by
  set B := Real.sqrt (∑ j : Fin K, b j ^ 2)
  set D := Real.sqrt (∑ j : Fin K, d j ^ 2)
  set δ : Fin K → ℝ := fun j => u j - s * (b j / B)
  have hB_ne : B ≠ 0 := ne_of_gt hB
  have hb_sq_nn : 0 ≤ ∑ j : Fin K, b j ^ 2 := Finset.sum_nonneg (fun j _ => sq_nonneg _)
  have hd_sq_nn : 0 ≤ ∑ j : Fin K, d j ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hδ_sq_nn : 0 ≤ ∑ j : Fin K, δ j ^ 2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  have hD_nn : 0 ≤ D := Real.sqrt_nonneg _
  have hB_sq : B ^ 2 = ∑ j : Fin K, b j ^ 2 := Real.sq_sqrt hb_sq_nn
  -- Cauchy-Schwarz bound on |⟨δ, d⟩|
  have hcs_d_sq := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K)) δ d
  have hcs_d : |∑ j : Fin K, δ j * d j| ≤ ε_DK * D := by
    have h1 : |∑ j : Fin K, δ j * d j| ≤ Real.sqrt (∑ j : Fin K, δ j ^ 2) * D := by
      have habs_sq : |∑ j : Fin K, δ j * d j| ^ 2 ≤
          (∑ j : Fin K, δ j ^ 2) * (∑ j : Fin K, d j ^ 2) := by
        rwa [sq_abs]
      have hprod := Real.le_sqrt_of_sq_le habs_sq
      rwa [Real.sqrt_mul hδ_sq_nn] at hprod
    exact h1.trans (mul_le_mul_of_nonneg_right h_dk hD_nn)
  have hdecomp_d :
      ∑ j : Fin K, u j * d j =
        s * ((∑ j : Fin K, b j * d j) / B) + ∑ j : Fin K, δ j * d j := by
    have ht : ∀ j : Fin K, u j * d j = s * ((b j * d j) / B) + δ j * d j := by
      intro j; simp only [δ]; field_simp [hB_ne]; ring
    simp_rw [ht, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div]
  have hs_eq : s = 1 := by
    rcases hs with rfl | rfl
    · rfl
    · exfalso
      have hle : ∑ j : Fin K, δ j * d j ≤ ε_DK * D := (abs_le.mp hcs_d).2
      have hmulB : 0 ≤ B * (∑ j : Fin K, u j * d j) := mul_nonneg (le_of_lt hB) h_orient
      have hexpB :
          B * (∑ j : Fin K, u j * d j) =
            -(∑ j : Fin K, b j * d j) + B * (∑ j : Fin K, δ j * d j) := by
        rw [hdecomp_d]
        field_simp [hB_ne]
      have hbdB : B * (∑ j : Fin K, δ j * d j) ≤ ε_DK * B * D := by
        have hm := mul_le_mul_of_nonneg_left hle (le_of_lt hB)
        linarith
      linarith
  refine ⟨hs_eq, ?_⟩
  -- Now prove signal alignment with s = 1
  have hcs_b_sq := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K)) δ b
  have hcs_b : |∑ j : Fin K, δ j * b j| ≤ ε_DK * B := by
    have h1 : |∑ j : Fin K, δ j * b j| ≤ Real.sqrt (∑ j : Fin K, δ j ^ 2) * B := by
      have habs_sq : |∑ j : Fin K, δ j * b j| ^ 2 ≤
          (∑ j : Fin K, δ j ^ 2) * (∑ j : Fin K, b j ^ 2) := by
        rwa [sq_abs]
      have hprod := Real.le_sqrt_of_sq_le habs_sq
      rwa [Real.sqrt_mul hδ_sq_nn] at hprod
    exact h1.trans (mul_le_mul_of_nonneg_right h_dk (le_of_lt hB))
  have hge_b : -(ε_DK * B) ≤ ∑ j : Fin K, δ j * b j := (abs_le.mp hcs_b).1
  have hdecomp_b : ∑ j : Fin K, b j * u j = B + ∑ j : Fin K, δ j * b j := by
    have ht : ∀ j : Fin K, b j * u j = (b j ^ 2) / B + δ j * b j := by
      intro j; simp only [δ, hs_eq, one_mul]; field_simp [hB_ne]; ring
    simp_rw [ht, Finset.sum_add_distrib, ← Finset.sum_div, ← hB_sq]
    have hBB : B ^ 2 / B = B := by field_simp [hB_ne]
    rw [hBB]
  linarith

/-- Converts a Davis–Kahan subspace `sin² θ = 1 - ⟨u, b̂⟩² ≤ sin_bd²` bound between
    unit vectors into chordal proximity `‖u - s b̂‖² ≤ 2 sin_bd²` with `s ∈ {1, -1}`. -/
theorem davis_kahan_chordal_from_sin_bound {K : ℕ}
    (u b_hat : Fin K → ℝ) (sin_bd : ℝ)
    (hu : ∑ j : Fin K, u j ^ 2 = 1)
    (hb : ∑ j : Fin K, b_hat j ^ 2 = 1)
    (hsin : 1 - (∑ j : Fin K, u j * b_hat j) ^ 2 ≤ sin_bd ^ 2) :
    let s : ℝ := if 0 ≤ ∑ j : Fin K, u j * b_hat j then 1 else -1
    (s = 1 ∨ s = -1) ∧
      ∑ j : Fin K, (u j - s * b_hat j) ^ 2 ≤ 2 * sin_bd ^ 2 := by
  dsimp only
  set c := ∑ j : Fin K, u j * b_hat j
  set s : ℝ := if 0 ≤ c then 1 else -1
  have hs_cases : s = 1 ∨ s = -1 := by
    by_cases hc : 0 ≤ c <;> simp [s, hc]
  have hsc : s * c = |c| := by
    by_cases hc : 0 ≤ c
    · simp [s, hc, abs_of_nonneg hc]
    · push Not at hc
      simp [s, not_le.mpr hc, abs_of_neg hc]
  have hs_sq : s ^ 2 = 1 := by
    rcases hs_cases with h1 | h2
    · rw [h1]; norm_num
    · rw [h2]; norm_num
  have hc_le1 : |c| ≤ 1 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin K)) u b_hat
    rw [hu, hb, mul_one, ← sq_abs] at hcs
    have h1 := Real.le_sqrt_of_sq_le hcs
    simpa using h1
  have habs_nn : 0 ≤ |c| := abs_nonneg c
  have h1mc : 1 - |c| ≤ 1 - c ^ 2 := by
    have hsq_abs : c ^ 2 = |c| ^ 2 := (sq_abs c).symm
    rw [hsq_abs]
    nlinarith
  have hexp : ∑ j : Fin K, (u j - s * b_hat j) ^ 2 = 2 * (1 - |c|) := by
    have ht : ∀ j : Fin K, (u j - s * b_hat j) ^ 2 =
        u j ^ 2 - 2 * s * (u j * b_hat j) + s ^ 2 * b_hat j ^ 2 := by
      intro j; ring
    simp_rw [ht, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    change (∑ j, u j ^ 2) - 2 * s * c + s ^ 2 * (∑ j, b_hat j ^ 2) = 2 * (1 - |c|)
    rw [hu, hb, hs_sq, mul_one]
    have h2sc : 2 * s * c = 2 * |c| := by linarith [hsc]
    linarith
  exact ⟨hs_cases, by linarith⟩

/-- Machine-checked rational boundary analysis of the 4-judge C2 panel
    `a = (1/5, 1/5, -3/20, -3/20)` with `R_{34} = 17/20` (`p = 6`, neglecting
    `O(10^{-9})` off-block `a_i^6 a_j^6` mass terms so `m_{1,2} = 1, m_{3,4} = 1 + (17/20)^6`):
    Theorem T4's weighted-loading sum is strictly positive, yet the balanced rank-1
    signal norm squared (`0.1127`) is strictly smaller than the adversarial block's balanced
    residual eigenvalue (`1.3107`), explaining why the eigengap premise of
    `spectral_sign_orientation_certified` is essential. -/
theorem c2_counterexample_t4_holds_yet_signal_subdominant :
    let m34 : ℝ := 1 + (17 / 20 : ℝ) ^ 6
    0 < 2 * (1 / 5 : ℝ) + 2 * (-3 / 20 : ℝ) / m34 ∧
      2 * (1 / 5 : ℝ) ^ 2 + 2 * (-3 / 20 : ℝ) ^ 2 / m34 <
        (1 + 17 / 20 - 2 * (3 / 20 : ℝ) ^ 2) / m34 := by
  dsimp only
  norm_num

/-- Anchor-oriented sign calibration (`sign(ĉ_anchor)` on a small anchor set or single
    trusted positive-competence reference) guarantees `0 < a^T v_oriented` whenever
    anchor estimation error satisfies `|ĉ_anchor - c| < |c|`, regardless of arbitrary
    adversarial residual blocks. -/
theorem anchor_sign_orientation_immune_to_residual_blocks
    (c c_hat : ℝ) (herr : |c_hat - c| < |c|) :
    let s_anchor : ℝ := if 0 ≤ c_hat then 1 else -1
    0 < s_anchor * c := by
  dsimp only
  have hc_ne : c ≠ 0 := by
    intro h0; rw [h0, sub_zero, abs_zero] at herr
    linarith [abs_nonneg c_hat]
  have hbounds := abs_lt.mp herr
  rcases lt_trichotomy c 0 with hneg | rfl | hpos
  · rw [abs_of_neg hneg] at hbounds
    have hch_neg : ¬ (0 ≤ c_hat) := by linarith
    simp [hch_neg]
    linarith
  · exact (hc_ne rfl).elim
  · rw [abs_of_pos hpos] at hbounds
    have hch_nn : 0 ≤ c_hat := by linarith
    simp [hch_nn, hpos]

end SpectralSignCharacterization

end TvdmiJudge
