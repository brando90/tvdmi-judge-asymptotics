"""Experiment 18: frozen closed-form predictions (written BEFORE any simulation is run).
Run: python predict.py  -> results/predictions.json (deterministic, no randomness)."""
import json, math
K_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
ELL, F = 0.06, 3          # confounder loading scale, number of confounder factors
SIG_E = [0.03, 0.1, 0.3]  # per-judge idiosyncratic noise (judge "information")
OMEGA = [0.0, 0.1, 0.25, 0.5, 1.0]  # shared-bias fraction (0 = diverse, 1 = clones)
TAU_SD = 0.15
def e1(omega, se, K):
    lf = ELL**2 * F
    var = lf * (omega + (1 - omega) / K) + se**2 / K   # exact K-law (Theorem 1)
    return var
out = {"E1": {}, "E2": {}, "E3": {}}
for se in SIG_E:
    for om in OMEGA:
        key = f"sig_e={se}|omega={om}"
        tot = ELL**2 * F + se**2
        out["E1"][key] = {
            "floor_var": ELL**2 * F * om,
            "pair_err_corr": ELL**2 * F * om / tot,
            "rmse": {K: math.sqrt(e1(om, se, K)) for K in K_LIST},
            "K_eff": {K: tot / e1(om, se, K) for K in K_LIST},
        }
# E2: knowledge coverage. M components, core fraction (known by all), dark (known by none), rest known w.p. p
def floor_mean(core, dark, p):
    mid = 1 - core - dark
    s1 = core + mid * p; s2 = core + mid * p * p
    return 1 - s1**2 / s2          # relative to Var(tau), K -> infinity, mean aggregator, affine calibration
for name, (core, dark, p) in {"unbalanced": (0.25, 0.25, 0.3), "balanced": (0.0, 0.25, 0.6), "no_dark_balanced": (0.0, 0.0, 0.3), "clones_know_little": (0.1, 0.9, 0.0), "diverse_know_little": (0.0, 0.5, 0.1)}.items():
    mid = 1 - core - dark
    out["E2"][name] = {"core": core, "dark": dark, "p": p, "floor_mean_rel": floor_mean(core, dark, p), "bayes_floor_rel": dark,
        "coverage_nondark_K": {K: (core + mid * (1 - (1 - p)**K)) / (core + mid) if core + mid > 0 else 0 for K in [1, 2, 4, 8, 16, 32, 64]}}
out["E3"] = {"rho_s": 0.8, "worldA_floor_rel": 0.0, "worldB_floor_uncal_rel": 2 * (1 - 0.8), "worldB_floor_cal_rel": 1 - 0.8**2}
json.dump(out, open("results/predictions.json", "w"), indent=1)
print("wrote results/predictions.json")
