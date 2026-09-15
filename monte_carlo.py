"""
monte_carlo.py
===============
Monte Carlo probabilistic risk analysis (manuscript Section 2.6 / 3.6, Table 8,
Fig. 6). Jointly varies the four parameters previously found most consequential
in the deterministic tornado analysis: self-consumption ratio, retail tariff,
discount rate, and capital cost. Reports NPV/IRR percentiles and the
probability of a positive NPV / above-discount-rate IRR, rather than single
point estimates.

Output: results/montecarlo_results.json, results/mc_npv.npy, results/mc_irr.npy
Run:    python monte_carlo.py
"""
import os, sys, json
import numpy as np
import numpy_financial as npf

sys.path.insert(0, os.path.dirname(__file__))
from financial_model import build_cashflows, npv

N_DEFAULT = 3000
SEED = 42


def run_monte_carlo(n=N_DEFAULT, seed=SEED):
    rng = np.random.default_rng(seed)

    # Self-consumption ratio: triangular(min=0.50, mode=0.70, max=0.90)
    sc_draws = rng.triangular(0.50, 0.70, 0.90, n)
    # Retail tariff: normal, CV = 5%
    tariff_mult_draws = rng.normal(1.0, 0.05, n)
    # Discount rate: normal around baseline, CV = 10%
    from parameters import DISCOUNT_RATE
    dr_draws = rng.normal(DISCOUNT_RATE, DISCOUNT_RATE * 0.10, n)
    # Capital cost multiplier: normal, CV = 10%
    capex_mult_draws = rng.normal(1.0, 0.10, n)

    npvs = np.zeros(n)
    irrs = np.zeros(n)
    for i in range(n):
        cfs, rows = build_cashflows(sc=sc_draws[i], tariff_mult=tariff_mult_draws[i],
                                     capex_mult=capex_mult_draws[i])
        npvs[i] = npv(cfs, dr=dr_draws[i]) / 1e6
        irrs[i] = npf.irr(cfs) * 100

    return npvs, irrs


def summarize(npvs, irrs):
    pct = [5, 10, 25, 50, 75, 90, 95]
    from parameters import DISCOUNT_RATE
    out = {
        "n_draws": int(len(npvs)),
        "npv_percentiles": {str(p): round(float(np.percentile(npvs, p)), 3) for p in pct},
        "npv_mean": round(float(np.mean(npvs)), 3),
        "npv_sd": round(float(np.std(npvs)), 3),
        "p_npv_positive": round(float((npvs > 0).mean() * 100), 2),
        "irr_percentiles": {str(p): round(float(np.nanpercentile(irrs, p)), 3) for p in pct},
        "irr_mean": round(float(np.nanmean(irrs)), 3),
        "irr_sd": round(float(np.nanstd(irrs)), 3),
        "p_irr_above_discount": round(float((irrs > DISCOUNT_RATE * 100).mean() * 100), 2),
    }
    return out


def main(n=N_DEFAULT):
    npvs, irrs = run_monte_carlo(n=n)
    out = summarize(npvs, irrs)

    print("=" * 60)
    print(f"MONTE CARLO PROBABILISTIC RISK ANALYSIS ({n} joint draws)")
    print("=" * 60)
    print("NPV (Million THB) percentiles:")
    for p, v in out["npv_percentiles"].items():
        print(f"  P{p}: {v}")
    print(f"  Mean: {out['npv_mean']}, SD: {out['npv_sd']}")
    print(f"  P(NPV > 0): {out['p_npv_positive']}%")
    print("\nIRR (%) percentiles:")
    for p, v in out["irr_percentiles"].items():
        print(f"  P{p}: {v}")
    print(f"  Mean: {out['irr_mean']}, SD: {out['irr_sd']}")
    print(f"  P(IRR > discount rate): {out['p_irr_above_discount']}%")

    os.makedirs("results", exist_ok=True)
    with open("results/montecarlo_results.json", "w") as f:
        json.dump(out, f, indent=2)
    np.save("results/mc_npv.npy", npvs)
    np.save("results/mc_irr.npy", irrs)
    print("\n[Saved] results/montecarlo_results.json, results/mc_npv.npy, results/mc_irr.npy")
    return out


if __name__ == "__main__":
    main()
