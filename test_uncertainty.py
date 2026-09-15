"""
test_uncertainty.py — Unit tests for monte_carlo.py, heatmap_analysis.py,
and bootstrap_validation.py (manuscript Section 2.6 / 3.6-3.8).
Run:  python test_uncertainty.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from monte_carlo import run_monte_carlo, summarize
from heatmap_analysis import compute_grid, breakeven_sc_at_zero_credit
from bootstrap_validation import load, iid_bootstrap, cluster_bootstrap, leave_one_country_out

TOL = 0.15  # Monte Carlo draws are stochastic; allow a wide relative tolerance


def approx(val, target, tol=TOL):
    return abs(val - target) / abs(target) < tol


def test_monte_carlo_median_near_deterministic_baseline():
    """MC median NPV/IRR should be close to the deterministic baseline (8.31M, 9.42%)."""
    npvs, irrs = run_monte_carlo(n=1500, seed=1)
    med_npv = np.median(npvs)
    med_irr = np.nanmedian(irrs)
    assert approx(med_npv, 8.31, tol=0.25), f"median NPV={med_npv:.2f}"
    assert approx(med_irr, 9.42, tol=0.15), f"median IRR={med_irr:.2f}"
    print(f"  PASS  MC median NPV={med_npv:.2f}M (~8.31), median IRR={med_irr:.2f}% (~9.42)")


def test_monte_carlo_probability_of_viability_high():
    """P(NPV>0) should be well above 50% given baseline is comfortably positive."""
    npvs, irrs = run_monte_carlo(n=1500, seed=2)
    out = summarize(npvs, irrs)
    assert out["p_npv_positive"] > 80, f"P(NPV>0)={out['p_npv_positive']}"
    assert out["p_irr_above_discount"] > 80, f"P(IRR>r)={out['p_irr_above_discount']}"
    print(f"  PASS  P(NPV>0)={out['p_npv_positive']}%, P(IRR>discount)={out['p_irr_above_discount']}%")


def test_heatmap_grid_shape_and_monotonicity():
    sc_grid, ec_grid, npv_grid = compute_grid()
    assert npv_grid.shape == (len(sc_grid), len(ec_grid))
    # NPV should increase monotonically with export credit at fixed SC (rows)
    for i in range(npv_grid.shape[0]):
        assert np.all(np.diff(npv_grid[i, :]) >= -1e-6), "NPV not monotone in export credit"
    # NPV should increase monotonically with SC at fixed export credit (columns)
    for j in range(npv_grid.shape[1]):
        assert np.all(np.diff(npv_grid[:, j]) >= -1e-6), "NPV not monotone in SC"
    print("  PASS  NPV grid is monotone increasing in both SC and export credit")


def test_heatmap_breakeven_matches_manuscript():
    """Break-even SC at zero export credit should be ~55% (Section 3.7)."""
    sc_grid, ec_grid, npv_grid = compute_grid()
    be = breakeven_sc_at_zero_credit(sc_grid, npv_grid)
    assert be is not None
    assert approx(be * 100, 55, tol=0.05), f"breakeven SC={be*100:.1f}%"
    print(f"  PASS  Break-even SC at x=0: {be*100:.1f}% (manuscript: ~55%)")


def test_bootstrap_rpaf_coefficient_positive():
    df = load()
    coefs = iid_bootstrap(df, n_boot=300, seed=10)
    assert len(coefs) > 250
    assert (coefs > 0).mean() > 0.95, "iid bootstrap: RPAF coef not robustly positive"
    print(f"  PASS  i.i.d. bootstrap: {(coefs>0).mean()*100:.1f}% of {len(coefs)} resamples positive")


def test_cluster_bootstrap_rpaf_coefficient_positive():
    df = load()
    coefs = cluster_bootstrap(df, n_boot=300, seed=11)
    assert len(coefs) > 250
    assert (coefs > 0).mean() > 0.95, "cluster bootstrap: RPAF coef not robustly positive"
    print(f"  PASS  Cluster bootstrap: {(coefs>0).mean()*100:.1f}% of {len(coefs)} resamples positive")


def test_leave_one_country_out_all_positive_significant():
    df = load()
    loco = leave_one_country_out(df)
    assert len(loco) == 7  # full sample + 6 exclusions
    for row in loco:
        assert row["rpaf_coef"] > 0, f"LOCO {row['excluded']}: coef not positive"
        assert row["rpaf_p"] < 0.01, f"LOCO {row['excluded']}: not significant"
    print(f"  PASS  All {len(loco)} LOCO folds (full sample + 6 exclusions) positive & significant")


if __name__ == "__main__":
    tests = [
        test_monte_carlo_median_near_deterministic_baseline,
        test_monte_carlo_probability_of_viability_high,
        test_heatmap_grid_shape_and_monotonicity,
        test_heatmap_breakeven_matches_manuscript,
        test_bootstrap_rpaf_coefficient_positive,
        test_cluster_bootstrap_rpaf_coefficient_positive,
        test_leave_one_country_out_all_positive_significant,
    ]
    print("=" * 60)
    print("UNCERTAINTY & ROBUSTNESS ANALYSIS — UNIT TESTS")
    print("=" * 60)
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{'='*60}\n  {passed} passed | {failed} failed | {len(tests)} total\n{'='*60}")
    sys.exit(failed)
