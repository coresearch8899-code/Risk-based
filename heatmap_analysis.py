"""
heatmap_analysis.py
====================
Two-dimensional sensitivity mapping of NPV across the joint self-consumption
ratio / export-credit rate parameter space (manuscript Section 2.6 / 3.7,
Fig. 7). Produces the "joint viability frontier" that a regulator can read
the minimum required export credit off directly, for any assumed
self-consumption ratio, rather than interpolating between a handful of
discrete scenarios.

Output: results/heatmap_results.json
Run:    python heatmap_analysis.py
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from financial_model import build_cashflows, npv

SC_RANGE = (0.40, 1.00, 13)   # (min, max, n_points)
EC_RANGE = (0.00, 3.00, 13)   # (min, max, n_points) THB/kWh


def compute_grid(sc_range=SC_RANGE, ec_range=EC_RANGE):
    sc_grid = np.linspace(*sc_range)
    ec_grid = np.linspace(*ec_range)
    npv_grid = np.zeros((len(sc_grid), len(ec_grid)))
    for i, sc in enumerate(sc_grid):
        for j, ec in enumerate(ec_grid):
            cfs, rows = build_cashflows(sc=sc, export_credit=ec)
            npv_grid[i, j] = npv(cfs) / 1e6
    return sc_grid, ec_grid, npv_grid


def breakeven_sc_at_zero_credit(sc_grid, npv_grid):
    """Self-consumption ratio at which NPV crosses zero when export_credit=0."""
    col0 = npv_grid[:, 0]
    for i in range(len(sc_grid) - 1):
        if col0[i] < 0 <= col0[i + 1]:
            x0 = sc_grid[i] + (0 - col0[i]) * (sc_grid[i + 1] - sc_grid[i]) / (col0[i + 1] - col0[i])
            return float(x0)
    return None


def main():
    sc_grid, ec_grid, npv_grid = compute_grid()

    print("=" * 60)
    print("TWO-DIMENSIONAL VIABILITY FRONTIER (Fig. 7)")
    print("=" * 60)
    print(f"Self-consumption range: {SC_RANGE[0]*100:.0f}% to {SC_RANGE[1]*100:.0f}% ({SC_RANGE[2]} points)")
    print(f"Export-credit range: {EC_RANGE[0]:.2f} to {EC_RANGE[1]:.2f} THB/kWh ({EC_RANGE[2]} points)")
    print(f"NPV range across grid: {npv_grid.min():.2f}M to {npv_grid.max():.2f}M THB")

    be = breakeven_sc_at_zero_credit(sc_grid, npv_grid)
    if be is not None:
        print(f"Break-even self-consumption ratio at zero export credit: {be*100:.1f}%")

    out = {
        "sc_grid": sc_grid.tolist(),
        "ec_grid": ec_grid.tolist(),
        "npv_grid": npv_grid.tolist(),
        "breakeven_sc_at_zero_credit_pct": round(be * 100, 2) if be is not None else None,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/heatmap_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[Saved] results/heatmap_results.json")
    return out


if __name__ == "__main__":
    main()
