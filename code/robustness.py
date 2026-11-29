"""
robustness.py - (1) distributional robustness of the chance-constrained credit,
(2) input-scenario table (carbon price, solar resource), (3) empirical SC prior.

(1) The reliability credit x_alpha (SC uncertain) is recomputed under alternative
    SC priors with the same central value 0.70 and under correlated inputs:
      triangular(0.5, 0.7, 0.9)      - main case
      uniform(0.5, 0.9)
      beta(mean 0.70, sd 0.0816)     - same mean and sd as the triangular prior
      empirical                       - SC from the CU-BEMS x PVGIS self-consumption curve,
                                        PV/load ratio ~ lognormal(median 0.62, sigma 0.35)
      correlated                      - triangular SC; Gaussian copula with
                                        corr(tariff, escalation) = +0.5,
                                        corr(performance ratio, degradation) = -0.3
    x_alpha^robust = max over these priors (Delage-Ye style ambiguity set, finite).
(2) Deterministic and probabilistic results (shared 200,000-draw sample) for carbon price
    0 / 39.95 / 52.28 (main) / 250 THB/t, solar resource PVGIS (main) / NASA POWER / earlier
    design value, and the bill-derived avoided tariffs (energy only; with demand saving).
Output: results/robustness.json
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import params as P
import pv_model as M
import case_uncertainty as CU

KEYS = CU.KEYS
N = 200_000


def sc_draws(kind, n, rng, rho_median=0.62):
    if kind == "triangular":
        return stats.triang.rvs(0.5, loc=0.5, scale=0.4, size=n, random_state=rng)
    if kind == "uniform":
        return rng.uniform(0.5, 0.9, n)
    if kind == "beta":
        m, s = 0.70, 0.0816
        k = m * (1 - m) / s ** 2 - 1
        return rng.beta(m * k, (1 - m) * k, n)
    if kind == "empirical":
        cur = pd.read_csv(P.RESULTS / "open" / "sc_vs_pv_to_load_ratio.csv")
        rho = np.exp(np.log(rho_median) + 0.35 * rng.standard_normal(n))
        return np.interp(rho, cur.pv_to_load_ratio, cur.SC)
    raise ValueError(kind)


def correlated_sample(n, rng):
    k = len(KEYS)
    Cm = np.eye(k)
    i, j = KEYS.index("tariff_mult"), KEYS.index("escal"); Cm[i, j] = Cm[j, i] = 0.5
    i, j = KEYS.index("pr"), KEYS.index("degr"); Cm[i, j] = Cm[j, i] = -0.3
    Z = rng.standard_normal((n, k)) @ np.linalg.cholesky(Cm).T
    U = stats.norm.cdf(Z)
    return np.column_stack([CU.ppf(key, U[:, c]) for c, key in enumerate(KEYS)])


def reliability(X):
    dr, kw = CU.to_kwargs(X)
    A, C = M.npv_decomposition(disc_rate=dr, **kw)
    xr = np.where(A >= 0, 0.0, -A / np.where(C > 0, C, np.nan))
    return {"p_viable_x0": float((A >= 0).mean()), "x_0.10": float(np.nanquantile(xr, 0.90)),
            "x_0.05": float(np.nanquantile(xr, 0.95)), "x_0.01": float(np.nanquantile(xr, 0.99)),
            "sc_mean": float(X[:, KEYS.index("sc")].mean()), "sc_p5": float(np.percentile(X[:, KEYS.index("sc")], 5)),
            "sc_p95": float(np.percentile(X[:, KEYS.index("sc")], 95))}


def distributional():
    """All priors share the main Monte Carlo sample of the other eight inputs
    (results/mc_draws.npz), so the triangular row equals the main-case result exactly."""
    rng = np.random.default_rng(P.SEED + 21)
    base = np.load(P.RESULTS / "mc_draws.npz")["X"]
    n = len(base)
    res = {"triangular": reliability(base)}
    for kind in ("uniform", "beta", "empirical"):
        X = base.copy(); X[:, KEYS.index("sc")] = sc_draws(kind, n, rng)
        res[kind] = reliability(X)
    res["correlated"] = reliability(correlated_sample(n, rng))
    robust = {a: max(v[a] for v in res.values()) for a in ("x_0.10", "x_0.05", "x_0.01")}
    # sensitivity of the empirically informed prior to the median PV-to-load ratio
    rho_sens = {}
    for med in (0.4, 0.6, 0.8, 1.0):
        X = base.copy(); X[:, KEYS.index("sc")] = sc_draws("empirical", n, rng, rho_median=med)
        rho_sens[str(med)] = reliability(X)
    return res, robust, rho_sens


def scenarios():
    keep = (P.CARBON_PRICE, P.IRRADIATION, P.RETAIL_TARIFF)
    H_nasa = json.load(open(P.RESULTS / "open" / "open_data_summary.json"))["nasa_power_ghi"]["mean_kWh_m2_d"]
    tb = json.load(open(P.RESULTS / "case" / "tariff_bills.json", encoding="utf-8"))
    pT, pD = P.RETAIL_TARIFF, P.CARBON_PRICE
    cases = [("Main: PVGIS yield, no carbon revenue", pD, P.IRRADIATION, pT),
             ("Carbon: TGO trade average (52.28 THB/t)", P.TGO_CARBON_PRICE, P.IRRADIATION, pT),
             ("Carbon: all-REF average (39.95 THB/t)", P.TGO_REF_ALL_PRICE, P.IRRADIATION, pT),
             ("Carbon: latest trade (250 THB/t)", P.TGO_LATEST_PRICE, P.IRRADIATION, pT),
             ("Solar resource: NASA POWER mean", pD, H_nasa, pT),
             ("Bill tariff, energy only", pD, P.IRRADIATION, tb["avoided_rate_incl_VAT"]),
             ("Bill tariff incl. demand saving", pD, P.IRRADIATION, tb["avoided_rate_with_demand_incl_VAT"]),
             ("Earlier inputs (5.1 kWh/m2/d, 200 THB/t)", P.LEGACY_CARBON_PRICE, P.LEGACY_IRRADIATION, pT)]
    out = []
    for name, cp, H, tar in cases:
        P.CARBON_PRICE, P.IRRADIATION, P.RETAIL_TARIFF = cp, H, tar
        m = M.metrics()
        sc = np.linspace(0.3, 0.99, 139); A, C = M.npv_decomposition(sc=sc)
        A50, C50 = (float(v) for v in M.npv_decomposition(sc=0.5))
        r = reliability(np.load(P.RESULTS / "mc_draws.npz")["X"])   # shared main sample (200,000 draws)
        out.append({"case": name, "carbon": cp, "H": H, "tariff": tar, "npv": m["npv_MTHB"], "irr": m["irr_pct"],
                    "sc_be": float(np.interp(0, A, sc)), "xstar50": max(0.0, -A50 / C50),
                    "p_viable": r["p_viable_x0"], "x_0.05": r["x_0.05"]})
    P.CARBON_PRICE, P.IRRADIATION, P.RETAIL_TARIFF = keep
    return out


def main():
    res, robust, rho_sens = distributional()
    sc = scenarios()
    out = {"distributional": res, "robust": robust, "empirical_rho_median_sensitivity": rho_sens,
           "scenarios": sc, "n": N}
    json.dump(out, open(P.RESULTS / "robustness.json", "w"), indent=2)
    for k, v in res.items():
        print(f"{k:<11} P(viable,x=0)={v['p_viable_x0']:.3f}  x0.10={v['x_0.10']:.2f}  x0.05={v['x_0.05']:.2f}"
              f"  x0.01={v['x_0.01']:.2f}  SC mean={v['sc_mean']:.3f} [{v['sc_p5']:.2f},{v['sc_p95']:.2f}]")
    print("robust:", robust)
    for k, v in rho_sens.items():
        print(f"rho median {k}: P(viable)={v['p_viable_x0']:.3f} x0.05={v['x_0.05']:.2f} SC mean={v['sc_mean']:.3f}")
    for s in sc:
        print(f"{s['case']:<42} NPV={s['npv']:.2f} IRR={s['irr']:.2f} SCbe={s['sc_be']:.3f} x*50={s['xstar50']:.2f}"
              f" P={s['p_viable']:.3f} x95={s['x_0.05']:.2f}")


if __name__ == "__main__":
    main()
