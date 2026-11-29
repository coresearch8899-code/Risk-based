"""
capacity_tou.py - capacity frontier under three revenue definitions, with a capacity-specific
Monte Carlo and the closed-form expansion threshold.

Scenarios (all with load = 2025 AMR net import, the conservative convention of crru_sc.py):
  A  documented flat tariff (4.75 THB/kWh) on self-consumed energy
  B  interval TOU energy charges + monthly Ft + VAT on self-consumed energy (from the 2025 bills)
  C  B + model-estimated demand-charge saving: sum_m d_m [max_A(L) - max_A(L - SC_kWh)] * (1 + VAT)
For each capacity P and PVGIS weather year 2018-2023 the year-1 value of self-consumed energy is
converted to an equivalent rate p_eff(P) = value / self-consumed kWh, so that the DCF model of
pv_model.py applies unchanged (SC at the lowest weather year, p_eff averaged over weather years).

Capacity-specific Monte Carlo: for every P, eight inputs are sampled as in Table 1 (capital cost scaled
with P); SC and the per-kWh avoided rate respond to the sampled yield through the effective capacity
P_eff = P m_Y (PR/PR0), interpolated on the frontier (SC at the least favourable weather year).
P(NPV(P, x=0) >= 0) and the 95 % credit are computed directly; P_max,95 is the largest capacity on the
grid with P(viable) >= 0.95. The earlier fixed-SC specification is reported for comparison.

Expansion threshold: with sigma(P) = d(P SC)/dP the marginal self-consumed share,
  dNPV/dP = B'(P) + K1 [x + (p - x) sigma(P)],  x_crit = -B'/K1,
so an interior NPV-maximising size exists only for x < x_crit, where sigma(P*) = (x_crit - x)/(p - x).

Output: results/case/capacity_tou.json, results/case/capacity_tou_frontier.csv
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code")); sys.path.insert(0, str(ROOT / "code" / "case_data"))
import params as P
import pv_model as M
import case_uncertainty as CU
from crru_sc import load_series, pv_on_2025
from tariff_bills import bills, VAT

OUT = ROOT / "results" / "case"
CAPS = np.round(np.concatenate([np.arange(250, 2000, 125), np.arange(2000, 8001, 250)]), 0)
CREDITS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
N_MC = 50_000


def interval_values(load, b, pvh, kwp):
    """year-1 self-consumed kWh, SC, TOU energy value and demand saving for capacity kwp."""
    L = load.kWh.fillna(0).values
    G = np.repeat(pvh.values * kwp / 4.0, 4)
    s = np.minimum(G, L)
    bm = b.set_index("month"); m = load.index.strftime("%Y-%m")
    onpk = load.period.values == "A"
    rate = np.where(onpk, bm.rate_P.reindex(m).values, bm.rate_OP.reindex(m).values) + bm.Ft_THB_per_kWh.reindex(m).values
    ev = float((s * rate).sum()) * (1 + VAT)
    df = pd.DataFrame({"m": m, "on": onpk, "L": L * 4, "N": (L - s) * 4})
    pk = df[df.on].groupby("m")[["L", "N"]].max()
    dv = float(((pk.L - pk.N) * bm.rate_D).sum()) * (1 + VAT)
    return {"sc_kWh": float(s.sum()), "SC": float(s.sum() / G.sum()), "energy_THB": ev, "demand_THB": dv,
            "demand_kW_mean": float((pk.L - pk.N).mean())}


def with_capacity(kwp, tariff, fn):
    keep = (P.CAPACITY_KWP, P.RETAIL_TARIFF)
    P.CAPACITY_KWP, P.RETAIL_TARIFF = kwp, tariff
    try:
        return fn(kwp / keep[0])
    finally:
        P.CAPACITY_KWP, P.RETAIL_TARIFF = keep


def det(kwp, tariff, sc):
    def f(cm):
        A, C = M.npv_decomposition(sc=sc, capex_mult=cm)
        return float(A) / 1e6, float(C) / 1e6
    return with_capacity(kwp, tariff, f)


def mc(kwp, tariff, sc_curve, p_curve, caps, X):
    """Capacity-specific Monte Carlo with yield-SC feedback: in each draw the effective capacity
    P_eff = P m_Y (PR/PR0) sets SC = SC(P_eff) and the per-kWh avoided rate p(P_eff) by interpolation
    on the capacity frontier (the PV profile shape is unchanged, only its scale)."""
    def f(cm):
        X2 = X.copy()
        peff = kwp * X2[:, CU.KEYS.index("irr_mult")] * X2[:, CU.KEYS.index("pr")] / P.PERFORMANCE_RATIO
        X2[:, CU.KEYS.index("sc")] = np.interp(peff, caps, sc_curve)
        X2[:, CU.KEYS.index("tariff_mult")] *= np.interp(peff, caps, p_curve) / tariff
        dr, kw = CU.to_kwargs(X2); kw = dict(kw); kw["capex_mult"] = kw["capex_mult"] * cm
        A, C = M.npv_decomposition(disc_rate=dr, **kw)
        xr = np.where(A >= 0, 0.0, -A / C)
        return float((A >= 0).mean()), float(np.quantile(xr, 0.95))
    return with_capacity(kwp, tariff, f)


def mc_fixed_sc(kwp, tariff, sc, X):
    """Previous specification (SC fixed at the least favourable weather year), kept for comparison."""
    def f(cm):
        X2 = X.copy(); X2[:, CU.KEYS.index("sc")] = sc
        dr, kw = CU.to_kwargs(X2); kw = dict(kw); kw["capex_mult"] = kw["capex_mult"] * cm
        A, _ = M.npv_decomposition(disc_rate=dr, **kw)
        return float((A >= 0).mean())
    return with_capacity(kwp, tariff, f)


def expansion_threshold():
    """x_crit = -B'/K1 from the DCF model (B linear in P with intercept = fixed O&M)."""
    def BK(kwp):
        def f(cm):
            B, K = M.npv_decomposition(sc=0.0, capex_mult=cm)
            return float(B), float(K)
        return with_capacity(kwp, P.RETAIL_TARIFF, f)
    (B1, K1a), (B2, K2a) = BK(1000.0), BK(2000.0)
    dB = (B2 - B1) / 1000.0; K1 = K2a / 2000.0
    c = P.CAPEX / P.CAPACITY_KWP
    return {"x_crit": -dB / K1, "c_THB_per_kWp": c, "K1_kWh_per_kWp_PV": K1, "c_over_K1": c / K1,
            "omega_minus_kappa": -dB / K1 - c / K1}


def main():
    b = bills(); load = load_series()
    pv = pd.read_csv(ROOT / "results" / "open" / "pvgis_hourly_kWh_per_kWp_local.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    years = list(range(2018, 2024)); pvy = {y: pv_on_2025(pv, y) for y in years}
    X = CU.sample(N_MC, np.random.default_rng(P.SEED + 53))
    rows = []
    for kwp in CAPS:
        iv = [interval_values(load, b, pvy[y], kwp) for y in years]
        sc_min = min(v["SC"] for v in iv)
        p_B = float(np.mean([v["energy_THB"] / v["sc_kWh"] for v in iv]))
        p_C = float(np.mean([(v["energy_THB"] + v["demand_THB"]) / v["sc_kWh"] for v in iv]))
        r = {"kWp": float(kwp), "SC_min": sc_min, "p_A": P.RETAIL_TARIFF, "p_B": p_B, "p_C": p_C,
             "demand_kW_mean": float(np.mean([v["demand_kW_mean"] for v in iv]))}
        for sname in ("A", "B", "C"):
            A, C = det(kwp, r[f"p_{sname}"], sc_min)
            r.update({f"A_{sname}": A, f"C_{sname}": C})
        rows.append(r)
    fr = pd.DataFrame(rows)
    caps = fr.kWp.values
    for i, kwp in enumerate(caps):
        for sname in ("A", "B", "C"):
            pv_, x95 = mc(kwp, fr[f"p_{sname}"].iloc[i], fr.SC_min.values, fr[f"p_{sname}"].values, caps, X)
            fr.loc[i, f"pviable_{sname}"] = pv_; fr.loc[i, f"x95_{sname}"] = x95
            fr.loc[i, f"pviable_fixedSC_{sname}"] = mc_fixed_sc(kwp, fr[f"p_{sname}"].iloc[i], fr.SC_min.iloc[i], X)
        print(int(kwp), round(fr.SC_min.iloc[i], 3), [round(fr.loc[i, f"pviable_{s}"], 3) for s in "ABC"],
              [round(fr.loc[i, f"pviable_fixedSC_{s}"], 3) for s in "ABC"])
    # marginal self-consumed share sigma(P) = d(P SC)/dP on the grid
    fr["sigma"] = np.gradient(fr.kWp * fr.SC_min, fr.kWp)
    fr.to_csv(OUT / "capacity_tou_frontier.csv", index=False)
    xc = expansion_threshold()
    summ = {}
    for s in "ABC":
        opt = []
        for x in CREDITS:
            tot = fr[f"A_{s}"] + x * fr[f"C_{s}"]; i = int(tot.idxmax())
            opt.append({"x": x, "kWp_opt": float(fr.kWp[i]), "npv_opt_MTHB": float(tot[i]),
                        "SC_at_opt": float(fr.SC_min[i]), "interior": bool(i < len(fr) - 1)})
        ok95 = fr[fr[f"pviable_{s}"] >= 0.95].kWp; ok0 = fr[fr[f"A_{s}"] >= 0].kWp
        contiguous = bool(len(ok95) == 0 or (fr.kWp <= ok95.max()).sum() == len(ok95))
        okf = fr[fr[f"pviable_fixedSC_{s}"] >= 0.95].kWp
        summ[s] = {"optimal_by_credit": opt, "P_max95_kWp": float(ok95.max()) if len(ok95) else None,
                   "P_max95_fixedSC_kWp": float(okf.max()) if len(okf) else None,
                   "P_max95_contiguous": contiguous,
                   "P_max_breakeven_kWp": float(ok0.max()) if len(ok0) else None,
                   "pviable_at_501": float(fr.loc[fr.kWp == 500, f"pviable_{s}"].iloc[0]) if (fr.kWp == 500).any() else None}
    # check of the first-order condition sigma(P*) = (x_crit - x)/(p - x) for scenario A
    foc = []
    for o in summ["A"]["optimal_by_credit"]:
        x = o["x"]
        if x < xc["x_crit"] and o["interior"]:
            target = (xc["x_crit"] - x) / (P.RETAIL_TARIFF - x)
            foc.append({"x": x, "sigma_target": target,
                        "sigma_at_opt": float(fr.loc[fr.kWp == o["kWp_opt"], "sigma"].iloc[0]),
                        "kWp_opt": o["kWp_opt"],
                        "kWp_where_sigma_eq_target": float(np.interp(-target, -fr.sigma.values, fr.kWp.values))})
    out = {"scenarios": summ, "expansion_threshold": xc, "foc_check_A": foc, "n_mc": N_MC,
           "p_B_at_500": float(fr.loc[fr.kWp == 500, "p_B"].iloc[0]), "p_C_at_500": float(fr.loc[fr.kWp == 500, "p_C"].iloc[0]),
           "p_B_range": [float(fr.p_B.min()), float(fr.p_B.max())], "p_C_range": [float(fr.p_C.min()), float(fr.p_C.max())]}
    json.dump(out, open(OUT / "capacity_tou.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:5000])


if __name__ == "__main__":
    main()
