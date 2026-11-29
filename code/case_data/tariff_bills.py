"""
tariff_bills.py - avoided tariff of the case-study PV from the university's twelve 2025 PEA bills
(campus 22 kV account, rate 4224 = TOU, 22-33 kV) and the 15-minute AMR series.

Steps
1. Reconcile the bills with the AMR data (monthly energy by TOU period, billed on-peak demand).
2. Recover the tariff components (on-peak / off-peak energy rate, demand rate, Ft, VAT).
3. Value each 15-minute PV interval at the rate of its TOU period plus that month's Ft
   (PVGIS-ERA5 weather years 2018-2023 on the 2025 calendar). The PV operated throughout
   2025 (confirmed by the university), so gross load = AMR net import + self-consumed PV.
4. Demand-charge saving: billed on-peak demand with PV removed (AMR + PV) minus billed
   demand with PV (AMR) - reported as an upside only, because it depends on the
   coincidence of a single 15-minute peak with sunshine.
5. Economics of the actual system at measured SC with the bill-derived avoided tariff.

Inputs : data/case/pea_bills_2025.csv (transcribed from the scanned bills), data/case/crru_load_15min.csv
Outputs: results/case/tariff_bills.json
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

VAT = 0.07
OUT = ROOT / "results" / "case" / "tariff_bills.json"


def bills():
    b = pd.read_csv(ROOT / "data" / "case" / "pea_bills_2025.csv")
    # internal consistency of the transcription
    base = b.demand_THB + b.energy_P_THB + b.energy_OPH_THB + b.service_THB
    assert np.allclose(base, b.base_THB, atol=0.02), "base charge does not add up"
    assert np.allclose(b.kWh_P + b.kWh_OP + b.kWh_H, b.Ft_THB / b.Ft_THB_per_kWh, rtol=2e-4)
    assert np.allclose((b.base_THB + b.Ft_THB) * (1 + VAT), b.total_THB, atol=0.05)
    b["rate_P"] = b.energy_P_THB / b.kWh_P
    b["rate_OP"] = b.energy_OPH_THB / (b.kWh_OP + b.kWh_H)
    b["rate_D"] = b.demand_THB / b.kW_P
    b["kWh"] = b.kWh_P + b.kWh_OP + b.kWh_H
    return b


def reconcile(load, b):
    m = load.index.strftime("%Y-%m")
    g = load.assign(m=m).groupby(["m", "period"])["kWh"].sum().unstack()
    kw = (load.kWh * 4).where(load.period == "A").groupby(m).max()
    rec = pd.DataFrame({"bill_P": b.set_index("month").kWh_P, "amr_A": g["A"],
                        "bill_OP": b.set_index("month").kWh_OP, "amr_B": g["B"],
                        "bill_H": b.set_index("month").kWh_H, "amr_C": g["C"],
                        "bill_kW_P": b.set_index("month").kW_P, "amr_kW_A_max": kw})
    tot_err = (g.sum(1) / b.set_index("month").kWh - 1)
    return rec, {"annual_bill_kWh": float(b.kWh.sum()), "annual_amr_kWh": float(load.kWh.sum()),
                 "max_abs_monthly_energy_error_pct": float(tot_err.abs().max() * 100),
                 "max_abs_period_error_pct": float(max((rec.amr_A / rec.bill_P - 1).abs().max(),
                                                       (rec.amr_B / rec.bill_OP - 1).abs().max(),
                                                       (rec.amr_C / rec.bill_H - 1).abs().max()) * 100),
                 "max_abs_demand_error_kW": float((rec.amr_kW_A_max - rec.bill_kW_P).abs().max())}


def pv_value(load, b, pvh, kwp=P.CAPACITY_KWP):
    """THB value of PV energy (all self-consumed) at TOU rates; demand saving per month."""
    G = np.repeat(pvh.values * kwp / 4.0, 4)                       # kWh per 15 min
    bm = b.set_index("month")
    m = load.index.strftime("%Y-%m")
    onpk = (load.period.values == "A")
    rate = np.where(onpk, bm.rate_P.reindex(m).values, bm.rate_OP.reindex(m).values)
    ft = bm.Ft_THB_per_kWh.reindex(m).values
    energy_thb = float((G * (rate + ft)).sum())
    energy_only_rate = float((G * rate).sum() / G.sum())
    # demand: billed kW = max 15-min mean kW in period A
    amr_kw = load.kWh.values * 4; gross_kw = amr_kw + G * 4
    s = pd.DataFrame({"m": m, "on": onpk, "amr": amr_kw, "gross": gross_kw})
    pk = s[s.on].groupby("m")[["amr", "gross"]].max()
    dsave = float(((pk.gross - pk.amr) * bm.rate_D).sum())
    return {"PV_MWh": float(G.sum() / 1000), "share_onpeak": float(G[onpk].sum() / G.sum()),
            "energy_rate_excl_Ft": energy_only_rate,
            "avoided_energy_THB": energy_thb, "avoided_rate_excl_VAT": energy_thb / G.sum(),
            "avoided_rate_incl_VAT": energy_thb * (1 + VAT) / G.sum(),
            "demand_saving_THB_incl_VAT": dsave * (1 + VAT),
            "demand_saving_per_kWh_incl_VAT": dsave * (1 + VAT) / G.sum(),
            "demand_reduction_kW_by_month": {k: float(v) for k, v in (pk.gross - pk.amr).items()}}


def economics(p, sc):
    keep = P.RETAIL_TARIFF; P.RETAIL_TARIFF = p
    try:
        m = M.metrics(sc=sc)
        X = CU.sample(200_000, np.random.default_rng(P.SEED + 47)); X[:, CU.KEYS.index("sc")] = sc
        dr, kw = CU.to_kwargs(X); A, C = M.npv_decomposition(disc_rate=dr, **kw)
        scg = np.linspace(0.05, 0.999, 400); A0, _ = M.npv_decomposition(sc=scg)
        sc0 = float(np.interp(0.0, A0, scg))
    finally:
        P.RETAIL_TARIFF = keep
    return {"tariff": p, "metrics": m, "p_viable": float((A >= 0).mean()),
            "npv_p5_MTHB": float(np.percentile(A / 1e6, 5)), "sc_breakeven": sc0}


def main():
    b = bills(); load = load_series()
    rec, recs = reconcile(load, b)
    pv = pd.read_csv(ROOT / "results" / "open" / "pvgis_hourly_kWh_per_kWp_local.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    years = list(range(2018, 2024))
    vals = {y: pv_value(load, b, pv_on_2025(pv, y)) for y in years}
    pe = np.array([v["avoided_rate_incl_VAT"] for v in vals.values()])
    pd_ = np.array([v["demand_saving_per_kWh_incl_VAT"] for v in vals.values()])
    p_bill = float(pe.mean()); p_bill_d = float((pe + pd_).mean())
    sc_meas = json.load(open(ROOT / "results" / "case" / "crru_sc.json"))["SC_lower_bound"]
    annual_cost = float(b.total_THB.sum())
    # per-weather-year economics (Table S9): each PVGIS year treated as the year-1 profile
    by_year = {}
    for y, v in vals.items():
        e1 = economics(v["avoided_rate_incl_VAT"], sc_meas)["metrics"]
        e2 = economics(v["avoided_rate_incl_VAT"] + v["demand_saving_per_kWh_incl_VAT"], sc_meas)["metrics"]
        by_year[str(y)] = {"PV_MWh": v["PV_MWh"], "energy_saving_THB": v["avoided_energy_THB"] * (1 + VAT),
                           "demand_saving_THB": v["demand_saving_THB_incl_VAT"],
                           "demand_kW_mean": float(np.mean(list(v["demand_reduction_kW_by_month"].values()))),
                           "npv_energy": e1["npv_MTHB"], "irr_energy": e1["irr_pct"],
                           "npv_with_demand": e2["npv_MTHB"], "irr_with_demand": e2["irr_pct"]}
    out = {"tariff_code": "4224 (TOU, 22-33 kV)",
           "rates": {"on_peak_THB_kWh": float(b.rate_P.mean()), "off_peak_THB_kWh": float(b.rate_OP.mean()),
                     "demand_THB_kW": float(b.rate_D.mean()), "service_THB_month": 312.24,
                     "Ft_by_month": dict(zip(b.month, b.Ft_THB_per_kWh.astype(float))), "VAT": VAT},
           "rates_constant_within_year": bool(b.rate_P.std() < 1e-3 and b.rate_OP.std() < 1e-3 and b.rate_D.std() < 1e-2),
           "reconciliation": recs, "reconciliation_table": rec.round(1).reset_index().to_dict("records"),
           "annual_bill_THB_incl_VAT": annual_cost, "average_cost_THB_kWh_incl_VAT": annual_cost / float(b.kWh.sum()),
           "demand_share_of_base": float(b.demand_THB.sum() / b.base_THB.sum()),
           "peak_demand_kW": float(b.kW_P.max()), "on_peak_energy_share": float(b.kWh_P.sum() / b.kWh.sum()),
           "pv_value_by_weather_year": vals, "economics_by_weather_year": by_year,
           "avoided_rate_incl_VAT_range": [float(pe.min()), float(pe.max())],
           "avoided_rate_incl_VAT": p_bill,
           "demand_saving_per_kWh_range": [float(pd_.min()), float(pd_.max())],
           "avoided_rate_with_demand_incl_VAT": p_bill_d,
           "avoided_rate_with_demand_range": [float((pe + pd_).min()), float((pe + pd_).max())],
           "demand_reduction_kW_mean": float(np.mean([np.mean(list(v["demand_reduction_kW_by_month"].values()))
                                                      for v in vals.values()])),
           "documented_tariff": P.RETAIL_TARIFF,
           "economics_measured_SC_documented_tariff": economics(P.RETAIL_TARIFF, sc_meas),
           "economics_measured_SC_bill_tariff": economics(p_bill, sc_meas),
           "economics_measured_SC_bill_tariff_with_demand": economics(p_bill_d, sc_meas),
           "economics_design_SC_bill_tariff": economics(p_bill, P.SELF_CONSUMPTION)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(rec.round(0).to_string())
    print(json.dumps({k: v for k, v in out.items() if k not in ("pv_value_by_weather_year", "reconciliation_table")},
                     indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
