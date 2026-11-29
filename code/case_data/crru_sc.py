"""
crru_sc.py - self-consumption of the case-study system from the university's own
2025 PEA AMR 15-minute import data, combined with PVGIS-ERA5 hourly PV output for
weather years 2018-2023 mapped onto the 2025 calendar (month, day, hour).

Because the metered series is net import, it equals gross load if the PV was not
operating and gross load minus self-consumed PV if it was; in both cases treating it
as the load gives a LOWER BOUND on self-consumption.

Outputs: results/case/crru_sc.json, results/case/crru_capacity_frontier.csv
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import params as P
import pv_model as M
import case_uncertainty as CU

OUTR = ROOT / "results" / "case"; OUTR.mkdir(parents=True, exist_ok=True)


def load_series():
    s = pd.read_csv(ROOT / "data" / "case" / "crru_load_15min.csv", parse_dates=["interval_start"],
                    index_col="interval_start")
    return s


def pv_on_2025(pv, year):
    """hourly kWh/kWp of weather year `year`, re-indexed onto 2025 by (month, day, hour)."""
    y = pv[pv.index.year == year]
    y = y[~((y.index.month == 2) & (y.index.day == 29))]
    idx = pd.to_datetime({"year": 2025, "month": y.index.month, "day": y.index.day, "hour": y.index.hour})
    out = pd.Series(y.values, index=idx).groupby(level=0).sum()
    return out.reindex(pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h"), fill_value=0.0)


def sc_stats(load15, pvh, kwp):
    """SC at 15-min (PV hourly energy split evenly) and at hourly resolution."""
    L15 = load15["kWh"].fillna(0).values
    G15 = np.repeat(pvh.values * kwp / 4.0, 4)
    m15 = np.minimum(G15, L15)
    Lh = load15["kWh"].fillna(0).resample("h").sum().values
    Gh = pvh.values * kwp
    mh = np.minimum(Gh, Lh)
    onpk = (load15["period"].values == "A")
    return {"SC_15min": float(m15.sum() / G15.sum()), "SC_hourly": float(mh.sum() / Gh.sum()),
            "PV_MWh": float(G15.sum() / 1000), "rho": float(G15.sum() / L15.sum()),
            "export_MWh_15min": float((G15 - m15).sum() / 1000),
            "share_PV_in_period_A": float(G15[onpk].sum() / G15.sum()),
            "share_selfcons_in_period_A": float(m15[onpk].sum() / m15.sum())}


def economics_at_capacity(kwp, sc):
    """closed-form break-even SC and required credit for a system of size kwp (capex per kWp constant)."""
    keep = P.CAPACITY_KWP
    P.CAPACITY_KWP = kwp
    try:
        cm = kwp / keep
        scg = np.linspace(0.05, 0.999, 400)
        A, C = M.npv_decomposition(sc=scg, capex_mult=cm)
        sc0 = float(np.interp(0.0, A, scg))
        A1, C1 = (float(v) for v in M.npv_decomposition(sc=sc, capex_mult=cm))
        npv = float(M.npv(sc=sc, capex_mult=cm)) / 1e6
    finally:
        P.CAPACITY_KWP = keep
    return {"sc0": sc0, "xstar": max(0.0, -A1 / C1), "npv_MTHB": npv, "npv_per_kWp_THB": npv * 1e6 / kwp,
            "A_MTHB": A1 / 1e6, "C_MTHB": C1 / 1e6}


def main():
    load15 = load_series()
    pv = pd.read_csv(ROOT / "results" / "open" / "pvgis_hourly_kWh_per_kWp_local.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    years = list(range(2018, 2024))
    pvy = {y: pv_on_2025(pv, y) for y in years}
    base = {y: sc_stats(load15, pvy[y], P.CAPACITY_KWP) for y in years}
    sc_lb = min(v["SC_15min"] for v in base.values())
    # capacity frontier
    caps = np.round(np.concatenate([np.arange(250, 2000, 125), np.arange(2000, 8001, 250)]), 0)
    rows = []
    for kwp in caps:
        st = [sc_stats(load15, pvy[y], kwp) for y in years]
        sc_min, sc_mean = min(s["SC_15min"] for s in st), float(np.mean([s["SC_15min"] for s in st]))
        ec = economics_at_capacity(kwp, sc_min)
        rows.append({"kWp": float(kwp), "SC_min": sc_min, "SC_mean": sc_mean,
                     "SC_max": max(s["SC_15min"] for s in st), "rho": float(np.mean([s["rho"] for s in st])),
                     **ec})
    fr = pd.DataFrame(rows)
    # NPV-maximising capacity as a function of the export credit (credit-induced oversizing)
    credits = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    opt = []
    for x in credits:
        tot = fr.A_MTHB + x * fr.C_MTHB
        fr[f"npv_total_x{x}"] = tot
        i = int(tot.idxmax())
        opt.append({"x": x, "kWp_opt": float(fr.kWp[i]), "npv_opt_MTHB": float(tot[i]), "SC_at_opt": float(fr.SC_min[i])})
    fr.to_csv(OUTR / "crru_capacity_frontier.csv", index=False)
    # largest capacity with SC_min >= SC0 (viable without credit) and with SC_min >= SC needed for 95 % reliability
    cc = json.load(open(P.RESULTS / "case_uncertainty.json"))["chance_constrained"]
    scg, x05 = np.array(cc["sc"]), np.array(cc["x_alpha"]["0.05"], float)
    sc95 = float(scg[np.argmax(x05 <= 1e-9)])           # smallest SC needing no credit for 95 % reliability
    ok0 = fr[fr.SC_min >= fr.sc0]; ok95 = fr[fr.SC_min >= sc95]
    # zero-import intervals (outages?)
    z = load15[load15.kWh == 0].index
    # economics at the measured (lower-bound) SC for the actual system
    m_meas = M.metrics(sc=sc_lb)
    rng = np.random.default_rng(P.SEED + 31)
    X = CU.sample(200_000, rng); X[:, CU.KEYS.index("sc")] = sc_lb
    dr, kw = CU.to_kwargs(X); A, C = M.npv_decomposition(disc_rate=dr, **kw)
    out = {"weather_years": base, "SC_lower_bound": sc_lb,
           "SC_15min_range": [min(v["SC_15min"] for v in base.values()), max(v["SC_15min"] for v in base.values())],
           "SC_hourly_range": [min(v["SC_hourly"] for v in base.values()), max(v["SC_hourly"] for v in base.values())],
           "rho_range": [min(v["rho"] for v in base.values()), max(v["rho"] for v in base.values())],
           "share_PV_in_period_A_range": [min(v["share_PV_in_period_A"] for v in base.values()),
                                          max(v["share_PV_in_period_A"] for v in base.values())],
           "zero_import_intervals": [str(t) for t in z],
           "metrics_at_measured_SC": m_meas,
           "p_viable_at_measured_SC": float((A >= 0).mean()),
           "npv_p5_at_measured_SC": float(np.percentile(A / 1e6, 5)),
           "sc_needed_95pct_no_credit": sc95,
           "max_kWp_viable_no_credit": float(ok0.kWp.max()) if len(ok0) else None,
           "max_kWp_95pct_no_credit": float(ok95.kWp.max()) if len(ok95) else None,
           "optimal_capacity_by_credit": opt}
    json.dump(out, open(OUTR / "crru_sc.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "weather_years"}, indent=1))
    for y, v in base.items():
        print(y, {k: round(val, 4) for k, val in v.items()})
    print(fr[["kWp", "SC_min", "SC_mean", "rho", "sc0", "xstar", "npv_per_kWp_THB"]].round(3).to_string())


if __name__ == "__main__":
    main()
