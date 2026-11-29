"""
process_open_data.py - turn downloaded open datasets into analysis inputs.

Inputs (data/open/):
  wdi_*.json                World Bank WDI: lending rate, CPI inflation, GDP per capita
  nasapower_*.csv           NASA POWER daily GHI, Chiang Rai (19.98 N, 99.86 E), 2001-2024
  pvgis_*.csv               PVGIS-ERA5 hourly PV output per kWp (15 deg, south, 14 % loss), 2018-2023
  cubems/csv/*.csv          CU-BEMS 1-min building load, Chulalongkorn University, 2018-07..2019-12
  tgo_tver_prices.json      TGO T-VER credit prices by project type (FY2569 = 2026)
Outputs (results/open/): tidy CSVs + open_data_summary.json
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OPEN = ROOT / "data" / "open"
OUT = ROOT / "results" / "open"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "code"))
import params as P

ISO = {"THA": "Thailand", "SGP": "Singapore", "MYS": "Malaysia", "VNM": "Vietnam", "PHL": "Philippines", "IDN": "Indonesia"}


def wb_panel(pattern, prefix):
    frames = []
    for f in sorted(OPEN.glob(pattern)):
        js = json.load(open(f))
        if len(js) < 2 or js[1] is None:
            continue
        ind = f.stem.replace(prefix, "")
        frames.append(pd.DataFrame([{"country": ISO[r["countryiso3code"]], "year": int(r["date"]),
                                     "indicator": ind, "value": r["value"]} for r in js[1]]))
    df = pd.concat(frames).pivot_table(index=["country", "year"], columns="indicator", values="value").reset_index()
    return df


def macro():
    panel = wb_panel("wdi_*.json", "wdi_").sort_values(["country", "year"])
    panel.to_csv(OUT / "macro_panel.csv", index=False)
    return panel


def solar_resource():
    df = pd.read_csv(next(OPEN.glob("nasapower_*.csv")), skiprows=lambda i: i < 100 and False, comment=None,
                     header=None, names=["YEAR", "MO", "DY", "GHI", "T2M"], engine="python")
    df = df[pd.to_numeric(df.YEAR, errors="coerce").notna()].astype(float)
    df = df[df.GHI > -900]
    ann = df.groupby("YEAR").GHI.mean()
    ann.to_csv(OUT / "nasapower_annual_ghi.csv")
    return {"years": f"{int(ann.index.min())}-{int(ann.index.max())}", "mean_kWh_m2_d": float(ann.mean()),
            "interannual_sd": float(ann.std()), "interannual_cv": float(ann.std() / ann.mean()),
            "min": float(ann.min()), "max": float(ann.max())}


def pv_profile():
    f = next(OPEN.glob("pvgis_*.csv"))
    lines = [l for l in open(f, encoding="utf-8", errors="ignore") if l[:2] in ("20",)]
    df = pd.DataFrame([l.strip().split(",")[:3] for l in lines], columns=["time", "P", "Gi"])
    df["t_utc"] = pd.to_datetime(df.time, format="%Y%m%d:%H%M")
    df["t"] = (df.t_utc + pd.Timedelta(hours=7)).dt.floor("h")          # Thailand local time
    df["kWh_per_kWp"] = df.P.astype(float) / 1000.0
    s = df.set_index("t").kWh_per_kWp
    s = s[(s.index.year >= 2018) & (s.index.year <= 2023)]          # drop the 7 h shifted into 2024
    yy = s.groupby(s.index.year).sum()
    s.to_csv(OUT / "pvgis_hourly_kWh_per_kWp_local.csv")
    return s, {"annual_yield_kWh_kWp": {int(k): float(v) for k, v in yy.items()},
               "mean_yield": float(yy.mean()), "cv_yield": float(yy.std() / yy.mean()),
               "model_year1_yield": 1474.3}


MIN_MINUTES = 50     # an hour of a floor is valid only if >= 50 of 60 minutes have every kW column


def building_load():
    """Hourly building load with strict completeness: a floor-hour is valid only if at
    least MIN_MINUTES minutes have all of that floor's kW channels; the building hour is
    valid only if all seven floors are valid (no partial sums). Three gap-filling methods."""
    files = sorted((OPEN / "cubems" / "csv").glob("2019Floor*.csv"))
    hours = pd.date_range("2019-01-01", "2019-12-31 23:00", freq="h")
    floors = []; cov = []
    for f in files:
        d = pd.read_csv(f, low_memory=False)
        d.index = pd.to_datetime(d.pop("Date"), errors="coerce")
        d = d[d.index.notna()]
        kw = d[[c for c in d.columns if c.endswith("(kW)")]].apply(pd.to_numeric, errors="coerce")
        complete = kw.notna().all(axis=1)
        tot = kw.sum(axis=1).where(complete)
        hmean = tot.resample("h").mean(); hcount = complete.resample("h").sum()
        fh = hmean.where(hcount >= MIN_MINUTES).reindex(hours)
        cov.append(float(fh.notna().mean())); floors.append(fh)
    raw = pd.concat(floors, axis=1).sum(axis=1, min_count=len(floors))      # NaN unless all floors valid
    how = raw.groupby([raw.index.dayofweek, raw.index.hour]).transform("median")
    methods = {
        "hour_of_week_median": raw.fillna(how),
        "interpolation": raw.interpolate(limit=6, limit_area="inside").fillna(how),
        "complete_days_only": raw.where(raw.groupby(raw.index.date).transform(lambda s: s.notna().all())),
    }
    for k, v in methods.items():
        v.to_csv(OUT / f"cubems_2019_hourly_kW_{k}.csv")
    main = methods["hour_of_week_median"]
    return methods, {"files": len(files), "MIN_MINUTES": MIN_MINUTES, "hour_coverage_by_floor": cov,
                     "hours_valid_all_floors": int(raw.notna().sum()), "hours_missing_before_fill": int(raw.isna().sum()),
                     "complete_days": int(methods["complete_days_only"].notna().sum() / 24),
                     "annual_MWh": float(main.sum() / 1000),
                     "weekday_daytime_mean_kW": float(main[(main.index.dayofweek < 5) & (main.index.hour.isin(range(8, 18)))].mean()),
                     "weekend_daytime_mean_kW": float(main[(main.index.dayofweek >= 5) & (main.index.hour.isin(range(8, 18)))].mean())}


def _curve(load, pv19):
    idx = load.dropna().index.intersection(pv19.index)
    L, g = load.loc[idx].values, pv19.loc[idx].values
    wk = idx.dayofweek >= 5
    rows = []
    for rho in np.round(np.arange(0.05, 2.001, 0.05), 3):
        G = rho * L.sum() / g.sum() * g                 # PV scaled so that annual PV = rho * annual load
        m = np.minimum(G, L)
        rows.append({"pv_to_load_ratio": rho, "SC": m.sum() / G.sum(), "self_sufficiency": m.sum() / L.sum(),
                     "SC_weekdays": m[~wk].sum() / G[~wk].sum(), "SC_weekends": m[wk].sum() / G[wk].sum()})
    return pd.DataFrame(rows)


def sc_curve(methods, pv):
    pv19 = pv[pv.index.year == 2019].groupby(level=0).sum()
    curves = {k: _curve(v, pv19) for k, v in methods.items()}
    cur = curves["hour_of_week_median"]
    cur.to_csv(OUT / "sc_vs_pv_to_load_ratio.csv", index=False)
    inv = lambda c, target: float(np.interp(-target, -c.SC.values, c.pv_to_load_ratio.values))
    sens = {k: {"rho_for_SC70": inv(c, 0.70), "SC_at_rho_0.62": float(np.interp(0.62, c.pv_to_load_ratio, c.SC)),
                "SC_at_rho_1.0": float(np.interp(1.0, c.pv_to_load_ratio, c.SC))} for k, c in curves.items()}
    return cur, {"rho_for_SC70": inv(cur, 0.70), "rho_for_SC50": inv(cur, 0.50),
                 "SC_at_rho_0.5": float(np.interp(0.5, cur.pv_to_load_ratio, cur.SC)),
                 "SC_at_rho_1.0": float(np.interp(1.0, cur.pv_to_load_ratio, cur.SC)),
                 "fill_method_sensitivity": sens}


def carbon():
    js = json.load(open(OPEN / "tgo_tver_prices.json", encoding="utf-8"))["result"]["records"]
    df = pd.DataFrame([r for r in js if r.get("FY")])
    df.to_csv(OUT / "tgo_tver_prices_FY2569.csv", index=False)
    ref = df[df["T-VER Project Type"] == "REF"].iloc[0]
    # by methodology (TGO cc_02_01 via gdcatalog.go.th datastore, retrieved 2026-11-28)
    mm = pd.DataFrame(json.load(open(OPEN / "tgo_tver_by_methodology_gdcatalog.json", encoding="utf-8"))["records"])
    mm.to_csv(OUT / "tgo_tver_by_methodology.csv", index=False)
    el = mm[mm["Methodology"] == "การผลิตไฟฟ้าจากพลังงานหมุนเวียน"].iloc[0]
    num = lambda v: float(str(v).replace(",", ""))
    return {"FY": int(ref.FY), "REF_weighted_avg_THB_t": float(ref["Weigh Average Price per ton(Baht)"]),
            "REF_min": float(ref["Minimum Price (Baht)"]), "REF_max": float(ref["Maximum Price (Baht)"]),
            "RE_electricity_weighted_avg_THB_t": num(el["Weigh average price  (Baht)"]),
            "RE_electricity_min": num(el["Minimum Price (Baht)"]), "RE_electricity_max": num(el["Maximum Price (Baht)"]),
            "RE_electricity_latest": num(el["Latest market price  (Baht)"]),
            "RE_electricity_volume_t": num(el["Accummulated Volume since FY 2016 (baht)"]),
            "RE_electricity_value_THB": num(el["Accummulated Value since FY 2016 (baht)"]),
            "note": "REF = renewable energy projects (incl. solar); methodology 'renewable electricity "
                    "generation' = cumulative trades FY2016-FY2569 (TGO carbon market statistics)"}


def main():
    macro()
    sol = solar_resource()
    pv, pvs = pv_profile()
    methods, ls = building_load()
    cur, scs = sc_curve(methods, pv)
    car = carbon()
    summ = {"nasa_power_ghi": sol, "pvgis": pvs, "cubems_load": ls, "sc_curve": scs, "tgo_carbon": car}
    json.dump(summ, open(OUT / "open_data_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
