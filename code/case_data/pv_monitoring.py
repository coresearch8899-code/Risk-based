"""
pv_monitoring.py - realised output of the campus PV system, 2019-2024, from the plant monitoring portal,
with data-quality diagnostics, robustness checks and scenario-conditioned reliability.

Inputs (institutional, on request):
  data/case/pv_monitoring/crru_pv_daily_2019_2023.xlsx   one sheet per year; per building daily energy,
                                                          building kWp in the header; site irradiance
  data/case/pv_monitoring/monthly-2024-MM.csv            portal daily exports for 2024 (same buildings)

Data gaps were attributed by the university to communication interruptions; coincident production losses
cannot be independently excluded. Each building-year is estimated from its valid days only:
  recorded day : output > 0 and site irradiance > 0
  valid day    : recorded and daily PR >= f x the building's 30-day rolling median PR (f = 0.3 main;
                 sensitivity f = 0, 0.1, 0.2, 0.3, 0.4) - removes days that were only partly logged
  ratio estimator  : Y_b = [sum E_valid / (kWp_b sum H_valid)] x H_year,  H_year = mean daily H x 365
  median estimator : Y_b = median daily Yf on valid days x 365
Capacities: as-built module counts (Supplementary Table S1, 320 Wp modules, 501.12 kWp). The portal
header lists Architecture building as 30.80 kWp; its 94 modules give 30.08 kWp (digit transposition).
System yield = capacity-weighted mean; balanced panel = buildings valid in every year.
Performance-loss rate: OLS of ln(Y_t) on t (n = 6 years), rate = 1 - exp(b), 95 % CI from t(n-2).

Yield paths (year 1 = 2019; restoration cost not included):
  S0 design: PVGIS yield, 0.8 %/yr        S1 observed 2019-2024, fitted decline continues
  S2 observed, then flat at 2024 level     S3 observed, then restored to the 2019 yield from 2025, 0.8 %/yr
Performance retention q_t = path_t / design path_t enters pv_model.cash_flows(perf=q). For each path:
NPV (valuation date: project start, 2019) and the forward-looking value at the start of 2025
(cash flows 2025-2043 discounted to 2025); scenario-conditioned reliability (main Monte Carlo sample,
design-stage SC prior, and SC at its AMR-informed estimate); x_crit(q) = c/(q K1) + omega.

Output: results/case/pv_monitoring.json, results/case/pv_monitoring_building_years.csv
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
import params as P
import pv_model as M
import case_uncertainty as CU

DATA = ROOT / "data" / "case" / "pv_monitoring"
YEARS = list(range(2019, 2025))
ASBUILT = {"Architecture building": 30.08}       # 94 x 320 Wp; portal header shows 30.80
FILTERS = [0.0, 0.1, 0.2, 0.3, 0.4]
MAIN_F = 0.3


def read_xlsx():
    f = DATA / "crru_pv_daily_2019_2023.xlsx"
    frames, kwp = [], {}
    for s in pd.ExcelFile(f).sheet_names:
        raw = pd.read_excel(f, sheet_name=s, header=None)
        r0, r1, r2 = raw.iloc[0], raw.iloc[1].ffill(), raw.iloc[2]
        d = raw.iloc[4:].copy(); d.index = pd.to_datetime(d[0], errors="coerce"); d = d[~d.index.isna()]
        out = pd.DataFrame(index=d.index)
        out["H"] = pd.to_numeric(d[1], errors="coerce") * 24 / 1000
        for j in range(2, raw.shape[1]):
            if str(r2[j]).strip() == "PV Energy Today":
                b = str(r1[j]).strip(); kwp[b] = float(r0[j + 1])
                out[b] = pd.to_numeric(d[j], errors="coerce")
        frames.append(out)
    return pd.concat(frames).sort_index(), kwp


def read_csv_2024(names):
    frames = []
    for f in sorted(glob.glob(str(DATA / "monthly-2024-*.csv"))):
        lines = open(f, encoding="utf-8-sig", errors="replace").read().splitlines()
        grp, hdr = lines[2].split(";"), lines[3].split(";")
        cur, cols = "", []
        for g, h in zip(grp, hdr):
            cur = g.strip() or cur
            cols.append(f"{cur}|{h.strip()}")
        rows = [l.split(";") for l in lines[5:] if l.strip()]
        df = pd.DataFrame(rows).iloc[:, :len(cols)]; df.columns = cols[:df.shape[1]]
        df.index = pd.to_datetime(df.iloc[:, 0], errors="coerce")
        df = df.drop(columns=df.columns[0]).apply(pd.to_numeric, errors="coerce")
        out = pd.DataFrame(index=df.index)
        out["H"] = df["Weather|Average Irradiance"] * 24 / 1000
        for b in names:
            out[b] = df[f"{b}|PV Energy Today"]
        frames.append(out)
    d = pd.concat(frames).sort_index()
    return d[~d.index.isna()]


def building_year(e, H, k, frac):
    rec = (e > 0) & (H > 0)
    pr = (e / k / H).where(rec)
    med = pr.rolling(30, min_periods=5, center=True).median()
    ok = rec & (pr >= frac * med) if frac > 0 else rec
    if ok.sum() < 20:
        return None
    yr = int(e.index[0].year)
    ny = 366 if (yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)) else 365       # days in the calendar year
    hy = H[H > 0].mean() * ny
    return {"recorded_days": int(rec.sum()), "valid_days": int(ok.sum()), "excluded_lowPR": int(rec.sum() - ok.sum()),
            "PR": float(e[ok].sum() / (k * H[ok].sum())),
            "yield_ratio": float(e[ok].sum() / (k * H[ok].sum()) * hy),
            "yield_median": float((e[ok] / k).median() * ny), "H_year": float(hy)}


def system(by, buildings=None):
    g = by if buildings is None else by[by.building.isin(buildings)]
    out = {}
    for y, gy in g.groupby("year"):
        w = gy.kWp / gy.kWp.sum()
        out[int(y)] = {k: float((gy[k] * w).sum()) for k in ("yield_ratio", "yield_median", "PR")}
        out[int(y)].update({"H_year": float(gy.H_year.iloc[0]), "kWp_covered": float(gy.kWp.sum()),
                            "n_buildings": int(len(gy))})
    return out


def trend(sysd, key="yield_ratio"):
    yrs = np.array(sorted(sysd)); Y = np.array([sysd[y][key] for y in yrs]); t = yrs - yrs[0]
    r = stats.linregress(t, np.log(Y)); n = len(t); tq = stats.t.ppf(0.975, n - 2)
    lo, hi = r.slope - tq * r.stderr, r.slope + tq * r.stderr
    return {"rate": float(1 - np.exp(r.slope)), "ci95": [float(1 - np.exp(hi)), float(1 - np.exp(lo))],
            "slope_ln": float(r.slope), "se_ln": float(r.stderr), "r2": float(r.rvalue ** 2), "n": int(n),
            "cagr_first_last": float(1 - (Y[-1] / Y[0]) ** (1 / (n - 1)))}


def path_cf(yields, sc, tariff):
    t = np.arange(1, P.LIFETIME + 1, dtype=float)
    E = np.asarray(yields, float) * P.CAPACITY_KWP
    esc = (1 + P.ESCALATION) ** (t - 1)
    return E * sc * tariff * esc + E / 1000 * P.EMISSION_FACTOR * P.CARBON_PRICE - (E * P.OM_RATE + P.STAFF_COST) * esc


def path_econ(yields, sc, tariff, start_year_index=6):
    cf = path_cf(yields, sc, tariff); t = np.arange(1, P.LIFETIME + 1, dtype=float)
    D = 1 / (1 + P.DISCOUNT_RATE) ** t
    npv = -P.CAPEX + float((cf * D).sum())
    irr = float(M.irr(np.array([-P.CAPEX]), cf[None, :])[0]) * 100
    k = start_year_index                         # cash flows of years k+1.. discounted to the start of year k+1
    fwd = float((cf[k:] / (1 + P.DISCOUNT_RATE) ** np.arange(1, P.LIFETIME - k + 1)).sum())
    return {"npv_MTHB": npv / 1e6, "irr_pct": irr, "forward_2025_MTHB": fwd / 1e6}


def conditioned_reliability(q, X, sc_fixed=None, xbar=P.RETAIL_TARIFF, alpha=0.05):
    """Reliability under a yield path q_t. Feasibility within a credit cap xbar:
    the target is attainable iff Pr[A + xbar C >= 0] >= 1 - alpha (NPV is affine and increasing in x).
    Regime I: x_alpha = 0; II: 0 < x_alpha <= xbar; III: x_alpha > xbar (tariff-infeasible)."""
    X2 = X.copy()
    if sc_fixed is not None:
        X2[:, CU.KEYS.index("sc")] = sc_fixed
    dr, kw = CU.to_kwargs(X2)
    A, C = M.npv_decomposition(disc_rate=dr, perf=q, **kw)
    xr = np.where(A >= 0, 0.0, -A / C)
    xa = float(np.quantile(xr, 1 - alpha)); p_cap = float((A + xbar * C >= 0).mean())
    regime = "I" if xa <= 1e-12 else ("II" if p_cap >= 1 - alpha else "III")
    return {"p_viable": float((A >= 0).mean()), "x_0.05": xa, "p_viable_at_cap": p_cap, "cap": xbar,
            "regime": regime, "mean_npv_MTHB": float(A.mean() / 1e6)}


def main():
    x, kwp = read_xlsx()
    kwp.update(ASBUILT)
    names = list(kwp)
    d = pd.concat([x, read_csv_2024(names)]).sort_index()
    d = d[~d.index.duplicated()]
    # building-years for every filter level
    allrows = []
    for frac in FILTERS:
        for y in YEARS:
            dy = d[d.index.year == y]
            for b in names:
                r = building_year(dy[b], dy["H"], kwp[b], frac)
                if r:
                    allrows.append({"filter": frac, "year": y, "building": b, "kWp": kwp[b],
                                    "calendar_days": 366 if y % 4 == 0 else 365, "export_days": int(len(dy)), **r})
    A = pd.DataFrame(allrows)
    by = A[A["filter"] == MAIN_F].drop(columns="filter")
    by.to_csv(ROOT / "results" / "case" / "pv_monitoring_building_years.csv", index=False)
    sysd = system(by)
    balanced = [b for b, g in by.groupby("building") if g.year.nunique() == len(YEARS)]
    sys_bal = system(by, balanced)
    sens = {}
    for frac in FILTERS:
        s = system(A[A["filter"] == frac])
        sens[str(frac)] = {"yield": {str(k): v["yield_ratio"] for k, v in s.items()}, "trend": trend(s)}
    # coverage sensitivity: building-years with valid-day coverage >= threshold
    cov = by.assign(coverage=by.valid_days / by.calendar_days)
    cov_sens = {}
    for thr in (0.5, 0.7, 0.8):
        sub = cov[cov.coverage >= thr]
        s_u = system(sub)
        bal_b = [b for b, g in sub.groupby("building") if g.year.nunique() == len(YEARS)]
        entry = {"building_years": int(len(sub)), "years_covered": sorted(int(y) for y in s_u),
                 "unbalanced": trend(s_u) if len(s_u) == len(YEARS) else None,
                 "balanced_buildings": bal_b, "balanced_kWp": float(sum(kwp[b] for b in bal_b)),
                 "balanced": trend(system(sub, bal_b)) if len(bal_b) >= 2 else None}
        cov_sens[str(thr)] = entry
    # data quality per year (building-days)
    dq = {}
    for y, g in by.groupby("year"):
        possible = g.calendar_days.iloc[0] * len(names)
        dq[str(int(y))] = {"calendar_days": int(g.calendar_days.iloc[0]), "export_days": int(g.export_days.iloc[0]),
                           "building_days_possible": int(possible), "recorded": int(g.recorded_days.sum()),
                           "valid": int(g.valid_days.sum()), "excluded_lowPR": int(g.excluded_lowPR.sum()),
                           "coverage_pct": float(g.valid_days.sum() / possible * 100),
                           "buildings": int(len(g))}
    # yield paths and economics
    sc = json.load(open(ROOT / "results" / "case" / "crru_sc.json"))["SC_lower_bound"]
    tb = json.load(open(ROOT / "results" / "case" / "tariff_bills.json", encoding="utf-8"))
    tariffs = {"documented": P.RETAIL_TARIFF, "bill_energy": tb["avoided_rate_incl_VAT"],
               "bill_with_demand": tb["avoided_rate_with_demand_incl_VAT"]}
    tr = trend(sysd)
    Y = [sysd[y]["yield_ratio"] for y in YEARS]
    t = np.arange(P.LIFETIME); n = len(Y); dec = tr["rate"]
    design = P.PVGIS_YIELD * (1 - P.DEGRADATION) ** t
    paths = {
        "S0 design (PVGIS, 0.8 %/yr)": design,
        "S1 observed, decline continues": np.concatenate([Y, Y[-1] * (1 - dec) ** np.arange(1, P.LIFETIME - n + 1)]),
        "S2 observed, then flat at 2024": np.concatenate([Y, np.full(P.LIFETIME - n, Y[-1])]),
        "S3 observed, then restored": np.concatenate([Y, Y[0] * (1 - P.DEGRADATION) ** np.arange(n, P.LIFETIME)]),
    }
    econ = {k: {tn: path_econ(p, sc, tv) for tn, tv in tariffs.items()} for k, p in paths.items()}
    chk = float(M.npv(sc=sc)) / 1e6 - econ["S0 design (PVGIS, 0.8 %/yr)"]["documented"]["npv_MTHB"]
    k1, k2, k3 = "S1 observed, decline continues", "S2 observed, then flat at 2024", "S3 observed, then restored"
    restore = {tn: {"gain_at_2019_MTHB": econ[k3][tn]["npv_MTHB"] - econ[k1][tn]["npv_MTHB"],
                    "gain_at_2025_MTHB": econ[k3][tn]["forward_2025_MTHB"] - econ[k1][tn]["forward_2025_MTHB"],
                    "gain_vs_S2_at_2025_MTHB": econ[k3][tn]["forward_2025_MTHB"] - econ[k2][tn]["forward_2025_MTHB"]}
               for tn in tariffs}
    # unit test: at baseline parameters the model reproduces each yield path exactly (no double-counted degradation)
    for k, p in paths.items():
        E = M.cash_flows(sc=sc, perf=np.asarray(p) / design)[2]
        assert np.allclose(np.ravel(E) / P.CAPACITY_KWP, p, rtol=1e-10), k
    # scenario-conditioned reliability (documented tariff; main Monte Carlo sample)
    X = np.load(P.RESULTS / "mc_draws.npz")["X"]
    cond = {}
    for k, p in paths.items():
        q = np.asarray(p) / design
        cond[k] = {"design_prior": conditioned_reliability(q, X), "amr_sc": conditioned_reliability(q, X, sc),
                   "q_mean": float(q.mean()), "q_2024": float(q[n - 1])}
    # critical export credit under proportional performance retention
    ct = json.load(open(ROOT / "results" / "case" / "capacity_tou.json"))["expansion_threshold"]
    q24 = Y[-1] / design[n - 1]
    xcq = {f"{q:.2f}": ct["c_over_K1"] / q + ct["omega_minus_kappa"]
           for q in sorted({1.0, 0.9, 0.8, 0.7, 0.6, 0.5, round(q24, 2)}, reverse=True)}
    out = {"capacity_kWp_asbuilt": float(sum(kwp.values())), "kWp_by_building": kwp,
           "capacity_note": "Architecture building 30.80 kWp in portal header; 94 x 320 Wp = 30.08 kWp used",
           "system_by_year": {str(k): v for k, v in sysd.items()}, "data_quality": dq,
           "trend": tr, "decline_per_yr": tr["rate"], "PR_trend": trend(sysd, "PR"),
           "balanced_panel": {"buildings": balanced, "system_by_year": {str(k): v for k, v in sys_bal.items()},
                              "trend": trend(sys_bal)},
           "filter_sensitivity": sens, "coverage_sensitivity": cov_sens,
           "median_trend": trend(sysd, "yield_median"),
           "yield_2019_over_PVGIS": Y[0] / P.PVGIS_YIELD, "yield_2024_over_PVGIS": Y[-1] / P.PVGIS_YIELD,
           "q_2024_vs_design_path": float(q24),
           "paths": {k: [float(v) for v in p] for k, p in paths.items()}, "economics": econ,
           "restoration_gain": restore, "conditioned_reliability": cond, "x_crit_by_q": xcq,
           "model_consistency_MTHB": chk, "SC_used": sc,
           "note": "gaps attributed by the university to communication interruptions; valid-day ratio estimator"}
    json.dump(out, open(ROOT / "results" / "case" / "pv_monitoring.json", "w"), indent=1)
    print("capacity", out["capacity_kWp_asbuilt"], "consistency", round(chk, 6))
    for y, v in sysd.items():
        print(y, {k: round(val, 3) for k, val in v.items()}, dq[str(y)])
    print("trend", tr); print("balanced", balanced and len(balanced), out["balanced_panel"]["trend"])
    for k, v in sens.items():
        print("filter", k, {y: round(val) for y, val in v["yield"].items()}, round(v["trend"]["rate"], 4))
    for k, e in econ.items():
        print(f"{k:<34}", {tn: (round(v['npv_MTHB'], 2), round(v['forward_2025_MTHB'], 2)) for tn, v in e.items()})
    print("restore", restore)
    for k, v in cov_sens.items():
        print("coverage >=", k, v["building_years"], v["years_covered"],
              None if v["unbalanced"] is None else round(v["unbalanced"]["rate"], 4),
              len(v["balanced_buildings"]), None if v["balanced"] is None else round(v["balanced"]["rate"], 4))
    for k, v in cond.items():
        print(k, v)
    print("x_crit(q)", {k: round(v, 2) for k, v in xcq.items()})


if __name__ == "__main__":
    main()
