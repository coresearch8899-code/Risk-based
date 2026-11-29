"""
energy_extensions.py - analyses added for the energy-system version of the paper.

1. Energy balance by capacity: PV output, self-consumed, exported and imported energy, self-consumption
   ratio (SCR), self-sufficiency ratio (SSR), export fraction, PV-to-load ratio, import reduction, on-peak
   demand reduction and specific yield (2025 AMR net import as load; PVGIS-ERA5 weather years 2018-2023).
2. Performance-dependent, risk-constrained capacity optimisation: for every capacity P and performance
   scenario S0-S3 (q_t paths from pv_monitoring.py, applied from year 1 as stress scenarios), the NPV is
   evaluated draw by draw with self-consumption and the time-of-use avoided rate interpolated at the
   year-specific effective capacity P m_Y (PR/PR0) (1 - d)^(t-1) q_t. Reported: deterministic optimum,
   stochastic optimum (max E[NPV]), 95 %-constrained optimum (max E[NPV] s.t. Pr[NPV >= 0] >= 0.95),
   expected NPV, P5 and lower-tail CVaR_0.05.
3. Capacity-performance viability map: Pr[NPV >= 0] over capacity and a constant retention factor q.
4. Benchmark of model classes M0-M4 for the installed system and for the capacity decision, with
   decision regret against two reference models (design performance and stabilised performance).

Revenue definition for 2-4: (B) interval time-of-use energy charges incl. Ft and VAT (bill-derived),
no export credit, no carbon revenue, unless stated otherwise.
Output: results/case/energy_extensions.json, results/case/energy_balance.csv,
        results/case/capacity_performance.csv, results/case/viability_map.csv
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

OUT = ROOT / "results" / "case"
N = 20_000
T = np.arange(1, P.LIFETIME + 1, dtype=float)
K = {k: CU.KEYS.index(k) for k in CU.KEYS}


def curves():
    fr = pd.read_csv(OUT / "capacity_tou_frontier.csv")
    return fr.kWp.values, fr.SC_min.values, {"A": fr.p_A.values, "B": fr.p_B.values, "C": fr.p_C.values}


def npv_draws(kwp, X, q, caps, scc, pc, x=0.0, dynamic=True, sc_fixed=None, flat=None, om_beta=0.0):
    """NPV per draw. dynamic: SC and avoided rate at year-specific effective capacity.
    sc_fixed: use a fixed SC (array per draw or scalar) instead; flat: flat tariff (THB/kWh) instead of pc.
    om_beta: fixed O&M scales as STAFF_COST (P/P0)^beta (0 = fixed staff cost, main case).
    Effective capacities outside the frontier range [caps[0], caps[-1]] take the end-point values (np.interp)."""
    my, pr, d = X[:, K["irr_mult"]], X[:, K["pr"]], X[:, K["degr"]]
    tm, cm, om, g, r = (X[:, K[k]] for k in ("tariff_mult", "capex_mult", "om_mult", "escal", "disc_rate"))
    scale = (my * pr / P.PERFORMANCE_RATIO)[:, None] * (1 - d[:, None]) ** (T - 1) * np.asarray(q)[None, :]
    E = kwp * P.PVGIS_YIELD * scale
    if sc_fixed is not None:
        SC = np.broadcast_to(np.asarray(sc_fixed, float).reshape(-1, 1), E.shape)
    else:
        SC = np.interp(kwp * scale if dynamic else np.full_like(scale, kwp), caps, scc)
    p = (flat if flat is not None else np.interp(kwp * scale if dynamic else np.full_like(scale, kwp), caps, pc)) * tm[:, None]
    esc = (1 + g)[:, None] ** (T - 1)
    rev = E * SC * p * esc + E * (1 - SC) * x * esc + E / 1000 * P.EMISSION_FACTOR * P.CARBON_PRICE
    cost = (E * P.OM_RATE + P.STAFF_COST * (kwp / P.CAPACITY_KWP) ** om_beta) * om[:, None] * esc
    return -P.CAPEX * (kwp / P.CAPACITY_KWP) * cm + ((rev - cost) / (1 + r)[:, None] ** T).sum(1)


def central():
    vals = {"sc": 0.70, "tariff_mult": 1.0, "disc_rate": P.DISCOUNT_RATE, "capex_mult": 1.0, "irr_mult": 1.0,
            "pr": P.PERFORMANCE_RATIO, "degr": P.DEGRADATION, "om_mult": 1.0, "escal": P.ESCALATION}
    return np.array([[vals[k] for k in CU.KEYS]])


def stats_of(v):
    s = np.sort(v); k = max(1, int(0.05 * len(s)))
    return {"mean": float(v.mean() / 1e6), "p_viable": float((v >= 0).mean()), "p5": float(np.percentile(v, 5) / 1e6),
            "cvar5": float(s[:k].mean() / 1e6)}


def energy_balance(load, pvy, caps_eb):
    L = load.kWh.fillna(0).values
    onpk = load.period.values == "A"; m = load.index.strftime("%Y-%m")
    rows = []
    for kwp in caps_eb:
        acc = []
        for y, pvh in pvy.items():
            G = np.repeat(pvh.values * kwp / 4.0, 4)
            s = np.minimum(G, L); ex = G - s; imp = L - s
            df = pd.DataFrame({"m": m, "on": onpk, "L": L * 4, "N": imp * 4})
            pk = df[df.on].groupby("m")[["L", "N"]].max()
            acc.append({"E_PV": G.sum(), "E_SC": s.sum(), "E_exp": ex.sum(), "E_imp": imp.sum(),
                        "peak_cut": float((pk.L - pk.N).mean())})
        a = pd.DataFrame(acc).mean()
        Lt = L.sum()
        rows.append({"kWp": float(kwp), "E_PV_MWh": a.E_PV / 1e3, "E_SC_MWh": a.E_SC / 1e3, "E_export_MWh": a.E_exp / 1e3,
                     "E_import_MWh": a.E_imp / 1e3, "SCR": a.E_SC / a.E_PV, "SSR": a.E_SC / Lt, "export_frac": a.E_exp / a.E_PV,
                     "PV_to_load": a.E_PV / Lt, "import_reduction_MWh": (Lt - a.E_imp) / 1e3,
                     "peak_reduction_kW": a.peak_cut, "specific_yield": a.E_PV / kwp, "load_MWh": Lt / 1e3})
    return pd.DataFrame(rows)


def main():
    caps, scc, pcs = curves()
    pm = json.load(open(OUT / "pv_monitoring.json"))
    design = np.array(pm["paths"]["S0 design (PVGIS, 0.8 %/yr)"])
    Q = {k.split()[0]: np.array(v) / design for k, v in pm["paths"].items()}
    # S1b: alternative continued decline at the high-coverage balanced-panel rate (from the 2024 yield)
    r_hc = pm["coverage_sensitivity"]["0.5"]["balanced"]["rate"]
    t_after = np.clip(T - 6, 0, None)                     # year 6 = 2024
    Q["S1b"] = Q["S2"] * (1 - r_hc) ** t_after
    chk_s1 = float(np.max(np.abs(Q["S2"] * (1 - pm["trend"]["rate"]) ** t_after - Q["S1"])))  # S1 rebuilt the same way
    X = CU.sample(N, np.random.default_rng(P.SEED + 71))
    Xc = central()
    pB = pcs["B"]
    # ---------- consistency: fixed SC, flat tariff, q = 1 equals the core DCF model
    chk = float(npv_draws(P.CAPACITY_KWP, Xc, np.ones(P.LIFETIME), caps, scc, pB, sc_fixed=0.7, flat=P.RETAIL_TARIFF)[0]
                - M.npv(sc=0.7)) / 1e6
    # ---------- 1. energy balance
    load = load_series()
    pv = pd.read_csv(ROOT / "results" / "open" / "pvgis_hourly_kWh_per_kWp_local.csv", parse_dates=[0], index_col=0).iloc[:, 0]
    pvy = {y: pv_on_2025(pv, y) for y in range(2018, 2024)}
    caps_eb = [250, 501.1, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000]
    eb = energy_balance(load, pvy, caps_eb)
    model_m = {kwp: M.metrics.__name__ for kwp in []}  # placeholder to keep linters quiet
    lcoe = []
    for kwp in caps_eb:
        keep = P.CAPACITY_KWP; P.CAPACITY_KWP = kwp
        try:
            lcoe.append(M.metrics(capex_mult=kwp / keep)["lcoe_THB_kWh"])
        finally:
            P.CAPACITY_KWP = keep
    eb["LCOE_THB_kWh"] = lcoe
    eb.to_csv(OUT / "energy_balance.csv", index=False)
    # ---------- 2. performance-dependent capacity optimisation (revenue B)
    rows = []
    for s, q in Q.items():
        for kwp in caps:
            det = float(npv_draws(kwp, Xc, q, caps, scc, pB)[0]) / 1e6
            st = stats_of(npv_draws(kwp, X, q, caps, scc, pB))
            rows.append({"scenario": s, "kWp": float(kwp), "det_npv": det, **st})
    cp = pd.DataFrame(rows); cp.to_csv(OUT / "capacity_performance.csv", index=False)
    opt = {}
    for s, g in cp.groupby("scenario"):
        g = g.reset_index(drop=True)
        i_det, i_sto = int(g.det_npv.idxmax()), int(g["mean"].idxmax())
        feas = g[g.p_viable >= 0.95]
        i95 = int(feas["mean"].idxmax()) if len(feas) else None
        top = len(g) - 1
        opt[s] = {"det_opt_kWp": float(g.kWp[i_det]), "det_opt_npv": float(g.det_npv[i_det]), "det_interior": i_det < top,
                  "sto_opt_kWp": float(g.kWp[i_sto]), "sto_opt": {k: float(g[k][i_sto]) for k in ("mean", "p_viable", "p5", "cvar5")},
                  "c95_opt_kWp": None if i95 is None else float(g.kWp[i95]),
                  "c95_opt": None if i95 is None else {k: float(g[k][i95]) for k in ("mean", "p_viable", "p5", "cvar5")},
                  "max_p_viable": float(g.p_viable.max()), "kWp_at_max_p": float(g.kWp[int(g.p_viable.idxmax())]),
                  "installed": {k: float(g.loc[g.kWp == 500, k].iloc[0]) for k in ("det_npv", "mean", "p_viable", "p5", "cvar5")}}
    # ---------- 3. capacity-performance viability map (constant q)
    caps_map = caps[caps <= 5000]
    qs = np.unique(np.round(np.concatenate([np.arange(0.50, 1.101, 0.05), np.arange(0.80, 0.901, 0.01)]), 2))
    vm = [{"kWp": float(kwp), "q": float(qv), "p_viable": float((npv_draws(kwp, X, np.full(P.LIFETIME, qv), caps, scc, pB) >= 0).mean())}
          for qv in qs for kwp in caps_map]
    vm = pd.DataFrame(vm); vm.to_csv(OUT / "viability_map.csv", index=False)
    pmax95 = {}
    for qv, g in vm.groupby("q"):
        ok = g[g.p_viable >= 0.95]
        pmax95[f"{qv:.2f}"] = float(ok.kWp.max()) if len(ok) else None
    q_min_installed = float(vm[(vm.kWp == 500) & (vm.p_viable >= 0.95)].q.min()) if ((vm.kWp == 500) & (vm.p_viable >= 0.95)).any() else None
    # ---------- 4. benchmark M0-M4
    sc_amr = json.load(open(OUT / "crru_sc.json"))["SC_lower_bound"]
    one = np.ones(P.LIFETIME)
    def curve(fn):
        return np.array([fn(kwp) for kwp in caps])
    bench = {}
    # M0 conventional deterministic: SC = 0.70 at every size, flat documented tariff, design performance
    m0 = curve(lambda k: float(npv_draws(k, Xc, one, caps, scc, pB, sc_fixed=0.70, flat=P.RETAIL_TARIFF)[0]) / 1e6)
    # M1 meter-informed deterministic: static SC(P) from AMR, TOU energy rate at P
    m1 = curve(lambda k: float(npv_draws(k, Xc, one, caps, scc, pB, dynamic=False)[0]) / 1e6)
    # M2 stochastic, design-stage SC prior (independent of size), flat tariff
    m2s = [stats_of(npv_draws(k, X, one, caps, scc, pB, sc_fixed=X[:, K["sc"]], flat=P.RETAIL_TARIFF)) for k in caps]
    # M3 capacity-dependent stochastic (dynamic SC, TOU), design performance
    m3s = [stats_of(npv_draws(k, X, one, caps, scc, pB)) for k in caps]
    # M4 integrated: M3 with monitoring-informed paths (S2 central; S1, S3 bounds)
    m4s = {s: [stats_of(npv_draws(k, X, Q[s], caps, scc, pB)) for k in caps] for s in ("S1", "S2", "S3")}
    i500 = int(np.argmin(abs(caps - 500)))
    def choose_det(c):
        return float(caps[int(np.argmax(c))])
    def choose_sto(stl, c95=False):
        mean = np.array([v["mean"] for v in stl]); pv_ = np.array([v["p_viable"] for v in stl])
        if c95:
            ok = np.where(pv_ >= 0.95)[0]
            return None if len(ok) == 0 else float(caps[ok[np.argmax(mean[ok])]])
        return float(caps[int(np.argmax(mean))])
    ref = {"S0": np.array([v["mean"] for v in m3s]), "S2": np.array([v["mean"] for v in m4s["S2"]])}
    def regret(kwp):
        if kwp is None:
            return {r_: None for r_ in ref}
        i = int(np.argmin(abs(caps - kwp)))
        return {r_: float(v.max() - v[i]) for r_, v in ref.items()}
    bench["M0"] = {"installed": {"mean": float(m0[i500])}, "choice_kWp": choose_det(m0), "interior": int(np.argmax(m0)) < len(caps) - 1}
    bench["M1"] = {"installed": {"mean": float(m1[i500])}, "choice_kWp": choose_det(m1), "interior": int(np.argmax(m1)) < len(caps) - 1}
    bench["M2"] = {"installed": m2s[i500], "choice_kWp": choose_sto(m2s), "choice95_kWp": choose_sto(m2s, True)}
    bench["M3"] = {"installed": m3s[i500], "choice_kWp": choose_sto(m3s), "choice95_kWp": choose_sto(m3s, True)}
    for s in ("S1", "S2", "S3"):
        bench[f"M4_{s}"] = {"installed": m4s[s][i500], "choice_kWp": choose_sto(m4s[s]), "choice95_kWp": choose_sto(m4s[s], True)}
    # controlled benchmark: change one factor at a time
    #   M0a: fixed SC 0.70, TOU rate at P (static)  vs  M1: SC(P) static, TOU rate at P
    #   M2a: SC prior, TOU rate at P_eff (dynamic)  vs  M3: SC(P_eff), TOU rate at P_eff
    #   M1f / M3f: as M1 / M3 with the flat documented tariff (tariff effect isolated)
    m0a = curve(lambda k: float(npv_draws(k, Xc, one, caps, scc, pB, sc_fixed=0.70, dynamic=False)[0]) / 1e6)
    m1f = curve(lambda k: float(npv_draws(k, Xc, one, caps, scc, pB, dynamic=False, flat=P.RETAIL_TARIFF)[0]) / 1e6)
    m2as = [stats_of(npv_draws(k, X, one, caps, scc, pB, sc_fixed=X[:, K["sc"]])) for k in caps]
    m3fs = [stats_of(npv_draws(k, X, one, caps, scc, pB, flat=P.RETAIL_TARIFF)) for k in caps]
    bench["M0a"] = {"installed": {"mean": float(m0a[i500])}, "choice_kWp": choose_det(m0a)}
    bench["M1f"] = {"installed": {"mean": float(m1f[i500])}, "choice_kWp": choose_det(m1f)}
    bench["M2a"] = {"installed": m2as[i500], "choice_kWp": choose_sto(m2as), "choice95_kWp": choose_sto(m2as, True)}
    bench["M3f"] = {"installed": m3fs[i500], "choice_kWp": choose_sto(m3fs), "choice95_kWp": choose_sto(m3fs, True)}
    for k, v in bench.items():
        v["regret_of_choice"] = regret(v["choice_kWp"])
    # search-bound sensitivity of the regret (reference M3 restricted to the same bound)
    m3mean = ref["S0"]
    curves_det = {"M0": m0, "M0a": m0a, "M1": m1}
    curves_sto = {"M2": np.array([v["mean"] for v in m2s]), "M2a": np.array([v["mean"] for v in m2as])}
    bound_sens = {}
    for bnd in (2000, 3000, 4000, 8000):
        sel = np.where(caps <= bnd)[0]
        best = m3mean[sel].max()
        row = {}
        for name, c in {**curves_det, **curves_sto}.items():
            i = sel[int(np.argmax(c[sel]))]
            row[name] = {"choice_kWp": float(caps[i]), "regret_MTHB": float(best - m3mean[i])}
        row["M3"] = {"choice_kWp": float(caps[sel[int(np.argmax(m3mean[sel]))]]), "regret_MTHB": 0.0}
        bound_sens[str(bnd)] = row
    # no-investment option: P* = 0 when no capacity has positive expected NPV
    def decision(best_kwp, best_stats):
        """Decision over P0 = {0} u P. The best positive candidate is kept separately."""
        inv = best_stats["mean"] > 0
        return {"decision_kWp": float(best_kwp) if inv else 0.0,
                "decision_mean_MTHB": float(best_stats["mean"]) if inv else 0.0,
                "decision_p_viable": float(best_stats["p_viable"]) if inv else None,
                "best_positive": {"kWp": float(best_kwp), **{k: float(v) for k, v in best_stats.items()}}}
    for s, o in opt.items():
        o.update(decision(o["sto_opt_kWp"], o["sto_opt"]))
    # local refinement of the grid optimum (25 kWp steps, +-150 kWp)
    refine = {}
    for s in ("S0", "S2", "S3"):
        c0 = opt[s]["sto_opt_kWp"]
        fine = np.arange(c0 - 150, c0 + 151, 25.0)
        st = [stats_of(npv_draws(k, X, Q[s], caps, scc, pB)) for k in fine]
        j = int(np.argmax([v["mean"] for v in st]))
        refine[s] = {"grid_opt_kWp": c0, "fine_opt_kWp": float(fine[j]), "fine_opt": st[j],
                     "mean_range_MTHB": [float(min(v["mean"] for v in st)), float(max(v["mean"] for v in st))]}
    # performance threshold q_min(P): smallest constant q with Pr >= 0.95
    qmin_by_P = {}
    for kwp, g in vm.groupby("kWp"):
        ok = g[g.p_viable >= 0.95]
        qmin_by_P[f"{kwp:.0f}"] = float(ok.q.min()) if len(ok) else None
    # revenue definitions A (flat) and C (TOU + demand) for S0-S3
    def summarise(st):
        mean = np.array([v["mean"] for v in st]); pv_ = np.array([v["p_viable"] for v in st])
        i = int(np.argmax(mean)); ok = np.where(pv_ >= 0.95)[0]
        return {**decision(caps[i], st[i]), "max_p_viable": float(pv_.max()),
                "c95_opt_kWp": float(caps[ok[np.argmax(mean[ok])]]) if len(ok) else None}
    opt_rev = {}
    for rv in ("A", "C"):
        opt_rev[rv] = {s: summarise([stats_of(npv_draws(k, X, q, caps, scc, pcs[rv])) for k in caps]) for s, q in Q.items()}
    # O&M scaling sensitivity: fixed O&M = STAFF_COST (P/P0)^beta, beta = 0 (main), 0.5, 1
    om_sens = {f"{b:.1f}": {s: summarise([stats_of(npv_draws(k, X, Q[s], caps, scc, pB, om_beta=b)) for k in caps])
                            for s in ("S0", "S1", "S1b", "S2", "S3")} for b in (0.0, 0.5, 1.0)}
    # share of draw-years whose effective capacity lies outside the load-matching curve (end-point values used)
    def outside(kwp, q):
        sc_ = (X[:, K["irr_mult"]] * X[:, K["pr"]] / P.PERFORMANCE_RATIO)[:, None] * (1 - X[:, K["degr"]][:, None]) ** (T - 1) * q[None, :]
        pe = kwp * sc_
        return {"below": float((pe < caps[0]).mean()), "above": float((pe > caps[-1]).mean())}
    interp_range = {"curve_kWp": [float(caps[0]), float(caps[-1])],
                    "at_decisions": {s: outside(max(opt[s]["sto_opt_kWp"], caps[0]), Q[s]) for s in Q},
                    "grid_max_below": max(outside(k, Q[s])["below"] for s in Q for k in caps),
                    "grid_max_above": max(outside(k, Q[s])["above"] for s in Q for k in caps),
                    "SC_at_curve_ends": [float(scc[0]), float(scc[-1])]}
    out = {"consistency_vs_core_MTHB": chk, "n_draws": N, "revenue": "B (TOU energy, bill-derived)",
           "bound_sensitivity": bound_sens, "refinement": refine, "q_min_by_P": qmin_by_P, "opt_by_revenue": opt_rev,
           "om_scaling": om_sens, "interp_range": interp_range, "S1b_rate": r_hc, "S1_rebuild_check": chk_s1,
           "q_grid": [float(v) for v in qs],
           "energy_balance_installed": eb[eb.kWp == 501.1].iloc[0].to_dict(),
           "optimisation": opt, "viability_map_Pmax95_by_q": pmax95, "q_min_for_95_installed": q_min_installed,
           "benchmark": bench, "sc_amr": sc_amr}
    json.dump(out, open(OUT / "energy_extensions.json", "w"), indent=1, default=float)
    print("consistency", chk)
    print(eb.round(3).to_string())
    for s, o in opt.items():
        print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if not isinstance(v, dict)},
              o["installed"], o["c95_opt"])
    print("Pmax95 by q", pmax95, "q_min_installed", q_min_installed)
    for k, v in bench.items():
        print(k, json.dumps(v, default=float)[:400])


if __name__ == "__main__":
    main()
