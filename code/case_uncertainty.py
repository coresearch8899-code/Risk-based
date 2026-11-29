"""
case_uncertainty.py - techno-economic uncertainty analysis of the case-study system.

  1. Deterministic results and the corrected net-billing sweep (Table 3).
  2. Closed-form viability frontier x*(SC) = max(0, -A(SC)/C(SC)).
  3. Monte Carlo propagation of nine uncertain inputs (Table 4).
  4. Variance-based global sensitivity (Sobol first/total order, Saltelli 2010
     sampling, Jansen total-effect estimator, bootstrap CIs) (Fig. 4a).
  5. Expected value of (partial) perfect information for the invest/do-not-invest
     decision -> monetary value of load (self-consumption) metering (Fig. 4b, 5).
  6. Chance-constrained export credit: the minimum credit x_alpha that keeps
     P(NPV >= 0) >= 1 - alpha (Fig. 3, 6; Table 5).

Output: results/case_uncertainty.json, results/*.npz
"""
import json
import numpy as np
from scipy import stats
from scipy.stats import qmc
import params as P
import pv_model as M

KEYS = list(P.UNCERTAIN)


def ppf(key, u):
    kind, a = P.UNCERTAIN[key]
    if kind == "tri":
        lo, mo, hi = a
        return stats.triang.ppf(u, (mo - lo) / (hi - lo), loc=lo, scale=hi - lo)
    if kind == "norm":
        mu, sd, lo, hi = a
        a_, b_ = (lo - mu) / sd, (hi - mu) / sd
        return stats.truncnorm.ppf(u, a_, b_, loc=mu, scale=sd)
    lo, hi = a
    return lo + u * (hi - lo)


def to_kwargs(X):
    kw = {k: X[:, i] for i, k in enumerate(KEYS)}
    dr = kw.pop("disc_rate")
    return dr, kw


def sample(n, rng):
    U = rng.random((n, len(KEYS)))
    return np.column_stack([ppf(k, U[:, i]) for i, k in enumerate(KEYS)])


def npv_of(X, x=0.0):
    dr, kw = to_kwargs(X)
    return M.npv(disc_rate=dr, x=x, **kw)


# ----------------------------------------------------------------------------
def deterministic():
    base = M.metrics()
    sweep70 = [{"x": x, **M.metrics(x=x)} for x in (0.0, 0.5, 1.0, 1.5, 2.0, 2.2, 3.0)]
    sweep50 = [{"x": x, **M.metrics(x=x, sc=0.5)} for x in (0.0, 0.5, 1.0, 1.5, 2.0)]
    A70, C70 = (float(v) for v in M.npv_decomposition())
    A50, C50 = (float(v) for v in M.npv_decomposition(sc=0.5))
    # closed-form frontier on a fine SC grid
    sc = np.linspace(0.30, 1.00, 141)
    A, C = M.npv_decomposition(sc=sc)
    xstar = np.where(A >= 0, 0.0, -A / np.where(C > 0, C, np.nan))
    sc_be = float(np.interp(0.0, A, sc))        # A is increasing in SC
    # NPV map for figure
    xs = np.linspace(0, 3.0, 121)
    NPVmap = (A[:, None] + xs[None, :] * C[:, None]) / 1e6
    np.savez(P.RESULTS / "npv_map.npz", sc=sc, x=xs, npv=NPVmap, xstar=xstar)
    # cash-flow table for Fig. 2
    cf0, cf, E, ex, om, rev = M.cash_flows()
    D = M.disc(P.DISCOUNT_RATE)
    cum = np.concatenate([[cf0], cf0 + np.cumsum(cf * D)])
    np.savez(P.RESULTS / "cashflow.npz", rev=rev, om=om, cf=cf, cum=cum, cf0=cf0, E=E)
    # one-at-a-time tornado (+-20 %, as in the earlier version) for SI
    torn = []
    for k, lo, hi in [("sc", 0.56, 0.84), ("tariff_mult", 0.8, 1.2), ("capex_mult", 1.2, 0.8),
                      ("om_mult", 1.2, 0.8), ("irr_mult", 0.8, 1.2), ("pr", 0.64, 0.96)]:
        torn.append({"var": P.LABELS[k], "lo": float(M.npv(**{k: lo})) / 1e6,
                     "hi": float(M.npv(**{k: hi})) / 1e6})
    torn.append({"var": P.LABELS["disc_rate"], "lo": float(M.npv(disc_rate=0.0631 * 1.2)) / 1e6,
                 "hi": float(M.npv(disc_rate=0.0631 * 0.8)) / 1e6})
    return {"baseline": base, "sweep_sc70": sweep70, "sweep_sc50": sweep50,
            "A70_MTHB": A70 / 1e6, "C70_MTHB_per_THBkWh": C70 / 1e6,
            "A50_MTHB": A50 / 1e6, "C50_MTHB_per_THBkWh": C50 / 1e6,
            "xstar_sc50": max(0.0, -A50 / C50), "sc_breakeven_x0": sc_be,
            "dNPV_dSC_MTHB_per_pp": float((M.npv(sc=0.71) - M.npv(sc=0.69)) / 2 / 1e6),
            "tornado": torn}


# ----------------------------------------------------------------------------
def monte_carlo(n=200_000, seed=P.SEED):
    rng = np.random.default_rng(seed)
    X = sample(n, rng)
    dr, kw = to_kwargs(X)
    cf0, cf, *_ = M.cash_flows(x=0.0, **kw)
    D = M.disc(dr)
    npv = (cf0 + (cf * D).sum(-1)) / 1e6
    irr = M.irr(cf0, cf) * 100
    A, C = M.npv_decomposition(disc_rate=dr, **kw)
    xreq = np.maximum(0.0, -A / C)
    np.savez_compressed(P.RESULTS / "mc_draws.npz", X=X, npv=npv, irr=irr, xreq=xreq, A=A, C=C)
    pct = [5, 10, 25, 50, 75, 90, 95]
    # convergence of P(NPV>0)
    ns = np.unique(np.logspace(2, np.log10(n), 40).astype(int))
    conv = [{"n": int(k), "p": float((npv[:k] > 0).mean())} for k in ns]
    return {
        "n": n,
        "npv_pct": {p: float(np.percentile(npv, p)) for p in pct},
        "irr_pct": {p: float(np.percentile(irr, p)) for p in pct},
        "npv_mean": float(npv.mean()), "npv_sd": float(npv.std()),
        "irr_mean": float(irr.mean()), "irr_sd": float(irr.std()),
        "p_npv_pos": float((npv > 0).mean()),
        "p_irr_gt_own_r": float((irr / 100 > dr).mean()),
        "cvar5_npv": float(npv[npv <= np.percentile(npv, 5)].mean()),
        "xreq_pct": {p: float(np.percentile(xreq, p)) for p in (50, 80, 90, 95, 99)},
        "convergence": conv,
    }, X, npv, A, C


def monte_carlo_legacy4(n=200_000, seed=P.SEED + 1):
    """Earlier 4-input design (SC, tariff, discount rate, capex) for comparison."""
    rng = np.random.default_rng(seed)
    X = sample(n, rng)
    base = {"irr_mult": 1.0, "pr": P.PERFORMANCE_RATIO, "degr": P.DEGRADATION,
            "om_mult": 1.0, "escal": P.ESCALATION}
    for k, v in base.items():
        X[:, KEYS.index(k)] = v
    npv = npv_of(X) / 1e6
    return {"p_npv_pos": float((npv > 0).mean()), "npv_median": float(np.median(npv)),
            "npv_p5": float(np.percentile(npv, 5))}


# ----------------------------------------------------------------------------
def sobol(m=15, seed=P.SEED, n_boot=300):
    """Saltelli (2010) radial design; first order: Saltelli 2010 eq.(b);
    total order: Jansen (1999)."""
    k = len(KEYS)
    s = qmc.Sobol(d=2 * k, scramble=True, seed=seed).random_base2(m)
    s = np.clip(s, 1e-9, 1 - 1e-9)
    UA, UB = s[:, :k], s[:, k:]
    to_x = lambda U: np.column_stack([ppf(key, U[:, i]) for i, key in enumerate(KEYS)])
    XA, XB = to_x(UA), to_x(UB)
    fA, fB = npv_of(XA) / 1e6, npv_of(XB) / 1e6
    fAB = []
    for i in range(k):
        XABi = XA.copy(); XABi[:, i] = XB[:, i]
        fAB.append(npv_of(XABi) / 1e6)
    fAB = np.array(fAB)
    N = len(fA)
    rng = np.random.default_rng(seed)

    def est(idx):
        a, b, ab = fA[idx], fB[idx], fAB[:, idx]
        V = np.var(np.concatenate([a, b]))
        S1 = np.mean(b * (ab - a), axis=1) / V
        ST = 0.5 * np.mean((a - ab) ** 2, axis=1) / V
        return S1, ST
    S1, ST = est(np.arange(N))
    boots = [est(rng.integers(0, N, N)) for _ in range(n_boot)]
    b1 = np.array([b[0] for b in boots]); bT = np.array([b[1] for b in boots])
    out = {}
    for i, key in enumerate(KEYS):
        out[key] = {"label": P.LABELS[key], "S1": float(S1[i]), "ST": float(ST[i]),
                    "S1_ci": [float(np.percentile(b1[:, i], 2.5)), float(np.percentile(b1[:, i], 97.5))],
                    "ST_ci": [float(np.percentile(bT[:, i], 2.5)), float(np.percentile(bT[:, i], 97.5))]}
    return {"N_base": N, "n_model_runs": int(N * (k + 2)), "indices": out,
            "sum_S1": float(S1.sum())}


# ----------------------------------------------------------------------------
def evppi_binned(npv, theta, nbins=200):
    """EVPPI for a binary invest decision, conditional means by quantile bins."""
    order = np.argsort(theta)
    chunks = np.array_split(npv[order], nbins)
    cond = np.array([c.mean() for c in chunks]); w = np.array([len(c) for c in chunks]) / len(npv)
    return float((w * np.maximum(cond, 0)).sum() - max(npv.mean(), 0))


def value_of_information(X, npv):
    evpi = float(np.maximum(npv, 0).mean() - max(npv.mean(), 0))
    ev = {key: evppi_binned(npv, X[:, i]) for i, key in enumerate(KEYS)}
    return {"evpi_MTHB": evpi, "evppi_MTHB": ev}


def voi_vs_sc_mode(n=120_000, seed=P.SEED + 7, credits=(0.0, 0.5, 1.0)):
    """EVPPI of self-consumption as the campus load prior shifts (mode 0.45-0.90)."""
    rng = np.random.default_rng(seed)
    modes = np.round(np.arange(0.45, 0.901, 0.025), 3)
    base = sample(n, rng)
    U_sc = rng.random(n)
    res = {str(x): [] for x in credits}
    pviab = {str(x): [] for x in credits}
    for mo in modes:
        lo, hi = max(0.2, mo - 0.20), min(1.0, mo + 0.20)
        sc = stats.triang.ppf(U_sc, (mo - lo) / (hi - lo), loc=lo, scale=hi - lo)
        X = base.copy(); X[:, KEYS.index("sc")] = sc
        for x in credits:
            v = npv_of(X, x=x) / 1e6
            res[str(x)].append(evppi_binned(v, sc))
            pviab[str(x)].append(float((v > 0).mean()))
    return {"modes": modes.tolist(), "evppi_sc_MTHB": res, "p_viable": pviab}


# ----------------------------------------------------------------------------
def chance_constrained(n=100_000, seed=P.SEED + 3, alphas=(0.50, 0.10, 0.05)):
    """x_alpha(SC): min credit s.t. P(NPV>=0 | SC) >= 1-alpha, others uncertain."""
    rng = np.random.default_rng(seed)
    X = sample(n, rng)
    scs = np.round(np.linspace(0.30, 1.00, 71), 3)
    out = {str(a): [] for a in alphas}
    for s in scs:
        Xs = X.copy(); Xs[:, KEYS.index("sc")] = s
        dr, kw = to_kwargs(Xs)
        A, C = M.npv_decomposition(disc_rate=dr, **kw)
        with np.errstate(divide="ignore", invalid="ignore"):
            xr = np.where(A >= 0, 0.0, np.where(C > 0, -A / C, np.inf))
        for a in alphas:
            out[str(a)].append(float(np.quantile(xr, 1 - a)))
    # P(viable) as a function of x with SC uncertain
    dr, kw = to_kwargs(X)
    A, C = M.npv_decomposition(disc_rate=dr, **kw)
    xs = np.linspace(0, 3, 61)
    pv = [float(((A + x * C) >= 0).mean()) for x in xs]
    # gross export compensation: present value of credit payments to the institution
    gec = [float(x * C.mean() / 1e6) for x in xs]
    # table of x_alpha at selected SC
    tab = []
    for s in (0.50, 0.55, 0.60, 0.70):
        i = int(np.argmin(np.abs(scs - s)))
        tab.append({"sc": s, **{f"x_{a}": out[str(a)][i] for a in alphas}})
    return {"sc": scs.tolist(), "x_alpha": out, "x_grid": xs.tolist(), "p_viable": pv,
            "gec_MTHB": gec, "mean_C_MTHB_per_THBkWh": float(C.mean() / 1e6), "table": tab}


def main():
    P.RESULTS.mkdir(exist_ok=True)
    res = {"deterministic": deterministic()}
    mc, X, npv, A, C = monte_carlo()
    res["monte_carlo"] = mc
    res["monte_carlo_legacy4"] = monte_carlo_legacy4()
    res["sobol"] = sobol()
    res["voi"] = value_of_information(X, npv)
    res["voi_vs_sc_mode"] = voi_vs_sc_mode()
    res["chance_constrained"] = chance_constrained()
    with open(P.RESULTS / "case_uncertainty.json", "w") as f:
        json.dump(res, f, indent=2)
    d = res["deterministic"]
    print("baseline", {k: round(v, 3) for k, v in d["baseline"].items()})
    print("x*(SC=0.5) =", round(d["xstar_sc50"], 3), " SC_be(x=0) =", round(d["sc_breakeven_x0"], 4))
    print("MC P(NPV>0) =", round(mc["p_npv_pos"], 4), " legacy4:", res["monte_carlo_legacy4"])
    print("Sobol:", {v["label"]: (round(v["S1"], 3), round(v["ST"], 3)) for v in res["sobol"]["indices"].values()})
    print("EVPI", res["voi"]["evpi_MTHB"], "EVPPI", {k: round(v, 4) for k, v in res["voi"]["evppi_MTHB"].items()})
    print("CC table", res["chance_constrained"]["table"])
    return res


if __name__ == "__main__":
    main()
