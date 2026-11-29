"""
pv_model.py - vectorised discounted-cash-flow model of the case-study PV system.

Every input may be a scalar or a NumPy array (one element per Monte Carlo draw).
The model is linear in the export credit x:

    NPV(x) = A + x * C,     C = sum_t E_t (1-SC) g_t / (1+r)^t  > 0

which yields closed-form viability frontiers (Section 2.3 of the paper).
"""
import numpy as np
import params as P


def _arr(v):
    return np.asarray(v, dtype=float)[..., None]   # broadcast against years


def cash_flows(sc=P.SELF_CONSUMPTION, x=P.EXPORT_CREDIT, tariff_mult=1.0,
               capex_mult=1.0, irr_mult=1.0, pr=P.PERFORMANCE_RATIO,
               degr=P.DEGRADATION, om_mult=1.0, escal=P.ESCALATION, perf=1.0):
    """Return (cf0, cf[...,25], energy[...,25], export_pv_factor_inputs).
    perf: performance-retention factor q_t (scalar or length-25 path) multiplying the
    degradation path, E_t = P Y m_Y (PR/PR0) (1 - d)^(t-1) q_t."""
    t = np.arange(1, P.LIFETIME + 1, dtype=float)
    sc, x, tm, cm, im, pr_, d, om, g = map(_arr, (sc, x, tariff_mult, capex_mult,
                                                   irr_mult, pr, degr, om_mult, escal))
    E = (P.CAPACITY_KWP * P.IRRADIATION * im * pr_ * P.AVAILABILITY * 365 * (1 - d) ** (t - 1)
         * np.asarray(perf, dtype=float))
    esc = (1 + g) ** (t - 1)
    rev = (E * sc * P.RETAIL_TARIFF * tm * esc
           + E * (1 - sc) * x * esc
           + E / 1000 * P.EMISSION_FACTOR * P.CARBON_PRICE)
    om_cost = (E * P.OM_RATE + P.STAFF_COST) * om * esc
    cf = rev - om_cost
    cf0 = -P.CAPEX * cm[..., 0]
    exp_energy_esc = E * (1 - sc) * esc            # THB per (THB/kWh of credit)
    return cf0, cf, E, exp_energy_esc, om_cost, rev


def disc(r):
    t = np.arange(1, P.LIFETIME + 1, dtype=float)
    return 1.0 / (1 + _arr(r)) ** t


def npv(disc_rate=P.DISCOUNT_RATE, **kw):
    cf0, cf, *_ = cash_flows(**kw)
    return cf0 + (cf * disc(disc_rate)).sum(-1)


def npv_decomposition(disc_rate=P.DISCOUNT_RATE, **kw):
    """Return (A, C): NPV = A + x*C, evaluated at x = 0."""
    kw = dict(kw); kw["x"] = 0.0
    cf0, cf, E, ex, *_ = cash_flows(**kw)
    D = disc(disc_rate)
    return cf0 + (cf * D).sum(-1), (ex * D).sum(-1)


def irr(cf0, cf, lo=-0.5, hi=1.0, iters=80):
    """Vectorised bisection IRR (cash flows are conventional: one sign change)."""
    cf0 = np.asarray(cf0, float); lo = np.full(cf0.shape, lo); hi = np.full(cf0.shape, hi)
    t = np.arange(1, cf.shape[-1] + 1, dtype=float)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        v = cf0 + (cf / (1 + mid[..., None]) ** t).sum(-1)
        pos = v > 0
        lo = np.where(pos, mid, lo); hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


def metrics(disc_rate=P.DISCOUNT_RATE, **kw):
    cf0, cf, E, ex, om, rev = cash_flows(**kw)
    cf, E, om, rev = (np.atleast_2d(a) for a in (cf, E, om, rev))
    cf0 = float(np.ravel(cf0)[0])
    D = np.atleast_2d(disc(disc_rate))
    out = {
        "npv_MTHB": float(cf0 + (cf * D).sum()) / 1e6,
        "irr_pct": float(np.ravel(irr(np.array([cf0]), cf))[0]) * 100,
        "bcr": float((rev * D).sum() / (-cf0 + (om * D).sum())),
        "lcoe_THB_kWh": float((-cf0 + (om * D).sum()) / (E * D).sum()),
    }
    cum = np.cumsum(cf[0] * D[0]) + cf0
    k = int(np.argmax(cum >= 0)) if (cum >= 0).any() else None
    out["dpb_yr"] = None if k is None else float(k + (-(cum[k] - cf[0, k] * D[0, k])) / (cf[0, k] * D[0, k]))
    cs = np.cumsum(cf[0]) + cf0
    k = int(np.argmax(cs >= 0))
    out["spb_yr"] = float(k + (-(cs[k] - cf[0, k])) / cf[0, k])
    out["year1_yield_kWh_kWp"] = float(E[0, 0] / P.CAPACITY_KWP)
    return out


def legacy_check():
    """With the earlier inputs (5.1 kWh/m2/d, 200 THB/t) the model reproduces the
    earlier repository exactly: NPV 8.3064 M THB, IRR 9.4173 %."""
    keep = (P.IRRADIATION, P.CARBON_PRICE)
    P.IRRADIATION, P.CARBON_PRICE = P.LEGACY_IRRADIATION, P.LEGACY_CARBON_PRICE
    m = metrics()
    P.IRRADIATION, P.CARBON_PRICE = keep
    assert abs(m["npv_MTHB"] - 8.3064) < 1e-3 and abs(m["irr_pct"] - 9.4173) < 1e-3
    return m


if __name__ == "__main__":
    print("legacy:", legacy_check())
    print("main  :", metrics())
