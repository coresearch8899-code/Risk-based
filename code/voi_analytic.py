"""
voi_analytic.py - semi-analytical value of load information and the
tariff-information substitution frontier.

Because NPV = B(theta) + K(theta) [p(theta) SC + x (1 - SC)] and SC is independent
of the other inputs theta,
    E[NPV | SC = s] = a(x) + b(x) s,
    a(x) = E[B] + x E[K],   b(x) = E[K p] - x E[K].
EVPPI_SC(x) = E_s[max(a + b s, 0)] - max(a + b E[s], 0)
is then a one-dimensional integral of a linear function against the SC prior,
evaluated exactly for triangular and uniform priors (piecewise polynomials) and by
adaptive quadrature for Beta priors. Only E[B], E[K], E[Kp] are Monte Carlo
estimates (their standard errors are reported).

Tariff-information frontier:
    x_info(m, C_m) = inf{ x >= 0 : for all x' >= x, a(x') + b(x') E[s] >= 0  and  EVPPI_SC(x') <= C_m }
the smallest credit at which a risk-neutral owner invests without first buying
load data that costs C_m (EVPPI is an upper bound on the value of any real metering
campaign, so this is a sufficient condition for not metering).

Output: results/voi_analytic.json
"""
import json
import numpy as np
from scipy import integrate, stats
import params as P
import pv_model as M
import case_uncertainty as CU

KEYS = CU.KEYS


def moments(n=400_000, seed=P.SEED + 11):
    rng = np.random.default_rng(seed)
    X = CU.sample(n, rng)
    dr, kw = CU.to_kwargs(X)
    kw = dict(kw); tm = kw.pop("tariff_mult"); kw.pop("sc")
    # B: NPV at SC = 0, x = 0 ; K: PV of escalated energy (C at SC = 0)
    B, K = M.npv_decomposition(disc_rate=dr, sc=0.0, tariff_mult=tm, **kw)
    # NPV at SC = 1, x = 0 equals B + K p
    A1, _ = M.npv_decomposition(disc_rate=dr, sc=1.0, tariff_mult=tm, **kw)
    Kp = A1 - B
    se = lambda v: float(v.std() / np.sqrt(len(v)) / 1e6)
    return {"EB": float(B.mean() / 1e6), "EK": float(K.mean() / 1e6), "EKp": float(Kp.mean() / 1e6),
            "se_EB": se(B), "se_EK": se(K), "se_EKp": se(Kp)}


# ----------------------------------------------------------------- priors
def tri(mode, half=0.20, lo_clip=0.20, hi_clip=1.0):
    lo, hi = max(lo_clip, mode - half), min(hi_clip, mode + half)
    return ("tri", lo, mode, hi)


def prior_mean(pr):
    if pr[0] == "tri":
        return (pr[1] + pr[2] + pr[3]) / 3
    if pr[0] == "unif":
        return (pr[1] + pr[2]) / 2
    return pr[1] / (pr[1] + pr[2])


def _int_lin_times_lin(a, b, c0, c1, s0, s1):
    """integral over [s0,s1] of (a + b s)(c0 + c1 s) ds, exact."""
    if s1 <= s0:
        return 0.0
    F = lambda s: a * c0 * s + (a * c1 + b * c0) * s ** 2 / 2 + b * c1 * s ** 3 / 3
    return F(s1) - F(s0)


def e_pos(a, b, pr):
    """E[max(a + b s, 0)] under prior pr, exact for tri / unif."""
    if pr[0] in ("tri", "unif"):
        if pr[0] == "tri":
            lo, mo, hi = pr[1:]
            h = 2 / (hi - lo)
            pieces = [(lo, mo, -h * lo / (mo - lo), h / (mo - lo)),        # rising: h (s-lo)/(mo-lo)
                      (mo, hi, h * hi / (hi - mo), -h / (hi - mo))]        # falling: h (hi-s)/(hi-mo)
        else:
            lo, hi = pr[1:]
            pieces = [(lo, hi, 1 / (hi - lo), 0.0)]
        if abs(b) < 1e-15:
            return max(a, 0.0)
        root = -a / b
        tot = 0.0
        for s0, s1, c0, c1 in pieces:
            if s1 - s0 < 1e-12:
                continue
            if b > 0:
                s0 = max(s0, root)
            else:
                s1 = min(s1, root)
            tot += _int_lin_times_lin(a, b, c0, c1, s0, s1)
        return tot
    al, be = pr[1], pr[2]
    f = lambda s: max(a + b * s, 0.0) * stats.beta.pdf(s, al, be)
    return integrate.quad(f, 0, 1, limit=200)[0]


def evppi(x, pr, mom):
    a = mom["EB"] + x * mom["EK"]
    b = mom["EKp"] - x * mom["EK"]
    return max(0.0, e_pos(a, b, pr) - max(a + b * prior_mean(pr), 0.0)), a + b * prior_mean(pr)


def main():
    mom = moments()
    modes = np.round(np.arange(0.45, 0.901, 0.005), 3)
    credits = (0.0, 0.25, 0.5, 1.0)
    curves = {str(x): [evppi(x, tri(m), mom)[0] for m in modes] for x in credits}
    # validation against the Monte Carlo binning estimator (case_uncertainty.voi_vs_sc_mode)
    bin_res = json.load(open(P.RESULTS / "case_uncertainty.json"))["voi_vs_sc_mode"]
    check = []
    for xk in ("0.0", "0.5", "1.0"):
        for m, eb in zip(bin_res["modes"], bin_res["evppi_sc_MTHB"][xk]):
            check.append(abs(evppi(float(xk), tri(m), mom)[0] - max(eb, 0)))
    # tariff-information frontier: smallest x such that the conditions hold for x and
    # for every larger credit on the grid (EVPPI need not be monotone in x)
    xs = np.round(np.arange(0, 3.0001, 0.005), 3)
    costs = (0.05, 0.25, 1.0)                       # M THB, illustrative metering/data costs
    frontier = {}
    for cm in costs:
        row = []
        for m in modes:
            ok = np.array([(lambda r: r[1] >= 0 and r[0] <= cm)(evppi(x, tri(m), mom)) for x in xs])
            bad = np.where(~ok)[0]
            if len(bad) == 0:
                row.append(0.0)
            elif bad[-1] == len(xs) - 1:
                row.append(np.nan)
            else:
                row.append(float(xs[bad[-1] + 1]))
        frontier[str(cm)] = row
    # unified reliability-information frontier (alpha = 0.05, C_m = 0.25 M THB):
    # x_joint = max{x_alpha(prior), x_info(C_m)}, checked against retail parity
    # x_alpha uses the main Monte Carlo sample (results/mc_draws.npz); SC draws are mapped to each
    # prior mode through their uniform ranks, so the mode-0.70 value equals the main-case credit exactly
    from scipy import stats as _st
    Xb = np.load(P.RESULTS / "mc_draws.npz")["X"]
    dr, kw = CU.to_kwargs(Xb); kw = dict(kw); sc_main = kw.pop("sc")
    A0, K0 = M.npv_decomposition(disc_rate=dr, sc=0.0, **kw)     # B and K per draw (x = 0, SC = 0)
    A1, _ = M.npv_decomposition(disc_rate=dr, sc=1.0, **kw)      # B + K p
    Bd, Kd, Kpd = A0, K0, A1 - A0
    _, lo0, mo0, hi0 = tri(0.70)
    Us = _st.triang.cdf(sc_main, (mo0 - lo0) / (hi0 - lo0), loc=lo0, scale=hi0 - lo0)
    xa = {"0.20": [], "0.10": [], "0.05": [], "0.01": []}
    for m in modes:
        _, lo, mo, hi = tri(m)
        s = _st.triang.ppf(Us, (mo - lo) / (hi - lo), loc=lo, scale=hi - lo)
        A = Bd + Kpd * s; C = Kd * (1 - s)
        xr = np.where(A >= 0, 0.0, -A / C)
        for a in xa:
            xa[a].append(float(np.quantile(xr, 1 - float(a))))
    joint = {}
    for a in xa:
        for cm in costs:
            xin = np.array(frontier[str(cm)], float)
            joint[f"{a}_{cm}"] = [float(max(u, v)) if np.isfinite(v) else np.nan for u, v in zip(xa[a], xin)]
    # regime analysis: share of prior modes at which the information condition binds (x_info > x_alpha)
    regime = {f"{a}_{cm}": float(np.mean([np.isfinite(v) and v > u + 1e-9 for u, v in
                                          zip(xa[a], np.array(frontier[str(cm)], float))]))
              for a in xa for cm in costs}
    # break-even (expected NPV = 0) credit for each prior mode, for reference
    xbe = []
    for m in modes:
        s = prior_mean(tri(m))
        num = -(mom["EB"] + mom["EKp"] * s); den = mom["EK"] * (1 - s)
        xbe.append(max(0.0, num / den))
    # closed-form frontier slope check: x~*(SC) = (-B/K - p SC)/(1 - SC)
    B_K, p = mom["EB"] / mom["EK"], mom["EKp"] / mom["EK"]
    out = {"moments": mom, "modes": modes.tolist(), "evppi_MTHB": curves,
           "max_abs_diff_vs_binning_MTHB": float(max(check)), "mean_abs_diff_vs_binning_MTHB": float(np.mean(check)),
           "frontier_costs_MTHB": list(costs), "x_info": frontier, "x_breakeven_expected": xbe,
           "x_alpha_by_mode": xa, "x_joint": joint, "info_binding_share": regime, "retail_tariff": P.RETAIL_TARIFF,
           "joint_exceeds_retail": bool(np.nanmax([np.nanmax(v) for v in joint.values()]) > P.RETAIL_TARIFF),
           "peak": {k: {"evppi": float(max(v)), "mode": float(modes[int(np.argmax(v))])} for k, v in curves.items()},
           "B_over_K": B_K, "p_eff": p,
           "dxstar_dSC_at_0.5": float((-B_K - p) / (1 - 0.5) ** 2)}
    json.dump(out, open(P.RESULTS / "voi_analytic.json", "w"), indent=2)
    print({k: v for k, v in out.items() if k in ("moments", "max_abs_diff_vs_binning_MTHB",
                                                 "mean_abs_diff_vs_binning_MTHB", "peak", "B_over_K", "p_eff")})
    for cm in costs:
        f = np.array(frontier[str(cm)])
        print(f"C_m={cm}: x_info at modes 0.50/0.55/0.60/0.70:",
              [None if np.isnan(f[np.argmin(abs(modes - m))]) else f[np.argmin(abs(modes - m))] for m in (0.5, 0.55, 0.6, 0.7)])


if __name__ == "__main__":
    main()
