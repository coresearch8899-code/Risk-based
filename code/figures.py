"""
figures.py - all manuscript and supplementary figures (1000-dpi PNG + vector PDF).
Widths: single 90 mm, 1.5-column 140 mm, double 190 mm. Panels labelled (a), (b).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
from scipy import stats
import params as P

DPI = 1000
MM = 1 / 25.4
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
BLUE_D, RED_D = "#1757ac", "#c93a3b"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.4, "pdf.fonttype": 42,
    "savefig.dpi": DPI, "figure.dpi": 150,
})
R = P.RESULTS


def _load():
    g = {}
    for k, f in (("CU", "case_uncertainty.json"), ("VA", "voi_analytic.json"), ("RB", "robustness.json"),
                 ("CE", "coc_equivalence.json"), ("OD", "open/open_data_summary.json"),
                 ("CS", "case/crru_sc.json")):
        p = R / f
        g[k] = json.load(open(p)) if p.exists() else None
    return g


G = _load()


def label(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            color=INK, va="bottom", ha="left")


def save(fig, name):
    P.FIGURES.mkdir(exist_ok=True)
    fig.savefig(P.FIGURES / f"{name}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(P.FIGURES / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------------------
def fig1_framework():
    fig, ax = plt.subplots(figsize=(190 * MM, 86 * MM))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc=fc, ec=AXIS, lw=0.6))
        ax.text(x + 1.2, y + h - 1.6, title, fontsize=7.2, fontweight="bold", color=INK, va="top")
        ax.text(x + 1.2, y + h - 4.6, body, fontsize=6.4, color=INK2, va="top", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2, mutation_scale=7))
    ta, tb, tc = "#eef5fd", "#fef1ea", "#e8f7f3"
    box(1, 26, 27, 18, "Metered and open data",
        "AMR load 2025; bills; PV monitoring\nPVGIS-ERA5; NASA POWER\nCU-BEMS; TGO carbon; WDI", tb)
    box(1, 2, 27, 18, "Case-study cash-flow model",
        "501.1 kWp rooftop PV, Chiang Rai\nNPV = B + K[p SC + x(1 − SC)]\n= A(SC) + x C(SC)", ta)
    box(36, 34, 27, 10.5, "Closed-form frontier",
        "x*(SC) = max{0, −A/C}, 0 ≤ SC < 1\nslope dx*/dSC in closed form", ta)
    box(36, 21.5, 27, 10.5, "Uncertainty and AMR-informed SC",
        "9-input Monte Carlo, Sobol S1/ST\nSC priors vs AMR-informed SC", ta)
    box(36, 2, 27, 17, "Value of load information",
        "semi-analytical EVPPI on SC\ntariff–information frontier\nx_info(prior, metering cost)", tc)
    box(71, 27.5, 28, 17, "Reliability-targeted net billing",
        "x_α: P(NPV ≥ 0) ≥ 1 − α\nreliability–compensation trade-off\ndistributionally robust x_α", tc)
    box(71, 4, 28, 19, "Capacity and cost of capital",
        "capacity frontier; x_crit\nperformance paths q_t\nx_eq(Δr): credit offsetting Δr", tc)
    arrow(28.6, 35, 35.6, 27); arrow(14.5, 25.6, 14.5, 20.6)
    arrow(28.6, 14, 35.6, 38); arrow(28.6, 11, 35.6, 26); arrow(28.6, 8, 35.6, 9)
    arrow(63.6, 39, 70.6, 37); arrow(63.6, 27, 70.6, 33); arrow(63.6, 10, 70.6, 12)
    ax.plot([28.6, 32, 32, 67.5], [4, 4, 0.8, 0.8], color=INK2, lw=0.8)
    ax.plot([67.5, 67.5], [0.8, 7], color=INK2, lw=0.8); arrow(67.4, 7, 70.6, 7)
    save(fig, "Fig1_framework")


def fig2_cashflow():
    d = np.load(R / "cashflow.npz"); CU = G["CU"]
    yrs = np.arange(1, 26)
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 62 * MM), gridspec_kw={"wspace": 0.28})
    ax = axs[0]; w = 0.38
    ax.bar(yrs - w / 2, d["rev"].ravel() / 1e6, w, color=C1, label="Revenue", edgecolor="white", linewidth=0.3)
    ax.bar(yrs + w / 2, d["om"].ravel() / 1e6, w, color=C2, label="O&M cost", edgecolor="white", linewidth=0.3)
    ax.plot(yrs, d["cf"].ravel() / 1e6, color=INK, lw=1.2, marker="o", ms=2.2, label="Net cash flow")
    ax.set_xlabel("Project year"); ax.set_ylabel("Annual amount (M THB)")
    ax.set_xlim(0.2, 25.8); ax.set_ylim(0, 4.2); ax.legend(loc="upper left", ncol=3)
    label(ax, "a")
    ax = axs[1]; cum = d["cum"] / 1e6
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.plot(np.arange(0, 26), cum, color=C1, lw=1.6)
    ax.fill_between(np.arange(0, 26), cum, 0, where=cum < 0, color=RED_D, alpha=0.10, lw=0)
    ax.fill_between(np.arange(0, 26), cum, 0, where=cum >= 0, color=C1, alpha=0.12, lw=0)
    dpb = CU["deterministic"]["baseline"]["dpb_yr"]
    ax.axvline(dpb, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.text(dpb - 0.4, -20, f"Discounted payback\n{dpb:.1f} yr", fontsize=6.6, color=INK2, ha="right")
    ax.annotate(f"NPV = {cum[-1]:.2f} M THB", xy=(25, cum[-1]), xytext=(18.6, -8.5),
                fontsize=6.8, color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    ax.set_xlabel("Project year"); ax.set_ylabel("Cumulative discounted cash flow (M THB)")
    ax.set_xlim(0, 25.5); label(ax, "b")
    save(fig, "Fig2_cashflow")


def fig3_frontier():
    m = np.load(R / "npv_map.npz"); CU = G["CU"]; cc = CU["chance_constrained"]
    cmap = LinearSegmentedColormap.from_list("div", [RED_D, "#f3b5b5", "#efefef", "#9dc8f7", BLUE_D])
    fig, ax = plt.subplots(figsize=(140 * MM, 92 * MM))
    sc, xs, Z = m["sc"], m["x"], m["npv"]; sel = sc <= 0.95
    im = ax.pcolormesh(xs, sc[sel] * 100, Z[sel], cmap=cmap, shading="auto",
                       norm=TwoSlopeNorm(vcenter=0, vmin=-14, vmax=26), rasterized=True)
    cs = ax.contour(xs, sc[sel] * 100, Z[sel], levels=[-10, -5, 5, 10, 15, 20], colors="white", linewidths=0.4)
    ax.clabel(cs, fmt="%d", fontsize=5.6, colors=INK2)
    scc = np.array(cc["sc"]) * 100
    for a, lab, col, ls in (("0.5", "Median-viable credit (P = 50 %)", INK, "-"),
                            ("0.1", "Chance-constrained, P(NPV ≥ 0) = 90 %", C2, (0, (4, 1.5))),
                            ("0.05", "Chance-constrained, P(NPV ≥ 0) = 95 %", C2, "-")):
        xa = np.array(cc["x_alpha"][a], float)
        pos = np.isfinite(xa) & (xa > 0) & (xa <= 3.2)
        i0 = int(np.argmax((xa == 0) & (scc > 30)))
        ax.plot(np.append(xa[pos], 0.0), np.append(scc[pos], scc[i0]), color=col, ls=ls, lw=1.5, label=lab)
    xd = m["xstar"]; ok = (xd > 0) & (xd <= 3)
    ax.plot(np.append(xd[ok], 0), np.append(sc[ok] * 100, CU["deterministic"]["sc_breakeven_x0"] * 100),
            color="white", lw=0.9, ls=(0, (1, 1.2)), label="Deterministic frontier x*(SC)")
    ax.plot(0, 70, marker="o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=5)
    ax.annotate("Design case\n(SC 70 %, x = 0)", xy=(0, 70), xytext=(0.25, 78), fontsize=6.6, color=INK,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    ax.set_xlabel("Export credit x (THB/kWh)"); ax.set_ylabel("Self-consumption ratio SC (%)")
    ax.set_xlim(0, 3.0); ax.set_ylim(30, 95); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("Deterministic NPV (M THB)"); cb.outline.set_linewidth(0.4)
    ax.legend(loc="lower right", handlelength=2.6, facecolor="#d9d9d9", frameon=True, edgecolor="none", framealpha=0.9)
    save(fig, "Fig5_viability_frontier")


def fig4_sobol_mc():
    CU = G["CU"]; so = CU["sobol"]["indices"]; keys = sorted(so, key=lambda k: so[k]["ST"])
    npv = np.load(R / "mc_draws.npz")["npv"]
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.1]})
    ax = axs[0]; y = np.arange(len(keys)); h = 0.36
    for off, idx, col, lab in ((h / 2, "S1", C1, "First order S$_1$"), (-h / 2, "ST", C2, "Total order S$_T$")):
        v = np.array([so[k][idx] for k in keys]); ci = np.array([so[k][idx + "_ci"] for k in keys])
        ax.barh(y + off, v, h, color=col, label=lab, edgecolor="white", linewidth=0.3)
        ax.errorbar(v, y + off, xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor=INK, elinewidth=0.5, capsize=1)
    ax.set_yticks(y); ax.set_yticklabels([so[k]["label"] for k in keys])
    ax.set_xlabel("Sobol sensitivity index of NPV"); ax.set_xlim(0, 0.5)
    ax.legend(loc="lower right"); ax.grid(axis="y", visible=False); label(ax, "a", x=-0.52)
    ax = axs[1]; bins = np.linspace(-17, 28, 91); mc = CU["monte_carlo"]
    ax.hist(npv[npv < 0], bins=bins, color=RED_D, alpha=0.85, label="NPV < 0", edgecolor="white", linewidth=0.2)
    ax.hist(npv[npv >= 0], bins=bins, color=C1, alpha=0.9, label="NPV ≥ 0", edgecolor="white", linewidth=0.2)
    for p, ls in (("5", (0, (2, 2))), ("50", "-"), ("95", (0, (2, 2)))):
        ax.axvline(mc["npv_pct"][p], color=INK, lw=0.7, ls=ls)
        ax.text(mc["npv_pct"][p] + 0.4, ax.get_ylim()[1] * 0.97, f"P{p}", fontsize=6.2, color=INK2, va="top")
    ax.text(1.0, 0.80, f"P(NPV > 0) = {mc['p_npv_pos'] * 100:.1f} %\nCVaR$_{{5\\%}}$ = {mc['cvar5_npv']:.2f} M THB\n"
            f"n = {mc['n']:,} draws", transform=ax.transAxes, ha="right", va="top", fontsize=6.6, color=INK)
    ax.set_xlabel("NPV (M THB)"); ax.set_ylabel("Number of draws"); ax.legend(loc="upper left"); label(ax, "b")
    save(fig, "Fig4_sobol_montecarlo")


def fig5_empirical_sc():
    cur = pd.read_csv(R / "open" / "sc_vs_pv_to_load_ratio.csv"); S = G["OD"]["sc_curve"]
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), gridspec_kw={"wspace": 0.28})
    ax = axs[0]
    fr = pd.read_csv(R / "case" / "crru_capacity_frontier.csv"); CS = G["CS"]
    ax.fill_between(fr.rho, fr.SC_min * 100, fr.SC_max * 100, color=INK, alpha=0.12, lw=0)
    ax.plot(fr.rho, fr.SC_mean * 100, color=INK, lw=1.8, label="Case-study campus, 2025 AMR load")
    ax.plot(cur.pv_to_load_ratio, cur.SC * 100, color=C1, lw=1.5, label="CU-BEMS building, all days")
    ax.plot(cur.pv_to_load_ratio, cur.SC_weekdays * 100, color=C3, lw=1.1, ls=(0, (4, 1.5)), label="CU-BEMS, weekdays")
    ax.plot(cur.pv_to_load_ratio, cur.SC_weekends * 100, color=C2, lw=1.1, ls=(0, (1.5, 1.5)), label="CU-BEMS, weekends")
    rho0 = float(np.mean(CS["rho_range"]))
    ax.plot(rho0, CS["SC_lower_bound"] * 100, "o", ms=5, mfc="white", mec=INK, mew=1.1, zorder=5)
    ax.annotate(f"Installed 501 kWp\nSC ≥ {CS['SC_lower_bound'] * 100:.1f} %", xy=(rho0, CS["SC_lower_bound"] * 100),
                xytext=(1.05, 86), fontsize=6.4, color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    be = G["CU"]["deterministic"]["sc_breakeven_x0"]
    for sc, lab, va, dy in ((0.70, "design SC 70 %", "bottom", 1.0), (be, f"break-even SC {be * 100:.1f} %", "top", -1.0)):
        ax.axhline(sc * 100, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.text(1.98, sc * 100 + dy, lab, fontsize=6.2, color=INK2, ha="right", va=va)
    ax.set_xlabel("Annual PV generation / annual load (ρ)"); ax.set_ylabel("Self-consumption ratio SC (%)")
    ax.set_xlim(0, 2.0); ax.set_ylim(0, 102); ax.legend(loc="lower left", fontsize=6.3); label(ax, "a")
    ax = axs[1]; s = np.linspace(0.3, 1.0, 400)
    m, sd = 0.70, 0.0816; k = m * (1 - m) / sd ** 2 - 1
    ax.plot(s * 100, stats.triang.pdf(s, 0.5, loc=0.5, scale=0.4) / 100, color=C1, lw=1.6, label="Triangular (main)")
    ax.plot(s * 100, stats.uniform.pdf(s, 0.5, 0.4) / 100, color=C2, lw=1.2, label="Uniform")
    ax.plot(s * 100, stats.beta.pdf(s, m * k, (1 - m) * k) / 100, color=C3, lw=1.2, ls=(0, (4, 1.5)), label="Beta, same mean and SD")
    rng = np.random.default_rng(1); rho = np.exp(np.log(0.62) + 0.35 * rng.standard_normal(200_000))
    emp = np.interp(rho, cur.pv_to_load_ratio, cur.SC) * 100
    ax.hist(emp, bins=np.linspace(30, 100, 71), density=True, histtype="step", color=C4, lw=1.1,
            label="Empirically informed (CU-BEMS curve)")
    ax.axvline(be * 100, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.axvspan(CS["SC_lower_bound"] * 100, 100, color=INK, alpha=0.18, lw=0, label="AMR-informed campus SC (2025)")
    ax.set_xlabel("Self-consumption ratio SC (%)"); ax.set_ylabel("Probability density (per %)")
    ax.set_xlim(30, 100); ax.set_ylim(0, 0.082); ax.legend(loc="upper left", fontsize=6.3, ncol=2); label(ax, "b")
    save(fig, "Fig3_empirical_self_consumption")


def fig6_voi():
    VA, CU = G["VA"], G["CU"]
    modes = np.array(VA["modes"]) * 100
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), gridspec_kw={"wspace": 0.30})
    ax = axs[0]
    cols = {"0.0": C1, "0.25": C3, "0.5": C2, "1.0": C4}
    for k, col in cols.items():
        ax.plot(modes, VA["evppi_MTHB"][k], color=col, lw=1.4, label=f"x = {float(k):.2f} THB/kWh")
    vb = CU["voi_vs_sc_mode"]
    for k in ("0.0", "0.5", "1.0"):
        ax.plot(np.array(vb["modes"]) * 100, np.clip(vb["evppi_sc_MTHB"][k], 0, None), "o", ms=2.6, mfc="white",
                mec=cols[k], mew=0.8)
    ax.plot([], [], "o", ms=2.6, mfc="white", mec=INK2, mew=0.8, label="Monte Carlo binning check")
    ax.set_xlabel("Most likely self-consumption ratio (%)"); ax.set_ylabel("EVPPI of self-consumption (M THB)")
    ax.set_ylim(0, 1.9); ax.legend(loc="upper right")
    ax2 = ax.secondary_yaxis("right", functions=(lambda v: v / (P.CAPEX / 1e6) * 100, lambda p: p * P.CAPEX / 1e6 / 100))
    ax2.set_ylabel("% of capital cost", color=INK2); ax2.tick_params(colors=INK2)
    ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(AXIS)
    label(ax, "a")
    ax = axs[1]
    ax.plot(modes, VA["x_breakeven_expected"], color=INK, lw=1.0, ls=(0, (3, 2)), label="Expected-NPV break-even credit")
    for cm, col in zip(VA["frontier_costs_MTHB"], (C1, C2, C3)):
        ax.plot(modes, VA["x_info"][str(cm)], color=col, lw=1.3, label=f"x_info, metering cost {cm:g} M THB")
    ax.plot(modes, VA["x_alpha_by_mode"]["0.05"], color=C4, lw=1.1, ls=(0, (4, 1.5)), label="x_0.05 (95 % viable)")
    ax.plot(modes, VA["x_joint"]["0.05_0.25"], color=INK, lw=2.0, alpha=0.85,
            label="Unified frontier: max{x_0.05, x_info(0.25)}")
    ax.set_xlabel("Most likely self-consumption ratio (%)")
    ax.set_ylabel("Export credit (THB/kWh)"); ax.set_ylim(0, 3.6); ax.legend(loc="upper right", fontsize=6.2)
    label(ax, "b")
    save(fig, "Fig7_value_of_information")


def fig7_reliability():
    CU, RB = G["CU"], G["RB"]; cc = CU["chance_constrained"]
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 66 * MM), gridspec_kw={"wspace": 0.32})
    ax = axs[0]
    gec, pv, xg = np.array(cc["gec_MTHB"]), np.array(cc["p_viable"]) * 100, np.array(cc["x_grid"])
    ax.plot(gec, pv, color=C1, lw=1.6)
    for x in (0.25, 0.5, 1.0, 1.5, 2.0):
        i = int(np.argmin(abs(xg - x)))
        ax.plot(gec[i], pv[i], "o", ms=3.5, color=C1, mec="white", mew=0.6)
        up = x in (1.0,)
        ax.text(gec[i] + (-0.15 if up else 0.15), pv[i] + (0.3 if up else -0.6), f"x = {x:g}", fontsize=6.3,
                color=INK, va="bottom" if up else "top", ha="right" if up else "left")
    ax.axhline(95, color=INK2, lw=0.6, ls=(0, (3, 2))); ax.axhline(99, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel("Gross export compensation, present value (M THB)")
    i2 = int(np.argmin(abs(xg - 2.0)))
    ax.set_ylabel("Probability of NPV ≥ 0 (%)"); ax.set_xlim(0, gec[i2] * 1.15); ax.set_ylim(84, 100.5)
    label(ax, "a")
    ax = axs[1]
    kinds = ["triangular", "beta", "correlated", "empirical", "uniform"]
    names = ["Triangular\n(main)", "Beta", "Correlated\ninputs", "Empirically\ninformed", "Uniform"]
    y = np.arange(len(kinds)); h = 0.36
    v10 = [RB["distributional"][k]["x_0.10"] for k in kinds]; v05 = [RB["distributional"][k]["x_0.05"] for k in kinds]
    ax.barh(y + h / 2, v10, h, color=C3, label="90 % viable (x$_{0.10}$)", edgecolor="white")
    ax.barh(y - h / 2, v05, h, color=C2, label="95 % viable (x$_{0.05}$)", edgecolor="white")
    for yi, a, b in zip(y, v10, v05):
        ax.text(a + 0.02, yi + h / 2, f"{a:.2f}", va="center", fontsize=6.2, color=INK)
        ax.text(b + 0.02, yi - h / 2, f"{b:.2f}", va="center", fontsize=6.2, color=INK)
    ax.axvline(RB["robust"]["x_0.05"], color=C2, lw=0.8, ls=(0, (3, 2)))
    ax.text(RB["robust"]["x_0.05"] + 0.03, -0.62, f"robust x$_{{0.05}}$ = {RB['robust']['x_0.05']:.2f}",
            fontsize=6.3, color=INK, va="center")
    ax.set_yticks(y); ax.set_yticklabels(names); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Reliability-targeted export credit (THB/kWh)"); ax.set_xlim(0, 1.6); ax.set_ylim(-0.85, len(kinds) - 0.4)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2); label(ax, "b", x=-0.25, y=1.10)
    save(fig, "Fig6_reliability_robustness")


def fig8_coc():
    CE = G["CE"]; dr = np.array(CE["dr"]) * 100
    fig, ax = plt.subplots(figsize=(140 * MM, 80 * MM))
    for sc, col in (("0.7", C1), ("0.5", C2)):
        ax.plot(dr, CE["curves"][sc], color=col, lw=1.6, label=f"SC = {float(sc) * 100:.0f} %")
    ax.axhline(CE["retail_tariff"], color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.text(0.1, CE["retail_tariff"] + 0.1, f"Retail tariff {CE['retail_tariff']:.2f} THB/kWh", fontsize=6.4, color=INK2)
    for r in CE["lending_spreads_2023"]:
        if r["spread_vs_TH_pp"] <= 0:
            continue
        ax.axvline(r["spread_vs_TH_pp"], color=AXIS, lw=0.6)
        left = r["country"] != "Vietnam"
        ax.text(r["spread_vs_TH_pp"] + (-0.06 if left else 0.06), 2.6, f"{r['country']} +{r['spread_vs_TH_pp']:.1f} pp",
                fontsize=6.0, color=INK2, va="bottom", ha="right" if left else "left", rotation=90)
    ax.set_xlabel("Increase in cost of capital Δr (percentage points)")
    ax.set_ylabel("Offsetting export credit x$_{eq}$ (THB/kWh)")
    ax.set_xlim(0, 5.6); ax.set_ylim(0, 6.2); ax.legend(loc="upper left")
    save(fig, "Fig9_cost_of_capital_equivalence")


def fig8_capacity():
    fr = pd.read_csv(R / "case" / "crru_capacity_frontier.csv")
    ct = pd.read_csv(R / "case" / "capacity_tou_frontier.csv")
    CT = json.load(open(R / "case" / "capacity_tou.json")); xc = CT["expansion_threshold"]["x_crit"]
    mw, mt = fr.kWp / 1000, ct.kWp / 1000
    fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 62 * MM), gridspec_kw={"wspace": 0.36})
    ax = axs[0]
    ax.fill_between(mw, fr.SC_min * 100, fr.SC_max * 100, color=C1, alpha=0.18, lw=0, label="SC, range over weather years")
    ax.plot(mw, fr.SC_min * 100, color=C1, lw=1.6, label="SC, lowest weather year")
    ax.plot(mt, ct.sigma * 100, color=C2, lw=1.4, label="Marginal self-consumed share σ")
    ax.axvline(0.5011, color=AXIS, lw=0.7); ax.text(0.58, 4, "installed", fontsize=6.0, color=INK2, rotation=90, va="bottom")
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("Share of PV output (%)")
    ax.set_xlim(0, 8); ax.set_ylim(0, 103)
    ax.legend(loc="upper right", fontsize=5.8, handlelength=1.4, borderaxespad=0.2); label(ax, "a", x=-0.22)
    ax = axs[1]
    names = {"A": ("(A)", C1, "-"), "B": ("(B)", C2, "-"), "C": ("(C)", C3, (0, (3, 1.5)))}
    for s, (lab, col, ls) in names.items():
        ax.plot(mt, ct[f"pviable_{s}"] * 100, color=col, lw=1.5, ls=ls,
                label=f"{lab} {CT['scenarios'][s]['P_max95_kWp'] / 1000:.2f}")
    ax.axhline(95, color=INK, lw=0.8, ls=(0, (3, 2))); ax.text(7.9, 96.5, "95 %", fontsize=6.0, color=INK2, ha="right")
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("P(NPV ≥ 0), no export credit (%)")
    ax.set_xlim(0, 8); ax.set_ylim(0, 103)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.40), fontsize=5.8, title="95 % limit\n(MWp)", title_fontsize=5.8,
              handlelength=1.4, borderaxespad=0.2)
    label(ax, "b", x=-0.22)
    ax = axs[2]
    cols = {0.0: C1, 1.0: C3, 2.0: C2, 2.5: C4}
    for x, col in cols.items():
        y = ct["A_B"] + x * ct["C_B"]
        ax.plot(mt, y, color=col, lw=1.5, label=f"{x:.1f}" + (" (> x_crit)" if x > xc else ""))
        i = int(y.idxmax())
        if i < len(y) - 1:
            ax.plot(mt[i], y[i], "o", ms=4, color=col, mec="white", mew=0.7, zorder=4)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("Project NPV, TOU energy (M THB)")
    ax.set_xlim(0, 8)
    ax.legend(loc="lower left", fontsize=5.8, title=f"Credit (THB/kWh)\nx_crit = {xc:.2f}", title_fontsize=5.8,
              handlelength=1.6, borderaxespad=0.2)
    label(ax, "c", x=-0.22)
    save(fig, "Fig8_capacity_frontier")


def figS4_dimensionless():
    sc = np.linspace(0, 0.99, 300)
    fig, ax = plt.subplots(figsize=(140 * MM, 74 * MM))
    taus = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    cols = ["#9dc8f7", "#6aabf1", C1, "#1b64be", BLUE_D, "#0e3d7e"]
    for t, col in zip(taus, cols):
        eta = np.maximum(0, (t - sc) / (1 - sc))
        ax.plot(sc * 100, eta, color=col, lw=1.4, label=f"τ = {t:.1f}")
    t0 = G["CU"]["deterministic"]["sc_breakeven_x0"]
    ax.plot(sc * 100, np.maximum(0, (t0 - sc) / (1 - sc)), color=C2, lw=1.8, label=f"case study, τ = {t0:.3f}")
    ax.axhline(1, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(1, 1.02, "credit at retail parity (η = 1)", fontsize=6.3, color=INK2, va="bottom")
    ax.set_xlabel("Self-consumption ratio SC (%)"); ax.set_ylabel("Normalised break-even credit η* = x*/p")
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.42); ax.legend(loc="upper right", ncol=4, fontsize=6.3)
    save(fig, "FigS2_dimensionless_frontier")


def figS1_tornado():
    t = G["CU"]["deterministic"]["tornado"]; base = G["CU"]["deterministic"]["baseline"]["npv_MTHB"]
    t = sorted(t, key=lambda d: abs(d["hi"] - d["lo"]))
    fig, ax = plt.subplots(figsize=(140 * MM, 62 * MM)); y = np.arange(len(t))
    for yi, d in zip(y, t):
        lo, hi = min(d["lo"], d["hi"]), max(d["lo"], d["hi"])
        ax.barh(yi, base - lo, 0.55, left=lo, color=C2, edgecolor="white")
        ax.barh(yi, hi - base, 0.55, left=base, color=C1, edgecolor="white")
    ax.axvline(base, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([d["var"] for d in t]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("NPV (M THB), each input varied by ±20 % with others at baseline")
    save(fig, "FigS3_tornado")


def figS2_convergence():
    c = G["CU"]["monte_carlo"]["convergence"]
    n = np.array([d["n"] for d in c]); p = np.array([d["p"] for d in c]) * 100
    se = np.sqrt(p / 100 * (1 - p / 100) / n) * 100
    fig, ax = plt.subplots(figsize=(90 * MM, 60 * MM))
    ax.fill_between(n, p - 1.96 * se, p + 1.96 * se, color=C1, alpha=0.15, lw=0)
    ax.plot(n, p, color=C1); ax.set_xscale("log")
    ax.set_xlabel("Number of Monte Carlo draws"); ax.set_ylabel("P(NPV > 0) (%)")
    save(fig, "FigS4_mc_convergence")


def figS3_solar():
    ann = pd.read_csv(R / "open" / "nasapower_annual_ghi.csv")
    fig, ax = plt.subplots(figsize=(90 * MM, 60 * MM))
    ax.plot(ann.iloc[:, 0], ann.iloc[:, 1], color=C1, marker="o", ms=2.5)
    ax.axhline(ann.iloc[:, 1].mean(), color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.axhline(P.LEGACY_IRRADIATION, color=C2, lw=0.8)
    ax.text(2001.3, P.LEGACY_IRRADIATION + 0.01, "earlier design value 5.1", fontsize=6.2, color=INK, va="bottom")
    ax.set_xlabel("Year"); ax.set_ylabel("Mean daily GHI (kWh m$^{-2}$ d$^{-1}$)")
    save(fig, "FigS1_nasa_power_ghi")


def figS5_realised_yield():
    p = R / "case" / "pv_monitoring.json"
    if not p.exists():
        return
    PMj = json.load(open(p)); by = pd.read_csv(R / "case" / "pv_monitoring_building_years.csv")
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 78 * MM), gridspec_kw={"wspace": 0.28, "width_ratios": [1.15, 1]})
    ax = axs[0]
    yrs = np.arange(2019, 2019 + P.LIFETIME)
    sty = {"S0": (INK2, (0, (3, 2))), "S1": (RED_D, "-"), "S2": (C2, "-"), "S3": (C3, "-")}
    short = {"S0": "S0 design", "S1": "S1 decline continues", "S2": "S2 flat at 2024", "S3": "S3 restored"}
    for k, path in PMj["paths"].items():
        col, ls = sty[k[:2]]
        ax.plot(yrs[5:], np.array(path)[5:], color=col, ls=ls, lw=1.3, label=short[k[:2]])
        if k.startswith("S0"):
            ax.plot(yrs[:6], np.array(path)[:6], color=col, ls=ls, lw=1.3)
    sy = PMj["system_by_year"]
    yy = sorted(int(y) for y in sy)
    ax.plot(yy, [sy[str(y)]["yield_ratio"] for y in yy], "o-", color=C1, ms=4, lw=1.6, label="Realised 2019–2024")
    ax.set_xlabel("Year"); ax.set_ylabel("Specific yield (kWh/kWp/yr)"); ax.set_xlim(2018.5, 2043.5); ax.set_ylim(0, 1650)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=5.8, handlelength=1.6); label(ax, "a")
    ax = axs[1]
    pv = by.pivot(index="year", columns="building", values="yield_ratio")
    order = pv.loc[2019].sort_values(ascending=False).index
    cmap = plt.get_cmap("viridis")
    for i, b in enumerate(order):
        ax.plot(pv.index, pv[b], marker="o", ms=2.5, lw=1.0, color=cmap(i / (len(order) - 1)), label=b.replace("Building of Industrial technology", "Industrial tech.").replace(" building", "")
                .replace("Faculty of management science", "Management science"))
    ax.set_xlabel("Year"); ax.set_ylabel("Building specific yield (kWh/kWp/yr)"); ax.set_ylim(0, 1700)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=5.4, ncol=2, handlelength=1.2, columnspacing=0.8)
    label(ax, "b")
    save(fig, "FigS5_realised_yield")


def main():
    for f in (fig1_framework, fig2_cashflow, fig3_frontier, fig4_sobol_mc, fig5_empirical_sc, fig6_voi,
              fig7_reliability, fig8_capacity, fig8_coc, figS1_tornado, figS2_convergence, figS3_solar,
              figS4_dimensionless, figS5_realised_yield):
        f()


if __name__ == "__main__":
    main()
