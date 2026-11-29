"""
figures_energy.py - figures added for the energy-system version (1000-dpi PNG + vector PDF):
  E_Fig1_framework              integrated modelling framework
  E_Fig_capacity_performance    energy indicators, expected NPV and Pr[NPV >= 0] against capacity, S0-S3
  E_Fig_viability_map           Pr[NPV >= 0] over capacity and constant performance retention q
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import params as P
from figures import save, label, MM, INK, INK2, AXIS, C1, C2, C3, C4, RED_D

R = P.RESULTS
SCN = {"S0": ("S0 design", INK2, (0, (3, 2))), "S1": ("S1 continued decline", RED_D, "-"),
       "S2": ("S2 stabilised at 2024", C2, "-"), "S3": ("S3 restored", C3, "-")}


def fig1_framework():
    fig, ax = plt.subplots(figsize=(190 * MM, 92 * MM))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=AXIS, lw=0.6))
        ax.text(x + 1.2, y + h - 1.4, title, fontsize=8.0, fontweight="bold", color=INK, va="top")
        ax.text(x + 1.2, y + h - 4.6, body, fontsize=7.2, color=INK2, va="top", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2, mutation_scale=7))
    ta, tb, tc = "#eef5fd", "#fef1ea", "#e8f7f3"
    box(1, 38, 30, 11, "PV generation", "PVGIS-ERA5 hourly, 2018–2023\nNASA POWER solar resource", tb)
    box(35, 38, 30, 11, "Load and tariff", "15-min AMR net import, 2025\n12 bills: TOU energy, demand, Ft", tb)
    box(69, 38, 30, 11, "Operational performance", "Daily monitoring 2019–2024\nloss rate; paths S0–S3 (q_t)", tb)
    box(14, 20.5, 72, 13, "Integrated lifetime PV model",
        "generation:  E_t = P Y m_Y (PR/PR_0)(1 − d)^(t−1) q_t\n"
        "load matching:  SC(P_eff,t), p(P_eff,t);  SCR, SSR_net, export, peak\n"
        "cash flow:  NPV = A + x C  (affine in the export credit)", ta)
    box(1, 2, 23, 14, "Analytical frontiers", "dimensionless viability\nfrontier; critical credit x_crit", tc)
    box(26, 2, 23, 14, "Stochastic modelling", "Monte Carlo; Sobol indices\nPr[NPV ≥ 0], P5, CVaR", tc)
    box(51, 2, 23, 14, "Information value", "semi-analytical EVPPI\nmetering decision frontier", tc)
    box(76, 2, 23, 14, "Risk-based sizing", "max E[NPV] with\nPr[NPV ≥ 0] ≥ 0.95, S0–S3\nbenchmark M0–M4", tc)
    for x in (16, 50, 84):
        arrow(x, 37.6, x if x == 50 else (30 if x == 16 else 70), 33.8)
    for x in (12.5, 37.5, 62.5, 87.5):
        arrow(x if 14 < x < 86 else (20 if x < 50 else 80), 20.1, x, 16.4)
    save(fig, "E_Fig1_framework")


def fig_capacity_performance():
    eb = pd.read_csv(R / "case" / "energy_balance.csv")
    cp = pd.read_csv(R / "case" / "capacity_performance.csv")
    EX = json.load(open(R / "case" / "energy_extensions.json"))
    fig, axs = plt.subplots(1, 3, figsize=(190 * MM, 64 * MM), gridspec_kw={"wspace": 0.36})
    ax = axs[0]; mw = eb.kWp / 1000
    ax.plot(mw, eb.SCR * 100, color=C1, lw=1.5, marker="o", ms=2.5, label="Self-consumption ratio")
    ax.plot(mw, eb.SSR * 100, color=C3, lw=1.5, marker="o", ms=2.5, label="Self-sufficiency (net-import basis)")
    ax.plot(mw, eb.export_frac * 100, color=C2, lw=1.5, marker="o", ms=2.5, label="Export fraction")
    ax.axvline(0.5011, color=AXIS, lw=0.7); ax.text(0.6, 30, "installed", fontsize=6, color=INK2, rotation=90, va="bottom")
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("Share (%)"); ax.set_xlim(0, 8); ax.set_ylim(0, 103)
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.4, borderaxespad=0.2); label(ax, "a", x=-0.22)
    ax = axs[1]
    for s, (lab, col, ls) in SCN.items():
        g = cp[cp.scenario == s]; m = g.kWp / 1000
        ax.plot(m, g["mean"], color=col, ls=ls, lw=1.4, label=lab)
        if s in ("S0", "S2"):
            ax.fill_between(m, g.p5, g["mean"], color=col, alpha=0.10, lw=0)
        o = EX["optimisation"][s]
        if o["sto_opt"]["mean"] > 0:
            ax.plot(o["sto_opt_kWp"] / 1000, o["sto_opt"]["mean"], "o", ms=4, color=col, mec="white", mew=0.7, zorder=5)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("Expected NPV (M THB)"); ax.set_xlim(0, 5)
    ax.set_ylim(-60, 40); label(ax, "b", x=-0.22)
    hl = ax.get_legend_handles_labels()
    ax = axs[2]
    for s, (lab, col, ls) in SCN.items():
        g = cp[cp.scenario == s]
        ax.plot(g.kWp / 1000, g.p_viable * 100, color=col, ls=ls, lw=1.4)
    ax.axhline(95, color=INK, lw=0.8, ls=(0, (3, 2))); ax.text(4.95, 96.5, "95 %", fontsize=6, color=INK2, ha="right")
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("Pr[NPV ≥ 0] (%)"); ax.set_xlim(0, 5); ax.set_ylim(0, 103)
    ax.legend(*hl, loc="lower left", bbox_to_anchor=(0.02, 0.05), fontsize=5.6, handlelength=1.6, borderaxespad=0.2,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    label(ax, "c", x=-0.22)
    save(fig, "E_Fig_capacity_performance")


def fig_viability_map():
    vm = pd.read_csv(R / "case" / "viability_map.csv")
    pm = json.load(open(R / "case" / "pv_monitoring.json"))
    piv = vm.pivot(index="q", columns="kWp", values="p_viable")
    Xg, Yg = np.meshgrid(piv.columns.values / 1000, piv.index.values)
    fig, ax = plt.subplots(figsize=(120 * MM, 82 * MM))
    cf = ax.contourf(Xg, Yg, piv.values * 100, levels=np.arange(0, 101, 10), cmap="viridis")
    cs = ax.contour(Xg, Yg, piv.values * 100, levels=[80, 90, 95, 99], colors="white", linewidths=[0.7, 0.7, 1.3, 0.7])
    ax.clabel(cs, fmt=lambda v: f"{v:.0f} %", fontsize=6)
    cb = fig.colorbar(cf, ax=ax, pad=0.02); cb.set_label("Pr[NPV ≥ 0] (%)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    ax.plot(0.5011, 1.0, "o", ms=5, color=C2, mec="white", mew=0.8, zorder=5)
    ax.text(0.62, 1.0, "installed, design performance", fontsize=6, color="white", va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.35, lw=0))
    q24 = pm["q_2024_vs_design_path"]
    ax.axhline(q24, color="white", lw=0.8, ls=(0, (3, 2)))
    ax.text(4.95, q24 + 0.008, f"2024 level, q = {q24:.2f}", fontsize=6, color="white", ha="right", va="bottom")
    ax.set_xlabel("Installed PV capacity (MWp)"); ax.set_ylabel("Constant performance retention q")
    ax.grid(False)
    save(fig, "E_Fig_viability_map")


def main():
    for f in (fig1_framework, fig_capacity_performance, fig_viability_map):
        f()


if __name__ == "__main__":
    main()
