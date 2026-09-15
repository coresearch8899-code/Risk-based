"""
figures.py
==========
Generate all manuscript figures.
Main text: Fig1 (cash flow), Fig2 (tornado), Fig3 (net-billing sensitivity),
           Fig4 (RPAF bar/ranking), Fig5 (RPAF univariate + multivariate
           partial-effect), Fig6 (Monte Carlo NPV/IRR distributions),
           Fig7 (2D self-consumption x export-credit viability frontier).
Supplementary: FigS1 (RPAF radar), FigS2 (standalone validation scatter with
           95% CI band), FigS3 (regression diagnostics: residual-vs-fitted
           and normal Q-Q plot for the multivariate model) — referenced in
           the Supplementary Material, not required for the main narrative.
Requires: results/*.json — run financial_model, rpaf_model, validation_analysis,
          multivariate_validation, monte_carlo, heatmap_analysis first,
          or just run_all.py.
Output:   figures/Fig1-7_*.png, figures/FigS1-3_*_supplementary.png

Run:  python figures.py
"""
import os, sys, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms
from scipy import stats
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(__file__))
from parameters import COUNTRY_ORDER, DIMS, RPAF_WEIGHTS, DISCOUNT_RATE


matplotlib.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size":   10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
})

BLUE   = "#1a5276"
ORANGE = "#d35400"
GREEN  = "#1e8449"
RED    = "#922b21"
GREY   = "#7f8c8d"
PURPLE = "#8e44ad"
LTBLUE = "#aed6f1"
LTOR   = "#f0b27a"
COLORS = [BLUE, GREEN, ORANGE, RED, GREY, PURPLE]

os.makedirs("figures", exist_ok=True)


def load_results():
    with open("results/financial_results.json")  as f: fin = json.load(f)
    with open("results/rpaf_results.json")        as f: rpf = json.load(f)
    with open("results/validation_results.json")  as f: val = json.load(f)
    with open("results/multivariate_results.json") as f: mv = json.load(f)
    return fin, rpf, val, mv


# ── FIGURE 6 (NEW): Net-billing sensitivity ─────────────────────────────────
def fig6_netbilling(fin):
    sw70 = fin["netbilling_sweep_SC70"]
    sw50 = fin["netbilling_sweep_SC50"]

    fig, ax = plt.subplots(figsize=(8, 5.5), tight_layout=True)
    x70 = [s["export_credit_THB_kWh"] for s in sw70]
    y70 = [s["npv_M"] for s in sw70]
    x50 = [s["export_credit_THB_kWh"] for s in sw50]
    y50 = [s["npv_M"] for s in sw50]

    ax.plot(x70, y70, color=BLUE, marker="o", lw=2.2,
            label="SC = 70% (baseline self-consumption)")
    ax.plot(x50, y50, color=ORANGE, marker="s", lw=2.2,
            label="SC = 50% (conservative self-consumption)")
    ax.axhline(0, color="black", lw=1)
    ax.axvline(0, color=GREY, lw=0.8, ls=":")

    # mark the credit at which SC=50% crosses zero
    for i in range(len(x50) - 1):
        if y50[i] < 0 <= y50[i+1]:
            x0 = x50[i] + (0 - y50[i]) * (x50[i+1]-x50[i]) / (y50[i+1]-y50[i])
            ax.axvline(x0, color=RED, lw=1.2, ls="--")
            ax.annotate(f"Viability-restoring\ncredit ≈ {x0:.2f} THB/kWh",
                        xy=(x0, 0), xytext=(x0+0.15, -3.5),
                        arrowprops=dict(arrowstyle="->", color=RED), fontsize=8, color=RED)
            break

    ax.set_xlabel("Net-billing / export-credit rate (THB/kWh)")
    ax.set_ylabel("NPV (Million THB)")
    ax.legend(fontsize=9, loc="upper left")
    fig.savefig("figures/Fig3_NetBilling.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig3_NetBilling.png")


# ── FIGURE 7 (NEW): Multivariate partial-effect of RPAF ────────────────────
def fig7_multivariate(mv, val):
    import pandas as pd
    df = pd.read_csv("validation_dataset.csv").dropna(subset=["RPAF_Score", "IRR_pct"])
    df["ln_capacity"] = np.log(df["Capacity_kWp"])
    df["vintage"] = df["Year"] - df["Year"].min()

    m1 = mv["model1_univariate"]
    m2 = mv["model2_multivariate_conventional"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), tight_layout=True)

    # Panel a: univariate scatter + line (same as Fig4 but compact, for side-by-side)
    country_color = dict(zip(COUNTRY_ORDER, COLORS))
    for country, col in country_color.items():
        sub = df[df["Country"] == country]
        ax1.scatter(sub["RPAF_Score"], sub["IRR_pct"], color=col, s=45, alpha=0.85,
                    label=country)
    xline = np.linspace(df["RPAF_Score"].min()-1, df["RPAF_Score"].max()+1, 100)
    yline = m1["params"]["RPAF_Score"] * xline + m1["params"]["Intercept"]
    ax1.plot(xline, yline, color="red", lw=2)
    ax1.set_xlabel("RPAF Score"); ax1.set_ylabel("Realized IRR (%)")
    ax1.set_title("(a)", fontweight="bold", loc="center")
    ax1.legend(fontsize=7, loc="lower right")

    # Panel b: partial-residual plot for RPAF from multivariate model
    beta = m2["params"]
    fitted_no_rpaf = (beta["ln_capacity"]*df["ln_capacity"] + beta["vintage"]*df["vintage"]
                       + beta["Intercept"])
    inst_cols = [c for c in beta if "Institution_type" in c]
    for c in inst_cols:
        itype = c.split("T.")[1].rstrip("]")
        fitted_no_rpaf += beta[c] * (df["Institution_type"] == itype)
    partial_resid = df["IRR_pct"] - fitted_no_rpaf

    for country, col in country_color.items():
        mask = df["Country"] == country
        ax2.scatter(df.loc[mask, "RPAF_Score"], partial_resid[mask], color=col, s=45, alpha=0.85)
    xline2 = np.linspace(df["RPAF_Score"].min()-1, df["RPAF_Score"].max()+1, 100)
    yline2 = beta["RPAF_Score"] * xline2
    ax2.plot(xline2, yline2, color="red", lw=2)
    ax2.set_xlabel("RPAF Score")
    ax2.set_ylabel("Partial residual of IRR\n(net of scale, vintage, institution type)")
    ax2.set_title("(b)", fontweight="bold", loc="center")
    fig.savefig("figures/Fig5_Multivariate.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig5_Multivariate.png")


# ── FIGURE 1: Cash Flow + Cumulative NPV ────────────────────────────────────
def fig1_cashflow(fin):
    cfs    = np.array(fin["cashflows"])
    rows   = fin["components"]
    rv     = np.array([r["revenue"]  for r in rows])
    om     = np.array([r["om_cost"]  for r in rows])
    spb    = fin["baseline"]["spb_yr"]
    dpb    = fin["baseline"]["dpb_yr"]
    cum    = np.array(fin["cum_disc_npv"])
    years  = np.arange(0, 26)
    yr25   = np.arange(1, 26)
    w      = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), tight_layout=True)

    ax1.bar(yr25 - w/2, rv/1e6, w, color=BLUE,   alpha=0.85,
            label="Revenue (bill savings + carbon credit)")
    ax1.bar(yr25 + w/2, om/1e6, w, color=ORANGE, alpha=0.85,
            label="O&M Cost")
    ax1.plot(yr25, cfs[1:]/1e6, "k--", lw=1.5, marker="o", ms=3,
             label="Net Cash Flow")
    ax1.axhline(0, color="black", lw=0.7)
    ax1.axvline(spb, color=GREEN, lw=1.5, ls="--",
                label=f"Simple Payback ({spb:.1f} yr)")
    ax1.set_xlabel("Year"); ax1.set_ylabel("Million THB")
    ax1.set_title("(a)", fontweight="bold", loc="center")
    ax1.legend(fontsize=8, ncol=2)
    ax1.set_xlim(0.5, 25.5)

    ax2.fill_between(years, cum/1e6, 0,
                     where=cum >= 0, color=LTBLUE,  alpha=0.7,
                     label="Positive region")
    ax2.fill_between(years, cum/1e6, 0,
                     where=cum < 0,  color=LTOR,    alpha=0.7,
                     label="Negative region")
    ax2.plot(years, cum/1e6, color=BLUE, lw=2, marker="o", ms=3,
             label="Cumulative Discounted NPV")
    ax2.axhline(0,   color="black", lw=0.7)
    ax2.axvline(dpb, color=RED, lw=1.5, ls="--",
                label=f"Discounted Payback ({dpb:.1f} yr)")
    final = cum[-1]
    ax2.annotate(f"Final NPV\n{final/1e6:.1f} M THB",
                 xy=(25, final/1e6), xytext=(19, final/1e6 - 4),
                 arrowprops=dict(arrowstyle="->", color=BLUE),
                 fontsize=8, color=BLUE)
    ax2.set_xlabel("Year"); ax2.set_ylabel("Cumulative Disc. NPV (M THB)")
    ax2.set_title("(b)", fontweight="bold", loc="center")
    ax2.legend(fontsize=8, ncol=2)
    ax2.set_xlim(0, 25)

    fig.savefig("figures/Fig1_CashFlow.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig1_CashFlow.png")


# ── FIGURE 2: Tornado ────────────────────────────────────────────────────────
def fig2_tornado(fin):
    tor   = fin["tornado"]
    base  = fin["baseline"]["npv_M"]
    vars_ = [t["variable"]  for t in tor]
    lo_   = [t["npv_low"]   for t in tor]
    hi_   = [t["npv_high"]  for t in tor]

    fig, ax = plt.subplots(figsize=(9, 5), tight_layout=True)
    yp = np.arange(len(vars_))
    for i, (lo, hi) in enumerate(zip(lo_, hi_)):
        ax.barh(i, lo - base, left=base, color=RED,   alpha=0.82, height=0.55)
        ax.barh(i, hi - base, left=base, color=GREEN, alpha=0.82, height=0.55)
        ax.text(lo - 0.12, i, f"{lo:.1f}", va="center", ha="right",  fontsize=8.5)
        ax.text(hi + 0.12, i, f"{hi:.1f}", va="center", ha="left",   fontsize=8.5)
    ax.axvline(base, color="black", lw=2)
    ax.text(base + 0.1, len(vars_) - 0.45,
            f"Baseline\n{base:.2f} M THB", fontsize=8)
    ax.set_yticks(yp); ax.set_yticklabels(vars_, fontsize=9)
    ax.set_xlabel("NPV (Million THB)")
    
    ax.legend(handles=[
        mpatches.Patch(color=RED,   alpha=0.82, label="Negative impact (−20%)"),
        mpatches.Patch(color=GREEN, alpha=0.82, label="Positive impact (+20%)"),
    ], fontsize=9, loc="lower right")

    fig.savefig("figures/Fig2_Tornado.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig2_Tornado.png")


# ── FIGURE 3: RPAF Radar ────────────────────────────────────────────────────
def fig3_radar(rpf):
    N      = len(DIMS)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += [angles[0]]
    labels = [
        "Policy\nStability\n(30%)", "Financial\nIncentives\n(25%)",
        "Regulatory\nEnvironment\n(20%)", "Market\nMaturity\n(15%)",
        "Implementation\nBarriers\n(10%)",
    ]
    scores = rpf["scores"]

    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw=dict(polar=True), tight_layout=True)
    for i, (country, col) in enumerate(zip(COUNTRY_ORDER, COLORS)):
        vals = [scores[country][d] for d in DIMS] + [scores[country][DIMS[0]]]
        ov   = scores[country]["overall_score"]
        lw   = 2.5 if country == "Thailand" else 1.5
        ax.plot(angles, vals, color=col, lw=lw, marker="o", ms=5,
                label=f"{country} ({ov:.1f})")
        ax.fill(angles, vals, color=col,
                alpha=0.12 if country == "Thailand" else 0.04)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20","40","60","80","100"], fontsize=7)
    ax.set_ylim(0, 100)
    
    ax.legend(loc="lower left", bbox_to_anchor=(1.05, 0.0), fontsize=9)

    fig.savefig("figures/FigS1_Radar_supplementary.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/FigS1_Radar_supplementary.png")


# ── FIGURE 4: Validation Scatter ─────────────────────────────────────────────
def fig4_scatter(val):
    reg   = val["regression"]
    pr    = val["pearson"]
    sr    = val["spearman"]
    x_raw = np.array(val["raw_x"])
    y_raw = np.array(val["raw_y"])
    ctry  = val["countries"]
    line  = val["scatter_line"]
    xline = np.array(line["x"])
    yline = np.array(line["y"])
    ci_lo = np.array(line["ci_lo"])
    ci_hi = np.array(line["ci_hi"])

    country_color = dict(zip(COUNTRY_ORDER, COLORS))

    fig, ax = plt.subplots(figsize=(9, 6), tight_layout=True)
    for country, col in country_color.items():
        mask = [c == country for c in ctry]
        xs   = x_raw[mask]; ys = y_raw[mask]
        ax.scatter(xs, ys, color=col, s=65, alpha=0.85, zorder=3,
                   label=f"{country} (n={mask.count(True)})")

    ax.plot(xline, yline, color="red", lw=2,
            label=(f"IRR = {reg['slope']:.3f}·RPAF "
                   f"{'+' if reg['intercept']>=0 else ''}{reg['intercept']:.2f}"))
    ax.fill_between(xline, ci_lo, ci_hi, color="red", alpha=0.12,
                    label="95% Confidence Interval")

    stats_txt = (f"n = {reg['n']}\n"
                 f"Pearson r = {pr['r']:.3f}  (p < 0.001)\n"
                 f"Spearman ρ = {sr['r']:.3f}  (p < 0.001)\n"
                 f"R² = {reg['r2']:.3f}   Adj.R² = {reg['adj_r2']:.3f}\n"
                 f"F(1,{reg['df']}) = {reg['F_stat']:.2f}")
    ax.text(0.03, 0.97, stats_txt, transform=ax.transAxes,
            fontsize=8.5, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="white",
                      ec=GREY, alpha=0.92))
    ax.axvline(75, color=GREY, lw=1, ls=":", alpha=0.7)
    ax.text(75.3, 5.2, "RPAF = 75\n(high-attractiveness\nthreshold)",
            fontsize=7.5, color=GREY)
    ax.set_xlabel("RPAF Score (0–100)", fontsize=11)
    ax.set_ylabel("Actual Project IRR (%)", fontsize=11)
    
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlim(54, 87); ax.set_ylim(4.5, 12.5)

    fig.savefig("figures/FigS2_ValidationScatter_supplementary.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/FigS2_ValidationScatter_supplementary.png")


# ── FIGURE 5: RPAF Bar + Ranking ─────────────────────────────────────────────
# ── FIGURE S3 (supplementary): Regression diagnostics ──────────────────────
def figS3_diagnostics(csv_path="validation_dataset.csv"):
    """Residual-vs-fitted and normal Q-Q plot for the multivariate model
    (Table 6, column 2). Also runs and prints Shapiro-Wilk (normality) and
    Breusch-Pagan (homoscedasticity) tests, and saves both to
    results/diagnostics_results.json."""
    df = pd.read_csv(csv_path)
    df["ln_capacity"] = np.log(df["Capacity_kWp"])
    df["vintage"] = df["Year"] - df["Year"].min()

    m2 = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                 data=df).fit()
    fitted = m2.fittedvalues
    resid = m2.resid

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), tight_layout=True)
    ax1.scatter(fitted, resid, alpha=0.75, color=BLUE, s=40)
    ax1.axhline(0, color="red", lw=1.2, ls="--")
    ax1.set_xlabel("Fitted values (IRR, %)")
    ax1.set_ylabel("Residuals")
    ax1.set_title("(a)", fontweight="bold", loc="center")

    stats.probplot(resid, dist="norm", plot=ax2)
    ax2.get_lines()[0].set_markerfacecolor(BLUE)
    ax2.get_lines()[0].set_markeredgecolor(BLUE)
    ax2.get_lines()[1].set_color("red")
    ax2.set_title("(b)", fontweight="bold", loc="center")
    ax2.set_xlabel("Theoretical quantiles")
    ax2.set_ylabel("Ordered residuals")

    fig.savefig("figures/FigS3_Diagnostics_supplementary.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/FigS3_Diagnostics_supplementary.png")

    sw_stat, sw_p = stats.shapiro(resid)
    bp = sms.het_breuschpagan(resid, m2.model.exog)
    out = {
        "shapiro_wilk": {"W": round(float(sw_stat), 4), "p": round(float(sw_p), 4)},
        "breusch_pagan": {"LM": round(float(bp[0]), 4), "p": round(float(bp[1]), 4)},
    }
    os.makedirs("results", exist_ok=True)
    with open("results/diagnostics_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Shapiro-Wilk: W={out['shapiro_wilk']['W']}, p={out['shapiro_wilk']['p']}")
    print(f"  Breusch-Pagan: LM={out['breusch_pagan']['LM']}, p={out['breusch_pagan']['p']}")
    return out


# ── FIGURE 4: RPAF Bar + Ranking ─────────────────────────────────────────────
def fig5_rpaf_bar(rpf):
    scores_mat = np.array([[rpf["scores"][c][d] for d in DIMS]
                            for c in COUNTRY_ORDER])
    overall    = [rpf["scores"][c]["overall_score"] for c in COUNTRY_ORDER]
    dim_short  = ["Policy\nStability","Financial\nIncentives",
                  "Regulatory\nEnv.","Market\nMaturity","Impl.\nBarriers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), tight_layout=True)

    x  = np.arange(len(DIMS))
    ww = 0.13
    for i, (country, col) in enumerate(zip(COUNTRY_ORDER, COLORS)):
        ax1.bar(x + i*ww, scores_mat[i], ww, color=col, alpha=0.85,
                label=country)
    ax1.set_xticks(x + ww*2.5)
    ax1.set_xticklabels(dim_short, fontsize=9)
    ax1.set_ylabel("Score (0–100)"); ax1.set_ylim(0, 108)
    ax1.set_title("(a)", fontweight="bold", loc="center")
    ax1.legend(fontsize=8, ncol=2, loc="lower right")
    ax1.axhline(70, color=GREY, lw=1, ls="--", alpha=0.6)

    sid  = np.argsort(overall)[::-1]
    cs   = [COUNTRY_ORDER[i] for i in sid]
    ss   = [overall[i] for i in sid]
    cols = [COLORS[i] for i in sid]
    yp   = np.arange(len(cs))
    bars = ax2.barh(yp, ss, color=cols, alpha=0.85, height=0.6)
    for bar, score in zip(bars, ss):
        ax2.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
                 f"{score:.1f}", va="center", ha="left",
                 fontsize=9, fontweight="bold")
    ax2.set_yticks(yp); ax2.set_yticklabels(cs, fontsize=10)
    ax2.set_xlabel("Overall RPAF Score (0–100)")
    ax2.set_title("(b)", fontweight="bold", loc="center")
    ax2.set_xlim(0, 96)
    ax2.axvline(75, color=GREEN,  lw=1.5, ls="--", alpha=0.8)
    ax2.axvline(65, color=ORANGE, lw=1.5, ls="--", alpha=0.8)
    ax2.text(75.3, 5.4, "High (≥75)",     fontsize=7, color=GREEN)
    ax2.text(65.3, 5.4, "Moderate (≥65)", fontsize=7, color=ORANGE)

    fig.savefig("figures/Fig4_RPAF_Bar.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig4_RPAF_Bar.png")


def fig6_montecarlo(mc_json="results/montecarlo_results.json",
                     npv_path="results/mc_npv.npy", irr_path="results/mc_irr.npy"):
    """Fig. 6: distribution of NPV and IRR across Monte Carlo draws (Table 8)."""
    npvs = np.load(npv_path)
    irrs = np.load(irr_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), tight_layout=True)

    ax1.hist(npvs, bins=50, color=BLUE, alpha=0.8, edgecolor="white")
    ax1.axvline(0, color=RED, lw=1.5, ls="--")
    ax1.axvline(np.median(npvs), color="black", lw=1.5, label="Median")
    ax1.set_xlabel("NPV (Million THB)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("(a)", fontweight="bold", loc="center")
    ax1.legend(fontsize=8)

    ax2.hist(irrs, bins=50, color=ORANGE, alpha=0.8, edgecolor="white")
    ax2.axvline(DISCOUNT_RATE * 100, color=RED, lw=1.5, ls="--",
                label=f"Discount rate ({DISCOUNT_RATE*100:.2f}%)")
    ax2.axvline(np.nanmedian(irrs), color="black", lw=1.5, label="Median")
    ax2.set_xlabel("IRR (%)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("(b)", fontweight="bold", loc="center")
    ax2.legend(fontsize=8)

    fig.savefig("figures/Fig6_MonteCarlo.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig6_MonteCarlo.png")


def fig7_heatmap(hm_json="results/heatmap_results.json"):
    """Fig. 7: NPV as a joint function of self-consumption ratio and
    export-credit rate, with the zero-NPV break-even contour (Section 3.7)."""
    hm = json.load(open(hm_json))
    sc = np.array(hm["sc_grid"])
    ec = np.array(hm["ec_grid"])
    grid = np.array(hm["npv_grid"])

    fig, ax = plt.subplots(figsize=(7.5, 6), tight_layout=True)
    c = ax.contourf(ec, sc * 100, grid, levels=20, cmap="RdYlGn")
    cs = ax.contour(ec, sc * 100, grid, levels=[0], colors="black", linewidths=2)
    ax.clabel(cs, fmt="NPV=0", fontsize=9)
    cbar = fig.colorbar(c, ax=ax)
    cbar.set_label("NPV (Million THB)")
    ax.set_xlabel("Export-credit / net-billing rate (THB/kWh)")
    ax.set_ylabel("Self-consumption ratio (%)")
    ax.scatter([0], [70], color="blue", s=90, marker="*", zorder=5,
               label="Baseline (SC=70%, x=0)")
    ax.legend(fontsize=8, loc="lower right")

    fig.savefig("figures/Fig7_Heatmap.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("[Saved] figures/Fig7_Heatmap.png")



def main():
    fin, rpf, val, mv = load_results()
    fig1_cashflow(fin)
    fig2_tornado(fin)
    fig6_netbilling(fin)      # -> saved as Fig3_NetBilling.png
    fig5_rpaf_bar(rpf)        # -> saved as Fig4_RPAF_Bar.png
    fig7_multivariate(mv, val)  # -> saved as Fig5_Multivariate.png
    if os.path.exists("results/montecarlo_results.json"):
        fig6_montecarlo()     # -> saved as Fig6_MonteCarlo.png
    if os.path.exists("results/heatmap_results.json"):
        fig7_heatmap()        # -> saved as Fig7_Heatmap.png
    fig3_radar(rpf)           # -> supplementary, FigS1
    fig4_scatter(val)         # -> supplementary, FigS2
    figS3_diagnostics()       # -> supplementary, FigS3
    print("\nAll figures saved to figures/ "
          "(Fig1-7 = main text, FigS1-3 = supplementary)")


if __name__ == "__main__":
    main()
