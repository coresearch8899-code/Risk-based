# Net Billing, Policy Quality, and Institutional Solar PV Returns — Reproducible Code & Data

**Paper:** Saengsuwan T. "Net Billing, Policy Quality, and the Economics of
Institutional Solar PV Investment: A Probabilistic and Cross-Country Assessment
for ASEAN." *Renewable and Sustainable Energy Reviews* (submitted).

---

## Model history (read this first)

This repository has evolved across three stages of the same underlying project:

| | Original submission (JUIP-D-25-02437, superseded) | Prior revision (*Utilities Policy*) | Current submission (*RSER*) |
|---|---|---|---|
| Revenue model | 100% of generation sold at a fixed feed-in tariff (`FIT_RATE`) | Self-consumption bill-offset + generalized net-billing rate | Same, plus probabilistic/resampling layer |
| System description | "Smart microgrid" | "Smart grid-connected" (corrected — no battery storage/islanding, does not meet IEC 62898-1) | Same |
| Baseline NPV / IRR | 8.61 M THB / 9.94% | 8.31 M THB / 9.42% | Same, plus Monte Carlo distribution |
| Cross-country validation | Synthetic placeholder data | Real 45-project dataset, univariate + multivariate OLS | Same, plus bootstrap + leave-one-country-out robustness |
| Code | `legacy_fit_model.py` (preserved, not used) | `financial_model.py`, `multivariate_validation.py` | Adds `monte_carlo.py`, `heatmap_analysis.py`, `bootstrap_validation.py` |

`legacy_fit_model.py` and `rpaf_analysis.py` are retained only for historical
reproducibility of the original submission's numbers. Both are clearly marked
SUPERSEDED in their headers and are excluded from `run_all.py` and all test
files. **Only the modular pipeline listed under "Project structure" below is
part of the current reproducibility package.**

---

## Reproducing all results in one command

```bash
git clone https://github.com/coresearch8899-code/Net-Billing-.git
cd Net-Billing-
pip install -r requirements.txt
python run_all.py
```

All results appear in `results/` (JSON) and `figures/` (PNG — Fig1-7 main text,
FigS1-3 supplementary). Full run takes roughly 30-40 seconds (the
leave-one-country-out step in `bootstrap_validation.py` is the slowest single
step, at ~30s for 2,000+2,000 bootstrap resamples).

---

## Project structure

```
├── parameters.py               # Central parameter store (Table 3)
├── financial_model.py          # Self-consumption + generalized net-billing revenue model
├── legacy_fit_model.py         # SUPERSEDED: original FiT-export model — reference only
├── rpaf_model.py                # RPAF scores & country rankings (Fig. 4)
├── validation_analysis.py       # Univariate OLS regression, Pearson r, Spearman rho
├── multivariate_validation.py   # Multivariate OLS (scale, vintage, institution
│                                 #   type controls), VIF, country-clustered SEs
├── monte_carlo.py               # Monte Carlo probabilistic risk analysis (Table 8, Fig. 6)
├── heatmap_analysis.py          # 2D self-consumption x export-credit viability frontier (Fig. 7)
├── bootstrap_validation.py      # i.i.d. + country-cluster bootstrap, leave-one-country-out (Tables 9-10)
├── figures.py                   # All manuscript figures (Fig1-7 main text + FigS1-3 supplementary)
├── run_all.py                   # Master script — runs everything (excl. legacy model)
├── validation_dataset.csv       # 45 institutional PV projects (Supplementary Table S2)
├── rpaf_analysis.py             # SUPERSEDED: early monolithic draft, synthetic data — reference only
├── test_financial.py            # 13 unit tests — financial model
├── test_rpaf.py                 # 10 unit tests — RPAF model
├── test_validation.py           # 13 unit tests — univariate regression
├── test_multivariate.py         # 8 unit tests — multivariate regression + diagnostics + LOCO stability
├── test_uncertainty.py          # 7 unit tests — Monte Carlo, heatmap, bootstrap, LOCO
├── requirements.txt
└── README.md
```

---

## Scripts overview

| Script | Purpose | Output |
|--------|---------|--------|
| `parameters.py` | All parameters (Table 3) | — |
| `financial_model.py` | NPV/IRR/BCR/LCOE/SPB/DPB (Table 4), net-billing sweeps (Tables 5-6), tornado (Fig. 2) | `results/financial_results.json` |
| `rpaf_model.py` | RPAF scores, rankings (Fig. 4) | `results/rpaf_results.json` |
| `validation_analysis.py` | Univariate OLS, Pearson, Spearman (Table 7, col. 1) | `results/validation_results.json` |
| `multivariate_validation.py` | Multivariate OLS, VIF, cluster-robust SE (Table 7, cols. 2-3) | `results/multivariate_results.json` |
| `monte_carlo.py` | Probabilistic risk analysis (Table 8) | `results/montecarlo_results.json`, `mc_npv.npy`, `mc_irr.npy` |
| `heatmap_analysis.py` | 2D viability frontier (Section 3.7) | `results/heatmap_results.json` |
| `bootstrap_validation.py` | Bootstrap + LOCO robustness (Tables 9-10) | `results/bootstrap_results.json`, `results/loco_results.json` |
| `figures.py` | Figures 1-7 + supplementary S1-3 | `figures/Fig*.png`, `results/diagnostics_results.json` |
| `run_all.py` | Run everything in sequence | all of the above |

---

## Table and figure numbering (matches the manuscript exactly)

| Manuscript item | Source script | Output file |
|---|---|---|
| Table 1 (positioning vs. prior literature) | static, not code-generated | manuscript text only |
| Table 2 (system configuration) | static, not code-generated | manuscript text only |
| Table 3 (technical/economic parameters) | `parameters.py` | — |
| Table 4 (baseline case study) | `financial_model.py` | `results/financial_results.json` → `baseline` |
| Table 5 (net-billing, SC=70%) | `financial_model.py` | `results/financial_results.json` → `netbilling_sweep_SC70` |
| Table 6 (net-billing, SC=50%) | `financial_model.py` | `results/financial_results.json` → `netbilling_sweep_SC50` |
| Table 7 (regression, univariate + multivariate) | `validation_analysis.py`, `multivariate_validation.py` | `results/validation_results.json`, `results/multivariate_results.json` |
| Table 8 (Monte Carlo risk analysis) | `monte_carlo.py` | `results/montecarlo_results.json` |
| Table 9 (bootstrap validation) | `bootstrap_validation.py` | `results/bootstrap_results.json` |
| Table 10 (leave-one-country-out) | `bootstrap_validation.py` | `results/loco_results.json` |
| Figure 1 (cash flow / cumulative NPV) | `figures.py` | `figures/Fig1_CashFlow.png` |
| Figure 2 (tornado) | `figures.py` | `figures/Fig2_Tornado.png` |
| Figure 3 (net-billing sensitivity) | `figures.py` | `figures/Fig3_NetBilling.png` |
| Figure 4 (RPAF bar / ranking) | `figures.py` | `figures/Fig4_RPAF_Bar.png` |
| Figure 5 (RPAF univariate + multivariate partial-effect) | `figures.py` | `figures/Fig5_Multivariate.png` |
| Figure 6 (Monte Carlo NPV/IRR distributions) | `figures.py` | `figures/Fig6_MonteCarlo.png` |
| Figure 7 (2D viability frontier) | `figures.py` | `figures/Fig7_Heatmap.png` |
| Supplementary Fig. S1 (RPAF radar) | `figures.py` | `figures/FigS1_Radar_supplementary.png` |
| Supplementary Fig. S2 (validation scatter, single panel w/ CI) | `figures.py` | `figures/FigS2_ValidationScatter_supplementary.png` |
| Supplementary Fig. S3 (regression diagnostics) | `figures.py` | `figures/FigS3_Diagnostics_supplementary.png`, `results/diagnostics_results.json` |

The `results/financial_results.json` file also contains an `sc_tariff_scenarios`
block (baseline/upper-bound/conservative self-consumption scenarios) — this is
**not** a numbered table in the current manuscript; retained as supplementary
sensitivity data only.

---

## Key results — current submission

### Table 4. Baseline case study (self-consumption model, current SSUP policy)

| Metric | Value |
|--------|-------|
| NPV | 8.31 million THB |
| IRR | 9.42% |
| BCR | 1.29 |
| LCOE | 3.31 THB/kWh |

### Table 8. Monte Carlo probabilistic risk analysis (3,000 joint draws)

| Statistic | NPV (M THB) | IRR (%) |
|---|---|---|
| Median | 8.30 | 9.36 |
| P(NPV > 0) | 93.4% | — |
| P(IRR > discount rate) | — | 94.7% |

### Table 7. Regression — univariate vs. multivariate vs. clustered

| | Univariate | Multivariate (conv. SE) | Multivariate (clustered SE) |
|---|---|---|---|
| RPAF Score | 0.145*** (0.019) | 0.150*** (0.015) | 0.150*** (0.010) |
| R² | 0.574 | 0.792 | 0.792 |
| n | 45 | 45 | 45 |

### Table 9. Bootstrap validation of the RPAF coefficient (2,000 resamples)

| Method | Mean coef. | 95% CI | % positive |
|---|---|---|---|
| Project-level (i.i.d.) bootstrap | 0.150 | [0.130, 0.172] | 100.0% |
| Country-cluster bootstrap | 0.149 | [0.131, 0.189] | 100.0% |

### Table 10. Leave-one-country-out sensitivity

RPAF coefficient remains positive and significant (p < 0.001) regardless of
which country is excluded, ranging from 0.137 to 0.162.

---

## Validation dataset

`validation_dataset.csv` — 45 institutional PV projects (100-1,000 kWp) across
6 ASEAN countries (2019-2024), compiled via secondary data synthesis from
published feasibility studies. Columns: `Country, Capacity_kWp,
Institution_type, Year, RPAF_Score, IRR_pct, Source_ref, DOI`. Source
citations are listed separately in the Supplementary Material as `[SR1]`-`[SR17]`,
distinct from the main manuscript's numbered reference list `[1]`-`[53]`.

---

## RPAF dimension weights

| Dimension | Weight | Key source |
|-----------|--------|-----------|
| Policy Stability | 30% | North (1990); Schmidt & Sewerin (2019) |
| Financial Incentives | 25% | Polzin et al. (2019) |
| Regulatory Environment | 20% | Sadeghi et al. (2025) |
| Market Maturity | 15% | Kostakis (2024) |
| Implementation Barriers | 10% | Mamat et al. (2025) |

**Limitation, disclosed in the manuscript (Section 4.5)**: RPAF assigns one
score per country-year to every project in that country. The multivariate
model (`multivariate_validation.py`) and the bootstrap/LOCO checks
(`bootstrap_validation.py`) rule out confounding by project-level factors
(scale, vintage, institution type) but cannot rule out unmeasured
country-level confounds (e.g., currency risk, grid capacity).

---

## Running tests

```bash
python test_financial.py       # 13 tests — financial model
python test_rpaf.py            # 10 tests
python test_validation.py      # 13 tests — univariate regression
python test_multivariate.py    # 8 tests — multivariate regression, diagnostics, VIF
python test_uncertainty.py     # 7 tests — Monte Carlo, heatmap, bootstrap, LOCO
```

All **51 tests** pass on Python 3.12. Note that `test_uncertainty.py` involves
stochastic Monte Carlo and bootstrap draws; its assertions use wide but
principled tolerances (e.g., MC median NPV within 25% of the deterministic
baseline) rather than exact equality, since exact reproducibility of a
pseudo-random draw is not the property being tested — robustness of the
qualitative conclusion is.

---

## Citation

```bibtex
@article{saengsuwan2026netbilling,
  author  = {Saengsuwan, Thanapon},
  title   = {Net Billing, Policy Quality, and the Economics of Institutional
             Solar {PV} Investment: A Probabilistic and Cross-Country
             Assessment for {ASEAN}},
  journal = {Renewable and Sustainable Energy Reviews},
  year    = {2026},
  note    = {Submitted}
}
```

---

## License
MIT License — see `LICENSE` for details.
