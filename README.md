# Net-Billing, Policy Quality, and Institutional Solar PV Returns — Reproducible Code & Data

**Paper:** Saengsuwan T, Kaewpia T. "Does Policy Quality Pay? Net-Billing Design,
Project Scale, and the Returns to Institutional Solar PV Investment in ASEAN."
*Utilities Policy* (submitted).

---

## Model history (read this first)

This repository has been used across two submissions to *Utilities Policy*:

| | First submission (JUIP-D-25-02437, superseded) | Current submission |
|---|---|---|
| Revenue model | 100% of generation sold at a fixed feed-in tariff (FIT_RATE) | Self-consumption bill-offset + generalized net-billing rate |
| System description | "Smart microgrid" | "Smart grid-connected" system (no battery storage/islanding — does not meet IEC 62898-1 microgrid definition) |
| Baseline NPV / IRR | 8.61 M THB / 9.94% | 8.31 M THB / 9.42% |
| Code | `legacy_fit_model.py` (preserved, not used) | `financial_model.py` (current) |

The self-consumption model was adopted because a guaranteed institutional export
tariff is not available under Thailand's Solar Self-Sufficiency Programme (SSUP);
selling 100% of output at a fixed FiT rate, as in the original submission, does
not reflect current regulatory practice. **`legacy_fit_model.py` is retained
only so the original submission's numbers remain independently reproducible on
request — it is not cited in the current manuscript and should not be run as
part of `run_all.py`.**

**`rpaf_analysis.py` is also superseded** — it is an early monolithic draft that
predates the modular pipeline (`financial_model.py` / `rpaf_model.py` /
`validation_analysis.py` / `multivariate_validation.py`) and used a synthetic
placeholder validation dataset before the real 45-project data was obtained.
It is retained for provenance only, is clearly marked SUPERSEDED in its header,
and is excluded from `run_all.py` and all test files. **Only the modular
pipeline listed under "Project structure" below is part of the current
reproducibility package.**

---

## Reproducing all results in one command

```bash
git clone https://github.com/thanaponsae/RPAF_Project.git
cd RPAF_Project
pip install -r requirements.txt
python run_all.py
```

All results appear in `results/` (JSON) and `figures/` (PNG, Fig1-5 main text + FigS1-3 supplementary).

---

## Project structure

```
├── parameters.py             # Central parameter store (Table 2)
├── financial_model.py        # CURRENT: self-consumption + net-billing model
├── legacy_fit_model.py       # SUPERSEDED: original FiT-export model (JUIP-D-25-02437) — reference only
├── rpaf_model.py              # RPAF scores & country rankings
├── validation_analysis.py     # Univariate OLS regression, Pearson r, Spearman rho
├── multivariate_validation.py # NEW: multivariate OLS (scale, vintage, institution
│                               #      type controls), VIF, country-clustered SEs
├── figures.py                 # All manuscript figures (Fig1-5 main text + FigS1-3 supplementary)
├── run_all.py                 # Master script — runs everything (excl. legacy model)
├── validation_dataset.csv     # 45 institutional PV projects (Table A2)
├── test_financial.py          # 13 unit tests — current financial model
├── test_rpaf.py                # 10 unit tests — RPAF model
├── test_validation.py          # 13 unit tests — univariate regression
├── test_multivariate.py        # NEW: 6 unit tests — multivariate regression
├── requirements.txt
└── README.md
```

---

## Scripts overview

| Script | Purpose | Output |
|--------|---------|--------|
| `parameters.py` | All parameters (Table 2) | — |
| `financial_model.py` | NPV/IRR/BCR/LCOE/SPB/DPB (Table 3), net-billing sweeps (Tables 4-5), tornado (Fig 2) | `results/financial_results.json` |
| `rpaf_model.py` | RPAF scores, rankings (Fig 4) | `results/rpaf_results.json` |
| `validation_analysis.py` | Univariate OLS, Pearson, Spearman | `results/validation_results.json` |
| `multivariate_validation.py` | Multivariate OLS, VIF, cluster-robust SE (NEW) | `results/multivariate_results.json` |
| `figures.py` | Figures 1-5 + supplementary S1-3 | `figures/Fig*.png`, `results/diagnostics_results.json` |
| `run_all.py` | Run everything | all of the above |

---

## Table and figure numbering (matches the manuscript exactly)

| Manuscript item | Source script | Output file |
|---|---|---|
| Table 1 (system config) | static, not code-generated | manuscript text only |
| Table 2 (parameters) | `parameters.py` | — |
| Table 3 (baseline case study) | `financial_model.py` | `results/financial_results.json` → `baseline` |
| Table 4 (net-billing, SC=70%) | `financial_model.py` | `results/financial_results.json` → `netbilling_sweep_SC70` |
| Table 5 (net-billing, SC=50%) | `financial_model.py` | `results/financial_results.json` → `netbilling_sweep_SC50` |
| Table 6 (regression, univariate + multivariate) | `multivariate_validation.py` | `results/multivariate_results.json` |
| Figure 1 (cash flow / cumulative NPV) | `figures.py` | `figures/Fig1_CashFlow.png` |
| Figure 2 (tornado) | `figures.py` | `figures/Fig2_Tornado.png` |
| Figure 3 (net-billing sensitivity) | `figures.py` | `figures/Fig3_NetBilling.png` |
| Figure 4 (RPAF bar / ranking) | `figures.py` | `figures/Fig4_RPAF_Bar.png` |
| Figure 5 (RPAF univariate + multivariate partial-effect) | `figures.py` | `figures/Fig5_Multivariate.png` |
| Supplementary Fig. S1 (RPAF radar) | `figures.py` | `figures/FigS1_Radar_supplementary.png` |
| Supplementary Fig. S2 (validation scatter, single panel w/ CI) | `figures.py` | `figures/FigS2_ValidationScatter_supplementary.png` |
| Supplementary Fig. S3 (regression diagnostics: residual-vs-fitted, Q-Q plot) | `figures.py` | `figures/FigS3_Diagnostics_supplementary.png`, `results/diagnostics_results.json` |

The `results/financial_results.json` file also contains a `sc_tariff_scenarios`
block (baseline/upper-bound/conservative self-consumption scenarios) — this is
**not** a numbered table in the current manuscript; it is retained as
supplementary sensitivity data only, superseded as the paper's headline
sensitivity result by Tables 4-5 above.

---

## Key results — current submission

### Table 3. Baseline case study (self-consumption model, current SSUP policy)

| Metric | Value |
|--------|-------|
| NPV | 8.31 million THB |
| IRR | 9.42% |
| BCR | 1.29 |
| Simple Payback | 10.0 years |
| Discounted Payback | 15.6 years |
| LCOE | 3.31 THB/kWh |

### Table 4. Net-billing sensitivity, SC = 70%

| Export credit (THB/kWh) | NPV (M THB) | IRR (%) | BCR |
|---|---|---|---|
| 0.00 (current policy) | 8.31 | 9.42 | 1.29 |
| 1.00 | 11.52 | 10.53 | 1.41 |
| 1.50 | 13.13 | 11.07 | 1.46 |
| 2.20 | 15.38 | 11.82 | 1.54 |
| 3.00 | 17.95 | 12.66 | 1.63 |

### Table 5. Net-billing sensitivity, SC = 50% (conservative)

| Export credit (THB/kWh) | NPV (M THB) | IRR (%) |
|---|---|---|
| 0.00 | −1.87 | 5.54 |
| 0.50 | 0.81 | 6.63 |
| 1.00 | 3.48 | 7.66 |
| 1.50 | 6.16 | 8.65 |
| 2.00 | 8.84 | 9.61 |

Viability-restoring export credit under this scenario: **≈0.35 THB/kWh**
(exact crossing point; see `Fig3_NetBilling.png`).

### Table 6. Regression — univariate vs. multivariate

| | (1) Univariate | (2) Multivariate | (2′) Multivariate, clustered SE |
|---|---|---|---|
| RPAF Score | 0.145*** (SE 0.019) | 0.150*** (SE 0.015) | 0.150*** (SE 0.010) |
| ln(Capacity) | — | 0.903*** | 0.903*** |
| Vintage (yrs since 2019) | — | −0.203* | −0.203 (n.s., p=0.40) |
| R² | 0.574 | 0.792 | 0.792 |
| n | 45 | 45 | 45 |

*p<0.05, ***p<0.001. Country-clustered SEs use only 6 clusters — below the
conventional ~30-cluster rule of thumb for reliable cluster-robust inference;
this is disclosed as a limitation in Section 4.4 of the manuscript, and the
loss of significance for vintage under clustering should not be read as
evidence against the vintage-decay finding.

---

## Validation dataset

`validation_dataset.csv` — 45 institutional PV projects (100-1,000 kWp) across
6 ASEAN countries (2019-2024), compiled from published feasibility studies via
secondary data synthesis. Columns: `Country, Capacity_kWp, Institution_type,
Year, RPAF_Score, IRR_pct, Source_ref, DOI`. Every project cites its source.

---

## RPAF dimension weights

Derived from a systematic review of 18 empirical studies (Section 2.5):

| Dimension | Weight | Key source |
|-----------|--------|-----------|
| Policy Stability | 30% | North (1990); Schmidt & Sewerin (2019) |
| Financial Incentives | 25% | Polzin et al. (2019) |
| Regulatory Environment | 20% | Sadeghi et al. (2025) |
| Market Maturity | 15% | Kostakis (2024) |
| Implementation Barriers | 10% | Mamat et al. (2025) |

**Limitation, disclosed in the manuscript**: RPAF assigns one score per
country-year to every project in that country. The multivariate model
(`multivariate_validation.py`) rules out confounding by project-level factors
(scale, vintage, institution type) but cannot rule out unmeasured country-level
confounds (e.g., currency risk, grid capacity) correlated with policy quality.

---

## Running tests

```bash
python test_financial.py       # 13 tests — current self-consumption model
python test_rpaf.py            # 10 tests
python test_validation.py      # 13 tests — univariate regression
python test_multivariate.py    # 6 tests — multivariate regression (NEW)
```

All 42 tests pass on Python 3.12.

---

## Citation

```bibtex
@article{saengsuwan2026netbilling,
  author  = {Saengsuwan, Thanapon and Kaewpia, Teerawat},
  title   = {Does Policy Quality Pay? Net-Billing Design, Project Scale,
             and the Returns to Institutional Solar {PV} Investment in {ASEAN}},
  journal = {Utilities Policy},
  year    = {2026},
  note    = {Submitted}
}
```

---

## License
MIT License — see `LICENSE` for details.
