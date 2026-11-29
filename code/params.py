"""
params.py - single source of truth for every numerical input (Table 1 of the paper).

Main case: specific yield calibrated to PVGIS-ERA5 (Chiang Rai, 2018-2023) and carbon
revenue at the TGO FY2569 weighted-average price of renewable-energy T-VER credits
(the university sells T-VER credits). pv_model.legacy_check() reproduces the
author's earlier model (NPV 8.3064 M THB, IRR 9.4173 %) with the earlier inputs.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# ---------------- case-study system (Chiang Rai Rajabhat University) ----------
CAPACITY_KWP = 501.1          # kWp
# * IRRADIATION is an effective value calibrated so that P*H*PR0*A*365 = P*Y_PVGIS,
#   i.e. year-1 net specific yield = PVGIS-ERA5 2018-2023 mean (1,430.3 kWh/kWp, which
#   already includes system losses); PR and yield multipliers in the Monte Carlo are
#   relative to this calibrated baseline, not additional losses.
# * Carbon revenue: none in the main case (decision 2026-11-28: registration and sale records are
#   not documented). TGO trade price for the renewable-electricity methodology (52.28 THB/t),
#   all-REF average (39.95) and latest trade (250 THB/t) are sensitivity cases.
# * RETAIL_TARIFF 4.75 is the documented design value. The 2025 PEA bills (TOU 4224) give an
#   avoided rate of 4.09 THB/kWh (energy + Ft + VAT) and 4.69 with the demand-charge saving
#   (results/case/tariff_bills.json); both are scenarios.
LEGACY_IRRADIATION = 5.1      # kWh m-2 day-1, author's earlier design value
LEGACY_CARBON_PRICE = 200.0   # THB tCO2-1, earlier assumption
PVGIS_YIELD = 1430.3324933333333
LEGACY_YIELD = 1474.308
IRRADIATION = LEGACY_IRRADIATION * PVGIS_YIELD / LEGACY_YIELD   # = 4.948
TGO_CARBON_PRICE = 52.28      # THB tCO2-1, TGO carbon market (cc_02_01), methodology "renewable
                              # electricity generation", weighted average of all trades FY2016-FY2569
TGO_REF_ALL_PRICE = 39.95     # THB tCO2-1, all renewable-energy (REF) methodologies, FY2569
TGO_LATEST_PRICE = 250.0      # THB tCO2-1, latest market price, renewable electricity generation
PERFORMANCE_RATIO = 0.80
AVAILABILITY = 0.99
DEGRADATION = 0.008           # yr-1
LIFETIME = 25                 # yr
DISCOUNT_RATE = 0.0631
CARBON_PRICE = 0.0            # THB tCO2-1, main case: no carbon revenue (T-VER sale not documented);
                              # TGO trade price 52.28, 39.95 and 250 THB/t are sensitivity cases
EMISSION_FACTOR = 0.5692      # tCO2 MWh-1
OM_RATE = 0.05                # THB kWh-1 (variable O&M)
STAFF_COST = 180_000.0        # THB yr-1 (fixed O&M)
ESCALATION = 0.025            # yr-1, applied to tariff, export credit and O&M
CAPEX = 24_930_000.0          # THB
RETAIL_TARIFF = 4.75          # THB kWh-1, year 1
SELF_CONSUMPTION = 0.70       # baseline self-consumption ratio
EXPORT_CREDIT = 0.0           # THB kWh-1, current policy

# ---------------- input uncertainty (this study) --------------------------
# kind: 'tri' (lo, mode, hi) | 'norm' (mean, sd, lo_clip, hi_clip) | 'unif' (lo, hi)
UNCERTAIN = {
    "sc":         ("tri",  (0.50, 0.70, 0.90)),
    "tariff_mult":("norm", (1.00, 0.05, 0.80, 1.20)),
    "disc_rate":  ("norm", (0.0631, 0.00631, 0.03, 0.10)),
    "capex_mult": ("norm", (1.00, 0.10, 0.70, 1.30)),
    "irr_mult":   ("norm", (1.00, 0.05, 0.85, 1.15)),   # long-term irradiation
    "pr":         ("tri",  (0.75, 0.80, 0.85)),
    "degr":       ("tri",  (0.005, 0.008, 0.012)),
    "om_mult":    ("norm", (1.00, 0.15, 0.55, 1.45)),
    "escal":      ("unif", (0.015, 0.035)),
}
LABELS = {
    "sc": "Self-consumption ratio",
    "tariff_mult": "Retail tariff",
    "disc_rate": "Discount rate",
    "capex_mult": "Capital cost",
    "irr_mult": "Solar resource",
    "pr": "Performance ratio",
    "degr": "Degradation rate",
    "om_mult": "O&M cost",
    "escal": "Price escalation",
}

SEED = 20261127
