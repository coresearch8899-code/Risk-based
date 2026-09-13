"""
parameters.py — Central parameter store
========================================
All scripts import from here. Change once, all results update.
Source: Table 2, Saengsuwan & Kaewpia (2026) Utilities Policy
"""
CAPACITY_KWP      = 501.1
IRRADIATION       = 5.1
PERFORMANCE_RATIO = 0.80
AVAILABILITY      = 0.99
DEGRADATION       = 0.008
LIFETIME          = 25
DISCOUNT_RATE     = 0.0631
CARBON_PRICE      = 200.0
EMISSION_FACTOR   = 0.5692
OM_RATE           = 0.05
STAFF_COST        = 180_000.0
INFLATION         = 0.025
EXCHANGE_RATE     = 33.5
TAX_RATE          = 0.0        # Govt university: Revenue Code §3(1)
CAPEX             = 24_930_000.0

# --- Self-consumption revenue model (current model, Utilities Policy submission) ---
# Consistent with Thailand's Solar Self-Sufficiency Programme (SSUP): institutional
# self-consumption tariff, NOT a guaranteed feed-in export tariff. Baseline export
# credit is 0 THB/kWh (current policy); EXPORT_CREDIT is a policy-design parameter
# swept in the net-billing sensitivity analysis (financial_model.py).
RETAIL_TARIFF     = 4.75        # THB/kWh, institutional retail tariff (Year 1)
SELF_CONSUMPTION  = 0.70        # baseline self-consumption ratio (SC)
EXPORT_CREDIT     = 0.0         # THB/kWh, baseline net-billing / export-credit rate

# DEPRECATED: retained only so that legacy FiT-export results (the original
# JUIP-D-25-02437 submission, superseded by the self-consumption model above)
# remain reproducible on request. NOT used by the current financial_model.py
# baseline. See README "Model history" section.
FIT_RATE_LEGACY   = 4.12

RPAF_WEIGHTS = {
    "Policy Stability":        0.30,
    "Financial Incentives":    0.25,
    "Regulatory Environment":  0.20,
    "Market Maturity":         0.15,
    "Implementation Barriers": 0.10,
}

COUNTRY_SCORES = {
    "Thailand":    {"Policy Stability":85,"Financial Incentives":78,
                    "Regulatory Environment":72,"Market Maturity":80,
                    "Implementation Barriers":75},
    "Singapore":   {"Policy Stability":90,"Financial Incentives":65,
                    "Regulatory Environment":85,"Market Maturity":85,
                    "Implementation Barriers":90},
    "Malaysia":    {"Policy Stability":75,"Financial Incentives":70,
                    "Regulatory Environment":68,"Market Maturity":75,
                    "Implementation Barriers":80},
    "Vietnam":     {"Policy Stability":70,"Financial Incentives":85,
                    "Regulatory Environment":60,"Market Maturity":70,
                    "Implementation Barriers":65},
    "Philippines": {"Policy Stability":65,"Financial Incentives":75,
                    "Regulatory Environment":65,"Market Maturity":65,
                    "Implementation Barriers":60},
    "Indonesia":   {"Policy Stability":60,"Financial Incentives":60,
                    "Regulatory Environment":55,"Market Maturity":60,
                    "Implementation Barriers":55},
}
COUNTRY_ORDER = ["Thailand","Singapore","Malaysia","Vietnam","Philippines","Indonesia"]
DIMS          = list(RPAF_WEIGHTS.keys())
