"""
financial_model.py
==================
CURRENT MODEL (matches manuscript Section 2.4, Table 2/3/4). Self-consumption
revenue model with generalized net-billing (export-credit) rate. Replaces the
legacy FiT-export model (see legacy_fit_model.py) used in the earlier
JUIP-D-25-02437 submission.

revenue_t = self_consumed_t x retail_tariff_t
          + exported_t      x export_credit_t   (0 under current SSUP policy)
          + carbon_credit_t

Output: results/financial_results.json
Run:    python financial_model.py
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from parameters import (
    CAPACITY_KWP, IRRADIATION, PERFORMANCE_RATIO, AVAILABILITY,
    DEGRADATION, LIFETIME, DISCOUNT_RATE, CARBON_PRICE,
    EMISSION_FACTOR, OM_RATE, STAFF_COST, TAX_RATE, CAPEX,
    RETAIL_TARIFF, SELF_CONSUMPTION, EXPORT_CREDIT, INFLATION
)


def annual_energy(year: int, pr_mult: float = 1.0) -> float:
    degrade = (1 - DEGRADATION) ** (year - 1)
    return (CAPACITY_KWP * IRRADIATION * PERFORMANCE_RATIO
            * pr_mult * AVAILABILITY * 365 * degrade)


def annual_cf(year: int, capex_mult=1.0, tariff_mult=1.0, sc=SELF_CONSUMPTION,
              export_credit=EXPORT_CREDIT, pr_mult=1.0, om_mult=1.0,
              carbon_mult=1.0, tariff0=RETAIL_TARIFF) -> dict:
    en = annual_energy(year, pr_mult)
    esc = (1 + INFLATION) ** (year - 1)
    tariff_t = tariff0 * tariff_mult * esc
    self_consumed = en * sc
    exported = en * (1 - sc)
    rev_bill = self_consumed * tariff_t
    rev_export = exported * export_credit * esc
    rev_carbon = en / 1000 * EMISSION_FACTOR * CARBON_PRICE * carbon_mult
    revenue = rev_bill + rev_export + rev_carbon
    om_cost = (en * OM_RATE + STAFF_COST) * om_mult * esc
    ebit = revenue - om_cost
    tax = max(ebit, 0) * TAX_RATE
    net_cf = ebit - tax
    return {"year": year, "energy_kwh": round(en, 2),
            "rev_bill": round(rev_bill, 2), "rev_export": round(rev_export, 2),
            "rev_carbon": round(rev_carbon, 2), "revenue": round(revenue, 2),
            "om_cost": round(om_cost, 2), "ebit": round(ebit, 2),
            "net_cf": round(net_cf, 2)}


def build_cashflows(capex_mult=1.0, tariff_mult=1.0, sc=SELF_CONSUMPTION,
                     export_credit=EXPORT_CREDIT, pr_mult=1.0, om_mult=1.0,
                     carbon_mult=1.0, tariff0=RETAIL_TARIFF):
    rows = [annual_cf(y, capex_mult, tariff_mult, sc, export_credit,
                       pr_mult, om_mult, carbon_mult, tariff0)
            for y in range(1, LIFETIME + 1)]
    cfs = np.array([-CAPEX * capex_mult] + [r["net_cf"] for r in rows])
    return cfs, rows


def npv(cfs, dr=DISCOUNT_RATE):
    return float(sum(cf / (1 + dr) ** t for t, cf in enumerate(cfs)))


def irr(cfs, tol=1e-10):
    lo, hi, mid = -0.9999, 10.0, 0.0
    for _ in range(15_000):
        mid = (lo + hi) / 2
        val = sum(cf / (1 + mid) ** t for t, cf in enumerate(cfs))
        if abs(val) < tol:
            break
        lo, hi = (mid, hi) if val > 0 else (lo, mid)
    return float(mid)


def payback(cfs, discounted=False, dr=DISCOUNT_RATE):
    cap = abs(cfs[0]); cum = 0.0
    for y in range(1, len(cfs)):
        cf = cfs[y] / (1 + dr) ** y if discounted else cfs[y]
        cum += cf
        if cum >= cap:
            return float(y - 1 + (cap - (cum - cf)) / cf)
    return float("inf")


def lcoe(cfs, rows, dr=DISCOUNT_RATE):
    cap = abs(cfs[0])
    num = cap + sum(r["om_cost"] / (1 + dr) ** r["year"] for r in rows)
    den = sum(r["energy_kwh"] / (1 + dr) ** r["year"] for r in rows)
    return float(num / den)


def bcr(cfs, rows, dr=DISCOUNT_RATE):
    cap = abs(cfs[0])
    pv_om = sum(r["om_cost"] / (1 + dr) ** r["year"] for r in rows)
    pv_rev = sum(r["revenue"] / (1 + dr) ** r["year"] for r in rows)
    return float(pv_rev / (cap + pv_om))


def summarize(cfs, rows, dr=DISCOUNT_RATE):
    spb = payback(cfs)
    dpb = payback(cfs, discounted=True, dr=dr)
    return {
        "npv_M": round(npv(cfs, dr) / 1e6, 4),
        "irr_pct": round(irr(cfs) * 100, 4),
        "bcr": round(bcr(cfs, rows, dr), 4),
        "spb_yr": round(spb, 2) if spb != float("inf") else None,
        "dpb_yr": round(dpb, 2) if dpb != float("inf") else None,
        "lcoe_THBkWh": round(lcoe(cfs, rows, dr), 4),
    }


def main():
    cfs_b, rows_b = build_cashflows()
    res = summarize(cfs_b, rows_b)
    print("=" * 60)
    print("TABLE 3 — BASELINE ECONOMIC PERFORMANCE (self-consumption model, current policy x=0)")
    print("=" * 60)
    for k, v in res.items():
        print(f"  {k:<18}: {v}")

    cum_disc = [0.0]; run = -CAPEX
    for y in range(1, LIFETIME + 1):
        run += cfs_b[y] / (1 + DISCOUNT_RATE) ** y
        cum_disc.append(round(run, 2))

    SC_SCENARIOS = {
        "Baseline (SC=70%, tariff=4.75)": dict(sc=0.70, tariff0=4.75),
        "Upper bound (SC=100%)": dict(sc=1.00, tariff0=4.75),
        "Conservative (SC=50%, tariff=4.50)": dict(sc=0.50, tariff0=4.50),
    }
    print("\nSUPPLEMENTARY — SC / TARIFF SCENARIOS (not a numbered table in the main text; "
          "superseded as the paper's primary sensitivity result by Tables 4-5 below):")
    sc_table = []
    for name, kw in SC_SCENARIOS.items():
        c, r = build_cashflows(**kw)
        s = summarize(c, r)
        via = "High viability" if s["npv_M"] > 15 else ("Viable" if s["npv_M"] > 0 else "Unviable")
        print(f"  {name:<38} NPV={s['npv_M']:>7.2f}M IRR={s['irr_pct']:>6.2f}% BCR={s['bcr']:.2f} {via}")
        sc_table.append({"scenario": name, **s, "viability": via})

    print("\nTABLE 4 — NET-BILLING SWEEP, SC=70% (baseline):")
    nb_sweep = []
    for ec in [0.0, 1.00, 1.50, 2.20, 3.00]:
        c, r = build_cashflows(export_credit=ec)
        s = summarize(c, r)
        print(f"  x={ec:.2f} THB/kWh: NPV={s['npv_M']:>7.2f}M IRR={s['irr_pct']:>6.2f}% BCR={s['bcr']:.2f} DPB={s['dpb_yr']}")
        nb_sweep.append({"export_credit_THB_kWh": ec, **s})

    print("\nTABLE 5 — NET-BILLING SWEEP, SC=50% (conservative):")
    nb_sweep_c = []
    for ec in [0.0, 0.5, 1.0, 1.5, 2.0]:
        c, r = build_cashflows(sc=0.50, export_credit=ec)
        s = summarize(c, r)
        print(f"  x={ec:.2f} THB/kWh: NPV={s['npv_M']:>7.2f}M IRR={s['irr_pct']:>6.2f}%")
        nb_sweep_c.append({"export_credit_THB_kWh": ec, **s})

    TVARS = [
        ("Self-consumption ratio", dict(sc=0.56), dict(sc=0.84)),
        ("Retail tariff", dict(tariff_mult=0.80), dict(tariff_mult=1.20)),
        ("Initial capital cost", dict(capex_mult=1.20), dict(capex_mult=0.80)),
        ("O&M costs", dict(om_mult=1.20), dict(om_mult=0.80)),
    ]
    tornado = []
    for label, klo, khi in TVARS:
        clo, _ = build_cashflows(**klo)
        chi, _ = build_cashflows(**khi)
        tornado.append({"variable": label, "npv_low": round(npv(clo)/1e6, 3),
                         "npv_high": round(npv(chi)/1e6, 3)})
    tornado.append({"variable": "Discount rate",
                     "npv_low": round(npv(cfs_b, dr=DISCOUNT_RATE*1.2)/1e6, 3),
                     "npv_high": round(npv(cfs_b, dr=DISCOUNT_RATE*0.8)/1e6, 3)})
    c0, _ = build_cashflows(export_credit=0.0)
    c1, _ = build_cashflows(export_credit=2.20)
    tornado.append({"variable": "Export-credit (net-billing) rate",
                     "npv_low": round(npv(c0)/1e6, 3), "npv_high": round(npv(c1)/1e6, 3)})
    tornado.sort(key=lambda x: abs(x["npv_high"] - x["npv_low"]))
    print("\nFIGURE 2 DATA — Tornado sensitivity (printed for reference; see figures/Fig2_Tornado.png):")
    for t in tornado:
        print(f"  {t['variable']:<32} low={t['npv_low']:>7.2f}M  high={t['npv_high']:>7.2f}M")

    os.makedirs("results", exist_ok=True)
    out = {"baseline": res, "cum_disc_npv": cum_disc, "cashflows": cfs_b.tolist(),
           "components": rows_b, "sc_tariff_scenarios": sc_table,
           "netbilling_sweep_SC70": nb_sweep, "netbilling_sweep_SC50": nb_sweep_c,
           "tornado": tornado}
    with open("results/financial_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[Saved] results/financial_results.json")
    return out


if __name__ == "__main__":
    main()
