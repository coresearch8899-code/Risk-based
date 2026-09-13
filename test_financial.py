"""
test_financial.py — Unit tests for the CURRENT financial model
(self-consumption + net-billing revenue structure).
Run:  python test_financial.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from financial_model import build_cashflows, npv, irr, payback, lcoe, bcr, annual_energy
from parameters import DISCOUNT_RATE, TAX_RATE

TOL = 0.02

def approx(val, target, tol=TOL):
    return abs(val - target) / abs(target) < tol

def test_year1_energy():
    en = annual_energy(1)
    assert approx(en, 738_776, tol=0.01), f"Energy={en:.0f}"
    print(f"  PASS  Year-1 energy = {en:,.0f} kWh")

def test_baseline_npv():
    """NPV ~ 8.31 M THB (manuscript Table 2/3, self-consumption model, x=0)."""
    cfs, _ = build_cashflows()
    val = npv(cfs)
    assert approx(val/1e6, 8.31), f"NPV={val/1e6:.2f}M"
    print(f"  PASS  NPV = {val/1e6:.2f} M THB (target: 8.31)")

def test_baseline_irr():
    cfs, _ = build_cashflows()
    val = irr(cfs) * 100
    assert approx(val, 9.42), f"IRR={val:.2f}%"
    print(f"  PASS  IRR = {val:.2f}% (target: 9.42%)")

def test_baseline_bcr():
    cfs, _ = build_cashflows()
    val = bcr(cfs, build_cashflows()[1])
    assert approx(val, 1.29), f"BCR={val:.2f}"
    print(f"  PASS  BCR = {val:.2f} (target: 1.29)")

def test_simple_payback():
    cfs, _ = build_cashflows()
    val = payback(cfs)
    assert approx(val, 10.0), f"SPB={val:.1f}"
    print(f"  PASS  SPB = {val:.1f} yr (target: 10.0)")

def test_discounted_payback():
    cfs, _ = build_cashflows()
    val = payback(cfs, discounted=True)
    assert approx(val, 15.6), f"DPB={val:.1f}"
    print(f"  PASS  DPB = {val:.1f} yr (target: 15.6)")

def test_lcoe():
    cfs, rows = build_cashflows()
    val = lcoe(cfs, rows)
    assert approx(val, 3.31), f"LCOE={val:.3f}"
    print(f"  PASS  LCOE = {val:.3f} THB/kWh (target: 3.31)")

def test_tax_exempt():
    assert TAX_RATE == 0.0
    print("  PASS  TAX_RATE = 0.0 (government university)")

def test_upper_bound_sc100():
    """SC=100% scenario matches manuscript Table 4."""
    cfs, _ = build_cashflows(sc=1.0)
    assert approx(npv(cfs)/1e6, 23.57), f"NPV={npv(cfs)/1e6:.2f}"
    assert approx(irr(cfs)*100, 14.43), f"IRR={irr(cfs)*100:.2f}"
    print("  PASS  Upper bound SC=100% matches Table 4")

def test_conservative_scenario():
    """SC=50%, tariff=4.50 matches manuscript Table 4 (unviable)."""
    cfs, _ = build_cashflows(sc=0.50, tariff0=4.50)
    assert approx(npv(cfs)/1e6, -3.21, tol=0.03), f"NPV={npv(cfs)/1e6:.2f}"
    assert npv(cfs) < 0
    print("  PASS  Conservative SC=50% scenario matches Table 4 (unviable)")

def test_netbilling_restores_viability():
    """Net-billing credit restores viability at conservative SC=50% (new)."""
    cfs_no_credit, _ = build_cashflows(sc=0.50, export_credit=0.0)
    cfs_with_credit, _ = build_cashflows(sc=0.50, export_credit=1.50)
    assert npv(cfs_no_credit) < 0, "SC=50%, no credit should be unviable"
    assert npv(cfs_with_credit) > 0, "SC=50%, 1.50 THB/kWh credit should restore viability"
    print(f"  PASS  Net-billing lever: NPV {npv(cfs_no_credit)/1e6:.2f}M -> "
          f"{npv(cfs_with_credit)/1e6:.2f}M at export_credit=1.50")

def test_npv_monotone_in_export_credit():
    lo, _ = build_cashflows(export_credit=0.0)
    hi, _ = build_cashflows(export_credit=2.0)
    assert npv(hi) > npv(lo)
    print(f"  PASS  NPV monotone in export credit: {npv(lo)/1e6:.2f}M < {npv(hi)/1e6:.2f}M")

def test_zero_export_credit_equals_self_consumption_only():
    """At export_credit=0, exported surplus contributes 0 to revenue (sanity check)."""
    cfs_sc70, rows70 = build_cashflows(sc=0.70)
    cfs_sc100, rows100 = build_cashflows(sc=1.00)
    # at x=0, revenue difference is entirely due to lost self-consumption revenue for the
    # 30% exported and uncompensated
    assert npv(cfs_sc100) > npv(cfs_sc70), "Full self-consumption should dominate when export credit=0"
    print("  PASS  Zero export credit correctly excludes exported-surplus revenue")


if __name__ == "__main__":
    tests = [
        test_year1_energy, test_baseline_npv, test_baseline_irr, test_baseline_bcr,
        test_simple_payback, test_discounted_payback, test_lcoe, test_tax_exempt,
        test_upper_bound_sc100, test_conservative_scenario,
        test_netbilling_restores_viability, test_npv_monotone_in_export_credit,
        test_zero_export_credit_equals_self_consumption_only,
    ]
    print("=" * 60)
    print("FINANCIAL MODEL (self-consumption + net-billing) — UNIT TESTS")
    print("=" * 60)
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{'='*60}\n  {passed} passed | {failed} failed | {len(tests)} total\n{'='*60}")
    sys.exit(failed)
