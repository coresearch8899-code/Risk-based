"""
test_multivariate.py — Unit tests for multivariate_validation.py
Run:  python test_multivariate.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from multivariate_validation import load, main
import statsmodels.formula.api as smf


def test_rpaf_capacity_independence():
    df = load()
    corr = df["RPAF_Score"].corr(df["Capacity_kWp"])
    assert abs(corr) < 0.15, f"RPAF-capacity correlation too high: {corr}"
    print(f"  PASS  RPAF-capacity correlation = {corr:.3f} (< 0.15, no confound)")


def test_multivariate_rpaf_significant():
    df = load()
    m = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                data=df).fit()
    assert m.pvalues["RPAF_Score"] < 0.001, f"p={m.pvalues['RPAF_Score']}"
    assert m.params["RPAF_Score"] > 0
    print(f"  PASS  Multivariate RPAF coef={m.params['RPAF_Score']:.3f}, "
          f"p={m.pvalues['RPAF_Score']:.2e}")


def test_r2_improves_with_controls():
    df = load()
    m1 = smf.ols("IRR_pct ~ RPAF_Score", data=df).fit()
    m2 = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                data=df).fit()
    assert m2.rsquared > m1.rsquared, "Multivariate R2 should exceed univariate R2"
    print(f"  PASS  R2 improves: {m1.rsquared:.3f} (univariate) -> {m2.rsquared:.3f} (multivariate)")


def test_vif_no_multicollinearity():
    import numpy as np
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    df = load()
    X = sm.add_constant(df[["RPAF_Score", "ln_capacity", "vintage"]])
    vifs = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    assert all(v < 5 for v in vifs), f"VIF too high: {vifs}"
    print(f"  PASS  All VIFs < 5: {[round(v,2) for v in vifs]}")


def test_capacity_effect_positive():
    """Larger projects should show higher IRR (economies of scale)."""
    df = load()
    m = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                data=df).fit()
    assert m.params["ln_capacity"] > 0
    print(f"  PASS  ln(capacity) coefficient = {m.params['ln_capacity']:.3f} (> 0)")


def test_vintage_effect_negative():
    """Later-vintage projects should show lower IRR (FiT/incentive decay over time)."""
    df = load()
    m = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                data=df).fit()
    assert m.params["vintage"] < 0
    print(f"  PASS  vintage coefficient = {m.params['vintage']:.3f} (< 0)")


def test_residual_diagnostics():
    """Multivariate model residuals should pass normality and homoscedasticity
    checks (Shapiro-Wilk, Breusch-Pagan) at conventional significance levels."""
    import statsmodels.stats.api as sms
    from scipy import stats
    df = load()
    m = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                data=df).fit()
    sw_stat, sw_p = stats.shapiro(m.resid)
    bp = sms.het_breuschpagan(m.resid, m.model.exog)
    assert sw_p > 0.05, f"Shapiro-Wilk p={sw_p:.4f} (residuals not normal)"
    assert bp[1] > 0.05, f"Breusch-Pagan p={bp[1]:.4f} (heteroskedasticity detected)"
    print(f"  PASS  Shapiro-Wilk p={sw_p:.3f} (>0.05), Breusch-Pagan p={bp[1]:.3f} (>0.05)")


def test_leave_one_country_out_stability():
    """RPAF coefficient should remain positive and significant when any single
    country is excluded from the multivariate model."""
    df = load()
    for country in df["Country"].unique():
        sub = df[df["Country"] != country]
        m = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                    data=sub).fit()
        assert m.params["RPAF_Score"] > 0, f"RPAF coef flipped sign excluding {country}"
        assert m.pvalues["RPAF_Score"] < 0.01, f"RPAF not significant excluding {country}"
    print("  PASS  RPAF coefficient positive and significant under all 6 leave-one-out folds")


if __name__ == "__main__":
    tests = [
        test_rpaf_capacity_independence, test_multivariate_rpaf_significant,
        test_r2_improves_with_controls, test_vif_no_multicollinearity,
        test_capacity_effect_positive, test_vintage_effect_negative,
        test_residual_diagnostics, test_leave_one_country_out_stability,
    ]
    print("=" * 60)
    print("MULTIVARIATE VALIDATION — UNIT TESTS")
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
