"""
multivariate_validation.py
===========================
Extends validation_analysis.py (univariate IRR ~ RPAF) with:
  (1) a multivariate specification controlling for project scale (ln capacity),
      commissioning vintage, and institution type;
  (2) variance inflation factors (multicollinearity check);
  (3) country-clustered standard errors (RPAF is assigned at country level,
      so conventional SEs likely understate uncertainty).

Input:  validation_dataset.csv
Output: results/multivariate_results.json

Run:  python multivariate_validation.py
"""
import os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor


def load(path="validation_dataset.csv"):
    df = pd.read_csv(path).dropna(subset=["RPAF_Score", "IRR_pct"])
    df["ln_capacity"] = np.log(df["Capacity_kWp"])
    df["vintage"] = df["Year"] - df["Year"].min()
    return df


def main():
    df = load()

    m1 = smf.ols("IRR_pct ~ RPAF_Score", data=df).fit()
    m2 = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                  data=df).fit()
    m2_cl = smf.ols("IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage",
                     data=df).fit(cov_type="cluster", cov_kwds={"groups": df["Country"]})

    X = sm.add_constant(df[["RPAF_Score", "ln_capacity", "vintage"]])
    vif = {col: round(variance_inflation_factor(X.values, i), 3)
           for i, col in enumerate(X.columns)}

    print("=" * 70)
    print("MODEL 1 — univariate (manuscript Table 6, column 1)")
    print("=" * 70)
    print(f"  RPAF coef = {m1.params['RPAF_Score']:.4f}  SE = {m1.bse['RPAF_Score']:.4f}  "
          f"p = {m1.pvalues['RPAF_Score']:.2e}  R2 = {m1.rsquared:.4f}")

    print("\n" + "=" * 70)
    print("MODEL 2 — multivariate, conventional SEs (manuscript Table 6, column 2)")
    print("=" * 70)
    print(m2.summary().tables[1])
    print(f"  R2={m2.rsquared:.4f}  Adj.R2={m2.rsquared_adj:.4f}  n={int(m2.nobs)}")

    print("\n" + "=" * 70)
    print("MODEL 2 — multivariate, country-CLUSTERED SEs, 6 clusters (manuscript Table 6, column 2\u2032)")
    print("=" * 70)
    print(m2_cl.summary().tables[1])

    print("\nVIF (multicollinearity check):", vif)

    hetero = df.groupby("Institution_type")["IRR_pct"].agg(["mean", "count"]).to_dict("index")
    print("\nIRR by institution type:", hetero)

    corr_rpaf_cap = float(df["RPAF_Score"].corr(df["Capacity_kWp"]))
    print(f"\nCorrelation RPAF vs Capacity (independence check): {corr_rpaf_cap:.4f}")

    def model_dict(m, label):
        return {
            "label": label,
            "params": {k: round(float(v), 4) for k, v in m.params.items()},
            "se": {k: round(float(v), 4) for k, v in m.bse.items()},
            "pvalues": {k: round(float(v), 6) for k, v in m.pvalues.items()},
            "r2": round(float(m.rsquared), 4),
            "adj_r2": round(float(m.rsquared_adj), 4),
            "n": int(m.nobs),
        }

    out = {
        "model1_univariate": model_dict(m1, "IRR ~ RPAF"),
        "model2_multivariate_conventional": model_dict(m2, "IRR ~ RPAF + ln(capacity) + institution_type + vintage"),
        "model2_multivariate_clustered": model_dict(m2_cl, "same, country-clustered SE (6 clusters)"),
        "vif": vif,
        "irr_by_institution_type": hetero,
        "corr_rpaf_capacity": round(corr_rpaf_cap, 4),
    }
    os.makedirs("results", exist_ok=True)
    with open("results/multivariate_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[Saved] results/multivariate_results.json")
    return out


if __name__ == "__main__":
    main()
