"""
bootstrap_validation.py
========================
Resampling-based robustness checks for the multivariate RPAF coefficient
(manuscript Section 2.6 / 3.8, Tables 9-10):
  1. Project-level (i.i.d.) bootstrap, 2,000 resamples.
  2. Country-cluster bootstrap (resamples whole countries), 2,000 resamples,
     since RPAF score does not vary within a country in a given year.
  3. Leave-one-country-out (LOCO): re-estimate the multivariate model with
     each of the six countries excluded in turn.

Output: results/bootstrap_results.json, results/loco_results.json
Run:    python bootstrap_validation.py
"""
import os, sys, json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, os.path.dirname(__file__))

FORMULA = "IRR_pct ~ RPAF_Score + ln_capacity + C(Institution_type) + vintage"
N_BOOT_DEFAULT = 2000
SEED = 123


def load(path="validation_dataset.csv"):
    df = pd.read_csv(path).dropna(subset=["RPAF_Score", "IRR_pct"])
    df["ln_capacity"] = np.log(df["Capacity_kWp"])
    df["vintage"] = df["Year"] - df["Year"].min()
    return df


def iid_bootstrap(df, n_boot=N_BOOT_DEFAULT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(df)
    coefs = []
    for _ in range(n_boot):
        sample = df.sample(n=n, replace=True, random_state=rng.integers(0, 2**31 - 1))
        try:
            m = smf.ols(FORMULA, data=sample).fit()
            coefs.append(m.params.get("RPAF_Score", np.nan))
        except Exception:
            continue
    coefs = np.array(coefs)
    return coefs[~np.isnan(coefs)]


def cluster_bootstrap(df, n_boot=N_BOOT_DEFAULT, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    countries = df["Country"].unique()
    coefs = []
    for _ in range(n_boot):
        sampled = rng.choice(countries, size=len(countries), replace=True)
        parts = [df[df["Country"] == c] for c in sampled]
        sample = pd.concat(parts, ignore_index=True)
        try:
            m = smf.ols(FORMULA, data=sample).fit()
            coefs.append(m.params.get("RPAF_Score", np.nan))
        except Exception:
            continue
    coefs = np.array(coefs)
    return coefs[~np.isnan(coefs)]


def summarize_bootstrap(coefs):
    return {
        "n": int(len(coefs)),
        "mean": round(float(np.mean(coefs)), 4),
        "ci_lo": round(float(np.percentile(coefs, 2.5)), 4),
        "ci_hi": round(float(np.percentile(coefs, 97.5)), 4),
        "p_positive": round(float((coefs > 0).mean() * 100), 2),
    }


def leave_one_country_out(df):
    results = []
    m_full = smf.ols(FORMULA, data=df).fit()
    results.append({"excluded": "None (full sample)", "n": int(m_full.nobs),
                     "rpaf_coef": round(float(m_full.params["RPAF_Score"]), 4),
                     "rpaf_se": round(float(m_full.bse["RPAF_Score"]), 4),
                     "rpaf_p": round(float(m_full.pvalues["RPAF_Score"]), 6),
                     "r2": round(float(m_full.rsquared), 4)})
    for c in df["Country"].unique():
        sub = df[df["Country"] != c]
        m = smf.ols(FORMULA, data=sub).fit()
        results.append({"excluded": c, "n": int(m.nobs),
                         "rpaf_coef": round(float(m.params["RPAF_Score"]), 4),
                         "rpaf_se": round(float(m.bse["RPAF_Score"]), 4),
                         "rpaf_p": round(float(m.pvalues["RPAF_Score"]), 6),
                         "r2": round(float(m.rsquared), 4)})
    return results


def main(n_boot=N_BOOT_DEFAULT):
    df = load()

    print("=" * 60)
    print("BOOTSTRAP VALIDATION OF THE RPAF COEFFICIENT")
    print("=" * 60)
    iid_coefs = iid_bootstrap(df, n_boot=n_boot)
    iid_summary = summarize_bootstrap(iid_coefs)
    print(f"Project-level (i.i.d.) bootstrap, n={iid_summary['n']}: "
          f"mean={iid_summary['mean']}, 95% CI=[{iid_summary['ci_lo']}, {iid_summary['ci_hi']}], "
          f"% positive={iid_summary['p_positive']}%")

    cl_coefs = cluster_bootstrap(df, n_boot=n_boot)
    cl_summary = summarize_bootstrap(cl_coefs)
    print(f"Country-cluster bootstrap, n={cl_summary['n']}: "
          f"mean={cl_summary['mean']}, 95% CI=[{cl_summary['ci_lo']}, {cl_summary['ci_hi']}], "
          f"% positive={cl_summary['p_positive']}%")

    boot_out = {"iid_bootstrap": iid_summary, "cluster_bootstrap": cl_summary}
    os.makedirs("results", exist_ok=True)
    with open("results/bootstrap_results.json", "w") as f:
        json.dump(boot_out, f, indent=2)
    print("[Saved] results/bootstrap_results.json")

    print("\n" + "=" * 60)
    print("LEAVE-ONE-COUNTRY-OUT SENSITIVITY")
    print("=" * 60)
    loco = leave_one_country_out(df)
    for row in loco:
        print(f"  Excluded={row['excluded']:<20} n={row['n']:<3} "
              f"RPAF coef={row['rpaf_coef']:<8} SE={row['rpaf_se']:<8} "
              f"p={row['rpaf_p']:<10} R2={row['r2']}")
    with open("results/loco_results.json", "w") as f:
        json.dump(loco, f, indent=2)
    print("[Saved] results/loco_results.json")

    return boot_out, loco


if __name__ == "__main__":
    main()
