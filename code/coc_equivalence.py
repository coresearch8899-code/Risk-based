"""
coc_equivalence.py - cost-of-capital / export-credit equivalence.

Policy quality acts on project finance mainly through the cost of capital
(Schmidt 2014; Egli et al. 2018; Polzin et al. 2019). Using the linear structure
NPV(x; r) = A(r) + x C(r), the export credit that exactly offsets a higher
discount rate r + dr is available in closed form:

    x_eq(dr) = [A(r) - A(r + dr)] / C(r + dr)        (NPV-equivalent)

i.e. the credit that restores the project NPV obtained at the baseline rate
without a credit. This is a model-based exchange rate between two levers; it makes
no claim about which country-level factors cause cost-of-capital differences.

For illustration only, observed 2023 commercial lending-rate spreads relative to
Thailand (World Bank WDI FR.INR.LEND) are marked; they are not project WACCs.
Output: results/coc_equivalence.json
"""
import json
import numpy as np
import pandas as pd
import params as P
import pv_model as M


def x_eq(dr, sc):
    A0, _ = M.npv_decomposition(disc_rate=P.DISCOUNT_RATE, sc=sc)
    A1, C1 = M.npv_decomposition(disc_rate=P.DISCOUNT_RATE + dr, sc=sc)
    return float(max(0.0, (float(A0) - float(A1)) / float(C1)))


def main():
    drs = np.round(np.arange(0, 0.0501, 0.0025), 4)
    curves = {str(sc): [x_eq(d, sc) for d in drs] for sc in (0.5, 0.7)}
    per_pp = {str(sc): x_eq(0.01, sc) for sc in (0.5, 0.7)}
    panel = pd.read_csv(P.RESULTS / "open" / "macro_panel.csv")
    lend = panel[panel.year == 2023].set_index("country")["FR.INR.LEND"].dropna()
    th = float(lend["Thailand"])
    spreads = []
    for c, v in lend.items():
        d = (float(v) - th) / 100
        spreads.append({"country": c, "lending_rate_2023": float(v), "spread_vs_TH_pp": d * 100,
                        "x_eq_sc0.7": x_eq(d, 0.7) if d > 0 else 0.0, "x_eq_sc0.5": x_eq(d, 0.5) if d > 0 else 0.0})
    out = {"dr": drs.tolist(), "curves": curves, "per_1pp": per_pp, "lending_spreads_2023": spreads,
           "retail_tariff": P.RETAIL_TARIFF}
    json.dump(out, open(P.RESULTS / "coc_equivalence.json", "w"), indent=2)
    print("per +1 pp:", per_pp); print(spreads)


if __name__ == "__main__":
    main()
