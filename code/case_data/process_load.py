"""
process_load.py - parse the utility's AMR 15-minute kWh reports for the campus 22 kV time-of-use
account and summarise them. Not part of run_all: the processed series data/case/crru_load_15min.csv
is distributed; this script documents how it was produced from the raw monthly exports.

Input : directory of raw monthly AMR exports (*.xls, HTML tables, UTF-8), given by the
        environment variable CRRU_AMR_RAW or as the first command-line argument
Output: data/case/crru_load_15min.csv, results/case/load_summary.json
Interval value = kWh in the 15 minutes ending at the stamp (kW = 4 x kWh).
"""
import io, json, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CRRU_AMR_RAW", ROOT / "data" / "case" / "raw_amr"))
OUTD = ROOT / "data" / "case"; OUTD.mkdir(parents=True, exist_ok=True)
OUTR = ROOT / "results" / "case"; OUTR.mkdir(parents=True, exist_ok=True)


def parse(f):
    txt = open(f, "rb").read().decode("utf-8")
    tabs = pd.read_html(io.StringIO(txt))
    head = tabs[0].astype(str).to_string()
    month = re.search(r"ประจำเดือน : (\S+) (\d{4})", head).groups()
    t = tabs[1]
    t.columns = ["stamp", "rate_A", "rate_B", "rate_C", "total"]
    t = t[t.stamp.astype(str).str.match(r"\d{2}/\d{2}/\d{4} \d{2}\.\d{2}")].copy()
    d = t.stamp.str.slice(0, 10); hm = t.stamp.str.slice(11)
    hh = hm.str.slice(0, 2).astype(int); mm = hm.str.slice(3, 5).astype(int)
    ts = pd.to_datetime(d, format="%d/%m/%Y") + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="m")
    out = pd.DataFrame({"end": ts.values,
                        "kWh": pd.to_numeric(t.total, errors="coerce").values,
                        "period": np.select([t.rate_A.notna(), t.rate_B.notna(), t.rate_C.notna()], ["A", "B", "C"], "?")})
    return out, month, head


def main():
    frames, meta = [], []
    for f in sorted(SRC.glob("*.xls")):
        df, month, head = parse(f)
        frames.append(df); meta.append({"file": f.name, "month": " ".join(month), "rows": len(df),
                                        "kWh": float(df.kWh.sum())})
    s = pd.concat(frames).sort_values("end").drop_duplicates("end")
    s["start"] = s["end"] - pd.Timedelta(minutes=15)
    s = s.set_index("start")
    full = pd.date_range(s.index.min().normalize(), s.index.max().normalize() + pd.Timedelta(hours=23, minutes=45), freq="15min")
    s = s.reindex(full)
    s[["kWh", "period"]].to_csv(OUTD / "crru_load_15min.csv", index_label="interval_start")
    kw = s.kWh * 4
    hours = kw.index.hour + kw.index.minute / 60
    wk = kw.index.dayofweek < 5
    prof = {"weekday": kw[wk].groupby(hours[wk]).mean().round(1).to_dict(),
            "weekend": kw[~wk].groupby(hours[~wk]).mean().round(1).to_dict()}
    monthly = (s.kWh.groupby(s.index.to_period("M")).sum() / 1000).round(1)
    summ = {"files": meta, "first": str(s.index.min()), "last": str(s.index.max()),
            "intervals": int(len(s)), "missing_intervals": int(s.kWh.isna().sum()),
            "zero_intervals": int((s.kWh == 0).sum()),
            "annual_MWh": float(s.kWh.sum() / 1000), "monthly_MWh": {str(k): float(v) for k, v in monthly.items()},
            "kW_min": float(kw.min()), "kW_p1": float(kw.quantile(0.01)), "kW_median": float(kw.median()),
            "kW_max": float(kw.max()), "period_counts": s.period.value_counts().to_dict(), "profile_kW": prof}
    json.dump(summ, open(OUTR / "load_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("profile_kW", "files")}, indent=1, ensure_ascii=False))
    for m in meta: print(m)
    print("weekday mean kW by hour:", {h: v for h, v in prof["weekday"].items() if h == int(h)})
    print("weekend mean kW by hour:", {h: v for h, v in prof["weekend"].items() if h == int(h)})


if __name__ == "__main__":
    main()
