"""
run_all.py - reproduces every number, table and figure of the paper.

    pip install -r requirements.txt
    cd code && python run_all.py

Inputs: public data in data/open/ and campus data in data/case/ (see DATA.md).
The CU-BEMS zip archives in data/open/cubems/ are extracted automatically on the first run.
Outputs: results/ (JSON/CSV/NPZ) and figures/ (1000-dpi PNG + vector PDF).
"""
import sys, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "open_data"), str(HERE / "case_data")]
import pv_model, case_uncertainty, voi_analytic, robustness, coc_equivalence, figures_entry


def extract_cubems(root):
    src = root / "data" / "open" / "cubems"; dst = src / "csv"
    zips = sorted(src.glob("2019Floor*.csv.zip"))
    if zips and not all((dst / z.name[:-4]).exists() for z in zips):
        dst.mkdir(exist_ok=True)
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if n.endswith(".csv") and "__MACOSX" not in n:
                        (dst / Path(n).name).write_bytes(zf.read(n))
        print("    CU-BEMS archives extracted")


def main():
    t0 = time.time()
    m = pv_model.legacy_check()
    print("[0] earlier model reproduced:", round(m["npv_MTHB"], 4), "M THB,", round(m["irr_pct"], 4), "%")
    root = HERE.parent
    extract_cubems(root)
    if (root / "data" / "open" / "cubems" / "csv").exists():
        import process_open_data; process_open_data.main(); print("[1] open data processed")
    case_uncertainty.main();  print("[2] case-study uncertainty")
    if (root / "data" / "case" / "crru_load_15min.csv").exists():
        import crru_sc; crru_sc.main(); print("[3] measured self-consumption and capacity frontier")
    if (root / "data" / "case" / "pea_bills_2025.csv").exists():
        import tariff_bills; tariff_bills.main(); print("[3b] bill reconciliation and avoided tariff")
        import capacity_tou; capacity_tou.main(); print("[3c] capacity frontier under TOU tariffs, capacity-specific MC")
    if (root / "data" / "case" / "pv_monitoring").exists():
        import pv_monitoring; pv_monitoring.main(); print("[3d] realised output from the monitoring portal 2019-2024")
        import energy_extensions; energy_extensions.main()
        print("[3e] energy balance, performance-dependent sizing, viability map, benchmark M0-M4")
    voi_analytic.main();      print("[4] semi-analytical value of information and unified frontier")
    robustness.main();        print("[5] distributional robustness and input scenarios")
    coc_equivalence.main();   print("[6] cost-of-capital equivalence")
    figures_entry.main();     print("[7] figures (1000-dpi PNG + PDF)")
    if (R_ENERGY := root / "results" / "case" / "energy_extensions.json").exists():
        import figures_energy; figures_energy.main(); print("[7b] Energy-version figures")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
