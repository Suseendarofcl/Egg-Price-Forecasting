"""
run_all.py
----------
One-click runner for the complete Review-2 pipeline.

    python run_all.py            # regenerate dataset + run Sections 1-6
    python run_all.py --no-gen   # keep the files in data/raw (e.g. live NECC data)

Execution order is 0 -> 1 -> 2 -> 4 -> 3 -> 5 -> 6 (-> 7 Excel export): feature engineering
(Section 3) is built on the integrated dataset produced by Section 4.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import s0_generate_dataset  # noqa: E402
import s1_data_quality  # noqa: E402
import s2_preprocessing  # noqa: E402
import s3_feature_engineering  # noqa: E402
import s4_data_integration  # noqa: E402
import s5_eda  # noqa: E402
import s6_insights  # noqa: E402
import s7_export_workbook  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Zone-wise Egg Price Prediction - Review 2 pipeline")
    ap.add_argument("--no-gen", action="store_true",
                    help="skip dataset generation and use the existing files in data/raw/")
    args = ap.parse_args()

    t0 = time.time()
    if not args.no_gen:
        s0_generate_dataset.main()
    s1_data_quality.main()
    s2_preprocessing.main()
    s4_data_integration.main()
    s3_feature_engineering.main()
    s5_eda.main()
    s6_insights.main()
    s7_export_workbook.main()
    print(f"\nPipeline finished in {time.time() - t0:.1f}s. "
          "See data/processed/, outputs/figures/, outputs/tables/ and outputs/reports/.")


if __name__ == "__main__":
    main()
