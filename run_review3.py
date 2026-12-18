"""
run_review3.py
--------------
One-click runner for Review 3 - Model Building and Comparison Analysis.

    python run_review3.py                 # steps 1-5 (GRU results come from the cached run)
    python run_review3.py --retrain-gru   # also retrain the GRU (needs TensorFlow, + ~4 min)
    python run_review3.py --from-raw      # first rebuild the Review-2 data pipeline

Steps
  1  modelling dataset + validation design     src/m1_prepare_model_data.py
  2  model development (default settings)      src/m2_train_models.py
  3  hyperparameter tuning and optimisation    src/m3_tune_models.py
  4  evaluation and comparison                 src/m4_evaluate_compare.py
  5  final model selection + saved model       src/m5_final_model.py

Afterwards:  streamlit run app.py
"""

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import m1_prepare_model_data  # noqa: E402
import m2_train_models  # noqa: E402
import m3_tune_models  # noqa: E402
import m4_evaluate_compare  # noqa: E402
import m5_final_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Zone-wise Egg Price Prediction - Review 3 pipeline")
    ap.add_argument("--retrain-gru", action="store_true",
                    help="retrain the GRU with TensorFlow instead of using the cached run")
    ap.add_argument("--from-raw", action="store_true",
                    help="re-run the Review-2 pipeline (run_all.py --no-gen) before modelling")
    args = ap.parse_args()

    t0 = time.time()
    if args.from_raw:
        import run_all
        sys.argv = [sys.argv[0], "--no-gen"]
        run_all.main()
    m1_prepare_model_data.main()
    m2_train_models.main(retrain_gru=args.retrain_gru)
    m3_tune_models.main(retrain_gru=args.retrain_gru)
    m4_evaluate_compare.main()
    m5_final_model.main()
    print(f"\nReview 3 pipeline finished in {(time.time() - t0) / 60:.1f} min.\n"
          "Results: outputs/tables_review3/, outputs/figures_review3/, models/\n"
          "Launch the app:  streamlit run app.py")


if __name__ == "__main__":
    main()
