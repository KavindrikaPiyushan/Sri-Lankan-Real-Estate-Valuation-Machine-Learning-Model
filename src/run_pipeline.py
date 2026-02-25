"""
=============================================================
  House Prices in Sri Lanka — Full ML Pipeline Runner
  Runs:  1_preprocessing → 2_model_training → 3_explainability
=============================================================
"""
import subprocess
import sys
import os
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR  = os.path.join(BASE_DIR, "src")

scripts = [
    ("1_preprocessing.py",  "DATA PREPROCESSING"),
    ("2_model_training.py", "MODEL TRAINING & EVALUATION"),
    ("3_explainability.py", "SHAP EXPLAINABILITY"),
]

print("=" * 65)
print("   HOUSE PRICES — SRI LANKA  |  FULL ML PIPELINE")
print("=" * 65)

for script, label in scripts:
    path = os.path.join(SRC_DIR, script)
    print(f"\n{'─'*65}")
    print(f"  ▶  Running: {label}")
    print(f"{'─'*65}\n")
    t0 = time.time()
    result = subprocess.run([sys.executable, path], check=False)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n  ✗  FAILED after {elapsed:.1f}s  [{script}]")
        sys.exit(1)
    print(f"\n  ✔  DONE in {elapsed:.1f}s  [{script}]")

print(f"\n{'='*65}")
print("  ✅  ALL STEPS COMPLETE!")
print(f"{'='*65}")
print("\n  To launch the Streamlit app, run:")
print("    py -m streamlit run streamlit_app.py\n")
