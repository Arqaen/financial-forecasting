"""Financial Market Directional Prediction Pipeline.

This script runs the default setup 2567, including feature engineering,
annual purged walk-forward predictions, double-signal investing and SHAP.
For general pipeline stage options, refer to `run_pipeline.py`.
"""

import sys
from pathlib import Path

# Ensure package modules can be imported when executing directly
_CURRENT_DIR = Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

from run_pipeline import run_pipeline


def main() -> None:
    """Execute the complete end-to-end quantitative financial research pipeline."""
    run_pipeline(stage="all")


if __name__ == "__main__":
    main()
