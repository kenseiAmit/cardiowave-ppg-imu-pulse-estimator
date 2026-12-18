"""NHLBI CAST post-myocardial-infarction 24-hour resting heart-rate cohort analytics."""

import numpy as np
import pandas as pd

RHR_PERCENTILE = 5.0


def load_metadata(metadata_path: str) -> dict[str, dict[str, str]]:
    """Load subject demographic metadata into a lookup dictionary."""
    meta_df = pd.read_csv(metadata_path)
    return meta_df.set_index("subject")[["age", "sex"]].to_dict("index")


def compute_resting_hr_percentile(hr_series: np.ndarray, percentile: float = RHR_PERCENTILE) -> float:
    """Compute robust resting heart rate as the lower 5th percentile of 24-hour 1Hz recordings."""
    arr = np.asarray(hr_series, dtype=float)
    return float(np.percentile(arr, percentile))
