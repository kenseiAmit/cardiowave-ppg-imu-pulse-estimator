from pathlib import Path
import numpy as np
from cardiowave.cohort_hrv import compute_resting_hr_percentile, load_metadata
from cardiowave.pulse_estimator import (
    AggregateErrorMetric,
    RunPulseRateAlgorithm,
    bandpass_filter,
)

ROOT = Path(__file__).resolve().parents[1]


def test_bandpass_filter_attenuates_out_of_band_noise():
    t = np.arange(0, 10, 1.0 / 125.0)
    # 1.5 Hz = 90 BPM (in-band), 0.1 Hz = 6 BPM & 15 Hz = 900 BPM (out-of-band)
    sig = np.sin(2 * np.pi * 1.5 * t) + 2.0 * np.sin(2 * np.pi * 0.1 * t) + 2.0 * np.sin(2 * np.pi * 15.0 * t)
    filtered = bandpass_filter(sig)
    assert filtered.shape == sig.shape
    assert np.std(filtered) < np.std(sig) * 0.65


