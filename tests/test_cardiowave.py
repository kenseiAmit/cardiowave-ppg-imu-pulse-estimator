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


def test_troika_sample_recording_beats_clinical_sla():
    data_fl = ROOT / "data/samples/DATA_01_TYPE01.mat"
    ref_fl = ROOT / "data/samples/REF_01_TYPE01.mat"
    errs, confs = RunPulseRateAlgorithm(str(data_fl), str(ref_fl))
    assert len(errs) == 148
    assert np.all((confs >= 0.0) & (confs <= 1.0))
    mae90 = AggregateErrorMetric(errs, confs)
    assert mae90 < 8.0


def test_cast_metadata_and_resting_hr_percentile():
    meta = load_metadata(str(ROOT / "data/cast_metadata.csv"))
    assert len(meta) == 1543
    hr = np.concatenate([np.full(60, 58.0), np.full(940, 82.0)])
    assert abs(compute_resting_hr_percentile(hr) - 58.0) < 1e-6
