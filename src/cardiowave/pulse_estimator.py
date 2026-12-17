"""Motion-Compensated Pulse Rate Estimation Algorithm.

This module estimates instantaneous pulse rate (in BPM) and per-estimate
confidence from wrist-worn photoplethysmography (PPG) and 3-axis
accelerometer signals sampled at 125 Hz.

Algorithm pipeline:
    1. Bandpass filter the PPG and 3-axis accelerometer signals to the
       physiological cardiac passband (40-240 BPM, i.e., 0.667-4.0 Hz).
    2. Aggregate the 3-axis accelerometer into a bandpass-filtered 3D
       dynamic acceleration magnitude signal and combine it with the
       individual axes as motion reference channels.
    3. Apply a multi-channel Normalized Least Mean Squares (NLMS) adaptive
       noise canceller to suppress motion-correlated artifacts in the PPG
       signal while preserving cardiac periodicity.
    4. Compute Hanning-tapered, zero-padded FFT power spectra over 8-second
       sliding windows advancing every 2 seconds.
    5. Track the most likely physiological heart-rate trajectory across
       windows using Viterbi dynamic programming with a Gaussian slew-rate
       transition prior.
    6. Compute per-window confidence as the fraction of passband spectral
       energy concentrated around the estimated pulse rate.
"""

import glob

import numpy as np
import scipy as sp
import scipy.io
import scipy.signal

# Signal & algorithm configuration constants
FS_HZ = 125.0
SECONDS_PER_MIN = 60.0
MIN_BPM = 40.0
MAX_BPM = 240.0
WINDOW_SEC = 8.0
STEP_SEC = 2.0
FILTER_ORDER = 4
NFFT = 4096
NLMS_FILTER_LEN = 21
NLMS_STEP_SIZE = 0.08
NLMS_EPS = 1e-6
VITERBI_TRANS_SIGMA_BPM = 8.0
VITERBI_MAX_JUMP_BPM = 25.0
CONFIDENCE_BAND_BPM = 7.5
SPECTRUM_EPS = 1e-12
LOG_PROB_EPS = 1e-9
VITERBI_FORBIDDEN_SCORE = -1e4


def LoadTroikaDataset():
    """
    Retrieve the .mat filenames for the troika dataset.

    Review the README in ./datasets/troika/ to understand the organization of the .mat files.

    Returns:
        data_fls: Names of the .mat files that contain signal data
        ref_fls: Names of the .mat files that contain reference data
        <data_fls> and <ref_fls> are ordered correspondingly, so that ref_fls[5] is the
            reference data for data_fls[5], etc...
    """
    data_dir = "./datasets/troika/training_data"
    data_fls = sorted(glob.glob(data_dir + "/DATA_*.mat"))
    ref_fls = sorted(glob.glob(data_dir + "/REF_*.mat"))
    return data_fls, ref_fls


def LoadTroikaDataFile(data_fl):
    """
    Loads and extracts signals from a troika data file.

    Usage:
        data_fls, ref_fls = LoadTroikaDataset()
        ppg, accx, accy, accz = LoadTroikaDataFile(data_fls[0])

    Args:
        data_fl: (str) filepath to a troika .mat file.

    Returns:
        numpy arrays for ppg, accx, accy, accz signals.
    """
    data = sp.io.loadmat(data_fl)['sig']
    return data[2:]


def AggregateErrorMetric(pr_errors, confidence_est):
    """
    Computes an aggregate error metric based on confidence estimates.

    Computes the MAE at 90% availability.

    Args:
        pr_errors: a numpy array of errors between pulse rate estimates and corresponding
            reference heart rates.
        confidence_est: a numpy array of confidence estimates for each pulse rate
            error.

    Returns:
        the MAE at 90% availability
    """
    # Higher confidence means a better estimate. The best 90% of the estimates
    #    are above the 10th percentile confidence.
    percentile90_confidence = np.percentile(confidence_est, 10)

    # Find the errors of the best pulse rate estimates
    best_estimates = pr_errors[confidence_est >= percentile90_confidence]

    # Return the mean absolute error
    return np.mean(np.abs(best_estimates))


def Evaluate():
    """
    Top-level function evaluation function.

    Runs the pulse rate algorithm on the Troika dataset and returns an aggregate error metric.

    Returns:
        Pulse rate error on the Troika dataset. See AggregateErrorMetric.
    """
    # Retrieve dataset files
    data_fls, ref_fls = LoadTroikaDataset()
    errs, confs = [], []
    for data_fl, ref_fl in zip(data_fls, ref_fls):
        # Run the pulse rate algorithm on each trial in the dataset
        errors, confidence = RunPulseRateAlgorithm(data_fl, ref_fl)
        errs.append(errors)
        confs.append(confidence)
        # Compute aggregate error metric
    errs = np.hstack(errs)
    confs = np.hstack(confs)
    return AggregateErrorMetric(errs, confs)


def bandpass_filter(signal, low_bpm=MIN_BPM, high_bpm=MAX_BPM, fs=FS_HZ, order=FILTER_ORDER):
    """Apply a zero-phase Butterworth bandpass filter to a 1D signal.

    Args:
        signal: 1D numpy array containing the raw time-series signal.
        low_bpm: Lower passband cutoff in beats per minute.
        high_bpm: Upper passband cutoff in beats per minute.
        fs: Sampling frequency in Hz.
        order: Butterworth filter order.

    Returns:
        1D numpy array of the bandpass-filtered signal.
    """
    low_hz = low_bpm / SECONDS_PER_MIN
