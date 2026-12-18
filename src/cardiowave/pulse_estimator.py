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
    high_hz = high_bpm / SECONDS_PER_MIN
    b, a = sp.signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs)
    return sp.signal.filtfilt(b, a, signal)


def compute_acc_magnitude(accx, accy, accz, low_bpm=MIN_BPM, high_bpm=MAX_BPM, fs=FS_HZ, order=FILTER_ORDER):
    """Aggregate 3-axis accelerometer signals into a filtered 3D magnitude signal.

    Taking the Euclidean norm of bandpass-filtered axes isolates dynamic arm
    acceleration (removing static gravity) and captures 2x stride rectification
    harmonics that frequently contaminate wrist PPG during running.

    Args:
        accx: 1D numpy array of filtered x-axis acceleration.
        accy: 1D numpy array of filtered y-axis acceleration.
        accz: 1D numpy array of filtered z-axis acceleration.
        low_bpm: Lower passband cutoff in beats per minute.
        high_bpm: Upper passband cutoff in beats per minute.
        fs: Sampling frequency in Hz.
        order: Butterworth filter order.

    Returns:
        1D numpy array of the bandpass-filtered 3D acceleration magnitude.
    """
    acc_mag = np.sqrt(accx**2 + accy**2 + accz**2)
    return bandpass_filter(acc_mag, low_bpm=low_bpm, high_bpm=high_bpm, fs=fs, order=order)


def nlms_motion_cancel(ppg, ref_signals, filter_len=NLMS_FILTER_LEN, mu=NLMS_STEP_SIZE, eps=NLMS_EPS):
    """Suppress motion artifacts in PPG via multi-channel NLMS adaptive filtering.

    Each accelerometer reference channel is normalized to unit standard
    deviation before adaptive FIR weight updates so step-size stability is
    invariant to sensor amplitude scaling.

    Args:
        ppg: 1D numpy array of bandpass-filtered PPG signal.
        ref_signals: Sequence of 1D numpy arrays for motion reference channels.
        filter_len: Number of FIR filter taps per reference channel.
        mu: Normalized LMS adaptation step size.
        eps: Small constant for numerical stability.

    Returns:
        1D numpy array of the motion-compensated PPG signal.
    """
    n_samples = len(ppg)
    ppg_std = np.std(ppg) + eps
    ppg_norm = ppg / ppg_std

    # Stack normalized, zero-padded reference channels into shape (n_channels, filter_len - 1 + n_samples)
    # for fast contiguous slice indexing during sample-by-sample causal FIR updates.
    padded_refs = np.vstack(
        [np.concatenate((np.zeros(filter_len - 1), ref / (np.std(ref) + eps))) for ref in ref_signals]
    )
    weights = np.zeros((padded_refs.shape[0], filter_len))
    cleaned = np.zeros(n_samples)

    for i in range(n_samples):
        x_taps = padded_refs[:, i : i + filter_len][:, ::-1]
        y_hat = np.sum(weights * x_taps)
        err = ppg_norm[i] - y_hat
        power = np.sum(x_taps * x_taps) + eps
        weights += (mu / power) * err * x_taps
        cleaned[i] = err * ppg_std

    return cleaned


def compute_sliding_spectra(
    signal,
    fs=FS_HZ,
    window_sec=WINDOW_SEC,
    step_sec=STEP_SEC,
    nfft=NFFT,
    low_bpm=MIN_BPM,
    high_bpm=MAX_BPM,
):
    """Compute normalized passband power spectra over vectorized sliding windows.

    Args:
        signal: 1D numpy array of the time-series signal.
        fs: Sampling frequency in Hz.
        window_sec: Analysis window duration in seconds.
        step_sec: Step size between consecutive windows in seconds.
        nfft: FFT size (zero-padded for high frequency resolution).
        low_bpm: Lower frequency bound in BPM.
        high_bpm: Upper frequency bound in BPM.

    Returns:
        Tuple (freqs_bpm, spectra_matrix, window_centers_sec) where freqs_bpm
        is a 1D array of passband frequencies in BPM, spectra_matrix has shape
        (n_windows, n_freqs), and window_centers_sec is a 1D array of window
        center timestamps in seconds.
    """
    win_len = int(round(window_sec * fs))
    step_len = int(round(step_sec * fs))
    hann_window = np.hanning(win_len)

    freqs_full_bpm = np.fft.rfftfreq(nfft, d=1.0 / fs) * SECONDS_PER_MIN
    band_mask = (freqs_full_bpm >= low_bpm) & (freqs_full_bpm <= high_bpm)
    freqs_bpm = freqs_full_bpm[band_mask]

    starts = np.arange(0, len(signal) - win_len + 1, step_len)
    idx_matrix = starts[:, None] + np.arange(win_len)[None, :]
    windows = signal[idx_matrix] * hann_window[None, :]

    power = np.abs(np.fft.rfft(windows, n=nfft, axis=1))[:, band_mask] ** 2
    spectra_matrix = power / (np.sum(power, axis=1, keepdims=True) + SPECTRUM_EPS)
    centers_sec = (starts + win_len / 2.0) / fs

    return freqs_bpm, spectra_matrix, centers_sec


def viterbi_track_bpm(
    spectra_matrix,
    freqs_bpm,
    trans_sigma_bpm=VITERBI_TRANS_SIGMA_BPM,
    max_jump_bpm=VITERBI_MAX_JUMP_BPM,
):
    """Track the globally optimal smooth pulse rate trajectory via Viterbi DP.

    Args:
        spectra_matrix: 2D array (n_windows, n_freqs) of normalized power spectra.
        freqs_bpm: 1D array of frequency bin centers in BPM.
        trans_sigma_bpm: Standard deviation (BPM) of the Gaussian transition prior.
        max_jump_bpm: Maximum allowed BPM change between consecutive windows.

    Returns:
        1D numpy array of estimated pulse rates in BPM for each window.
    """
    n_windows, n_bins = spectra_matrix.shape
    log_obs = np.log(spectra_matrix + LOG_PROB_EPS)

    diff_matrix = np.abs(freqs_bpm[:, None] - freqs_bpm[None, :])
    trans_penalty = -0.5 * (diff_matrix / trans_sigma_bpm) ** 2
    trans_penalty[diff_matrix > max_jump_bpm] = VITERBI_FORBIDDEN_SCORE

    dp_scores = np.zeros((n_windows, n_bins))
    backpointers = np.zeros((n_windows, n_bins), dtype=int)
    dp_scores[0] = log_obs[0]

    for t in range(1, n_windows):
        candidate_scores = dp_scores[t - 1][:, None] + trans_penalty
        best_prev = np.argmax(candidate_scores, axis=0)
        dp_scores[t] = candidate_scores[best_prev, np.arange(n_bins)] + log_obs[t]
        backpointers[t] = best_prev

    best_path = np.zeros(n_windows, dtype=int)
    best_path[-1] = int(np.argmax(dp_scores[-1]))
    for t in range(n_windows - 2, -1, -1):
        best_path[t] = backpointers[t + 1, best_path[t + 1]]

    return freqs_bpm[best_path]


def compute_confidence(spectra_matrix, freqs_bpm, est_bpms, band_bpm=CONFIDENCE_BAND_BPM):
    """Compute per-window confidence from spectral energy concentration.

    Args:
        spectra_matrix: 2D array (n_windows, n_freqs) of normalized power spectra.
        freqs_bpm: 1D array of frequency bin centers in BPM.
        est_bpms: 1D array of estimated pulse rates in BPM.
        band_bpm: Half-width (BPM) around est_bpm over which energy is summed.

    Returns:
        1D numpy array of confidence scores in [0, 1].
    """
    # Vectorized mask of shape (n_windows, n_freqs)
    band_masks = np.abs(freqs_bpm[None, :] - est_bpms[:, None]) <= band_bpm
    return np.sum(spectra_matrix * band_masks, axis=1)


def pair_estimates_with_reference(est_bpms, est_centers_sec, confs, ref_bpms, window_sec=WINDOW_SEC, step_sec=STEP_SEC):
    """Align pulse rate estimates with reference BPM values and compute errors.

    When the number of sliding windows matches the reference length, estimates
    are paired 1:1. Otherwise, nearest-neighbor timestamp matching is used.

    Args:
        est_bpms: 1D array of estimated pulse rates in BPM.
        est_centers_sec: 1D array of estimate window center timestamps in seconds.
        confs: 1D array of confidence scores aligned with est_bpms.
        ref_bpms: 1D array of ground-truth reference BPM values.
        window_sec: Reference window length in seconds.
        step_sec: Reference window step size in seconds.

    Returns:
        Tuple (errors, aligned_confs) as 1D numpy arrays matching ref_bpms length.
    """
    if len(est_bpms) == len(ref_bpms):
        return np.abs(est_bpms - ref_bpms), confs

    ref_centers_sec = (np.arange(len(ref_bpms)) * step_sec) + (window_sec / 2.0)
    nearest_idx = np.argmin(np.abs(est_centers_sec[:, None] - ref_centers_sec[None, :]), axis=0)
    return np.abs(est_bpms[nearest_idx] - ref_bpms), confs[nearest_idx]


def RunPulseRateAlgorithm(
    data_fl,
    ref_fl,
    fs=FS_HZ,
    low_bpm=MIN_BPM,
    high_bpm=MAX_BPM,
    window_sec=WINDOW_SEC,
    step_sec=STEP_SEC,
    filter_order=FILTER_ORDER,
    nfft=NFFT,
    nlms_len=NLMS_FILTER_LEN,
    nlms_mu=NLMS_STEP_SIZE,
    trans_sigma_bpm=VITERBI_TRANS_SIGMA_BPM,
    max_jump_bpm=VITERBI_MAX_JUMP_BPM,
    conf_band_bpm=CONFIDENCE_BAND_BPM,
):
    """Estimate pulse rate and confidence for a single Troika recording.

    Args:
        data_fl: Path to the .mat file containing PPG and accelerometer signals.
        ref_fl: Path to the .mat file containing ground-truth BPM0 reference.
        fs: Sampling rate in Hz.
        low_bpm: Minimum physiological pulse rate in BPM.
        high_bpm: Maximum physiological pulse rate in BPM.
        window_sec: Sliding window duration in seconds.
        step_sec: Step between consecutive estimates in seconds.
        filter_order: Butterworth bandpass filter order.
        nfft: FFT size for spectral estimation.
        nlms_len: Number of FIR taps for NLMS motion cancellation.
        nlms_mu: NLMS adaptation step size.
        trans_sigma_bpm: Viterbi Gaussian transition standard deviation in BPM.
        max_jump_bpm: Maximum allowed BPM jump per step in Viterbi tracking.
        conf_band_bpm: Spectral half-width in BPM for confidence calculation.

    Returns:
        Tuple (errors, confidence) of 1D numpy arrays containing per-estimate
        absolute BPM errors and corresponding confidence values.
    """
    ppg, accx, accy, accz = LoadTroikaDataFile(data_fl)
    ref_bpm = sp.io.loadmat(ref_fl)['BPM0'].flatten()

    ppg_f = bandpass_filter(ppg, low_bpm=low_bpm, high_bpm=high_bpm, fs=fs, order=filter_order)
    accx_f = bandpass_filter(accx, low_bpm=low_bpm, high_bpm=high_bpm, fs=fs, order=filter_order)
    accy_f = bandpass_filter(accy, low_bpm=low_bpm, high_bpm=high_bpm, fs=fs, order=filter_order)
    accz_f = bandpass_filter(accz, low_bpm=low_bpm, high_bpm=high_bpm, fs=fs, order=filter_order)
    acc_mag_f = compute_acc_magnitude(accx_f, accy_f, accz_f, low_bpm=low_bpm, high_bpm=high_bpm, fs=fs, order=filter_order)

    ppg_clean = nlms_motion_cancel(
        ppg_f,
        [accx_f, accy_f, accz_f, acc_mag_f],
        filter_len=nlms_len,
        mu=nlms_mu,
    )

    freqs_bpm, spectra_matrix, centers_sec = compute_sliding_spectra(
        ppg_clean,
        fs=fs,
        window_sec=window_sec,
        step_sec=step_sec,
        nfft=nfft,
        low_bpm=low_bpm,
        high_bpm=high_bpm,
    )

    est_bpms = viterbi_track_bpm(
        spectra_matrix,
        freqs_bpm,
        trans_sigma_bpm=trans_sigma_bpm,
        max_jump_bpm=max_jump_bpm,
    )
    confidence = compute_confidence(spectra_matrix, freqs_bpm, est_bpms, band_bpm=conf_band_bpm)

    errors, confidence = pair_estimates_with_reference(
        est_bpms,
        centers_sec,
        confidence,
        ref_bpm,
        window_sec=window_sec,
        step_sec=step_sec,
    )
    return errors, confidence

