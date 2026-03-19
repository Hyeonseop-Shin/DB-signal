"""Shared transform and feature extraction functions for DBSignal experiments.

Used by V2 (comparison), V3 (composite), V5 (signatures).
"""
import numpy as np
import pywt
from scipy.fft import rfft


def compute_dwt_features(x: np.ndarray, wavelet: str = 'db4', level: int = 4) -> np.ndarray:
    """DWT decomposition -> energy per level. Returns shape (level+1,)."""
    coeffs = pywt.wavedec(x, wavelet, level=level)
    return np.array([np.sum(c ** 2) for c in coeffs])


def compute_fft_features(x: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """FFT power spectrum binned into n_bins frequency bands. Returns shape (n_bins,)."""
    X = rfft(x - x.mean())
    power = np.abs(X) ** 2
    if len(power) < n_bins:
        result = np.zeros(n_bins)
        result[: len(power)] = power
        return result
    edges = np.linspace(0, len(power), n_bins + 1, dtype=int)
    return np.array([power[edges[i] : edges[i + 1]].sum() for i in range(n_bins)])


def compute_sampen(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Sample Entropy. m=embedding dim, r=r_factor*std(x)."""
    std = np.std(x)
    if len(x) < m + 2 or std == 0:
        return 0.0
    r = r_factor * std
    N = len(x)

    def _count(tlen):
        templates = np.lib.stride_tricks.sliding_window_view(x, tlen)
        count = 0
        for i in range(len(templates)):
            dists = np.max(np.abs(templates[i] - templates[i + 1 :]), axis=1)
            count += np.sum(dists <= r)
        return count

    A = _count(m + 1)
    B = _count(m)
    if B == 0:
        return 0.0
    return -np.log(A / B) if A > 0 else 5.0


def sliding_window_features(
    x: np.ndarray,
    window_size: int = 64,
    step: int = 16,
    method: str = 'dwt',
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features from sliding windows.
    Returns (features_array, center_indices).
    """
    features, centers = [], []
    for start in range(0, len(x) - window_size + 1, step):
        window = x[start : start + window_size]
        center = start + window_size // 2
        if method == 'dwt':
            feat = compute_dwt_features(window, **kwargs)
        elif method == 'fft':
            feat = compute_fft_features(window, **kwargs)
        elif method == 'sampen':
            feat = np.array([compute_sampen(window, **kwargs)])
        else:
            raise ValueError(f"Unknown method: {method}")
        features.append(feat)
        centers.append(center)
    if not features:
        return np.empty((0, 0)), np.empty(0, dtype=int)
    return np.array(features), np.array(centers)


def window_attack_labels(
    attack_mask_values: np.ndarray,
    window_size: int,
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window binary labels: True if any attack bin in window."""
    labels, centers = [], []
    for start in range(0, len(attack_mask_values) - window_size + 1, step):
        labels.append(attack_mask_values[start : start + window_size].any())
        centers.append(start + window_size // 2)
    return np.array(labels, dtype=bool), np.array(centers)


def zscore_anomaly_scores(
    baseline_features: np.ndarray,
    test_features: np.ndarray,
) -> np.ndarray:
    """Z-score test features against baseline. Returns max |Z| per sample."""
    mu = baseline_features.mean(axis=0)
    std = baseline_features.std(axis=0) + 1e-10
    z = np.abs((test_features - mu) / std)
    return z.max(axis=1) if z.ndim > 1 else z.ravel()
