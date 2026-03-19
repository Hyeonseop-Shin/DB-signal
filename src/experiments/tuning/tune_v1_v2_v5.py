"""Hyperparameter tuning for V1, V2, and V5 experiments.

Sweeps specified parameter grids and saves detailed results to:
  results/tuning/v1_tuning.json
  results/tuning/v2_tuning.json
  results/tuning/v5_tuning.json
"""
import sys
import time
import json
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import stumpy
from scipy.signal import welch
from scipy.fft import rfft, rfftfreq
from sklearn.metrics import roc_curve, auc as sk_auc
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

warnings.filterwarnings('ignore')

TUNING_DIR = Path('/workspace/dbsignal/results/tuning')
TUNING_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _print_separator(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def _save_json(obj: dict, path: Path):
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2, default=common._json_default)
    print(f"Saved: {path}")


# ===========================================================================
# V1 TUNING: Periodicity Discovery
# ===========================================================================

def fisher_g_test(periodogram: np.ndarray) -> tuple[float, float]:
    """Fisher's exact test for periodicity. Returns (g_statistic, p_value)."""
    g = periodogram.max() / periodogram.sum()
    n = len(periodogram)
    p_value = sum(
        (-1) ** (k + 1) * comb(n, k) * max(0.0, 1.0 - k * g) ** (n - 1)
        for k in range(1, int(1.0 / g) + 1)
    )
    return float(g), float(max(min(p_value, 1.0), 0.0))


def v1_analyze(x: np.ndarray, bin_sec: int, nperseg: int) -> dict:
    """Run FFT + Welch + Fisher g-test with the given parameters."""
    N = len(x)
    if N < 8 or np.std(x) == 0:
        return {
            'has_periodicity': False,
            'fisher_p': 1.0,
            'fisher_g': 0.0,
            'top5_power_share': 0.0,
            'dominant_periods_min': [],
        }

    X = rfft(x - x.mean())
    freqs = rfftfreq(N, d=bin_sec)
    power = np.abs(X) ** 2
    periods_min = np.where(freqs > 0, 1.0 / (freqs * 60), np.inf)

    periodogram = power[1:]
    freqs_no_dc = freqs[1:]
    periods_no_dc = periods_min[1:]

    top_k = min(5, len(periodogram))
    peak_idx = np.argsort(periodogram)[-top_k:][::-1]
    dominant_periods = periods_no_dc[peak_idx]
    dominant_powers = periodogram[peak_idx]

    g_stat, p_value = fisher_g_test(periodogram)
    top5_power_share = float(dominant_powers.sum() / (periodogram.sum() + 1e-10))

    # Welch with the tunable nperseg (clamped to valid range)
    _nperseg = min(nperseg, N // 2)
    if _nperseg < 4:
        _nperseg = min(4, N)
    welch(x, fs=1.0 / bin_sec, nperseg=_nperseg, noverlap=_nperseg // 2, detrend='linear')

    return {
        'has_periodicity': bool(p_value < 0.01),
        'fisher_p': float(p_value),
        'fisher_g': float(g_stat),
        'top5_power_share': top5_power_share,
        'dominant_periods_min': dominant_periods.tolist(),
    }


def tune_v1():
    _print_separator("V1 TUNING: Periodicity Discovery")

    bin_sizes = [10, 20, 30, 45, 60, 120]   # seconds
    nperseg_values = [64, 128, 256, 512]
    channels_of_interest = ['QUERY__slow', 'QUERY__general']

    print("Loading normal_only data...")
    t0 = time.time()
    df = common.load_normal_only()
    print(f"  Loaded {len(df):,} events in {time.time()-t0:.1f}s")

    results = []
    total = len(bin_sizes) * len(nperseg_values)
    done = 0

    for bin_sec in bin_sizes:
        bin_str = f"{bin_sec}s"
        print(f"\n  Building time series for bin={bin_str}...")
        t_build = time.time()
        ts = common.build_channel_timeseries(
            df, bin_size=bin_str, split_query_by_source=True,
            channels=channels_of_interest,
        )
        print(f"    Shape: {ts.shape} in {time.time()-t_build:.1f}s")

        for nperseg in nperseg_values:
            t_sweep = time.time()
            combo_results = []

            for ch in channels_of_interest:
                if ch not in ts.columns:
                    combo_results.append({
                        'channel': ch,
                        'has_periodicity': False,
                        'fisher_p': 1.0,
                        'fisher_g': 0.0,
                        'top5_power_share': 0.0,
                        'dominant_periods_min': [],
                    })
                    continue
                x = ts[ch].values.astype(float)
                r = v1_analyze(x, bin_sec, nperseg)
                r['channel'] = ch
                combo_results.append(r)

            elapsed = time.time() - t_sweep
            done += 1

            for r in combo_results:
                entry = {
                    'bin_size': bin_str,
                    'bin_sec': bin_sec,
                    'nperseg': nperseg,
                    'channel': r['channel'],
                    'fisher_p': r['fisher_p'],
                    'fisher_g': r['fisher_g'],
                    'top5_power_share': r['top5_power_share'],
                    'dominant_periods_min': r['dominant_periods_min'],
                    'has_periodicity': r['has_periodicity'],
                    'elapsed_sec': round(elapsed, 3),
                }
                results.append(entry)
                status = "PERIODIC" if r['has_periodicity'] else "flat"
                print(
                    f"  [{done}/{total}] bin={bin_str} nperseg={nperseg:4d} "
                    f"ch={r['channel']:20s}: p={r['fisher_p']:.2e} "
                    f"top5={r['top5_power_share']:.1%} [{status}]"
                )

    out = {
        'experiment': 'V1_tuning',
        'description': 'Sweep bin_size x nperseg for Fisher periodicity test',
        'parameters_swept': {
            'bin_sizes_sec': bin_sizes,
            'nperseg_values': nperseg_values,
            'channels': channels_of_interest,
        },
        'results': results,
    }
    _save_json(out, TUNING_DIR / 'v1_tuning.json')
    print(f"\n  V1 tuning complete: {len(results)} entries")
    return out


# ===========================================================================
# V2 TUNING: Transform Comparison
# ===========================================================================

CHANNELS_V2 = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']


def _v2_compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Safe AUC computation."""
    scores = np.nan_to_num(
        scores, nan=0.0,
        posinf=scores[np.isfinite(scores)].max() if np.isfinite(scores).any() else 0.0,
        neginf=0.0,
    )
    if labels.sum() == 0 or labels.sum() == len(labels):
        return 0.5
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(sk_auc(fpr, tpr))


def _v2_scores_dwt(x_normal, x_labeled, window_size, step, wavelet, level):
    bf, _ = transforms.sliding_window_features(
        x_normal, window_size=window_size, step=step, method='dwt',
        wavelet=wavelet, level=level,
    )
    tf, _ = transforms.sliding_window_features(
        x_labeled, window_size=window_size, step=step, method='dwt',
        wavelet=wavelet, level=level,
    )
    if bf.shape[0] == 0 or np.all(bf == 0):
        bf = np.zeros((1, tf.shape[1] if tf.ndim > 1 else 1))
    return transforms.zscore_anomaly_scores(bf, tf)


def _v2_scores_fft(x_normal, x_labeled, window_size, step, n_bins):
    bf, _ = transforms.sliding_window_features(
        x_normal, window_size=window_size, step=step, method='fft',
        n_bins=n_bins,
    )
    tf, _ = transforms.sliding_window_features(
        x_labeled, window_size=window_size, step=step, method='fft',
        n_bins=n_bins,
    )
    if bf.shape[0] == 0 or np.all(bf == 0):
        bf = np.zeros((1, tf.shape[1] if tf.ndim > 1 else 1))
    return transforms.zscore_anomaly_scores(bf, tf)


def _v2_scores_sampen(x_normal, x_labeled, window_size, step, m, r_factor):
    bf, _ = transforms.sliding_window_features(
        x_normal, window_size=window_size, step=step, method='sampen',
        m=m, r_factor=r_factor,
    )
    tf, _ = transforms.sliding_window_features(
        x_labeled, window_size=window_size, step=step, method='sampen',
        m=m, r_factor=r_factor,
    )
    if bf.shape[0] == 0 or np.all(bf == 0):
        bf = np.zeros((1, tf.shape[1] if tf.ndim > 1 else 1))
    return transforms.zscore_anomaly_scores(bf, tf)


def _v2_scores_mp(x_normal, x_labeled, mp_m):
    if len(x_labeled) < mp_m * 2:
        return None  # signal too short
    if len(x_normal) >= mp_m * 2:
        mp_result = stumpy.stump(x_labeled, m=mp_m, T_B=x_normal)
    else:
        mp_result = stumpy.stump(x_labeled, m=mp_m)
    mp_distances = mp_result[:, 0].astype(np.float64)
    mu = mp_distances.mean()
    std = mp_distances.std() + 1e-10
    return (mp_distances - mu) / std


def _v2_align_scores(raw_scores, n_windows, window_size, step):
    """Align MP raw distances or other non-windowed scores to window grid."""
    if raw_scores is None:
        return np.zeros(n_windows)
    if len(raw_scores) == n_windows:
        return raw_scores
    # MP case: aggregate over each window
    aligned = []
    for w_start in range(0, n_windows):
        start = w_start * step
        end = start + window_size
        # raw_scores index corresponds to subsequence start position
        seg = raw_scores[start : min(end, len(raw_scores))]
        aligned.append(seg.mean() if len(seg) > 0 else 0.0)
    return np.array(aligned[:n_windows])


def _v2_combined_auc(
    method: str,
    ts_normal: pd.DataFrame,
    ts_labeled: pd.DataFrame,
    window_labels: np.ndarray,
    window_size: int,
    step: int,
    **kwargs,
) -> tuple[float, dict]:
    """Compute combined-channel AUC for a given method + params."""
    n_windows = len(window_labels)
    per_ch_scores = {}

    for ch in CHANNELS_V2:
        x_norm = ts_normal[ch].values.astype(np.float64)
        x_lab = ts_labeled[ch].values.astype(np.float64)

        if method == 'dwt':
            raw = _v2_scores_dwt(
                x_norm, x_lab, window_size, step,
                kwargs.get('wavelet', 'db4'), kwargs.get('level', 4),
            )
        elif method == 'fft':
            raw = _v2_scores_fft(
                x_norm, x_lab, window_size, step,
                kwargs.get('n_bins', 20),
            )
        elif method == 'sampen':
            raw = _v2_scores_sampen(
                x_norm, x_lab, window_size, step,
                kwargs.get('m', 2), kwargs.get('r_factor', 0.2),
            )
        elif method == 'mp':
            raw = _v2_scores_mp(x_norm, x_lab, kwargs.get('mp_m', 50))
            raw = _v2_align_scores(raw, n_windows, window_size, step)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Align length
        if method != 'mp':
            if len(raw) > n_windows:
                raw = raw[:n_windows]
            elif len(raw) < n_windows:
                raw = np.pad(raw, (0, n_windows - len(raw)), constant_values=0.0)

        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        per_ch_scores[ch] = raw

    combined = np.stack(list(per_ch_scores.values()), axis=1).mean(axis=1)
    combined_auc = _v2_compute_auc(combined, window_labels)
    per_ch_aucs = {ch: _v2_compute_auc(per_ch_scores[ch], window_labels) for ch in CHANNELS_V2}
    return combined_auc, per_ch_aucs


def tune_v2():
    _print_separator("V2 TUNING: Transform Comparison")

    # ---- Load data once ----
    print("Loading data...")
    t0 = time.time()
    df_normal = common.load_normal_only()
    df_labeled = common.load_labeled_train()
    print(f"  normal: {len(df_normal):,}  labeled: {len(df_labeled):,}  ({time.time()-t0:.1f}s)")

    # ---- Cache time series for each bin_size ----
    # We need 10s, 30s, 60s for bin_size sweep; 60s for all others
    needed_bin_sizes = {'10s', '30s', '60s'}
    ts_cache: dict[str, tuple] = {}  # bin_str -> (ts_normal, ts_labeled, attack_mask)

    for bin_str in needed_bin_sizes:
        print(f"  Building time series for bin={bin_str}...")
        ts_norm = common.build_channel_timeseries(df_normal, bin_size=bin_str)
        ts_lab = common.build_channel_timeseries(df_labeled, bin_size=bin_str)
        atk_mask = common.get_attack_mask(df_labeled, bin_str)
        atk_mask = atk_mask.reindex(ts_lab.index, fill_value=False)
        for ch in CHANNELS_V2:
            if ch not in ts_norm.columns:
                ts_norm[ch] = 0
            if ch not in ts_lab.columns:
                ts_lab[ch] = 0
        ts_cache[bin_str] = (ts_norm, ts_lab, atk_mask.values)
        print(f"    normal_bins={len(ts_norm)} labeled_bins={len(ts_lab)} "
              f"attack_frac={atk_mask.values.mean():.2%}")

    def _get_window_labels(bin_str, window_size, step):
        _, _, atk = ts_cache[bin_str]
        labels, _ = transforms.window_attack_labels(atk, window_size, step)
        return labels

    sweeps: dict[str, list] = {}
    best_per_method: dict[str, dict] = {}

    # Default params for non-swept dimensions
    DEFAULT = dict(wavelet='db4', level=4, n_bins=20, m=2, r_factor=0.2, mp_m=50)
    DEFAULT_WIN = 32
    DEFAULT_BIN = '60s'
    DEFAULT_STEP = 8  # step = window_size // 4

    # ---- Sweep 1: bin_size for DWT ----
    print("\n[Sweep 1/8] bin_size for DWT (window=32, db4, level=4)")
    sweep_name = 'bin_size'
    sweeps[sweep_name] = []
    for bin_str in ['10s', '30s', '60s']:
        ts_norm, ts_lab, _ = ts_cache[bin_str]
        wl = _get_window_labels(bin_str, DEFAULT_WIN, DEFAULT_STEP)
        if wl.sum() == 0:
            print(f"    bin={bin_str}: no attack windows — skip")
            continue
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'dwt', ts_norm, ts_lab, wl, DEFAULT_WIN, DEFAULT_STEP,
            **DEFAULT,
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': bin_str,
            'method': 'dwt', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    bin={bin_str:5s}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 2: window_size for all methods at 60s ----
    print("\n[Sweep 2/8] window_size for all methods (bin=60s)")
    sweep_name = 'window_size'
    sweeps[sweep_name] = []
    ts_norm60, ts_lab60, _ = ts_cache['60s']
    for ws in [16, 32, 48, 64, 96]:
        step = max(1, ws // 4)
        wl = _get_window_labels('60s', ws, step)
        if wl.sum() == 0:
            print(f"    window={ws}: no attack windows — skip")
            continue
        for method in ('dwt', 'fft', 'sampen', 'mp'):
            t_s = time.time()
            cauc, per_ch = _v2_combined_auc(
                method, ts_norm60, ts_lab60, wl, ws, step,
                **DEFAULT,
            )
            elapsed = time.time() - t_s
            entry = {
                'param_name': sweep_name, 'param_value': ws,
                'method': method, 'combined_auc': cauc,
                'per_channel_aucs': per_ch,
                'elapsed_sec': round(elapsed, 2),
            }
            sweeps[sweep_name].append(entry)
            print(f"    window={ws:3d} method={method:6s}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 3: DWT wavelet (window=32, 60s) ----
    print("\n[Sweep 3/8] DWT wavelet (window=32, bin=60s, level=4)")
    sweep_name = 'dwt_wavelet'
    sweeps[sweep_name] = []
    wl32 = _get_window_labels('60s', DEFAULT_WIN, DEFAULT_STEP)
    for wav in ['haar', 'db2', 'db4', 'db6', 'db8', 'sym4', 'coif2']:
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'dwt', ts_norm60, ts_lab60, wl32, DEFAULT_WIN, DEFAULT_STEP,
            wavelet=wav, level=DEFAULT['level'], n_bins=DEFAULT['n_bins'],
            m=DEFAULT['m'], r_factor=DEFAULT['r_factor'], mp_m=DEFAULT['mp_m'],
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': wav,
            'method': 'dwt', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    wavelet={wav:6s}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 4: DWT level (window=32, db4, 60s) ----
    print("\n[Sweep 4/8] DWT level (window=32, db4, bin=60s)")
    sweep_name = 'dwt_level'
    sweeps[sweep_name] = []
    for lvl in [2, 3, 4, 5]:
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'dwt', ts_norm60, ts_lab60, wl32, DEFAULT_WIN, DEFAULT_STEP,
            wavelet='db4', level=lvl, n_bins=DEFAULT['n_bins'],
            m=DEFAULT['m'], r_factor=DEFAULT['r_factor'], mp_m=DEFAULT['mp_m'],
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': lvl,
            'method': 'dwt', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    level={lvl}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 5: FFT n_bins (window=32, 60s) ----
    print("\n[Sweep 5/8] FFT n_bins (window=32, bin=60s)")
    sweep_name = 'fft_n_bins'
    sweeps[sweep_name] = []
    for nb in [5, 10, 20, 30, 50]:
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'fft', ts_norm60, ts_lab60, wl32, DEFAULT_WIN, DEFAULT_STEP,
            wavelet=DEFAULT['wavelet'], level=DEFAULT['level'], n_bins=nb,
            m=DEFAULT['m'], r_factor=DEFAULT['r_factor'], mp_m=DEFAULT['mp_m'],
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': nb,
            'method': 'fft', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    n_bins={nb:3d}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 6: SampEn m (window=32, 60s) ----
    print("\n[Sweep 6/8] SampEn m (window=32, r_factor=0.2, bin=60s)")
    sweep_name = 'sampen_m'
    sweeps[sweep_name] = []
    for m_val in [1, 2, 3]:
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'sampen', ts_norm60, ts_lab60, wl32, DEFAULT_WIN, DEFAULT_STEP,
            wavelet=DEFAULT['wavelet'], level=DEFAULT['level'], n_bins=DEFAULT['n_bins'],
            m=m_val, r_factor=DEFAULT['r_factor'], mp_m=DEFAULT['mp_m'],
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': m_val,
            'method': 'sampen', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    m={m_val}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 7: SampEn r_factor (window=32, 60s) ----
    print("\n[Sweep 7/8] SampEn r_factor (window=32, m=2, bin=60s)")
    sweep_name = 'sampen_r_factor'
    sweeps[sweep_name] = []
    for rf in [0.1, 0.15, 0.2, 0.3, 0.5]:
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'sampen', ts_norm60, ts_lab60, wl32, DEFAULT_WIN, DEFAULT_STEP,
            wavelet=DEFAULT['wavelet'], level=DEFAULT['level'], n_bins=DEFAULT['n_bins'],
            m=DEFAULT['m'], r_factor=rf, mp_m=DEFAULT['mp_m'],
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': rf,
            'method': 'sampen', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    r_factor={rf}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 8: MP m (60s, default window alignment) ----
    print("\n[Sweep 8/8] MP m (bin=60s)")
    sweep_name = 'mp_m'
    sweeps[sweep_name] = []
    for mp_m_val in [20, 30, 50, 80, 100]:
        # window_size = mp_m for MP; step = mp_m // 4
        ws_mp = mp_m_val
        step_mp = max(1, mp_m_val // 4)
        wl_mp = _get_window_labels('60s', ws_mp, step_mp)
        if wl_mp.sum() == 0:
            print(f"    mp_m={mp_m_val}: no attack windows — skip")
            continue
        t_s = time.time()
        cauc, per_ch = _v2_combined_auc(
            'mp', ts_norm60, ts_lab60, wl_mp, ws_mp, step_mp,
            mp_m=mp_m_val, wavelet=DEFAULT['wavelet'], level=DEFAULT['level'],
            n_bins=DEFAULT['n_bins'], m=DEFAULT['m'], r_factor=DEFAULT['r_factor'],
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': mp_m_val,
            'method': 'mp', 'combined_auc': cauc,
            'per_channel_aucs': per_ch,
            'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        print(f"    mp_m={mp_m_val:4d}: combined_auc={cauc:.4f}  ({elapsed:.1f}s)")

    # ---- best per method ----
    all_entries = [e for entries in sweeps.values() for e in entries]
    for method in ('dwt', 'fft', 'sampen', 'mp'):
        method_entries = [e for e in all_entries if e['method'] == method]
        if not method_entries:
            continue
        best = max(method_entries, key=lambda e: e['combined_auc'])
        best_per_method[method] = {
            'best_params': {best['param_name']: best['param_value']},
            'best_auc': best['combined_auc'],
        }

    out = {
        'experiment': 'V2_tuning',
        'description': 'Sweep transforms hyperparameters for combined-channel AUC',
        'sweeps': sweeps,
        'best_per_method': best_per_method,
    }
    _save_json(out, TUNING_DIR / 'v2_tuning.json')
    print(f"\n  V2 tuning complete: {sum(len(v) for v in sweeps.values())} entries across {len(sweeps)} sweeps")
    return out


# ===========================================================================
# V5 TUNING: Attack Signatures
# ===========================================================================

TECHNIQUES_V5 = ['T1110', 'T1213', 'T1190', 'Normal']
MIN_WINDOWS_V5 = 10
TRAIN_RATIO_V5 = 0.70


def _v5_get_contiguous_segments(labels: pd.Series, technique: str, min_len: int = 1):
    arr = (labels == technique).values
    segments = []
    i = 0
    while i < len(arr):
        if arr[i]:
            j = i
            while j < len(arr) and arr[j]:
                j += 1
            if (j - i) >= min_len:
                segments.append((i, j))
            i = j
        else:
            i += 1
    return segments


def _v5_windows_from_segments(ts: np.ndarray, segments: list, wsize: int, step: int) -> list:
    windows = []
    for (start, end) in segments:
        seg = ts[start:end]
        for w_start in range(0, len(seg) - wsize + 1, step):
            windows.append(seg[w_start: w_start + wsize])
    return windows


def _v5_pick_window_size(ts: np.ndarray, labels: pd.Series, technique: str,
                         window_size_candidates: list) -> tuple[int, list]:
    for wsize in window_size_candidates:
        segs = _v5_get_contiguous_segments(labels, technique, min_len=wsize)
        wins = _v5_windows_from_segments(ts, segs, wsize, step=1)
        if len(wins) >= MIN_WINDOWS_V5:
            return wsize, wins
    wsize = window_size_candidates[-1]
    segs = _v5_get_contiguous_segments(labels, technique, min_len=wsize)
    wins = _v5_windows_from_segments(ts, segs, wsize, step=1)
    return wsize, wins


def _v5_extract_signature(window: np.ndarray, wavelet: str, dwt_level: int,
                           n_fft_bins: int, feature_set: str) -> np.ndarray:
    """Extract feature vector based on feature_set selection."""
    parts = []

    if 'dwt' in feature_set:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dwt = transforms.compute_dwt_features(window, wavelet=wavelet, level=dwt_level)
        dwt_prof = dwt / (dwt.sum() + 1e-10)
        parts.append(dwt_prof)

    if 'fft' in feature_set:
        fft = transforms.compute_fft_features(window, n_bins=n_fft_bins)
        fft_prof = fft / (fft.sum() + 1e-10)
        parts.append(fft_prof)

    if 'stats' in feature_set:
        mean_v = np.mean(window)
        std_v = np.std(window) + 1e-10
        # burstiness = (std - mean) / (std + mean)
        burstiness = (std_v - abs(mean_v)) / (std_v + abs(mean_v) + 1e-10)
        parts.append(np.array([mean_v, std_v, burstiness]))

    if not parts:
        return np.zeros(1)
    return np.concatenate(parts)


def _v5_run_classification(ts_all, tech_labels, window_size_candidates,
                            wavelet, knn_k, feature_set, n_fft_bins,
                            dwt_level=4) -> float:
    """Run V5 KNN classification with given params. Returns macro-F1."""
    all_windows = {}
    for tech in TECHNIQUES_V5:
        wsize, wins = _v5_pick_window_size(ts_all, tech_labels, tech, window_size_candidates)
        all_windows[tech] = wins

    available = {t: v for t, v in all_windows.items() if len(v) > 0}
    if len(available) < 2:
        return 0.0

    signatures = {}
    for tech, wins in available.items():
        feats = []
        for w in wins:
            f = _v5_extract_signature(w, wavelet, dwt_level, n_fft_bins, feature_set)
            feats.append(f)
        signatures[tech] = np.array(feats)

    X_train, y_train, X_test, y_test = [], [], [], []
    rng = np.random.default_rng(42)
    for tech, feats in signatures.items():
        n = len(feats)
        idx = rng.permutation(n)
        n_train = max(1, int(n * TRAIN_RATIO_V5))
        for i in idx[:n_train]:
            X_train.append(feats[i])
            y_train.append(tech)
        for i in idx[n_train:]:
            X_test.append(feats[i])
            y_test.append(tech)

    if len(X_test) == 0 or len(set(y_test)) < 2:
        return 0.0

    X_train = np.array(X_train)
    X_test = np.array(X_test)

    k_actual = min(knn_k, len(X_train))
    clf = KNeighborsClassifier(n_neighbors=k_actual)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    return float(rep.get('macro avg', {}).get('f1-score', 0.0))


def tune_v5():
    _print_separator("V5 TUNING: Attack Signatures")

    print("Loading labeled train data...")
    t0 = time.time()
    df = common.load_labeled_train()
    print(f"  Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

    print("Building per-bin technique labels and aggregate time series...")
    BIN_SIZE = '60s'
    tech_labels = common.get_technique_labels(df, BIN_SIZE)
    ts_all = (
        df.groupby(pd.Grouper(key='timestamp', freq=BIN_SIZE))
        .size()
        .reindex(tech_labels.index, fill_value=0)
        .values.astype(np.float64)
    )
    print(f"  Bins: {len(tech_labels):,}  Distribution (top 5):")
    print(tech_labels.value_counts().head(5).to_string(header=False))

    # Default params
    DEFAULT_WIN_CANDIDATES = [64, 32, 16, 8, 6, 4]
    DEFAULT_WAVELET = 'db4'
    DEFAULT_KNN_K = 5
    DEFAULT_FEATURE_SET = 'dwt+fft'
    DEFAULT_N_FFT_BINS = 20
    DEFAULT_DWT_LEVEL = 4

    sweeps: dict[str, list] = {}
    best_config = {'params': {}, 'macro_f1': 0.0}

    all_entries_for_best = []

    # ---- Sweep 1: window_size candidates ----
    print("\n[Sweep 1/5] window_size (fixed first-choice candidate)")
    sweep_name = 'window_size'
    sweeps[sweep_name] = []
    for ws in [8, 16, 32, 64]:
        # Use only that window size as the single candidate (adaptive fallback still possible)
        candidates = [ws, max(4, ws // 2), max(4, ws // 4), 4]
        t_s = time.time()
        f1 = _v5_run_classification(
            ts_all, tech_labels, candidates,
            DEFAULT_WAVELET, DEFAULT_KNN_K,
            DEFAULT_FEATURE_SET, DEFAULT_N_FFT_BINS, DEFAULT_DWT_LEVEL,
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': ws,
            'macro_f1': f1, 'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        all_entries_for_best.append(entry)
        print(f"    window_size={ws:3d}: macro_f1={f1:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 2: wavelet ----
    print("\n[Sweep 2/5] wavelet (window_candidates=default, k=5, dwt+fft)")
    sweep_name = 'wavelet'
    sweeps[sweep_name] = []
    for wav in ['haar', 'db2', 'db4', 'db8']:
        t_s = time.time()
        f1 = _v5_run_classification(
            ts_all, tech_labels, DEFAULT_WIN_CANDIDATES,
            wav, DEFAULT_KNN_K,
            DEFAULT_FEATURE_SET, DEFAULT_N_FFT_BINS, DEFAULT_DWT_LEVEL,
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': wav,
            'macro_f1': f1, 'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        all_entries_for_best.append(entry)
        print(f"    wavelet={wav:6s}: macro_f1={f1:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 3: KNN k ----
    print("\n[Sweep 3/5] KNN k (window=default, db4, dwt+fft)")
    sweep_name = 'knn_k'
    sweeps[sweep_name] = []
    for k in [1, 3, 5, 7, 11]:
        t_s = time.time()
        f1 = _v5_run_classification(
            ts_all, tech_labels, DEFAULT_WIN_CANDIDATES,
            DEFAULT_WAVELET, k,
            DEFAULT_FEATURE_SET, DEFAULT_N_FFT_BINS, DEFAULT_DWT_LEVEL,
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': k,
            'macro_f1': f1, 'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        all_entries_for_best.append(entry)
        print(f"    k={k:3d}: macro_f1={f1:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 4: feature_set ----
    print("\n[Sweep 4/5] feature_set (window=default, db4, k=5)")
    sweep_name = 'feature_set'
    sweeps[sweep_name] = []
    for fs in ['dwt_only', 'fft_only', 'dwt+fft', 'dwt+fft+stats']:
        t_s = time.time()
        f1 = _v5_run_classification(
            ts_all, tech_labels, DEFAULT_WIN_CANDIDATES,
            DEFAULT_WAVELET, DEFAULT_KNN_K,
            fs, DEFAULT_N_FFT_BINS, DEFAULT_DWT_LEVEL,
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': fs,
            'macro_f1': f1, 'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        all_entries_for_best.append(entry)
        print(f"    feature_set={fs:20s}: macro_f1={f1:.4f}  ({elapsed:.1f}s)")

    # ---- Sweep 5: n_fft_bins ----
    print("\n[Sweep 5/5] n_fft_bins (window=default, db4, k=5, dwt+fft)")
    sweep_name = 'n_fft_bins'
    sweeps[sweep_name] = []
    for nb in [5, 10, 20, 30]:
        t_s = time.time()
        f1 = _v5_run_classification(
            ts_all, tech_labels, DEFAULT_WIN_CANDIDATES,
            DEFAULT_WAVELET, DEFAULT_KNN_K,
            DEFAULT_FEATURE_SET, nb, DEFAULT_DWT_LEVEL,
        )
        elapsed = time.time() - t_s
        entry = {
            'param_name': sweep_name, 'param_value': nb,
            'macro_f1': f1, 'elapsed_sec': round(elapsed, 2),
        }
        sweeps[sweep_name].append(entry)
        all_entries_for_best.append(entry)
        print(f"    n_fft_bins={nb:3d}: macro_f1={f1:.4f}  ({elapsed:.1f}s)")

    # ---- Find best overall config ----
    if all_entries_for_best:
        best_entry = max(all_entries_for_best, key=lambda e: e['macro_f1'])
        best_config = {
            'params': {best_entry['param_name']: best_entry['param_value']},
            'macro_f1': best_entry['macro_f1'],
        }

    out = {
        'experiment': 'V5_tuning',
        'description': 'Sweep KNN + spectral feature parameters for macro-F1',
        'sweeps': sweeps,
        'best_config': best_config,
    }
    _save_json(out, TUNING_DIR / 'v5_tuning.json')
    print(f"\n  V5 tuning complete: {sum(len(v) for v in sweeps.values())} entries across {len(sweeps)} sweeps")
    return out


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == '__main__':
    total_t0 = time.time()
    print("DBSignal Hyperparameter Tuning: V1 + V2 + V5")
    print(f"Output directory: {TUNING_DIR}")

    tune_v1()
    tune_v2()
    tune_v5()

    elapsed_total = time.time() - total_t0
    print(f"\n{'='*60}")
    print(f"All tuning complete in {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
    print(f"Results saved to: {TUNING_DIR}")
    print(f"  {TUNING_DIR}/v1_tuning.json")
    print(f"  {TUNING_DIR}/v2_tuning.json")
    print(f"  {TUNING_DIR}/v5_tuning.json")
    print(f"{'='*60}")
