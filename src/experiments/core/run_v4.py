"""V4: Anomaly Metrics Comparison.

Compare 6 anomaly metrics:
  - Z-score (max absolute Z across dimensions)
  - Mahalanobis distance
  - Hotelling T²
  - Itakura-Saito divergence (spectral)
  - Log Spectral Distance (spectral)
  - CUSUM (applied on top of Z-score series)

Uses V3 Track A feature pipeline: 6-channel DWT 30-dim composite features.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
from scipy.linalg import inv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

OUT_DIR = Path('/workspace/dbsignal/results/V4_anomaly_metrics')
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
WINDOW_SIZE = 32
STEP = 8
FPR_LEVELS = [0.001, 0.01, 0.05]


# ─── Feature building (same as V3 Track A) ───────────────────────────────────

def build_channel_matrix(df: pd.DataFrame, channels: list[str], bin_size: str = '60s') -> pd.DataFrame:
    """Build (n_bins, n_channels) time series."""
    ts = common.build_channel_timeseries(df, bin_size=bin_size)
    for ch in channels:
        if ch not in ts.columns:
            ts[ch] = 0
    return ts[channels].astype(float)


def extract_dwt_features(ts_matrix: pd.DataFrame, window_size: int = 32, step: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Sliding-window DWT energy per channel, concatenated.

    Returns (features array shape (n_windows, n_channels * 5), center_indices).
    """
    data = ts_matrix.values  # (n_bins, n_channels)
    n_channels = data.shape[1]

    all_channel_feats = []
    centers = None
    for ch_idx in range(n_channels):
        ch_signal = data[:, ch_idx]
        feats, ch_centers = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step, method='dwt',
            wavelet='db4', level=4,
        )
        all_channel_feats.append(feats)
        if centers is None:
            centers = ch_centers

    if len(all_channel_feats) == 0 or all_channel_feats[0].shape[0] == 0:
        return np.empty((0, n_channels * 5)), np.empty(0, dtype=int)

    return np.hstack(all_channel_feats), centers


def extract_fft_features(ts_matrix: pd.DataFrame, window_size: int = 32, step: int = 8, n_fft_bins: int = 20) -> np.ndarray:
    """Sliding-window FFT power features per channel, concatenated.

    Returns shape (n_windows, n_channels * n_fft_bins).
    """
    data = ts_matrix.values
    n_channels = data.shape[1]

    all_channel_feats = []
    for ch_idx in range(n_channels):
        ch_signal = data[:, ch_idx]
        feats, _ = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step, method='fft',
            n_bins=n_fft_bins,
        )
        all_channel_feats.append(feats)

    if len(all_channel_feats) == 0 or all_channel_feats[0].shape[0] == 0:
        return np.empty((0, n_channels * n_fft_bins))

    return np.hstack(all_channel_feats)


# ─── Anomaly metrics ──────────────────────────────────────────────────────────

def zscore_anomaly(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Max absolute Z-score across dimensions."""
    return float(np.max(np.abs((x - mu) / (sigma + 1e-10))))


def mahalanobis_anomaly(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray) -> float:
    """Mahalanobis distance."""
    diff = x - mu
    return float(np.sqrt(np.maximum(0.0, diff @ cov_inv @ diff)))


def hotelling_t2(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray) -> float:
    """Hotelling T² statistic."""
    diff = x - mu
    return float(diff @ cov_inv @ diff)


def itakura_saito(p_current: np.ndarray, p_baseline: np.ndarray) -> float:
    """Itakura-Saito divergence between two power spectra."""
    ratio = (p_current + 1e-10) / (p_baseline + 1e-10)
    return float(np.mean(ratio - np.log(ratio) - 1))


def log_spectral_distance(p_current: np.ndarray, p_baseline: np.ndarray) -> float:
    """Log spectral distance between two power spectra."""
    log_diff = np.log10(p_current + 1e-10) - np.log10(p_baseline + 1e-10)
    return float(np.sqrt(np.mean(log_diff**2)))


def cusum_detector(scores: np.ndarray, drift: float = 0.5) -> np.ndarray:
    """Two-sided CUSUM. Returns max(cusum_pos, cusum_neg) per step."""
    cusum_pos = np.zeros(len(scores))
    cusum_neg = np.zeros(len(scores))
    for i in range(1, len(scores)):
        cusum_pos[i] = max(0, cusum_pos[i - 1] + scores[i] - drift)
        cusum_neg[i] = max(0, cusum_neg[i - 1] - scores[i] - drift)
    return np.maximum(cusum_pos, cusum_neg)


def batch_scores(
    test_feats_dwt: np.ndarray,
    test_feats_fft: np.ndarray,
    mu_dwt: np.ndarray,
    sigma_dwt: np.ndarray,
    cov_inv: np.ndarray,
    mu_fft: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all metric scores for all test windows."""
    n = len(test_feats_dwt)

    zscores = np.array([zscore_anomaly(test_feats_dwt[i], mu_dwt, sigma_dwt) for i in range(n)])
    mahal = np.array([mahalanobis_anomaly(test_feats_dwt[i], mu_dwt, cov_inv) for i in range(n)])
    t2 = np.array([hotelling_t2(test_feats_dwt[i], mu_dwt, cov_inv) for i in range(n)])
    is_div = np.array([itakura_saito(test_feats_fft[i], mu_fft) for i in range(n)])
    lsd = np.array([log_spectral_distance(test_feats_fft[i], mu_fft) for i in range(n)])

    # CUSUM on normalized Z-score series
    normal_zscore_std = sigma_dwt.mean()  # rough scale; actual drift computed in main
    cusum = cusum_detector(zscores, drift=0.5)  # drift updated in main after computing normal scores

    return {
        'zscore': zscores,
        'mahalanobis': mahal,
        'hotelling_t2': t2,
        'itakura_saito': is_div,
        'log_spectral_distance': lsd,
        'cusum': cusum,
    }


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_levels: list[float]) -> dict[float, float]:
    """Compute TPR at each given FPR level using the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    result = {}
    for target_fpr in fpr_levels:
        result[target_fpr] = float(np.interp(target_fpr, fpr, tpr))
    return result


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("V4: Anomaly Metrics Comparison")
    print("=" * 50)

    # ── 1. Build normal_only features ────────────────────────────────────────
    print("\n[1] Loading normal_only data...")
    df_normal = common.load_normal_only()
    ts_normal = build_channel_matrix(df_normal, CHANNELS)
    print(f"  Normal time series shape: {ts_normal.shape}")

    print("  Extracting DWT features from normal data...")
    normal_dwt, _ = extract_dwt_features(ts_normal, WINDOW_SIZE, STEP)
    print(f"  Normal DWT features: {normal_dwt.shape}")

    print("  Extracting FFT features from normal data...")
    normal_fft = extract_fft_features(ts_normal, WINDOW_SIZE, STEP)
    print(f"  Normal FFT features: {normal_fft.shape}")

    # ── 2. Build labeled/train features ──────────────────────────────────────
    print("\n[2] Loading labeled/train data...")
    df_labeled = common.load_labeled_train()
    ts_labeled = build_channel_matrix(df_labeled, CHANNELS)
    print(f"  Labeled time series shape: {ts_labeled.shape}")

    print("  Extracting DWT features from labeled data...")
    labeled_dwt, _ = extract_dwt_features(ts_labeled, WINDOW_SIZE, STEP)
    print(f"  Labeled DWT features: {labeled_dwt.shape}")

    print("  Extracting FFT features from labeled data...")
    labeled_fft = extract_fft_features(ts_labeled, WINDOW_SIZE, STEP)
    print(f"  Labeled FFT features: {labeled_fft.shape}")

    # ── 3. Attack labels per window ───────────────────────────────────────────
    print("\n[3] Computing attack labels per window...")
    attack_mask_bins = common.get_attack_mask(df_labeled).values.astype(bool)
    attack_labels, centers = transforms.window_attack_labels(attack_mask_bins, WINDOW_SIZE, STEP)

    n = min(len(labeled_dwt), len(labeled_fft), len(attack_labels))
    labeled_dwt = labeled_dwt[:n]
    labeled_fft = labeled_fft[:n]
    attack_labels = attack_labels[:n]
    centers = centers[:n]

    print(f"  Windows: {n}, Attack: {attack_labels.sum()} ({attack_labels.mean():.1%})")

    if attack_labels.sum() == 0:
        print("  ERROR: No attack windows found!")
        return

    # ── 4. Fit baseline statistics on normal features ─────────────────────────
    print("\n[4] Fitting baseline statistics...")

    # StandardScaler on DWT features
    scaler = StandardScaler()
    normal_dwt_scaled = scaler.fit_transform(normal_dwt)
    labeled_dwt_scaled = scaler.transform(labeled_dwt)

    mu_dwt = normal_dwt_scaled.mean(axis=0)
    sigma_dwt = normal_dwt_scaled.std(axis=0)

    # Covariance matrix with regularization
    cov = np.cov(normal_dwt_scaled.T)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    d = cov.shape[0]
    cov_reg = cov + 1e-6 * np.eye(d)
    cov_inv = inv(cov_reg)
    print(f"  DWT covariance shape: {cov.shape}, condition number: {np.linalg.cond(cov_reg):.2e}")

    # FFT baseline mean (no scaling for spectral metrics — use raw power)
    mu_fft = normal_fft.mean(axis=0)

    # ── 5. Compute scores on normal windows (for CUSUM drift) ─────────────────
    print("\n[5] Computing normal-set Z-scores for CUSUM drift calibration...")
    normal_zscores = np.array([zscore_anomaly(normal_dwt_scaled[i], mu_dwt, sigma_dwt)
                                for i in range(len(normal_dwt_scaled))])
    zscore_std_normal = float(normal_zscores.std())
    cusum_drift = 0.5 * zscore_std_normal
    print(f"  Normal Z-score std: {zscore_std_normal:.4f}, CUSUM drift: {cusum_drift:.4f}")

    # ── 6. Compute all metric scores on test windows ──────────────────────────
    print("\n[6] Computing metric scores on labeled windows...")
    n_test = len(labeled_dwt_scaled)

    zscores = np.array([zscore_anomaly(labeled_dwt_scaled[i], mu_dwt, sigma_dwt) for i in range(n_test)])
    mahal = np.array([mahalanobis_anomaly(labeled_dwt_scaled[i], mu_dwt, cov_inv) for i in range(n_test)])
    t2 = np.array([hotelling_t2(labeled_dwt_scaled[i], mu_dwt, cov_inv) for i in range(n_test)])
    is_div = np.array([itakura_saito(labeled_fft[i], mu_fft) for i in range(n_test)])
    lsd = np.array([log_spectral_distance(labeled_fft[i], mu_fft) for i in range(n_test)])
    cusum = cusum_detector(zscores, drift=cusum_drift)

    all_scores = {
        'zscore': zscores,
        'mahalanobis': mahal,
        'hotelling_t2': t2,
        'itakura_saito': is_div,
        'log_spectral_distance': lsd,
        'cusum': cusum,
    }
    print("  Done.")

    # ── 7. ROC / AUC ──────────────────────────────────────────────────────────
    print("\n[7] Computing ROC/AUC for each metric...")
    has_both = len(np.unique(attack_labels)) == 2

    auc_results = {}
    tpr_results = {}
    roc_data = {}
    for name, scores in all_scores.items():
        if not has_both:
            auc_results[name] = float('nan')
            tpr_results[name] = {fpr: float('nan') for fpr in FPR_LEVELS}
            continue
        auc = float(roc_auc_score(attack_labels, scores))
        tpr_vals = tpr_at_fpr(attack_labels, scores, FPR_LEVELS)
        auc_results[name] = auc
        tpr_results[name] = tpr_vals
        fpr_arr, tpr_arr, _ = roc_curve(attack_labels, scores)
        roc_data[name] = (fpr_arr, tpr_arr)
        print(f"  {name:25s}: AUC={auc:.4f}  TPR@1%FPR={tpr_vals[0.01]:.3f}")

    best_metric = max(auc_results, key=lambda k: auc_results[k] if not np.isnan(auc_results[k]) else -1)
    best_auc = auc_results[best_metric]
    best_tpr_1pct = tpr_results[best_metric].get(0.01, float('nan'))
    print(f"\n  Best metric: {best_metric} (AUC={best_auc:.4f})")

    # ── 8. Verdict ─────────────────────────────────────────────────────────────
    if best_auc > 0.75 and best_tpr_1pct > 0.50:
        verdict = 'PASS'
    elif best_auc >= 0.65 or (not np.isnan(best_tpr_1pct) and best_tpr_1pct >= 0.30):
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'
    print(f"  Verdict: {verdict}")

    # ── 9. Plot: ROC curves ────────────────────────────────────────────────────
    print("\n[8] Generating plots...")
    colors = ['steelblue', 'darkorange', 'green', 'red', 'purple', 'brown']
    metric_names = list(all_scores.keys())

    fig, ax = plt.subplots(figsize=(9, 7))
    for (name, (fpr_arr, tpr_arr)), color in zip(roc_data.items(), colors):
        auc = auc_results[name]
        ax.plot(fpr_arr, tpr_arr, color=color, lw=1.8,
                label=f'{name} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random')
    for fpr_lvl in FPR_LEVELS:
        ax.axvline(fpr_lvl, linestyle=':', alpha=0.4, color='gray')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('V4: Anomaly Metrics ROC Comparison')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    out_roc = OUT_DIR / 'metric_comparison_roc.png'
    plt.savefig(out_roc, dpi=150)
    plt.close()
    print(f"  Saved: {out_roc}")

    # ── 10. Plot: CUSUM timeline ───────────────────────────────────────────────
    # Resolve bin timestamps for x-axis
    ts_labeled_index = ts_labeled.index  # DatetimeIndex of bins

    # Map window centers (bin indices) to timestamps if possible
    n_bins = len(ts_labeled_index)
    center_times = None
    if centers is not None and len(centers) > 0 and centers[-1] < n_bins:
        center_times = ts_labeled_index[centers]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    x = center_times if center_times is not None else np.arange(len(cusum))

    ax0 = axes[0]
    ax0.plot(x, zscores, color='steelblue', lw=0.8, alpha=0.8, label='Z-score')
    ax0.set_ylabel('Z-score')
    ax0.set_title('V4: Z-score and CUSUM over time')
    ax0.grid(True, alpha=0.3)

    # Shade attack periods
    attack_bool = attack_labels.astype(bool)
    in_attack = False
    start_idx = 0
    for i, is_atk in enumerate(attack_bool):
        xi = x[i] if hasattr(x, '__len__') else i
        if is_atk and not in_attack:
            start_idx = i
            in_attack = True
        elif not is_atk and in_attack:
            xs = x[start_idx] if hasattr(x, '__len__') else start_idx
            xe = x[i - 1] if hasattr(x, '__len__') else i - 1
            for ax_ in axes:
                ax_.axvspan(xs, xe, alpha=0.15, color='red', zorder=0)
            in_attack = False
    if in_attack:
        xs = x[start_idx] if hasattr(x, '__len__') else start_idx
        xe = x[-1] if hasattr(x, '__len__') else len(attack_bool) - 1
        for ax_ in axes:
            ax_.axvspan(xs, xe, alpha=0.15, color='red', zorder=0, label='Attack period')

    ax1 = axes[1]
    ax1.plot(x, cusum, color='darkorange', lw=1.0, label='CUSUM')
    ax1.set_ylabel('CUSUM statistic')
    ax1.set_xlabel('Time' if center_times is not None else 'Window index')
    ax1.grid(True, alpha=0.3)

    handles0, labels0 = ax0.get_legend_handles_labels()
    handles1, labels1 = ax1.get_legend_handles_labels()
    # Add attack patch legend manually
    from matplotlib.patches import Patch
    attack_patch = Patch(facecolor='red', alpha=0.3, label='Attack period')
    ax0.legend(handles=handles0 + [attack_patch], fontsize=8)
    ax1.legend(handles=handles1 + [attack_patch], fontsize=8)

    plt.tight_layout()
    out_cusum = OUT_DIR / 'cusum_timeline.png'
    plt.savefig(out_cusum, dpi=150)
    plt.close()
    print(f"  Saved: {out_cusum}")

    # ── 11. Save tpr_at_fixed_fpr.json ────────────────────────────────────────
    tpr_table = {}
    for metric, tpr_vals in tpr_results.items():
        tpr_table[metric] = {
            'auc': auc_results[metric],
            **{f'tpr_at_fpr_{fpr:.3f}': tpr_v for fpr, tpr_v in tpr_vals.items()},
        }

    tpr_path = OUT_DIR / 'tpr_at_fixed_fpr.json'
    with open(tpr_path, 'w') as f:
        json.dump(tpr_table, f, indent=2, default=common._json_default)
    print(f"  Saved: {tpr_path}")

    # ── 12. Save metric_scores.parquet ────────────────────────────────────────
    scores_df = pd.DataFrame({
        'window_center_bin': centers,
        'is_attack': attack_labels,
        **{name: scores_arr for name, scores_arr in all_scores.items()},
    })
    scores_path = OUT_DIR / 'metric_scores.parquet'
    scores_df.to_parquet(scores_path, index=False)
    print(f"  Saved: {scores_path}")

    # ── 13. Save v4_report.json ───────────────────────────────────────────────
    report = {
        'experiment': 'V4_anomaly_metrics',
        'verdict': verdict,
        'best_metric': best_metric,
        'best_auc': best_auc,
        'best_tpr_at_1pct_fpr': best_tpr_1pct,
        'auc_per_metric': auc_results,
        'tpr_per_metric': {
            m: {str(k): v for k, v in tv.items()}
            for m, tv in tpr_results.items()
        },
        'cusum_drift': cusum_drift,
        'zscore_std_normal': zscore_std_normal,
        'n_normal_windows': int(len(normal_dwt)),
        'n_test_windows': int(n),
        'n_attack_windows': int(attack_labels.sum()),
        'attack_fraction': float(attack_labels.mean()),
        'channels': CHANNELS,
        'window_size': WINDOW_SIZE,
        'step': STEP,
        'fpr_levels': FPR_LEVELS,
    }
    common.save_report(report, OUT_DIR / 'v4_report.json')

    print(f"\n{'=' * 50}")
    print(f"V4 Complete. Verdict: {verdict}")
    print(f"Best metric: {best_metric} AUC={best_auc:.4f}, TPR@1%FPR={best_tpr_1pct:.3f}")


if __name__ == '__main__':
    main()
