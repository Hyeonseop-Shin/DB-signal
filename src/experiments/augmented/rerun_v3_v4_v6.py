"""Augmented re-run of V3 (Track A only), V4, and V6 experiments.

Loads labeled/train data with include_augmented=True (tabddpm_v3 synthetic events).
Outputs to results/augmented_rerun/{v3,v4,v6}_report.json.

Baselines to beat:
  V3 Track A AUC combined: 0.769
  V4 CUSUM AUC:            0.847
  V6 tuned delta:          +0.034
"""
import sys
import time
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.linalg import inv
from statsmodels.tsa.seasonal import STL
from matplotlib.patches import Patch

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

warnings.filterwarnings('ignore')

OUT_DIR = Path('/workspace/dbsignal/results/augmented_rerun')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Shared constants ─────────────────────────────────────────────────────────

CHANNELS_V3 = ['QUERY', 'CONNECT', 'CONNECT_FAILED', 'QUIT', 'SERVER_WARNING']
CHANNELS_V4 = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
CHANNELS_V6 = ['QUERY', 'CONNECT', 'AUTH_FAILURE']

BIN_SIZE = '60s'
WINDOW_SIZE = 32
STEP = 8
N_COMPONENTS_TEST = [2, 5, 8, 10, 15]
FPR_LEVELS = [0.001, 0.01, 0.05]
STL_PERIODS = [60, 180]  # tuned best from V6 original


# ─── Shared feature helpers ───────────────────────────────────────────────────

def build_channel_matrix(df: pd.DataFrame, channels: list, bin_size: str = '60s') -> pd.DataFrame:
    """Build (n_bins, n_channels) time series, filling missing channels with 0."""
    ts = common.build_channel_timeseries(df, bin_size=bin_size)
    for ch in channels:
        if ch not in ts.columns:
            ts[ch] = 0
    return ts[channels].astype(float)


def extract_dwt_features(ts_matrix: pd.DataFrame, window_size: int = 32, step: int = 8):
    """Sliding-window DWT energy per channel, concatenated.

    Returns (features array shape (n_windows, n_channels * 5), center_indices).
    """
    data = ts_matrix.values
    n_channels = data.shape[1]
    all_channel_feats = []
    centers = None
    for ch_idx in range(n_channels):
        ch_signal = data[:, ch_idx]
        feats, ch_centers = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step,
            method='dwt', wavelet='db4', level=4,
        )
        all_channel_feats.append(feats)
        if centers is None:
            centers = ch_centers
    if not all_channel_feats or all_channel_feats[0].shape[0] == 0:
        n_ch = n_channels
        return np.empty((0, n_ch * 5)), np.empty(0, dtype=int)
    return np.hstack(all_channel_feats), centers


def extract_fft_features(ts_matrix: pd.DataFrame, window_size: int = 32, step: int = 8, n_fft_bins: int = 20) -> np.ndarray:
    """Sliding-window FFT power features per channel, concatenated."""
    data = ts_matrix.values
    n_channels = data.shape[1]
    all_channel_feats = []
    for ch_idx in range(n_channels):
        ch_signal = data[:, ch_idx]
        feats, _ = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step,
            method='fft', n_bins=n_fft_bins,
        )
        all_channel_feats.append(feats)
    if not all_channel_feats or all_channel_feats[0].shape[0] == 0:
        return np.empty((0, n_channels * n_fft_bins))
    return np.hstack(all_channel_feats)


# ─── V3: Composite PCA (Track A only) ────────────────────────────────────────

def run_v3(df_normal: pd.DataFrame, df_labeled: pd.DataFrame) -> dict:
    print("\n" + "=" * 60)
    print("V3: Composite PCA — Track A (augmented)")
    print("=" * 60)

    print("  Building normal time series...")
    ts_normal = build_channel_matrix(df_normal, CHANNELS_V3)
    print(f"  Normal ts shape: {ts_normal.shape}")

    normal_feats, _ = extract_dwt_features(ts_normal, WINDOW_SIZE, STEP)
    print(f"  Normal DWT features: {normal_feats.shape}")

    print("  Building labeled+augmented time series...")
    ts_labeled = build_channel_matrix(df_labeled, CHANNELS_V3)
    print(f"  Labeled ts shape: {ts_labeled.shape}")

    labeled_feats, _ = extract_dwt_features(ts_labeled, WINDOW_SIZE, STEP)

    attack_mask_bins = common.get_attack_mask(df_labeled).values.astype(bool)
    attack_labels, _ = transforms.window_attack_labels(attack_mask_bins, WINDOW_SIZE, STEP)

    n = min(len(labeled_feats), len(attack_labels))
    labeled_feats = labeled_feats[:n]
    attack_labels = attack_labels[:n]

    print(f"  Labeled DWT features: {labeled_feats.shape}")
    print(f"  Attack windows: {attack_labels.sum()} / {len(attack_labels)}")

    if normal_feats.shape[0] < 5:
        print("  WARNING: Too few normal windows, skipping V3")
        return {'error': 'insufficient_normal_windows', 'n_normal_windows': int(normal_feats.shape[0])}

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_feats)
    labeled_scaled = scaler.transform(labeled_feats)

    # Full PCA for variance analysis
    pca_full = PCA().fit(normal_scaled)
    evr = pca_full.explained_variance_ratio_
    cumvar = np.cumsum(evr)
    n95 = int(np.searchsorted(cumvar, 0.95) + 1)
    print(f"  95% variance in {n95} components")

    has_both = len(np.unique(attack_labels)) == 2
    subspace_tests = {}

    for k in N_COMPONENTS_TEST:
        if k > normal_scaled.shape[1] or k > normal_scaled.shape[0]:
            continue
        pca_k = PCA(n_components=k).fit(normal_scaled)

        normal_recon = pca_k.inverse_transform(pca_k.transform(normal_scaled))
        test_recon = pca_k.inverse_transform(pca_k.transform(labeled_scaled))
        normal_spe = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
        test_spe = np.mean((labeled_scaled - test_recon) ** 2, axis=1)

        eigenvalues = pca_k.explained_variance_
        normal_scores = pca_k.transform(normal_scaled)
        test_scores = pca_k.transform(labeled_scaled)
        normal_t2 = np.sum(normal_scores ** 2 / eigenvalues, axis=1)
        test_t2 = np.sum(test_scores ** 2 / eigenvalues, axis=1)

        spe_thresh = np.percentile(normal_spe, 99)
        t2_mean = np.mean(normal_t2) if np.mean(normal_t2) > 0 else 1.0
        combined = test_t2 / t2_mean + test_spe / (spe_thresh if spe_thresh > 0 else 1.0)

        if has_both:
            auc_spe = float(roc_auc_score(attack_labels, test_spe))
            auc_t2 = float(roc_auc_score(attack_labels, test_t2))
            auc_combined = float(roc_auc_score(attack_labels, combined))
        else:
            auc_spe = auc_t2 = auc_combined = float('nan')

        attack_bool = attack_labels.astype(bool)
        attack_spe_mean = float(test_spe[attack_bool].mean()) if attack_bool.any() else float('nan')
        normal_spe_mean = float(normal_spe.mean())
        spe_ratio = attack_spe_mean / normal_spe_mean if normal_spe_mean > 0 else float('nan')

        subspace_tests[k] = {
            'auc_spe': auc_spe,
            'auc_t2': auc_t2,
            'auc_combined': auc_combined,
            'normal_spe_mean': normal_spe_mean,
            'attack_spe_mean': attack_spe_mean,
            'spe_ratio': float(spe_ratio),
        }
        print(f"  k={k:2d}: AUC_SPE={auc_spe:.3f}  AUC_T2={auc_t2:.3f}  "
              f"AUC_combined={auc_combined:.3f}  SPE_ratio={spe_ratio:.2f}")

    best_k = max(
        (k for k in subspace_tests if not np.isnan(subspace_tests[k]['auc_combined'])),
        key=lambda k: subspace_tests[k]['auc_combined'],
        default=None,
    )
    best_auc = float(subspace_tests[best_k]['auc_combined']) if best_k is not None else float('nan')
    print(f"  Best k={best_k}, AUC_combined={best_auc:.3f}  [baseline=0.769]")

    # Plot: scree
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(cumvar) + 1), cumvar, marker='o', markersize=3, color='steelblue')
    ax.axvline(n95, linestyle='--', color='steelblue', alpha=0.5, label=f'95% @ k={n95}')
    ax.axhline(0.95, linestyle=':', color='gray', alpha=0.7, label='95% threshold')
    ax.set_xlabel('Number of PCA Components')
    ax.set_ylabel('Cumulative Explained Variance')
    ax.set_title('V3 (augmented): PCA Scree — Track A DWT')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v3_pca_scree.png', dpi=150)
    plt.close()

    # Plot: SPE distribution at best_k
    if best_k is not None:
        pca_k = PCA(n_components=best_k).fit(normal_scaled)
        normal_recon = pca_k.inverse_transform(pca_k.transform(normal_scaled))
        test_recon = pca_k.inverse_transform(pca_k.transform(labeled_scaled))
        normal_spe_plot = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
        test_spe_plot = np.mean((labeled_scaled - test_recon) ** 2, axis=1)
        attack_bool = attack_labels.astype(bool)
        attack_spe_plot = test_spe_plot[attack_bool]
        normal_test_spe_plot = test_spe_plot[~attack_bool]

        all_vals = np.concatenate([normal_spe_plot, test_spe_plot])
        pos = all_vals[all_vals > 0]
        lo = np.percentile(pos, 1) if len(pos) > 0 else 1e-10
        hi = np.percentile(all_vals, 99.5)
        bins = np.logspace(np.log10(max(lo, 1e-10)), np.log10(max(hi, lo * 10)), 60)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(normal_spe_plot, bins=bins, alpha=0.5, color='steelblue',
                label=f'Normal fit (n={len(normal_spe_plot)})', density=True)
        ax.hist(normal_test_spe_plot, bins=bins, alpha=0.4, color='green',
                label=f'Normal test (n={len(normal_test_spe_plot)})', density=True)
        ax.hist(attack_spe_plot, bins=bins, alpha=0.5, color='red',
                label=f'Attack (n={len(attack_spe_plot)})', density=True)
        ax.set_xscale('log')
        ax.set_xlabel('SPE (log scale)')
        ax.set_ylabel('Density')
        ax.set_title(f'V3 (augmented): SPE Distribution — k={best_k}, AUC_SPE={subspace_tests[best_k]["auc_spe"]:.3f}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(OUT_DIR / 'v3_spe_distribution.png', dpi=150)
        plt.close()

    if best_k is not None and best_auc > 0.65:
        verdict = 'PASS'
    elif best_auc >= 0.55:
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'

    report = {
        'experiment': 'V3_composite_pca_augmented',
        'verdict': verdict,
        'track': 'A_only',
        'n_components_test': N_COMPONENTS_TEST,
        'channels': CHANNELS_V3,
        'window_size': WINDOW_SIZE,
        'step': STEP,
        'n_normal_windows': int(normal_feats.shape[0]),
        'n_labeled_windows': int(labeled_feats.shape[0]),
        'n_attack_windows': int(attack_labels.sum()),
        'feature_dim': int(normal_feats.shape[1]),
        'n_components_95pct': n95,
        'explained_variance_ratio': evr.tolist(),
        'cumulative_variance': cumvar.tolist(),
        'subspace_tests': subspace_tests,
        'best_k': best_k,
        'best_auc_combined': best_auc,
        'baseline_track_a_auc': 0.769,
        'delta_vs_baseline': round(best_auc - 0.769, 4) if not np.isnan(best_auc) else None,
    }
    common.save_report(report, OUT_DIR / 'v3_report.json')
    print(f"  V3 verdict: {verdict}  (delta vs baseline: {report['delta_vs_baseline']})")
    return report


# ─── V4: Anomaly Metrics ──────────────────────────────────────────────────────

def zscore_anomaly(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    return float(np.max(np.abs((x - mu) / (sigma + 1e-10))))


def mahalanobis_anomaly(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray) -> float:
    diff = x - mu
    return float(np.sqrt(np.maximum(0.0, diff @ cov_inv @ diff)))


def hotelling_t2(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray) -> float:
    diff = x - mu
    return float(diff @ cov_inv @ diff)


def itakura_saito(p_current: np.ndarray, p_baseline: np.ndarray) -> float:
    ratio = (p_current + 1e-10) / (p_baseline + 1e-10)
    return float(np.mean(ratio - np.log(ratio) - 1))


def log_spectral_distance(p_current: np.ndarray, p_baseline: np.ndarray) -> float:
    log_diff = np.log10(p_current + 1e-10) - np.log10(p_baseline + 1e-10)
    return float(np.sqrt(np.mean(log_diff ** 2)))


def cusum_detector(scores: np.ndarray, drift: float = 0.5) -> np.ndarray:
    cusum_pos = np.zeros(len(scores))
    cusum_neg = np.zeros(len(scores))
    for i in range(1, len(scores)):
        cusum_pos[i] = max(0, cusum_pos[i - 1] + scores[i] - drift)
        cusum_neg[i] = max(0, cusum_neg[i - 1] - scores[i] - drift)
    return np.maximum(cusum_pos, cusum_neg)


def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_levels: list) -> dict:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return {lvl: float(np.interp(lvl, fpr, tpr)) for lvl in fpr_levels}


def run_v4(df_normal: pd.DataFrame, df_labeled: pd.DataFrame) -> dict:
    print("\n" + "=" * 60)
    print("V4: Anomaly Metrics — augmented")
    print("=" * 60)

    print("  [1] Building normal features...")
    ts_normal = build_channel_matrix(df_normal, CHANNELS_V4)
    normal_dwt, _ = extract_dwt_features(ts_normal, WINDOW_SIZE, STEP)
    normal_fft = extract_fft_features(ts_normal, WINDOW_SIZE, STEP)
    print(f"  Normal DWT: {normal_dwt.shape}, FFT: {normal_fft.shape}")

    print("  [2] Building labeled+augmented features...")
    ts_labeled = build_channel_matrix(df_labeled, CHANNELS_V4)
    labeled_dwt, _ = extract_dwt_features(ts_labeled, WINDOW_SIZE, STEP)
    labeled_fft = extract_fft_features(ts_labeled, WINDOW_SIZE, STEP)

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
        return {'error': 'no_attack_windows'}

    print("  [3] Fitting baseline statistics...")
    scaler = StandardScaler()
    normal_dwt_scaled = scaler.fit_transform(normal_dwt)
    labeled_dwt_scaled = scaler.transform(labeled_dwt)

    mu_dwt = normal_dwt_scaled.mean(axis=0)
    sigma_dwt = normal_dwt_scaled.std(axis=0)

    cov = np.cov(normal_dwt_scaled.T)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    d = cov.shape[0]
    cov_reg = cov + 1e-6 * np.eye(d)
    cov_inv_mat = inv(cov_reg)
    print(f"  DWT cov shape: {cov.shape}, cond: {np.linalg.cond(cov_reg):.2e}")

    mu_fft = normal_fft.mean(axis=0)

    print("  [4] Calibrating CUSUM drift from normal Z-scores...")
    normal_zscores = np.array([zscore_anomaly(normal_dwt_scaled[i], mu_dwt, sigma_dwt)
                                for i in range(len(normal_dwt_scaled))])
    zscore_std_normal = float(normal_zscores.std())
    cusum_drift = 0.5 * zscore_std_normal
    print(f"  Normal Z-score std: {zscore_std_normal:.4f}, drift: {cusum_drift:.4f}")

    print("  [5] Computing metric scores on labeled+augmented windows...")
    n_test = len(labeled_dwt_scaled)
    zscores = np.array([zscore_anomaly(labeled_dwt_scaled[i], mu_dwt, sigma_dwt) for i in range(n_test)])
    mahal = np.array([mahalanobis_anomaly(labeled_dwt_scaled[i], mu_dwt, cov_inv_mat) for i in range(n_test)])
    t2 = np.array([hotelling_t2(labeled_dwt_scaled[i], mu_dwt, cov_inv_mat) for i in range(n_test)])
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

    print("  [6] ROC/AUC per metric...")
    has_both = len(np.unique(attack_labels)) == 2
    auc_results = {}
    tpr_results = {}
    roc_data = {}
    for name, scores in all_scores.items():
        if not has_both:
            auc_results[name] = float('nan')
            tpr_results[name] = {fpr: float('nan') for fpr in FPR_LEVELS}
            continue
        auc_val = float(roc_auc_score(attack_labels, scores))
        tpr_vals = tpr_at_fpr(attack_labels, scores, FPR_LEVELS)
        auc_results[name] = auc_val
        tpr_results[name] = tpr_vals
        fpr_arr, tpr_arr, _ = roc_curve(attack_labels, scores)
        roc_data[name] = (fpr_arr, tpr_arr)
        print(f"  {name:25s}: AUC={auc_val:.4f}  TPR@1%FPR={tpr_vals[0.01]:.3f}")

    best_metric = max(auc_results, key=lambda k: auc_results[k] if not np.isnan(auc_results[k]) else -1)
    best_auc = auc_results[best_metric]
    best_tpr_1pct = tpr_results[best_metric].get(0.01, float('nan'))
    print(f"  Best: {best_metric} AUC={best_auc:.4f}  [CUSUM baseline=0.847]")

    # Plot: ROC curves
    colors = ['steelblue', 'darkorange', 'green', 'red', 'purple', 'brown']
    fig, ax = plt.subplots(figsize=(9, 7))
    for (name, (fpr_arr, tpr_arr)), color in zip(roc_data.items(), colors):
        ax.plot(fpr_arr, tpr_arr, color=color, lw=1.8,
                label=f'{name} (AUC={auc_results[name]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5, label='Random')
    for fpr_lvl in FPR_LEVELS:
        ax.axvline(fpr_lvl, linestyle=':', alpha=0.4, color='gray')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('V4 (augmented): Anomaly Metrics ROC')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v4_roc_curves.png', dpi=150)
    plt.close()

    # Plot: CUSUM timeline
    ts_labeled_index = ts_labeled.index
    n_bins = len(ts_labeled_index)
    center_times = None
    if centers is not None and len(centers) > 0 and centers[-1] < n_bins:
        center_times = ts_labeled_index[centers]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    x = center_times if center_times is not None else np.arange(len(cusum))
    attack_bool = attack_labels.astype(bool)
    in_attack = False
    start_idx = 0
    for i, is_atk in enumerate(attack_bool):
        if is_atk and not in_attack:
            start_idx = i
            in_attack = True
        elif not is_atk and in_attack:
            xs = x[start_idx]
            xe = x[i - 1]
            for ax_ in axes:
                ax_.axvspan(xs, xe, alpha=0.15, color='red', zorder=0)
            in_attack = False
    if in_attack:
        for ax_ in axes:
            ax_.axvspan(x[start_idx], x[-1], alpha=0.15, color='red', zorder=0)

    attack_patch = Patch(facecolor='red', alpha=0.3, label='Attack period')
    axes[0].plot(x, zscores, color='steelblue', lw=0.8, alpha=0.8, label='Z-score')
    axes[0].set_ylabel('Z-score')
    axes[0].set_title('V4 (augmented): Z-score and CUSUM over time')
    axes[0].legend(handles=axes[0].get_legend_handles_labels()[0] + [attack_patch], fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, cusum, color='darkorange', lw=1.0, label='CUSUM')
    axes[1].set_ylabel('CUSUM statistic')
    axes[1].set_xlabel('Time' if center_times is not None else 'Window index')
    axes[1].legend(handles=axes[1].get_legend_handles_labels()[0] + [attack_patch], fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v4_cusum_timeline.png', dpi=150)
    plt.close()

    if best_auc > 0.75 and best_tpr_1pct > 0.50:
        verdict = 'PASS'
    elif best_auc >= 0.65 or (not np.isnan(best_tpr_1pct) and best_tpr_1pct >= 0.30):
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'

    report = {
        'experiment': 'V4_anomaly_metrics_augmented',
        'verdict': verdict,
        'best_metric': best_metric,
        'best_auc': best_auc,
        'best_tpr_at_1pct_fpr': best_tpr_1pct,
        'auc_per_metric': auc_results,
        'tpr_per_metric': {
            m: {str(k): v for k, v in tv.items()}
            for m, tv in tpr_results.items()
        },
        'cusum_drift': float(cusum_drift),
        'zscore_std_normal': zscore_std_normal,
        'n_normal_windows': int(len(normal_dwt)),
        'n_test_windows': int(n),
        'n_attack_windows': int(attack_labels.sum()),
        'attack_fraction': float(attack_labels.mean()),
        'channels': CHANNELS_V4,
        'window_size': WINDOW_SIZE,
        'step': STEP,
        'fpr_levels': FPR_LEVELS,
        'baseline_cusum_auc': 0.847,
        'delta_cusum_vs_baseline': round(auc_results.get('cusum', float('nan')) - 0.847, 4),
    }
    common.save_report(report, OUT_DIR / 'v4_report.json')
    print(f"  V4 verdict: {verdict}  (CUSUM delta vs baseline: {report['delta_cusum_vs_baseline']})")
    return report


# ─── V6: STL Decomposition ────────────────────────────────────────────────────

def zscore_anomaly_scores_v6(x: np.ndarray, attack_mask_values: np.ndarray) -> np.ndarray:
    """Z-score anomaly scores using known-normal bins as baseline."""
    normal_vals = x[~attack_mask_values]
    if len(normal_vals) < 2:
        normal_vals = x[:max(1, len(x) // 4)]
    mu = normal_vals.mean()
    sigma = normal_vals.std() + 1e-10
    return np.abs((x - mu) / sigma)


def run_stl_series(ts: pd.Series, attack_mask_values: np.ndarray, period: int) -> dict:
    """Run STL on a single time series and return metrics."""
    stl = STL(ts, period=period, robust=True)
    result = stl.fit()

    raw = ts.values.astype(np.float64)
    remainder = result.resid.astype(np.float64)
    trend = result.trend.astype(np.float64)
    seasonal = result.seasonal.astype(np.float64)

    scores_raw = zscore_anomaly_scores_v6(raw, attack_mask_values)
    scores_remainder = zscore_anomaly_scores_v6(remainder, attack_mask_values)

    scores_raw = np.nan_to_num(scores_raw, nan=0.0, posinf=0.0, neginf=0.0)
    scores_remainder = np.nan_to_num(scores_remainder, nan=0.0, posinf=0.0, neginf=0.0)

    auc_raw = float(roc_auc_score(attack_mask_values, scores_raw))
    auc_stl = float(roc_auc_score(attack_mask_values, scores_remainder))

    var_detrended = np.var(raw - trend)
    seasonal_strength = float(max(0.0, 1 - np.var(remainder) / (var_detrended + 1e-10)))

    var_deseasonalized = np.var(raw - seasonal)
    trend_strength = float(max(0.0, 1 - np.var(remainder) / (var_deseasonalized + 1e-10)))

    return {
        'auc_raw': auc_raw,
        'auc_stl_remainder': auc_stl,
        'improvement': float(auc_stl - auc_raw),
        'seasonal_strength': seasonal_strength,
        'trend_strength': trend_strength,
        'raw': raw,
        'trend': trend,
        'seasonal': seasonal,
        'remainder': remainder,
        'scores_raw': scores_raw,
        'scores_remainder': scores_remainder,
    }


def run_v6(df_labeled: pd.DataFrame) -> dict:
    print("\n" + "=" * 60)
    print("V6: STL Decomposition — augmented")
    print("=" * 60)

    print("  Building time series from labeled+augmented...")
    ts_labeled = common.build_channel_timeseries(df_labeled, bin_size=BIN_SIZE)
    ts_aggregate = ts_labeled.sum(axis=1)
    ts_aggregate.name = 'aggregate'
    print(f"  Bins: {len(ts_labeled)}, channels: {list(ts_labeled.columns)}")

    # Ensure channels exist
    for ch in CHANNELS_V6:
        if ch not in ts_labeled.columns:
            ts_labeled[ch] = 0

    attack_mask = common.get_attack_mask(df_labeled, BIN_SIZE)
    attack_mask = attack_mask.reindex(ts_labeled.index, fill_value=False)
    attack_mask_values = attack_mask.values
    print(f"  Attack fraction: {attack_mask.mean():.2%} ({attack_mask.sum()} attack bins)")

    if attack_mask.sum() == 0 or attack_mask.sum() == len(attack_mask):
        print("  ERROR: attack mask has only one class")
        return {'error': 'single_class_attack_mask'}

    print("\n  Running STL decomposition...")
    results_stl = {}
    for period in STL_PERIODS:
        print(f"  aggregate, period={period}...")
        t0 = time.time()
        res = run_stl_series(ts_aggregate, attack_mask_values, period)
        print(f"    AUC raw={res['auc_raw']:.4f}, STL={res['auc_stl_remainder']:.4f}, "
              f"improvement={res['improvement']:+.4f}, seasonal_strength={res['seasonal_strength']:.4f}"
              f"  [{time.time()-t0:.1f}s]")
        results_stl[('aggregate', period)] = res

        for ch in CHANNELS_V6:
            print(f"  {ch}, period={period}...")
            t0 = time.time()
            ch_ts = ts_labeled[ch].copy()
            res_ch = run_stl_series(ch_ts, attack_mask_values, period)
            print(f"    AUC raw={res_ch['auc_raw']:.4f}, STL={res_ch['auc_stl_remainder']:.4f}, "
                  f"improvement={res_ch['improvement']:+.4f}  [{time.time()-t0:.1f}s]")
            results_stl[(ch, period)] = res_ch

    # Plot: STL components (aggregate, primary period)
    primary_period = STL_PERIODS[0]
    primary_res = results_stl[('aggregate', primary_period)]
    time_index = ts_aggregate.index

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f'V6 (augmented): STL Decomposition — Aggregate (period={primary_period})', fontsize=13)
    axes[0].plot(time_index, primary_res['raw'], color='steelblue', linewidth=0.8, label='Original')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Original')
    attack_times = time_index[attack_mask_values]
    if len(attack_times) > 0:
        axes[0].axvspan(attack_times[0], attack_times[-1], alpha=0.15, color='red', label='Attack period')
    axes[0].legend(fontsize=8, loc='upper left')
    axes[1].plot(time_index, primary_res['trend'], color='darkorange', linewidth=1.0, label='Trend')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Trend')
    axes[2].plot(time_index, primary_res['seasonal'], color='green', linewidth=0.8, label='Seasonal')
    axes[2].set_ylabel('Count')
    axes[2].set_title(f'Seasonal (period={primary_period} bins)')
    axes[3].plot(time_index, primary_res['remainder'], color='purple', linewidth=0.8, label='Remainder')
    axes[3].axhline(0, color='k', linewidth=0.5, linestyle='--')
    axes[3].set_ylabel('Count')
    axes[3].set_title(f'Remainder  [seasonal_strength={primary_res["seasonal_strength"]:.4f}]')
    axes[3].set_xlabel('Time')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v6_stl_components.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Plot: ROC raw vs STL per series/period
    series_names = ['aggregate'] + CHANNELS_V6
    n_series = len(series_names)
    fig, axes2d = plt.subplots(len(STL_PERIODS), n_series, figsize=(5 * n_series, 5 * len(STL_PERIODS)))
    fig.suptitle('V6 (augmented): Raw vs STL Remainder ROC', fontsize=13)
    if len(STL_PERIODS) == 1:
        axes2d = [axes2d]
    colors_period = {60: ('steelblue', 'darkorange'), 180: ('cornflowerblue', 'tomato')}

    for row_idx, period in enumerate(STL_PERIODS):
        for col_idx, sname in enumerate(series_names):
            ax = axes2d[row_idx][col_idx]
            res = results_stl[(sname, period)]
            fpr_raw, tpr_raw, _ = roc_curve(attack_mask_values, res['scores_raw'])
            fpr_stl, tpr_stl, _ = roc_curve(attack_mask_values, res['scores_remainder'])
            c_raw, c_stl = colors_period.get(period, ('steelblue', 'darkorange'))
            ax.plot(fpr_raw, tpr_raw, color=c_raw, linewidth=1.5,
                    label=f"Raw (AUC={res['auc_raw']:.3f})")
            ax.plot(fpr_stl, tpr_stl, color=c_stl, linewidth=1.5, linestyle='--',
                    label=f"STL (AUC={res['auc_stl_remainder']:.3f})")
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=0.8)
            ax.set_title(f"{sname}\nperiod={period}  delta={res['improvement']:+.4f}", fontsize=9)
            ax.set_xlabel('FPR')
            ax.set_ylabel('TPR')
            ax.legend(fontsize=7)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v6_raw_vs_stl_roc.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Verdict based on primary period (aggregate)
    agg_primary = results_stl[('aggregate', primary_period)]
    auc_raw_primary = agg_primary['auc_raw']
    auc_stl_primary = agg_primary['auc_stl_remainder']
    improvement_primary = agg_primary['improvement']
    seasonal_strength_primary = agg_primary['seasonal_strength']

    print(f"\n  Primary (aggregate, period={primary_period}):")
    print(f"    AUC raw:         {auc_raw_primary:.4f}")
    print(f"    AUC STL:         {auc_stl_primary:.4f}")
    print(f"    Improvement:     {improvement_primary:+.4f}  [tuned baseline=+0.034]")
    print(f"    Seasonal strength: {seasonal_strength_primary:.4f}")

    if seasonal_strength_primary < 0.05:
        verdict = 'FAIL'
        verdict_reason = f"Seasonal strength {seasonal_strength_primary:.4f} < 0.05 threshold"
    elif improvement_primary >= 0.03:
        verdict = 'PASS'
        verdict_reason = f"STL improvement {improvement_primary:+.4f} >= 0.03 on aggregate"
    elif improvement_primary > 0.0:
        verdict = 'PARTIAL_PASS'
        verdict_reason = f"STL improvement exists ({improvement_primary:+.4f}) but < 0.03"
    else:
        verdict = 'FAIL'
        verdict_reason = f"STL remainder AUC ({auc_stl_primary:.4f}) not better than raw ({auc_raw_primary:.4f})"

    per_series_metrics = {
        f"{sname}_period{period}": {
            'auc_raw': results_stl[(sname, period)]['auc_raw'],
            'auc_stl_remainder': results_stl[(sname, period)]['auc_stl_remainder'],
            'improvement': results_stl[(sname, period)]['improvement'],
            'seasonal_strength': results_stl[(sname, period)]['seasonal_strength'],
            'trend_strength': results_stl[(sname, period)]['trend_strength'],
        }
        for sname in series_names
        for period in STL_PERIODS
    }

    report = {
        'experiment': 'V6_stl_decomposition_augmented',
        'parameters': {
            'bin_size': BIN_SIZE,
            'periods_tested': STL_PERIODS,
            'channels': CHANNELS_V6,
            'stl_robust': True,
            'n_bins': int(len(ts_labeled)),
            'attack_fraction': float(attack_mask.mean()),
        },
        'metrics': {
            f'aggregate_period{STL_PERIODS[0]}': {
                'auc_raw': auc_raw_primary,
                'auc_stl_remainder': auc_stl_primary,
                'improvement': improvement_primary,
                'seasonal_strength': seasonal_strength_primary,
                'trend_strength': agg_primary['trend_strength'],
            },
            'per_series': per_series_metrics,
        },
        'verdict': verdict,
        'verdict_reason': verdict_reason,
        'baseline_tuned_delta': 0.034,
        'delta_vs_baseline': round(improvement_primary - 0.034, 4),
        'criteria': {
            'seasonal_strength_gt_0.05': bool(seasonal_strength_primary > 0.05),
            'improvement_gt_0.0': bool(improvement_primary > 0.0),
            'improvement_gte_0.03': bool(improvement_primary >= 0.03),
        },
    }

    # Add second period metrics if present
    if len(STL_PERIODS) > 1:
        agg_p2 = results_stl[('aggregate', STL_PERIODS[1])]
        report['metrics'][f'aggregate_period{STL_PERIODS[1]}'] = {
            'auc_raw': agg_p2['auc_raw'],
            'auc_stl_remainder': agg_p2['auc_stl_remainder'],
            'improvement': agg_p2['improvement'],
            'seasonal_strength': agg_p2['seasonal_strength'],
            'trend_strength': agg_p2['trend_strength'],
        }

    common.save_report(report, OUT_DIR / 'v6_report.json')
    print(f"  V6 verdict: {verdict}")
    print(f"  Reason: {verdict_reason}")
    return report


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Augmented Re-run: V3 (Track A), V4, V6")
    print("=" * 60)
    print(f"Output dir: {OUT_DIR}")

    print("\nLoading normal_only data (shared across V3/V4)...")
    t0 = time.time()
    df_normal = common.load_normal_only()
    print(f"  Loaded {len(df_normal):,} normal events in {time.time()-t0:.1f}s")

    print("\nLoading labeled/train data WITH augmented (include_augmented=True)...")
    t0 = time.time()
    df_labeled = common.load_labeled_train(include_augmented=True)
    print(f"  Loaded {len(df_labeled):,} events (labeled+augmented) in {time.time()-t0:.1f}s")

    t_total = time.time()
    report_v3 = run_v3(df_normal, df_labeled)
    report_v4 = run_v4(df_normal, df_labeled)
    report_v6 = run_v6(df_labeled)

    # Summary
    print("\n" + "=" * 60)
    print("AUGMENTED RE-RUN SUMMARY")
    print("=" * 60)

    v3_auc = report_v3.get('best_auc_combined', float('nan'))
    v3_delta = report_v3.get('delta_vs_baseline', None)
    print(f"V3 Track A: AUC_combined={v3_auc:.3f}  baseline=0.769  delta={v3_delta}")
    print(f"  verdict: {report_v3.get('verdict', 'N/A')}")

    v4_cusum = report_v4.get('auc_per_metric', {}).get('cusum', float('nan'))
    v4_delta = report_v4.get('delta_cusum_vs_baseline', None)
    v4_best = report_v4.get('best_metric', 'N/A')
    v4_best_auc = report_v4.get('best_auc', float('nan'))
    print(f"V4: CUSUM AUC={v4_cusum:.3f}  baseline=0.847  delta={v4_delta}")
    print(f"  best metric: {v4_best} AUC={v4_best_auc:.3f}")
    print(f"  verdict: {report_v4.get('verdict', 'N/A')}")

    v6_delta = report_v6.get('metrics', {}).get(f'aggregate_period{STL_PERIODS[0]}', {}).get('improvement', float('nan'))
    v6_vs_base = report_v6.get('delta_vs_baseline', None)
    print(f"V6: STL improvement={v6_delta:+.4f}  tuned_baseline=+0.034  delta={v6_vs_base}")
    print(f"  verdict: {report_v6.get('verdict', 'N/A')}")

    summary = {
        'run': 'augmented_rerun',
        'total_time_seconds': round(time.time() - t_total, 1),
        'v3': {
            'best_auc_combined': v3_auc,
            'baseline': 0.769,
            'delta': v3_delta,
            'verdict': report_v3.get('verdict'),
        },
        'v4': {
            'cusum_auc': float(v4_cusum),
            'best_auc': float(v4_best_auc),
            'best_metric': v4_best,
            'baseline_cusum': 0.847,
            'delta_cusum': v4_delta,
            'verdict': report_v4.get('verdict'),
        },
        'v6': {
            'improvement_primary': float(v6_delta),
            'tuned_baseline_delta': 0.034,
            'delta_vs_baseline': v6_vs_base,
            'verdict': report_v6.get('verdict'),
        },
    }
    common.save_report(summary, OUT_DIR / 'summary.json')
    print(f"\nAll outputs saved to: {OUT_DIR}")
    print(f"Total experiment time: {summary['total_time_seconds']:.1f}s")


if __name__ == '__main__':
    main()
