"""V2: Transform Domain Comparison
Compare DWT, FFT, SampEn, and Matrix Profile for anomaly detection
on DB transaction time series.
"""
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import stumpy
from sklearn.metrics import roc_curve, auc
from pathlib import Path

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

warnings.filterwarnings('ignore')

OUT_DIR = Path('/workspace/dbsignal/results/V2_transform_comparison')
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
BIN_SIZE = '60s'
WINDOW_SIZE = 64
STEP = 16
MP_M = 50


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("Loading normal_only data...")
t0 = time.time()
df_normal = common.load_normal_only()
print(f"  normal_only: {len(df_normal):,} events in {time.time()-t0:.1f}s")

print("Loading labeled/train data (selected columns)...")
t0 = time.time()
df_labeled = common.load_labeled_train()
print(f"  labeled/train: {len(df_labeled):,} events in {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# 2. Build time series
# ---------------------------------------------------------------------------
print("Building channel time series...")
ts_normal = common.build_channel_timeseries(df_normal, bin_size=BIN_SIZE)
ts_labeled = common.build_channel_timeseries(df_labeled, bin_size=BIN_SIZE)

print(f"  normal bins: {len(ts_normal)}, labeled bins: {len(ts_labeled)}")
print(f"  normal channels: {list(ts_normal.columns)}")
print(f"  labeled channels: {list(ts_labeled.columns)}")

# Attack mask
attack_mask = common.get_attack_mask(df_labeled, BIN_SIZE)
attack_mask = attack_mask.reindex(ts_labeled.index, fill_value=False)
attack_mask_values = attack_mask.values

# Add missing channels to normal (fill with 0)
for ch in CHANNELS:
    if ch not in ts_normal.columns:
        ts_normal[ch] = 0
    if ch not in ts_labeled.columns:
        ts_labeled[ch] = 0

print(f"  attack fraction: {attack_mask_values.mean():.2%}")
print(f"  normal channels (post-fill): {[c for c in CHANNELS if c in ts_normal.columns]}")


# ---------------------------------------------------------------------------
# 3. Per-window ground truth labels
# ---------------------------------------------------------------------------
window_labels, window_centers = transforms.window_attack_labels(
    attack_mask_values, WINDOW_SIZE, STEP
)
n_windows = len(window_labels)
print(f"  labeled windows: {n_windows}, attack windows: {window_labels.sum()}")


# ---------------------------------------------------------------------------
# 4. Feature extraction and scoring
# ---------------------------------------------------------------------------

def extract_method_scores(method: str, ts_normal_ch, ts_labeled_ch, channel: str):
    """Extract anomaly scores for one method on one channel."""
    x_normal = ts_normal_ch.astype(np.float64)
    x_labeled = ts_labeled_ch.astype(np.float64)

    if method in ('dwt', 'fft', 'sampen'):
        # baseline features from normal_only
        baseline_feats, _ = transforms.sliding_window_features(
            x_normal, window_size=WINDOW_SIZE, step=STEP, method=method
        )
        # test features from labeled
        test_feats, _ = transforms.sliding_window_features(
            x_labeled, window_size=WINDOW_SIZE, step=STEP, method=method
        )

        # Handle edge case: AUTH_FAILURE has zero normal baseline
        if baseline_feats.shape[0] == 0 or np.all(baseline_feats == 0):
            # Use tiny std so any non-zero signal scores high
            baseline_feats = np.zeros((1, test_feats.shape[1] if test_feats.ndim > 1 else 1))

        scores = transforms.zscore_anomaly_scores(baseline_feats, test_feats)
        return scores

    elif method == 'mp':
        if len(x_labeled) < MP_M * 2:
            return np.zeros(n_windows)
        # Compute matrix profile as AB-join: labeled vs normal baseline
        if len(x_normal) >= MP_M * 2:
            mp_result = stumpy.stump(x_labeled, m=MP_M, T_B=x_normal)
        else:
            mp_result = stumpy.stump(x_labeled, m=MP_M)
        mp_distances = mp_result[:, 0].astype(np.float64)  # shape: (len-m+1,)

        # Z-normalize using normal-only MP statistics
        mu = mp_distances.mean()
        std = mp_distances.std() + 1e-10
        mp_z = (mp_distances - mu) / std

        # Align MP distances to window centers
        # mp_distances[i] corresponds to subsequence starting at bin i
        # window center c means window covers [c - W//2, c + W//2)
        # We average MP values over each window
        scores = []
        for start in range(0, len(x_labeled) - WINDOW_SIZE + 1, STEP):
            center = start + WINDOW_SIZE // 2
            # MP covers [start, start+WINDOW_SIZE-MP_M] within that window
            mp_start = start
            mp_end = min(start + WINDOW_SIZE - MP_M + 1, len(mp_z))
            if mp_end > mp_start:
                scores.append(mp_z[mp_start:mp_end].mean())
            else:
                scores.append(0.0)
        return np.array(scores)

    raise ValueError(f"Unknown method: {method}")


# Collect scores per method per channel
print("\nExtracting features...")
method_channel_scores = {m: {} for m in ('dwt', 'fft', 'sampen', 'mp')}

for ch in CHANNELS:
    x_norm = ts_normal[ch].values.astype(np.float64)
    x_lab = ts_labeled[ch].values.astype(np.float64)
    print(f"  channel={ch} | normal max={x_norm.max():.0f} labeled max={x_lab.max():.0f}")

    for method in ('dwt', 'fft', 'sampen', 'mp'):
        t0 = time.time()
        scores = extract_method_scores(method, x_norm, x_lab, ch)
        dt = time.time() - t0

        # Ensure scores align with window_labels
        if len(scores) != n_windows:
            # Truncate or pad
            if len(scores) > n_windows:
                scores = scores[:n_windows]
            else:
                scores = np.pad(scores, (0, n_windows - len(scores)), constant_values=0.0)

        # Replace inf/nan
        scores = np.nan_to_num(scores, nan=0.0, posinf=scores[np.isfinite(scores)].max() if np.isfinite(scores).any() else 0.0, neginf=0.0)
        method_channel_scores[method][ch] = scores
        print(f"    {method:6s}: {dt:.1f}s | score range [{scores.min():.3f}, {scores.max():.3f}]")


# ---------------------------------------------------------------------------
# 5. Combine channels: mean score across all 6 channels
# ---------------------------------------------------------------------------
for method in ('dwt', 'fft', 'sampen', 'mp'):
    all_ch = np.stack([method_channel_scores[method][ch] for ch in CHANNELS], axis=1)
    method_channel_scores[method]['combined'] = all_ch.mean(axis=1)


# ---------------------------------------------------------------------------
# 6. Compute AUC per method x channel
# ---------------------------------------------------------------------------
print("\nComputing AUC...")
auc_results = {}
tpr_at_fpr = {}

for method in ('dwt', 'fft', 'sampen', 'mp'):
    auc_results[method] = {}
    tpr_at_fpr[method] = {}
    for ch in CHANNELS + ['combined']:
        scores = method_channel_scores[method][ch]
        labels = window_labels

        # Need at least 2 classes
        if labels.sum() == 0 or labels.sum() == len(labels):
            auc_results[method][ch] = 0.5
            tpr_at_fpr[method][ch] = {'fpr_1pct': 0.0, 'fpr_01pct': 0.0}
            continue

        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)
        auc_results[method][ch] = roc_auc

        # TPR at FPR = 1%
        tpr_1pct = float(np.interp(0.01, fpr, tpr))
        tpr_01pct = float(np.interp(0.001, fpr, tpr))
        tpr_at_fpr[method][ch] = {'fpr_1pct': tpr_1pct, 'fpr_01pct': tpr_01pct}

        print(f"  {method:6s} | {ch:20s}: AUC={roc_auc:.4f}, TPR@1%={tpr_1pct:.3f}")


# ---------------------------------------------------------------------------
# 7. Plot ROC curves
# ---------------------------------------------------------------------------
print("\nPlotting ROC curves...")
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle('V2: Transform Domain Comparison - ROC Curves', fontsize=14)

all_channels = CHANNELS + ['combined']
colors = {'dwt': 'blue', 'fft': 'orange', 'sampen': 'green', 'mp': 'red'}

for idx, ch in enumerate(all_channels):
    row, col = divmod(idx, 4)
    ax = axes[row][col]

    for method in ('dwt', 'fft', 'sampen', 'mp'):
        scores = method_channel_scores[method][ch]
        labels = window_labels
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc_results[method][ch]
        ax.plot(fpr, tpr, color=colors[method], label=f"{method.upper()} (AUC={roc_auc:.3f})", linewidth=1.5)

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=0.8)
    ax.set_title(ch, fontsize=10)
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.legend(fontsize=7)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

# Hide unused subplot
axes[1][3].set_visible(False)

plt.tight_layout()
roc_path = OUT_DIR / 'roc_curves.png'
plt.savefig(roc_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {roc_path}")


# ---------------------------------------------------------------------------
# 8. Determine verdict
# ---------------------------------------------------------------------------
best_combined_auc = max(auc_results[m]['combined'] for m in ('dwt', 'fft', 'sampen', 'mp'))
best_method = max(('dwt', 'fft', 'sampen', 'mp'), key=lambda m: auc_results[m]['combined'])

methods_above_06 = sum(1 for m in ('dwt', 'fft', 'sampen', 'mp') if auc_results[m]['combined'] > 0.60)
dwt_auc = auc_results['dwt']['combined']
fft_auc = auc_results['fft']['combined']
dwt_vs_fft = "PASS" if dwt_auc >= fft_auc - 0.05 else "FAIL"

# Check per-channel AUC > 0.70
best_channels_above_07 = sum(
    1 for ch in CHANNELS
    if auc_results[best_method][ch] > 0.70
)

if best_combined_auc > 0.70:
    verdict = "PASS"
elif best_combined_auc >= 0.60:
    verdict = "PARTIAL_PASS"
else:
    verdict = "FAIL"

print(f"\nVerdict: {verdict}")
print(f"  Best method: {best_method} (AUC={best_combined_auc:.4f})")
print(f"  DWT vs FFT: {dwt_vs_fft} (DWT={dwt_auc:.4f}, FFT={fft_auc:.4f})")
print(f"  Methods > 0.60: {methods_above_06}")
print(f"  Best method channels > 0.70: {best_channels_above_07}")


# ---------------------------------------------------------------------------
# 9. Save outputs
# ---------------------------------------------------------------------------
tpr_path = OUT_DIR / 'tpr_at_fpr.json'
with open(tpr_path, 'w') as f:
    json.dump(tpr_at_fpr, f, indent=2)
print(f"Saved: {tpr_path}")

report = {
    "experiment": "V2_transform_comparison",
    "parameters": {
        "bin_size": BIN_SIZE,
        "window_size": WINDOW_SIZE,
        "step": STEP,
        "mp_m": MP_M,
        "channels": CHANNELS,
    },
    "metrics": {
        "auc_per_method_channel": auc_results,
        "tpr_at_fpr": tpr_at_fpr,
        "best_method": best_method,
        "best_combined_auc": best_combined_auc,
        "dwt_combined_auc": dwt_auc,
        "fft_combined_auc": fft_auc,
        "dwt_vs_fft_check": dwt_vs_fft,
        "methods_above_0_60": methods_above_06,
        "best_method_channels_above_0_70": best_channels_above_07,
        "n_normal_bins": len(ts_normal),
        "n_labeled_bins": len(ts_labeled),
        "n_windows": n_windows,
        "attack_window_fraction": float(window_labels.mean()),
    },
    "verdict": verdict,
    "criteria": {
        "best_auc_gt_0.70": bool(best_combined_auc > 0.70),
        "best_auc_0.60_to_0.70": bool(0.60 <= best_combined_auc <= 0.70),
        "methods_above_0.60 >= 2": bool(methods_above_06 >= 2),
        "dwt_vs_fft_ok": bool(dwt_auc >= fft_auc - 0.05),
    },
}

report_path = OUT_DIR / 'v2_report.json'
common.save_report(report, report_path)

print(f"\n{'='*60}")
print(f"V2 VERDICT: {verdict}")
print(f"Best method: {best_method.upper()} with combined AUC={best_combined_auc:.4f}")
print(f"{'='*60}")
