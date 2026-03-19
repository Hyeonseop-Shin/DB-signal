"""Augmented Data Integration: re-run V5 (Attack Signatures) and
time-series PCA+SPE with TabDDPM-augmented synthetic data.

Tasks:
  1. V5 re-run: KNN classification on original + augmented combined data
  2. Time-series PCA+SPE detection rates with augmented data
  3. Summary comparison JSON
"""

import sys
import time
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cosine as cosine_dist

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path('/workspace/dbsignal/results/augmented')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUGMENTED_PATH = Path('/workspace/dbsignal/data/augmented/tabddpm_v3/events.parquet')

# ── V5 parameters (matching original) ────────────────────────────────────────
BIN_SIZE       = '60s'
WINDOW_SIZES_CANDIDATES = [64, 32, 16, 8, 6, 4]
MIN_WINDOWS    = 10
STEP           = 1
DWT_LEVEL      = 4
N_FFT_BINS     = 20
TRAIN_RATIO    = 0.70
KNN_K          = 5
WAVELET        = 'db4'

# Augmented techniques (5 minority classes added)
AUG_TECHNIQUES = ['T1546', 'T1136', 'T1041', 'T1005', 'T1070']
# Original V5 techniques
ORIG_TECHNIQUES = ['T1110', 'T1213', 'T1190', 'Normal']
# All techniques to classify in augmented run
ALL_TECHNIQUES = ORIG_TECHNIQUES + AUG_TECHNIQUES

# ── V3-style PCA+SPE parameters ───────────────────────────────────────────────
PCA_K          = 10
PCA_WINDOW     = 32
PCA_STEP       = 8
PCA_CHANNELS   = ['QUERY', 'CONNECT', 'CONNECT_FAILED', 'QUIT', 'SERVER_WARNING']


# ── Feature extraction (same as V5) ──────────────────────────────────────────

def extract_signature(window: np.ndarray) -> np.ndarray:
    """25-dim: normalised DWT energies (5) + normalised FFT powers (20)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dwt = transforms.compute_dwt_features(window, wavelet=WAVELET, level=DWT_LEVEL)
    dwt_prof = dwt / (dwt.sum() + 1e-10)
    fft = transforms.compute_fft_features(window, n_bins=N_FFT_BINS)
    fft_prof = fft / (fft.sum() + 1e-10)
    return np.concatenate([dwt_prof, fft_prof])


def extract_dwt_profile(window: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dwt = transforms.compute_dwt_features(window, wavelet=WAVELET, level=DWT_LEVEL)
    return dwt / (dwt.sum() + 1e-10)


def extract_fft_profile(window: np.ndarray) -> np.ndarray:
    fft = transforms.compute_fft_features(window, n_bins=N_FFT_BINS)
    return fft / (fft.sum() + 1e-10)


def get_contiguous_segments(labels: pd.Series, technique: str, min_len: int = 1):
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


def windows_from_segments(ts: np.ndarray, segments: list, window_size: int, step: int) -> list:
    windows = []
    for (start, end) in segments:
        seg = ts[start:end]
        for w_start in range(0, len(seg) - window_size + 1, step):
            windows.append(seg[w_start : w_start + window_size])
    return windows


def pick_window_size(ts: np.ndarray, labels: pd.Series, technique: str) -> tuple:
    for wsize in WINDOW_SIZES_CANDIDATES:
        segs = get_contiguous_segments(labels, technique, min_len=wsize)
        wins = windows_from_segments(ts, segs, wsize, STEP)
        if len(wins) >= MIN_WINDOWS:
            return wsize, wins
    wsize = WINDOW_SIZES_CANDIDATES[-1]
    segs = get_contiguous_segments(labels, technique, min_len=wsize)
    wins = windows_from_segments(ts, segs, wsize, STEP)
    return wsize, wins


def run_knn_classification(signatures: dict, train_ratio: float, k: int, n_fft_bins: int,
                           label_name: str) -> dict:
    """Run KNN train/test split and return metrics dict."""
    X_train, y_train, X_test, y_test = [], [], [], []
    rng = np.random.default_rng(42)

    for tech, feats in signatures.items():
        if len(feats) == 0:
            continue
        n = len(feats)
        idx = rng.permutation(n)
        n_train = max(1, int(n * train_ratio))
        for i in idx[:n_train]:
            X_train.append(feats[i]); y_train.append(tech)
        for i in idx[n_train:]:
            X_test.append(feats[i]); y_test.append(tech)

    X_train = np.array(X_train)
    X_test  = np.array(X_test)
    print(f"  [{label_name}] Train: {len(X_train)}  Test: {len(X_test)}")

    clf = KNeighborsClassifier(n_neighbors=min(k, len(X_train)))
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    macro_f1 = report.get('macro avg', {}).get('f1-score', 0.0)
    print(f"  [{label_name}] Macro-F1 = {macro_f1:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    present_labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)

    return {
        'macro_f1': float(macro_f1),
        'accuracy': float(report.get('accuracy', 0)),
        'weighted_avg_f1': float(report.get('weighted avg', {}).get('f1-score', 0)),
        'per_technique': {
            tech: {
                'precision': float(report.get(tech, {}).get('precision', 0)),
                'recall':    float(report.get(tech, {}).get('recall', 0)),
                'f1':        float(report.get(tech, {}).get('f1-score', 0)),
                'support':   int(report.get(tech, {}).get('support', 0)),
            }
            for tech in signatures.keys()
        },
        'y_test': y_test,
        'y_pred': y_pred,
        'present_labels': present_labels,
        'cm': cm.tolist(),
        'train_size': len(X_train),
        'test_size': len(X_test),
    }


# ── Task 1: V5 re-run ─────────────────────────────────────────────────────────

def task1_v5_augmented():
    print("\n" + "="*60)
    print("TASK 1: V5 Attack Signatures with Augmented Data")
    print("="*60)

    t0 = time.time()

    # 1. Load labeled/train
    print("\n[1/5] Loading labeled/train data …")
    df_train = common.load_labeled_train()
    print(f"  Loaded {len(df_train):,} rows from labeled/train")

    # 2. Load augmented data
    print("\n[2/5] Loading augmented data …")
    aug_cols = ['timestamp', 'event_type', 'log_source', 'is_attack',
                'mitre_technique', 'scenario_id']
    df_aug = pd.read_parquet(AUGMENTED_PATH, columns=aug_cols)
    df_aug['timestamp'] = pd.to_datetime(df_aug['timestamp'], utc=True)
    print(f"  Loaded {len(df_aug):,} augmented rows")
    print(f"  Augmented technique counts:")
    print(df_aug['mitre_technique'].value_counts().to_string())

    # 3. Combine
    print("\n[3/5] Combining datasets …")
    df_combined = pd.concat([df_train, df_aug], ignore_index=True)
    df_combined = df_combined.sort_values('timestamp').reset_index(drop=True)
    print(f"  Combined: {len(df_combined):,} rows")

    # 4. Build time series + technique labels
    print("\n[4/5] Building time series and technique labels …")
    tech_labels_combined = common.get_technique_labels(df_combined, BIN_SIZE)
    ts_combined = (
        df_combined.groupby(pd.Grouper(key='timestamp', freq=BIN_SIZE))
        .size()
        .reindex(tech_labels_combined.index, fill_value=0)
        .values.astype(np.float64)
    )
    print(f"  Bins: {len(tech_labels_combined):,}")
    print(f"  Technique distribution (combined):")
    print(tech_labels_combined.value_counts().head(15).to_string())

    # 5. Extract windows for all techniques
    print("\n[5/5] Extracting windows and running KNN …")
    all_windows: dict = {}
    window_sizes_used: dict = {}

    for tech in ALL_TECHNIQUES:
        wsize, wins = pick_window_size(ts_combined, tech_labels_combined, tech)
        window_sizes_used[tech] = wsize
        all_windows[tech] = wins
        segs = get_contiguous_segments(tech_labels_combined, tech, min_len=wsize)
        print(f"  {tech}: window_size={wsize}, segments={len(segs)}, windows={len(wins)}")

    available = {t: v for t, v in all_windows.items() if len(v) > 0}
    print(f"\n  Techniques with data: {list(available.keys())}")

    # Compute spectral signatures
    signatures: dict = {}
    dwt_profiles: dict = {}
    fft_profiles: dict = {}

    for tech, wins in available.items():
        feats = np.array([extract_signature(w) for w in wins])
        dwt_p = np.array([extract_dwt_profile(w) for w in wins])
        fft_p = np.array([extract_fft_profile(w) for w in wins])
        signatures[tech] = feats
        dwt_profiles[tech] = dwt_p
        fft_profiles[tech] = fft_p
        print(f"  {tech}: {feats.shape}")

    # KNN with original params (k=5)
    print("\n--- KNN k=5 (standard) ---")
    res_k5 = run_knn_classification(signatures, TRAIN_RATIO, k=5,
                                    n_fft_bins=N_FFT_BINS, label_name='k=5')

    # KNN with tuned params (k=1)
    print("\n--- KNN k=1 (tuned) ---")
    res_k1 = run_knn_classification(signatures, TRAIN_RATIO, k=1,
                                    n_fft_bins=N_FFT_BINS, label_name='k=1')

    # Cosine similarities
    techs_with_data = list(signatures.keys())
    centroids = {t: feats.mean(axis=0) for t, feats in signatures.items()}
    cosine_sims = {}
    print("\n  Centroid cosine similarities (augmented classes):")
    for i, a in enumerate(techs_with_data):
        for b in techs_with_data[i+1:]:
            ca, cb = centroids[a], centroids[b]
            if np.any(np.isnan(ca)) or np.any(np.isnan(cb)):
                continue
            sim = float(1.0 - cosine_dist(ca, cb))
            cosine_sims[f"{a}_vs_{b}"] = sim
    # Print aug-related pairs
    for k, v in cosine_sims.items():
        parts = k.split('_vs_')
        if any(t in AUG_TECHNIQUES for t in parts):
            print(f"    {k}: {v:.4f}")

    # Confusion matrix plot (k=5)
    present_labels = res_k5['present_labels']
    cm = np.array(res_k5['cm'])
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=present_labels, yticklabels=present_labels, ax=ax)
    ax.set_title(f'V5 Augmented: KNN Confusion Matrix (k=5, macro-F1={res_k5["macro_f1"]:.3f})')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'v5_augmented_confusion.png', dpi=120)
    plt.close()
    print("\n  Saved v5_augmented_confusion.png")

    elapsed = time.time() - t0

    # Build report
    report_out = {
        'experiment': 'V5_augmented',
        'parameters': {
            'window_sizes_used': window_sizes_used,
            'step': STEP,
            'dwt_level': DWT_LEVEL,
            'n_fft_bins': N_FFT_BINS,
            'wavelet': WAVELET,
            'knn_k': KNN_K,
            'train_ratio': TRAIN_RATIO,
            'bin_size': BIN_SIZE,
            'augmented_rows': int(len(df_aug)),
        },
        'window_counts': {t: len(v) for t, v in all_windows.items()},
        'techniques_with_data': techs_with_data,
        'n_classes_classified': len(available),
        'metrics_k5': {
            'macro_f1': res_k5['macro_f1'],
            'accuracy': res_k5['accuracy'],
            'weighted_avg_f1': res_k5['weighted_avg_f1'],
            'per_technique': res_k5['per_technique'],
        },
        'metrics_k1_tuned': {
            'macro_f1': res_k1['macro_f1'],
            'accuracy': res_k1['accuracy'],
            'weighted_avg_f1': res_k1['weighted_avg_f1'],
            'per_technique': res_k1['per_technique'],
        },
        'cosine_similarities': cosine_sims,
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report_out, OUTPUT_DIR / 'v5_augmented_report.json')
    print(f"\n  V5 augmented macro-F1 (k=5): {res_k5['macro_f1']:.4f}")
    print(f"  V5 augmented macro-F1 (k=1): {res_k1['macro_f1']:.4f}")

    return report_out, signatures, dwt_profiles, fft_profiles


# ── Task 2: Time-series PCA+SPE with augmented data ───────────────────────────

def task2_timeseries_augmented(df_combined: pd.DataFrame):
    print("\n" + "="*60)
    print("TASK 2: Time-series PCA+SPE with Augmented Data")
    print("="*60)

    t0 = time.time()

    # Build channel time series from combined data
    print("\n[1/4] Building channel time series …")
    ts = common.build_channel_timeseries(df_combined, bin_size=BIN_SIZE)
    for ch in PCA_CHANNELS:
        if ch not in ts.columns:
            ts[ch] = 0
    ts_mat = ts[PCA_CHANNELS].astype(float)
    print(f"  Bins: {len(ts_mat):,}, Channels: {len(PCA_CHANNELS)}")

    # Attack mask
    attack_mask = common.get_attack_mask(df_combined, BIN_SIZE)
    attack_mask = attack_mask.reindex(ts_mat.index, fill_value=False)

    # Sliding-window DWT features
    print("\n[2/4] Extracting DWT features (sliding window) …")
    all_channel_feats = []
    for ch in PCA_CHANNELS:
        ch_signal = ts_mat[ch].values
        feats, centers = transforms.sliding_window_features(
            ch_signal, window_size=PCA_WINDOW, step=PCA_STEP, method='dwt',
            wavelet='db4', level=4,
        )
        all_channel_feats.append(feats)

    X_all = np.hstack(all_channel_feats)  # (n_windows, n_channels*5)
    win_labels, win_centers = transforms.window_attack_labels(
        attack_mask.values, window_size=PCA_WINDOW, step=PCA_STEP,
    )
    print(f"  Windows: {X_all.shape[0]:,}, Features: {X_all.shape[1]}")
    print(f"  Attack windows: {win_labels.sum():,} / {len(win_labels):,}")

    # Split normal / attack for PCA training
    X_normal = X_all[~win_labels]
    X_attack  = X_all[win_labels]
    print(f"  Normal windows: {len(X_normal):,}, Attack windows: {len(X_attack):,}")

    if len(X_normal) < PCA_K or len(X_attack) == 0:
        print("  WARNING: insufficient data for PCA+SPE — skipping")
        return None

    # Standardise
    print("\n[3/4] PCA+SPE scoring …")
    scaler = StandardScaler().fit(X_normal)
    X_normal_s = scaler.transform(X_normal)
    X_attack_s = scaler.transform(X_attack)
    X_all_s    = scaler.transform(X_all)

    pca = PCA(n_components=min(PCA_K, X_normal_s.shape[1])).fit(X_normal_s)

    normal_recon = pca.inverse_transform(pca.transform(X_normal_s))
    normal_spe   = np.mean((X_normal_s - normal_recon) ** 2, axis=1)
    all_recon    = pca.inverse_transform(pca.transform(X_all_s))
    all_spe      = np.mean((X_all_s - all_recon) ** 2, axis=1)

    # Thresholds
    thresholds = {
        'max_f1':   np.percentile(normal_spe, 95),
        'fpr_1pct': np.percentile(normal_spe, 99),
        'fpr_5pct': np.percentile(normal_spe, 95),
    }

    def metrics_at_threshold(thresh: float):
        y_pred = (all_spe >= thresh).astype(int)
        y_true = win_labels.astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        precision = tp / (tp + fp + 1e-10)
        recall    = tp / (tp + fn + 1e-10)
        f1        = 2 * precision * recall / (precision + recall + 1e-10)
        fpr       = fp / (fp + tn + 1e-10)
        return {
            'threshold': float(thresh),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'fpr': float(fpr),
        }

    detection_rates = {name: metrics_at_threshold(thresh)
                       for name, thresh in thresholds.items()}

    # AUC-ROC
    try:
        auc = float(roc_auc_score(win_labels.astype(int), all_spe))
    except Exception:
        auc = 0.0
    print(f"  AUC-ROC: {auc:.4f}")

    # Per-technique detection rates
    print("\n[4/4] Per-technique detection rates …")
    # Map bins back to windows via centers
    bin_tech_labels = common.get_technique_labels(df_combined, BIN_SIZE)
    bin_tech_arr = bin_tech_labels.reindex(ts_mat.index, fill_value='Normal').values

    def window_technique(center_idx):
        idx = min(center_idx, len(bin_tech_arr) - 1)
        return bin_tech_arr[idx]

    win_techniques = np.array([window_technique(c) for c in win_centers])

    per_technique_detection = {}
    for tech in ALL_TECHNIQUES:
        tech_mask = (win_techniques == tech)
        if tech_mask.sum() == 0:
            continue
        tech_spe = all_spe[tech_mask]
        for thresh_name, thresh in thresholds.items():
            detected = int((tech_spe >= thresh).sum())
            total    = int(tech_mask.sum())
            per_technique_detection.setdefault(tech, {})[thresh_name] = {
                'detected': detected,
                'total': total,
                'rate': float(detected / total) if total > 0 else 0.0,
            }
        print(f"  {tech}: windows={tech_mask.sum()}, "
              f"detected@max_f1={per_technique_detection[tech].get('max_f1',{}).get('detected',0)}")

    elapsed = time.time() - t0

    report_out = {
        'experiment': 'timeseries_pca_spe_augmented',
        'parameters': {
            'bin_size': BIN_SIZE,
            'pca_k': PCA_K,
            'window_size': PCA_WINDOW,
            'step': PCA_STEP,
            'channels': PCA_CHANNELS,
        },
        'window_counts': {
            'total': int(len(win_labels)),
            'normal': int((~win_labels).sum()),
            'attack': int(win_labels.sum()),
        },
        'auc_roc': auc,
        'detection_rates': detection_rates,
        'per_technique_detection': per_technique_detection,
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report_out, OUTPUT_DIR / 'timeseries_augmented_report.json')
    print(f"\n  PCA+SPE AUC: {auc:.4f}")
    print(f"  Detection rates: {json.dumps({k: v['recall'] for k, v in detection_rates.items()}, indent=2)}")

    return report_out


# ── Task 3: Summary comparison ────────────────────────────────────────────────

def task3_summary(v5_aug_report: dict, ts_aug_report: dict | None):
    print("\n" + "="*60)
    print("TASK 3: Summary Comparison")
    print("="*60)

    # Load original V5 report
    orig_v5_path = Path('/workspace/dbsignal/results/V5_attack_signatures/v5_report.json')
    orig_v5 = {}
    if orig_v5_path.exists():
        with open(orig_v5_path) as f:
            orig_v5 = json.load(f)

    # Load original time-series results if available (V3 Track A)
    orig_ts_auc = None
    v3_path = Path('/workspace/dbsignal/results/V3_composite_pca/v3_report.json')
    if v3_path.exists():
        with open(v3_path) as f:
            v3_data = json.load(f)
        # Try to extract AUC from V3
        for track in v3_data.get('tracks', {}).values():
            for result in track.get('subspace_tests', {}).values():
                if 'auc_roc' in result:
                    orig_ts_auc = result['auc_roc']
                    break
            if orig_ts_auc:
                break

    # Build per-technique comparison for V5
    orig_per_tech = orig_v5.get('metrics', {}).get('per_technique', {})
    aug_per_tech  = v5_aug_report.get('metrics_k5', {}).get('per_technique', {})

    per_technique_comparison = {}
    all_techs_union = set(list(orig_per_tech.keys()) + list(aug_per_tech.keys()))
    for tech in sorted(all_techs_union):
        orig_f1 = orig_per_tech.get(tech, {}).get('f1', None)
        aug_f1  = aug_per_tech.get(tech, {}).get('f1', None)
        per_technique_comparison[tech] = {
            'original_f1': orig_f1,
            'augmented_f1': aug_f1,
            'delta': round(float(aug_f1) - float(orig_f1), 4)
                     if (aug_f1 is not None and orig_f1 is not None) else None,
        }

    comparison = {
        'comparison': {
            'v5_original': {
                'macro_f1': orig_v5.get('metrics', {}).get('macro_f1'),
                'n_classes': orig_v5.get('n_classes_classified'),
                'per_technique': orig_per_tech,
            },
            'v5_augmented_k5': {
                'macro_f1': v5_aug_report.get('metrics_k5', {}).get('macro_f1'),
                'n_classes': v5_aug_report.get('n_classes_classified'),
                'per_technique': aug_per_tech,
            },
            'v5_augmented_k1_tuned': {
                'macro_f1': v5_aug_report.get('metrics_k1_tuned', {}).get('macro_f1'),
                'n_classes': v5_aug_report.get('n_classes_classified'),
                'per_technique': v5_aug_report.get('metrics_k1_tuned', {}).get('per_technique'),
            },
            'per_technique_f1_delta': per_technique_comparison,
            'timeseries_original_auc': orig_ts_auc,
            'timeseries_augmented_auc': ts_aug_report.get('auc_roc') if ts_aug_report else None,
            'timeseries_augmented_detection_rates': (
                ts_aug_report.get('detection_rates') if ts_aug_report else None
            ),
            'timeseries_per_technique_detection': (
                ts_aug_report.get('per_technique_detection') if ts_aug_report else None
            ),
        }
    }

    common.save_report(comparison, OUTPUT_DIR / 'v5_comparison.json')

    # Print summary table
    print("\n  V5 Classification Summary:")
    print(f"  {'Technique':<12} {'Orig F1':>9} {'Aug F1':>9} {'Delta':>7}")
    print(f"  {'-'*42}")
    for tech, vals in sorted(per_technique_comparison.items()):
        orig_f = f"{vals['original_f1']:.4f}" if vals['original_f1'] is not None else "    N/A"
        aug_f  = f"{vals['augmented_f1']:.4f}" if vals['augmented_f1'] is not None else "    N/A"
        delta  = f"{vals['delta']:+.4f}" if vals['delta'] is not None else "    N/A"
        print(f"  {tech:<12} {orig_f:>9} {aug_f:>9} {delta:>7}")
    orig_mf1 = orig_v5.get('metrics', {}).get('macro_f1')
    aug_mf1  = v5_aug_report.get('metrics_k5', {}).get('macro_f1')
    print(f"\n  Macro-F1 original: {orig_mf1}")
    print(f"  Macro-F1 augmented (k=5): {aug_mf1}")
    if ts_aug_report:
        print(f"  Time-series AUC (augmented): {ts_aug_report.get('auc_roc'):.4f}")

    return comparison


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    t_total = time.time()
    print("=== Augmented Data Integration: V5 + Time-series PCA+SPE ===")

    # Task 1: V5 re-run
    v5_report, signatures, dwt_profiles, fft_profiles = task1_v5_augmented()

    # Reload combined df for task 2 (we need the full combined df)
    print("\nReloading combined data for time-series task …")
    df_train = common.load_labeled_train()
    aug_cols = ['timestamp', 'event_type', 'log_source', 'is_attack',
                'mitre_technique', 'scenario_id']
    df_aug = pd.read_parquet(AUGMENTED_PATH, columns=aug_cols)
    df_aug['timestamp'] = pd.to_datetime(df_aug['timestamp'], utc=True)
    df_combined = pd.concat([df_train, df_aug], ignore_index=True)
    df_combined = df_combined.sort_values('timestamp').reset_index(drop=True)

    # Task 2: time-series PCA+SPE
    ts_report = task2_timeseries_augmented(df_combined)

    # Task 3: summary comparison
    comparison = task3_summary(v5_report, ts_report)

    total_elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"All tasks complete. Total elapsed: {total_elapsed:.1f}s")
    print(f"Outputs in: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
