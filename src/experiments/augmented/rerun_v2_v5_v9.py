"""Re-run V2, V5, V9 with augmented data integrated.

Loads labeled train data with include_augmented=True for all three experiments.
Saves results to results/augmented_rerun/ and prints comparison vs original.

Original baselines:
  V2: SampEn=0.814, MP=0.772, DWT=0.674, FFT=0.644
  V5: macro-F1=0.889 (original), 0.925 (tuned)
  V9: Mann-Whitney p=9.2e-05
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
import seaborn as sns
import stumpy
from pathlib import Path
from collections import Counter
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from scipy.spatial.distance import cosine as cosine_dist
from scipy.stats import mannwhitneyu
import matplotlib.patches as mpatches

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

warnings.filterwarnings('ignore')

OUT_DIR = Path('/workspace/dbsignal/results/augmented_rerun')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Original baselines for comparison
ORIGINAL = {
    'v2': {'SampEn': 0.814, 'MP': 0.772, 'DWT': 0.674, 'FFT': 0.644},
    'v5': {'macro_f1_original': 0.889, 'macro_f1_tuned': 0.925},
    'v9': {'mannwhitney_p': 9.2e-05},
}


# ===========================================================================
# V2: Transform Domain Comparison
# ===========================================================================

def run_v2(df_labeled):
    print("\n" + "=" * 60)
    print("V2: Transform Domain Comparison (augmented data)")
    print("=" * 60)

    CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
    BIN_SIZE = '60s'
    WINDOW_SIZE = 64
    STEP = 16
    MP_M = 50

    # Load normal_only (unchanged)
    print("Loading normal_only data...")
    t0 = time.time()
    df_normal = common.load_normal_only()
    print(f"  normal_only: {len(df_normal):,} events in {time.time()-t0:.1f}s")
    print(f"  labeled/train (augmented): {len(df_labeled):,} events")

    # Build time series
    print("Building channel time series...")
    ts_normal = common.build_channel_timeseries(df_normal, bin_size=BIN_SIZE)
    ts_labeled = common.build_channel_timeseries(df_labeled, bin_size=BIN_SIZE)

    print(f"  normal bins: {len(ts_normal)}, labeled bins: {len(ts_labeled)}")

    # Attack mask
    attack_mask = common.get_attack_mask(df_labeled, BIN_SIZE)
    attack_mask = attack_mask.reindex(ts_labeled.index, fill_value=False)
    attack_mask_values = attack_mask.values

    # Add missing channels
    for ch in CHANNELS:
        if ch not in ts_normal.columns:
            ts_normal[ch] = 0
        if ch not in ts_labeled.columns:
            ts_labeled[ch] = 0

    print(f"  attack fraction: {attack_mask_values.mean():.2%}")

    # Per-window ground truth labels
    window_labels, window_centers = transforms.window_attack_labels(
        attack_mask_values, WINDOW_SIZE, STEP
    )
    n_windows = len(window_labels)
    print(f"  labeled windows: {n_windows}, attack windows: {window_labels.sum()}")

    def extract_method_scores(method, ts_normal_ch, ts_labeled_ch):
        x_normal = ts_normal_ch.astype(np.float64)
        x_labeled = ts_labeled_ch.astype(np.float64)

        if method in ('dwt', 'fft', 'sampen'):
            baseline_feats, _ = transforms.sliding_window_features(
                x_normal, window_size=WINDOW_SIZE, step=STEP, method=method
            )
            test_feats, _ = transforms.sliding_window_features(
                x_labeled, window_size=WINDOW_SIZE, step=STEP, method=method
            )
            if baseline_feats.shape[0] == 0 or np.all(baseline_feats == 0):
                baseline_feats = np.zeros((1, test_feats.shape[1] if test_feats.ndim > 1 else 1))
            scores = transforms.zscore_anomaly_scores(baseline_feats, test_feats)
            return scores

        elif method == 'mp':
            if len(x_labeled) < MP_M * 2:
                return np.zeros(n_windows)
            if len(x_normal) >= MP_M * 2:
                mp_result = stumpy.stump(x_labeled, m=MP_M, T_B=x_normal)
            else:
                mp_result = stumpy.stump(x_labeled, m=MP_M)
            mp_distances = mp_result[:, 0].astype(np.float64)
            mu = mp_distances.mean()
            std = mp_distances.std() + 1e-10
            mp_z = (mp_distances - mu) / std
            scores = []
            for start in range(0, len(x_labeled) - WINDOW_SIZE + 1, STEP):
                mp_start = start
                mp_end = min(start + WINDOW_SIZE - MP_M + 1, len(mp_z))
                if mp_end > mp_start:
                    scores.append(mp_z[mp_start:mp_end].mean())
                else:
                    scores.append(0.0)
            return np.array(scores)

        raise ValueError(f"Unknown method: {method}")

    print("\nExtracting features...")
    method_channel_scores = {m: {} for m in ('dwt', 'fft', 'sampen', 'mp')}

    for ch in CHANNELS:
        x_norm = ts_normal[ch].values.astype(np.float64)
        x_lab = ts_labeled[ch].values.astype(np.float64)
        print(f"  channel={ch} | normal max={x_norm.max():.0f} labeled max={x_lab.max():.0f}")

        for method in ('dwt', 'fft', 'sampen', 'mp'):
            t0 = time.time()
            scores = extract_method_scores(method, x_norm, x_lab)
            dt = time.time() - t0

            if len(scores) != n_windows:
                if len(scores) > n_windows:
                    scores = scores[:n_windows]
                else:
                    scores = np.pad(scores, (0, n_windows - len(scores)), constant_values=0.0)

            scores = np.nan_to_num(
                scores, nan=0.0,
                posinf=scores[np.isfinite(scores)].max() if np.isfinite(scores).any() else 0.0,
                neginf=0.0,
            )
            method_channel_scores[method][ch] = scores
            print(f"    {method:6s}: {dt:.1f}s | score range [{scores.min():.3f}, {scores.max():.3f}]")

    # Combine channels
    for method in ('dwt', 'fft', 'sampen', 'mp'):
        all_ch = np.stack([method_channel_scores[method][ch] for ch in CHANNELS], axis=1)
        method_channel_scores[method]['combined'] = all_ch.mean(axis=1)

    # Compute AUC
    print("\nComputing AUC...")
    auc_results = {}
    tpr_at_fpr = {}

    for method in ('dwt', 'fft', 'sampen', 'mp'):
        auc_results[method] = {}
        tpr_at_fpr[method] = {}
        for ch in CHANNELS + ['combined']:
            scores = method_channel_scores[method][ch]
            labels = window_labels
            if labels.sum() == 0 or labels.sum() == len(labels):
                auc_results[method][ch] = 0.5
                tpr_at_fpr[method][ch] = {'fpr_1pct': 0.0, 'fpr_01pct': 0.0}
                continue
            fpr, tpr, _ = roc_curve(labels, scores)
            roc_auc = auc(fpr, tpr)
            auc_results[method][ch] = roc_auc
            tpr_1pct = float(np.interp(0.01, fpr, tpr))
            tpr_01pct = float(np.interp(0.001, fpr, tpr))
            tpr_at_fpr[method][ch] = {'fpr_1pct': tpr_1pct, 'fpr_01pct': tpr_01pct}
            print(f"  {method:6s} | {ch:20s}: AUC={roc_auc:.4f}, TPR@1%={tpr_1pct:.3f}")

    # Plot ROC curves
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('V2 (Augmented): Transform Domain Comparison - ROC Curves', fontsize=14)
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
            ax.plot(fpr, tpr, color=colors[method],
                    label=f"{method.upper()} (AUC={roc_auc:.3f})", linewidth=1.5)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=0.8)
        ax.set_title(ch, fontsize=10)
        ax.set_xlabel('FPR')
        ax.set_ylabel('TPR')
        ax.legend(fontsize=7)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])

    axes[1][3].set_visible(False)
    plt.tight_layout()
    roc_path = OUT_DIR / 'v2_roc_curves.png'
    plt.savefig(roc_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {roc_path}")

    # Verdict
    best_combined_auc = max(auc_results[m]['combined'] for m in ('dwt', 'fft', 'sampen', 'mp'))
    best_method = max(('dwt', 'fft', 'sampen', 'mp'), key=lambda m: auc_results[m]['combined'])
    methods_above_06 = sum(1 for m in ('dwt', 'fft', 'sampen', 'mp') if auc_results[m]['combined'] > 0.60)
    dwt_auc = auc_results['dwt']['combined']
    fft_auc = auc_results['fft']['combined']
    dwt_vs_fft = "PASS" if dwt_auc >= fft_auc - 0.05 else "FAIL"
    best_channels_above_07 = sum(
        1 for ch in CHANNELS if auc_results[best_method][ch] > 0.70
    )

    if best_combined_auc > 0.70:
        verdict = "PASS"
    elif best_combined_auc >= 0.60:
        verdict = "PARTIAL_PASS"
    else:
        verdict = "FAIL"

    # Comparison vs original
    orig = ORIGINAL['v2']
    comparison = {
        'SampEn': {'original': orig['SampEn'], 'augmented': auc_results['sampen']['combined'],
                   'delta': auc_results['sampen']['combined'] - orig['SampEn']},
        'MP':     {'original': orig['MP'],     'augmented': auc_results['mp']['combined'],
                   'delta': auc_results['mp']['combined'] - orig['MP']},
        'DWT':    {'original': orig['DWT'],    'augmented': auc_results['dwt']['combined'],
                   'delta': auc_results['dwt']['combined'] - orig['DWT']},
        'FFT':    {'original': orig['FFT'],    'augmented': auc_results['fft']['combined'],
                   'delta': auc_results['fft']['combined'] - orig['FFT']},
    }

    print(f"\nV2 Comparison (combined AUC):")
    for m, v in comparison.items():
        sign = '+' if v['delta'] >= 0 else ''
        print(f"  {m:6s}: original={v['original']:.3f}  augmented={v['augmented']:.3f}  delta={sign}{v['delta']:+.3f}")

    report = {
        'experiment': 'V2_transform_comparison_augmented',
        'data': 'labeled_train + augmented (include_augmented=True)',
        'parameters': {
            'bin_size': BIN_SIZE,
            'window_size': WINDOW_SIZE,
            'step': STEP,
            'mp_m': MP_M,
            'channels': CHANNELS,
        },
        'metrics': {
            'auc_per_method_channel': auc_results,
            'tpr_at_fpr': tpr_at_fpr,
            'best_method': best_method,
            'best_combined_auc': best_combined_auc,
            'dwt_combined_auc': dwt_auc,
            'fft_combined_auc': fft_auc,
            'dwt_vs_fft_check': dwt_vs_fft,
            'methods_above_0_60': methods_above_06,
            'best_method_channels_above_0_70': best_channels_above_07,
            'n_normal_bins': len(ts_normal),
            'n_labeled_bins': len(ts_labeled),
            'n_windows': n_windows,
            'attack_window_fraction': float(window_labels.mean()),
        },
        'comparison_vs_original': comparison,
        'verdict': verdict,
        'criteria': {
            'best_auc_gt_0.70': bool(best_combined_auc > 0.70),
            'best_auc_0.60_to_0.70': bool(0.60 <= best_combined_auc <= 0.70),
            'methods_above_0.60 >= 2': bool(methods_above_06 >= 2),
            'dwt_vs_fft_ok': bool(dwt_auc >= fft_auc - 0.05),
        },
    }

    report_path = OUT_DIR / 'v2_report.json'
    common.save_report(report, report_path)

    print(f"\n{'='*60}")
    print(f"V2 VERDICT: {verdict}")
    print(f"Best method: {best_method.upper()} with combined AUC={best_combined_auc:.4f}")
    print(f"{'='*60}")
    return report


# ===========================================================================
# V5: Attack-Type Spectral Signatures
# ===========================================================================

def run_v5(df_labeled):
    print("\n" + "=" * 60)
    print("V5: Attack-Type Spectral Signatures (augmented data)")
    print("=" * 60)

    TECHNIQUES = ['T1110', 'T1213', 'T1190', 'Normal']
    BIN_SIZE = '60s'
    WINDOW_SIZES_CANDIDATES = [64, 32, 16, 8, 6, 4]
    MIN_WINDOWS = 10
    STEP = 1
    DWT_LEVEL = 4
    N_FFT_BINS = 20
    TRAIN_RATIO = 0.70
    KNN_K = 5
    WAVELET = 'db4'

    t0 = time.time()

    def extract_signature(window):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dwt = transforms.compute_dwt_features(window, wavelet=WAVELET, level=DWT_LEVEL)
        dwt_prof = dwt / (dwt.sum() + 1e-10)
        fft = transforms.compute_fft_features(window, n_bins=N_FFT_BINS)
        fft_prof = fft / (fft.sum() + 1e-10)
        return np.concatenate([dwt_prof, fft_prof])

    def extract_dwt_profile(window):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dwt = transforms.compute_dwt_features(window, wavelet=WAVELET, level=DWT_LEVEL)
        return dwt / (dwt.sum() + 1e-10)

    def extract_fft_profile(window):
        fft = transforms.compute_fft_features(window, n_bins=N_FFT_BINS)
        return fft / (fft.sum() + 1e-10)

    def get_contiguous_segments(labels, technique, min_len=1):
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

    def windows_from_segments(ts, segments, window_size, step):
        windows = []
        for (start, end) in segments:
            seg = ts[start:end]
            for w_start in range(0, len(seg) - window_size + 1, step):
                windows.append(seg[w_start: w_start + window_size])
        return windows

    def pick_window_size(ts, labels, technique):
        for wsize in WINDOW_SIZES_CANDIDATES:
            segs = get_contiguous_segments(labels, technique, min_len=wsize)
            wins = windows_from_segments(ts, segs, wsize, STEP)
            if len(wins) >= MIN_WINDOWS:
                return wsize, wins
        wsize = WINDOW_SIZES_CANDIDATES[-1]
        segs = get_contiguous_segments(labels, technique, min_len=wsize)
        wins = windows_from_segments(ts, segs, wsize, STEP)
        return wsize, wins

    print(f"  labeled/train (augmented): {len(df_labeled):,} rows")

    # Build per-bin labels + aggregate time series
    print("\n[2/6] Building per-bin technique labels...")
    tech_labels = common.get_technique_labels(df_labeled, BIN_SIZE)
    print(f"  Bins: {len(tech_labels):,}  Distribution (top 10):")
    print(tech_labels.value_counts().head(10).to_string(header=False))

    ts_all = (
        df_labeled.groupby(pd.Grouper(key='timestamp', freq=BIN_SIZE))
        .size()
        .reindex(tech_labels.index, fill_value=0)
        .values.astype(np.float64)
    )

    # Extract windows per technique
    print("\n[3/6] Extracting sliding windows per technique...")
    all_windows = {}
    window_sizes_used = {}

    for tech in TECHNIQUES:
        wsize, wins = pick_window_size(ts_all, tech_labels, tech)
        window_sizes_used[tech] = wsize
        all_windows[tech] = wins
        segs = get_contiguous_segments(tech_labels, tech, min_len=wsize)
        print(f"  {tech}: window_size={wsize}, segments={len(segs)}, windows={len(wins)}")

    available = {t: v for t, v in all_windows.items() if len(v) > 0}
    if len(available) < 2:
        print("ERROR: fewer than 2 techniques have data — cannot classify.")
        sys.exit(1)
    print(f"\n  Techniques with data: {list(available.keys())}")

    # Compute signatures
    print("\n[4/6] Computing spectral signatures...")
    signatures = {}
    dwt_profiles = {}
    fft_profiles = {}

    for tech, wins in available.items():
        feats = np.array([extract_signature(w) for w in wins])
        dwt_p = np.array([extract_dwt_profile(w) for w in wins])
        fft_p = np.array([extract_fft_profile(w) for w in wins])
        signatures[tech] = feats
        dwt_profiles[tech] = dwt_p
        fft_profiles[tech] = fft_p
        print(f"  {tech}: {feats.shape}")

    # KNN classification
    print("\n[5/6] KNN classification (k=5)...")
    X_train, y_train = [], []
    X_test, y_test = [], []

    rng = np.random.default_rng(42)
    for tech, feats in signatures.items():
        n = len(feats)
        idx = rng.permutation(n)
        n_train = max(1, int(n * TRAIN_RATIO))
        for i in idx[:n_train]:
            X_train.append(feats[i])
            y_train.append(tech)
        for i in idx[n_train:]:
            X_test.append(feats[i])
            y_test.append(tech)

    X_train = np.array(X_train)
    X_test = np.array(X_test)
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    present_labels = sorted(set(y_test))
    clf = KNeighborsClassifier(n_neighbors=min(KNN_K, len(X_train)))
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    clf_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    macro_f1 = clf_report.get('macro avg', {}).get('f1-score', 0.0)
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"  Macro-F1 = {macro_f1:.4f}")

    # Cosine similarities
    techs_with_data = list(signatures.keys())
    centroids = {tech: feats.mean(axis=0) for tech, feats in signatures.items()}
    cosine_sims = {}
    print("\n  Centroid cosine similarities:")
    for i, a in enumerate(techs_with_data):
        for b in techs_with_data[i + 1:]:
            ca, cb = centroids[a], centroids[b]
            if np.any(np.isnan(ca)) or np.any(np.isnan(cb)):
                continue
            sim = float(1.0 - cosine_dist(ca, cb))
            cosine_sims[f"{a}_vs_{b}"] = sim
            print(f"    {a} vs {b}: {sim:.4f}")

    n_distinguishable = sum(1 for v in cosine_sims.values() if v < 0.8)

    # Plots
    print("\n[6/6] Generating plots...")
    colors = {'T1110': '#e41a1c', 'T1213': '#377eb8', 'T1190': '#4daf4a', 'Normal': '#984ea3'}
    level_labels = [f'A{DWT_LEVEL}'] + [f'D{i}' for i in range(DWT_LEVEL, 0, -1)]

    mean_dwt = {tech: dwt_profiles[tech].mean(axis=0) for tech in techs_with_data}
    heatmap_data = pd.DataFrame(mean_dwt, index=level_labels).T
    fig, ax = plt.subplots(figsize=(8, max(3, len(techs_with_data))))
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', linewidths=0.5, ax=ax)
    ax.set_title('V5 (Augmented): Mean DWT Energy Profile per Technique (Normalised)')
    ax.set_xlabel('DWT Level')
    ax.set_ylabel('Technique')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v5_spectral_signatures_heatmap.png', dpi=120)
    plt.close()
    print("  Saved v5_spectral_signatures_heatmap.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    freq_bins = np.arange(N_FFT_BINS)
    for tech in techs_with_data:
        mean_fft = fft_profiles[tech].mean(axis=0)
        std_fft = fft_profiles[tech].std(axis=0)
        c = colors.get(tech, 'grey')
        ax.plot(freq_bins, mean_fft, label=f"{tech} (n={len(fft_profiles[tech])})",
                color=c, linewidth=2)
        ax.fill_between(freq_bins, mean_fft - std_fft, mean_fft + std_fft, alpha=0.15, color=c)
    ax.set_title('V5 (Augmented): FFT Power Profiles by Technique')
    ax.set_xlabel('Frequency Band')
    ax.set_ylabel('Normalised Power')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v5_fft_profiles_by_technique.png', dpi=120)
    plt.close()
    print("  Saved v5_fft_profiles_by_technique.png")

    cm = confusion_matrix(y_test, y_pred, labels=present_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=present_labels, yticklabels=present_labels, ax=ax)
    ax.set_title(f'V5 (Augmented): KNN Confusion Matrix (macro-F1={macro_f1:.3f})')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v5_signature_confusion_matrix.png', dpi=120)
    plt.close()
    print("  Saved v5_signature_confusion_matrix.png")

    # Verdict
    n_classes = len(available)
    if macro_f1 > 0.50:
        verdict = 'PASS'
    elif macro_f1 >= 0.35:
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'

    elapsed = time.time() - t0

    # Comparison vs original
    orig = ORIGINAL['v5']
    comparison = {
        'macro_f1': {
            'original': orig['macro_f1_original'],
            'tuned': orig['macro_f1_tuned'],
            'augmented': float(macro_f1),
            'delta_vs_original': float(macro_f1) - orig['macro_f1_original'],
            'delta_vs_tuned': float(macro_f1) - orig['macro_f1_tuned'],
        }
    }
    print(f"\nV5 Comparison (macro-F1):")
    print(f"  original={orig['macro_f1_original']:.3f}  tuned={orig['macro_f1_tuned']:.3f}  "
          f"augmented={macro_f1:.3f}  "
          f"delta_vs_original={comparison['macro_f1']['delta_vs_original']:+.3f}")

    report_out = {
        'experiment': 'V5_attack_signatures_augmented',
        'data': 'labeled_train + augmented (include_augmented=True)',
        'parameters': {
            'window_sizes_used': window_sizes_used,
            'step': STEP,
            'dwt_level': DWT_LEVEL,
            'n_fft_bins': N_FFT_BINS,
            'wavelet': WAVELET,
            'knn_k': KNN_K,
            'train_ratio': TRAIN_RATIO,
            'bin_size': BIN_SIZE,
        },
        'window_counts': {t: len(v) for t, v in all_windows.items()},
        'techniques_with_data': techs_with_data,
        'n_classes_classified': n_classes,
        'metrics': {
            'macro_f1': float(macro_f1),
            'accuracy': float(clf_report.get('accuracy', 0)),
            'weighted_avg_f1': float(clf_report.get('weighted avg', {}).get('f1-score', 0)),
            'per_technique': {
                tech: {
                    'precision': float(clf_report.get(tech, {}).get('precision', 0)),
                    'recall': float(clf_report.get(tech, {}).get('recall', 0)),
                    'f1': float(clf_report.get(tech, {}).get('f1-score', 0)),
                    'support': int(clf_report.get(tech, {}).get('support', 0)),
                }
                for tech in TECHNIQUES
            },
        },
        'cosine_similarities': cosine_sims,
        'n_distinguishable_pairs': n_distinguishable,
        'comparison_vs_original': comparison,
        'verdict': verdict,
        'note': (
            'T1213 and T1190 lacked contiguous 64-bin segments; '
            'adaptive window sizes used per technique.'
            if any(window_sizes_used.get(t, 64) < 64 for t in TECHNIQUES) else ''
        ),
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report_out, OUT_DIR / 'v5_report.json')

    print(f"\n{'='*50}")
    print(f"V5 VERDICT: {verdict}")
    print(f"Macro-F1 = {macro_f1:.4f} ({n_classes} classes)")
    print(f"Distinguishable pairs (cosine<0.8): {n_distinguishable}/{len(cosine_sims)}")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"{'='*50}")
    return report_out


# ===========================================================================
# V9: Transfer Entropy Causality
# ===========================================================================

def run_v9(df_labeled):
    print("\n" + "=" * 60)
    print("V9: Transfer Entropy Causality (augmented data)")
    print("=" * 60)

    def transfer_entropy(source, target, k=1, l=1, n_bins=8):
        N = len(source)
        if N < k + l + 1:
            return 0.0

        def discretize(x, nb):
            if x.std() == 0:
                return np.zeros_like(x, dtype=int)
            edges = np.linspace(x.min() - 1e-10, x.max() + 1e-10, nb + 1)
            return np.digitize(x, edges) - 1

        src_d = discretize(source, n_bins)
        tgt_d = discretize(target, n_bins)
        max_lag = max(k, l)
        tgt_future = tgt_d[max_lag:]
        tgt_past = tgt_d[max_lag - 1: N - 1]
        src_past = src_d[max_lag - 1: N - 1]

        def entropy_from_counts(counts):
            p = counts / counts.sum()
            p = p[p > 0]
            return -np.sum(p * np.log2(p))

        h_ft = entropy_from_counts(
            np.array(list(Counter(zip(tgt_future, tgt_past)).values()), dtype=float)
        )
        h_t = entropy_from_counts(
            np.array(list(Counter(tgt_past).values()), dtype=float)
        )
        h_fts = entropy_from_counts(
            np.array(list(Counter(zip(tgt_future, tgt_past, src_past)).values()), dtype=float)
        )
        h_ts = entropy_from_counts(
            np.array(list(Counter(zip(tgt_past, src_past)).values()), dtype=float)
        )
        return max(0.0, h_ft - h_t - h_fts + h_ts)

    def compute_te_matrix(ts_df, k=1, l=1, n_bins=8):
        channels = ts_df.columns.tolist()
        n = len(channels)
        te_mat = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    te_mat[i, j] = transfer_entropy(
                        ts_df[channels[j]].values,
                        ts_df[channels[i]].values,
                        k=k, l=l, n_bins=n_bins,
                    )
        return pd.DataFrame(te_mat, index=channels, columns=channels)

    def total_te(te_df):
        mat = te_df.values.copy()
        np.fill_diagonal(mat, 0.0)
        return float(mat.sum())

    # Step 1: Normal-only baseline
    print("=== Step 1: Loading normal_only data ===")
    df_normal = common.load_normal_only()
    print(f"  normal_only shape: {df_normal.shape}")

    ts_normal = common.build_channel_timeseries(
        df_normal,
        bin_size='60s',
        split_query_by_source=True,
        channels=['QUERY__slow', 'QUERY__general', 'CONNECT', 'CONNECT_FAILED'],
    )
    valid_cols = [c for c in ts_normal.columns if ts_normal[c].sum() > 100]
    print(f"  Valid channels (>100 events): {valid_cols}")
    ts_normal = ts_normal[valid_cols]

    print("Computing normal TE matrix (n_bins=8)...")
    te_normal = compute_te_matrix(ts_normal, k=1, l=1, n_bins=8)
    print(f"Normal TE matrix:\n{te_normal.round(4)}")
    total_te_normal = total_te(te_normal)
    print(f"Total TE (normal): {total_te_normal:.4f} bits")
    pairs_above_01 = int((te_normal.values[~np.eye(len(te_normal), dtype=bool)] > 0.1).sum())
    print(f"Pairs with TE > 0.1 bits: {pairs_above_01}")

    # Plot normal TE heatmap
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(te_normal, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax, vmin=0,
                linewidths=0.5, cbar_kws={'label': 'Transfer Entropy (bits)'})
    ax.set_title('V9 (Augmented): TE Matrix — Normal Baseline\n(TE[i,j] = TE(j→i))')
    ax.set_xlabel('Source channel')
    ax.set_ylabel('Target channel')
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'v9_te_matrix_normal.png', dpi=150)
    plt.close(fig)
    print("Saved: v9_te_matrix_normal.png")

    # Step 3: Labeled train (augmented)
    print(f"\n=== Step 3: Using labeled train data (augmented): {len(df_labeled):,} rows ===")

    LABELED_CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED',
                        'SERVER_WARNING', 'QUIT']
    ts_labeled = common.build_channel_timeseries(
        df_labeled, bin_size='60s', split_query_by_source=False, channels=LABELED_CHANNELS,
    )
    existing_labeled = [c for c in LABELED_CHANNELS if c in ts_labeled.columns]
    ts_labeled = ts_labeled[existing_labeled]
    print(f"  Time series shape: {ts_labeled.shape}")

    attack_mask = common.get_attack_mask(df_labeled, bin_size='60s')
    attack_mask = attack_mask.reindex(ts_labeled.index, fill_value=False)
    print(f"  Total bins: {len(ts_labeled)}")
    print(f"  Attack bins: {attack_mask.sum()} ({100*attack_mask.mean():.1f}%)")

    # Step 4: Rolling TE
    print("\n=== Step 4: Rolling TE computation ===")
    WINDOW = 120
    STEP = 30
    N_BINS_ROLLING = 4

    n_bins_labeled = len(ts_labeled)
    window_starts = list(range(0, n_bins_labeled - WINDOW, STEP))
    print(f"  Total windows: {len(window_starts)}")

    window_times = []
    window_total_te = []
    window_is_attack = []
    te_matrices_all = []

    for w_idx, start in enumerate(window_starts):
        end = start + WINDOW
        window_ts = ts_labeled.iloc[start:end]
        window_time = ts_labeled.index[start + WINDOW // 2]
        w_attack_mask = attack_mask.iloc[start:end]
        is_attack_window = w_attack_mask.mean() > 0.5
        te_mat = compute_te_matrix(window_ts, k=1, l=1, n_bins=N_BINS_ROLLING)
        tot_te = total_te(te_mat)
        window_times.append(window_time)
        window_total_te.append(tot_te)
        window_is_attack.append(is_attack_window)
        te_matrices_all.append(te_mat)
        if w_idx % 20 == 0:
            print(f"  Window {w_idx+1}/{len(window_starts)}: t={window_time}, "
                  f"total_TE={tot_te:.3f}, attack={is_attack_window}")

    window_times = pd.DatetimeIndex(window_times)
    window_total_te = np.array(window_total_te)
    window_is_attack = np.array(window_is_attack, dtype=bool)

    n_normal_windows = (~window_is_attack).sum()
    n_attack_windows = window_is_attack.sum()
    print(f"\n  Normal windows: {n_normal_windows}")
    print(f"  Attack windows: {n_attack_windows}")

    # Step 5: Mann-Whitney
    print("\n=== Step 5: Significance test ===")
    normal_te_vals = window_total_te[~window_is_attack]
    attack_te_vals = window_total_te[window_is_attack]

    if len(normal_te_vals) > 0 and len(attack_te_vals) > 0:
        stat, p_value = mannwhitneyu(normal_te_vals, attack_te_vals, alternative='two-sided')
        print(f"  Mann-Whitney U: stat={stat:.1f}, p={p_value:.4e}")
        print(f"  Normal TE: mean={normal_te_vals.mean():.3f}, std={normal_te_vals.std():.3f}")
        print(f"  Attack TE: mean={attack_te_vals.mean():.3f}, std={attack_te_vals.std():.3f}")
    else:
        stat, p_value = 0.0, 1.0
        print("  Insufficient data for Mann-Whitney test.")

    # Step 6: Representative attack window heatmap
    print("\n=== Step 6: Attack window TE heatmap ===")
    attack_indices = np.where(window_is_attack)[0]
    if len(attack_indices) > 0:
        attack_total_tes = window_total_te[attack_indices]
        best_attack_idx = attack_indices[np.argmax(attack_total_tes)]
        te_attack = te_matrices_all[best_attack_idx]
    else:
        best_attack_idx = int(np.argmax(window_total_te))
        te_attack = te_matrices_all[best_attack_idx]

    fig, ax = plt.subplots(figsize=(8, 7))
    vmax = max(te_normal.values.max(), te_attack.values.max(), 0.1)
    sns.heatmap(te_attack, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax,
                vmin=0, vmax=vmax, linewidths=0.5,
                cbar_kws={'label': 'Transfer Entropy (bits)'})
    label = 'Attack' if len(attack_indices) > 0 else 'Max-TE'
    ax.set_title(f'V9 (Augmented): TE Matrix — Representative {label} Window\n'
                 f'(window {best_attack_idx}, '
                 f't={window_times[best_attack_idx].strftime("%H:%M")})')
    ax.set_xlabel('Source channel')
    ax.set_ylabel('Target channel')
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'v9_te_matrix_attack.png', dpi=150)
    plt.close(fig)
    print("Saved: v9_te_matrix_attack.png")

    # Step 7: Timeline plot
    print("\n=== Step 7: Timeline plot ===")
    channels_labeled = ts_labeled.columns.tolist()
    n_ch = len(channels_labeled)
    pair_te_normal_arr = np.zeros((n_ch, n_ch))
    pair_te_attack_arr = np.zeros((n_ch, n_ch))
    pair_count_n = 0
    pair_count_a = 0

    for idx, is_atk in enumerate(window_is_attack):
        mat = te_matrices_all[idx].values
        if is_atk:
            pair_te_attack_arr += mat
            pair_count_a += 1
        else:
            pair_te_normal_arr += mat
            pair_count_n += 1

    if pair_count_n > 0:
        pair_te_normal_arr /= pair_count_n
    if pair_count_a > 0:
        pair_te_attack_arr /= pair_count_a

    with np.errstate(divide='ignore', invalid='ignore'):
        rel_change = np.abs(pair_te_attack_arr - pair_te_normal_arr) / (pair_te_normal_arr + 1e-10)

    diag_mask = np.eye(n_ch, dtype=bool)
    rel_change[diag_mask] = 0.0
    top_pairs_flat = np.argsort(rel_change.ravel())[::-1][:3]
    top_pairs = [(idx // n_ch, idx % n_ch) for idx in top_pairs_flat if idx // n_ch != idx % n_ch]

    pair_timelines = {}
    for (i, j) in top_pairs:
        src = channels_labeled[j]
        tgt = channels_labeled[i]
        key = f'TE({src}→{tgt})'
        pair_timelines[key] = [te_matrices_all[w].values[i, j] for w in range(len(window_times))]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    ax1.plot(window_times, window_total_te, color='steelblue', lw=1.5, label='Total TE')
    ax1.axhline(normal_te_vals.mean() if len(normal_te_vals) > 0 else 0,
                color='green', ls='--', lw=1, label='Normal mean')
    if len(attack_te_vals) > 0:
        ax1.axhline(attack_te_vals.mean(), color='red', ls='--', lw=1, label='Attack mean')

    prev_atk = False
    atk_start = None
    for t_idx, (t, is_atk) in enumerate(zip(window_times, window_is_attack)):
        if is_atk and not prev_atk:
            atk_start = t
        elif not is_atk and prev_atk and atk_start is not None:
            ax1.axvspan(atk_start, t, alpha=0.15, color='red')
        prev_atk = is_atk
    if prev_atk and atk_start is not None:
        ax1.axvspan(atk_start, window_times[-1], alpha=0.15, color='red')

    atk_patch = mpatches.Patch(color='red', alpha=0.3, label='Attack period')
    ax1.legend(handles=ax1.get_legend_handles_labels()[0] + [atk_patch], fontsize=8)
    ax1.set_ylabel('Total TE (bits)')
    attack_mean_str = f'{attack_te_vals.mean():.3f}' if len(attack_te_vals) > 0 else '0.000'
    ax1.set_title(f'V9 (Augmented): Transfer Entropy Timeline\n'
                  f'Mann-Whitney p={p_value:.4e} | '
                  f'Normal mean={normal_te_vals.mean():.3f} | '
                  f'Attack mean={attack_mean_str}')
    ax1.grid(True, alpha=0.3)

    colors_timeline = ['darkorange', 'purple', 'teal']
    for (key, vals), color in zip(pair_timelines.items(), colors_timeline):
        ax2.plot(window_times, vals, color=color, lw=1.2, label=key, alpha=0.85)

    prev_atk = False
    atk_start = None
    for t_idx, (t, is_atk) in enumerate(zip(window_times, window_is_attack)):
        if is_atk and not prev_atk:
            atk_start = t
        elif not is_atk and prev_atk and atk_start is not None:
            ax2.axvspan(atk_start, t, alpha=0.15, color='red')
        prev_atk = is_atk
    if prev_atk and atk_start is not None:
        ax2.axvspan(atk_start, window_times[-1], alpha=0.15, color='red')

    ax2.set_ylabel('TE (bits)')
    ax2.set_xlabel('Time')
    ax2.set_title('Top TE Pairs (highest relative change: normal vs attack)')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'v9_te_change_timeline.png', dpi=150)
    plt.close(fig)
    print("Saved: v9_te_change_timeline.png")

    # Best changing pair
    best_pair_rel_change = 0.0
    best_pair_info = {}
    if pair_count_n > 0 and pair_count_a > 0:
        off_diag = ~np.eye(n_ch, dtype=bool)
        rel_vals = rel_change[off_diag]
        if len(rel_vals) > 0:
            max_rc_idx = np.argmax(rel_vals)
            flat_indices = np.argwhere(off_diag).tolist()
            i_best, j_best = flat_indices[max_rc_idx]
            best_pair_rel_change = float(rel_change[i_best, j_best])
            best_pair_info = {
                'source': channels_labeled[j_best],
                'target': channels_labeled[i_best],
                'normal_mean_te': float(pair_te_normal_arr[i_best, j_best]),
                'attack_mean_te': float(pair_te_attack_arr[i_best, j_best]),
                'relative_change': best_pair_rel_change,
            }
            print(f"\n  Best TE pair: {best_pair_info['source']} -> {best_pair_info['target']}")
            print(f"    Normal mean TE: {best_pair_info['normal_mean_te']:.4f}")
            print(f"    Attack mean TE: {best_pair_info['attack_mean_te']:.4f}")
            print(f"    Relative change: {best_pair_rel_change:.2%}")

    # Verdict
    print("\n=== Step 9: Verdict ===")
    te_nontrivial = pairs_above_01 >= 2
    te_significant = p_value < 0.05
    pair_change_significant = best_pair_rel_change > 0.50

    print(f"  Pairs with TE > 0.1 bits (normal): {pairs_above_01} (need >= 2): {'PASS' if te_nontrivial else 'FAIL'}")
    print(f"  Mann-Whitney p={p_value:.4e} (need < 0.05): {'PASS' if te_significant else 'FAIL'}")
    print(f"  Best pair relative change={best_pair_rel_change:.2%} (need > 50%): {'PASS' if pair_change_significant else 'FAIL'}")

    if te_nontrivial and te_significant:
        verdict = 'PASS'
    elif te_nontrivial or total_te_normal > 0.05:
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'

    print(f"\n  VERDICT: {verdict}")

    # Comparison vs original
    orig = ORIGINAL['v9']
    comparison = {
        'mannwhitney_p': {
            'original': orig['mannwhitney_p'],
            'augmented': float(p_value),
            'both_significant': bool(orig['mannwhitney_p'] < 0.05 and p_value < 0.05),
        }
    }
    print(f"\nV9 Comparison (Mann-Whitney p):")
    print(f"  original={orig['mannwhitney_p']:.2e}  augmented={p_value:.2e}  "
          f"both_significant={comparison['mannwhitney_p']['both_significant']}")

    report = {
        'experiment': 'V9_transfer_entropy_augmented',
        'data': 'labeled_train + augmented (include_augmented=True)',
        'parameters': {
            'normal_bins': int(len(ts_normal)),
            'normal_channels': valid_cols,
            'normal_n_bins': 8,
            'labeled_channels': existing_labeled,
            'labeled_bins_total': int(len(ts_labeled)),
            'rolling_window': WINDOW,
            'rolling_step': STEP,
            'rolling_n_bins': N_BINS_ROLLING,
        },
        'normal_te_matrix': {
            'channels': valid_cols,
            'values': te_normal.values.tolist(),
            'total_te': total_te_normal,
            'pairs_above_01': pairs_above_01,
        },
        'attack_te_matrix': {
            'channels': existing_labeled,
            'values': te_attack.values.tolist(),
            'window_index': int(best_attack_idx),
        },
        'rolling_analysis': {
            'n_windows': len(window_times),
            'n_normal_windows': int(n_normal_windows),
            'n_attack_windows': int(n_attack_windows),
            'normal_total_te_mean': float(normal_te_vals.mean()) if len(normal_te_vals) > 0 else 0.0,
            'normal_total_te_std': float(normal_te_vals.std()) if len(normal_te_vals) > 0 else 0.0,
            'attack_total_te_mean': float(attack_te_vals.mean()) if len(attack_te_vals) > 0 else 0.0,
            'attack_total_te_std': float(attack_te_vals.std()) if len(attack_te_vals) > 0 else 0.0,
            'mannwhitney_stat': float(stat),
            'mannwhitney_p': float(p_value),
        },
        'best_changing_pair': best_pair_info,
        'criteria': {
            'te_nontrivial': te_nontrivial,
            'te_significant_change': te_significant,
            'pair_change_gt_50pct': pair_change_significant,
        },
        'comparison_vs_original': comparison,
        'verdict': verdict,
    }

    common.save_report(report, OUT_DIR / 'v9_report.json')
    print(f"\nOutputs in: {OUT_DIR}")
    return report


# ===========================================================================
# Main
# ===========================================================================

if __name__ == '__main__':
    total_start = time.time()

    print("=" * 60)
    print("Augmented Re-run: V2, V5, V9")
    print(f"Output directory: {OUT_DIR}")
    print("=" * 60)

    # Load augmented labeled data once — shared across all three experiments
    print("\nLoading labeled train data with augmented=True (shared load)...")
    t0 = time.time()
    df_labeled = common.load_labeled_train(include_augmented=True)
    print(f"  Loaded {len(df_labeled):,} rows in {time.time()-t0:.1f}s")

    # Run experiments
    r_v2 = run_v2(df_labeled)
    r_v5 = run_v5(df_labeled)
    r_v9 = run_v9(df_labeled)

    # Final summary
    elapsed_total = time.time() - total_start
    print("\n" + "=" * 60)
    print("AUGMENTED RE-RUN SUMMARY")
    print("=" * 60)

    v2_best = r_v2['metrics']['best_combined_auc']
    v5_f1 = r_v5['metrics']['macro_f1']
    v9_p = r_v9['rolling_analysis']['mannwhitney_p']

    print(f"\nV2 Transform Comparison:")
    print(f"  Best combined AUC: {v2_best:.4f} (original best: {max(ORIGINAL['v2'].values()):.3f})")
    for m, orig_val in [('sampen', ORIGINAL['v2']['SampEn']), ('mp', ORIGINAL['v2']['MP']),
                        ('dwt', ORIGINAL['v2']['DWT']), ('fft', ORIGINAL['v2']['FFT'])]:
        aug_val = r_v2['metrics']['auc_per_method_channel'][m]['combined']
        print(f"    {m.upper():6s}: {orig_val:.3f} -> {aug_val:.3f} ({aug_val - orig_val:+.3f})")
    print(f"  Verdict: {r_v2['verdict']}")

    print(f"\nV5 Attack Signatures:")
    print(f"  Macro-F1: {ORIGINAL['v5']['macro_f1_original']:.3f} (original) "
          f"/ {ORIGINAL['v5']['macro_f1_tuned']:.3f} (tuned) -> {v5_f1:.4f} (augmented)")
    print(f"  Verdict: {r_v5['verdict']}")

    print(f"\nV9 Transfer Entropy:")
    print(f"  Mann-Whitney p: {ORIGINAL['v9']['mannwhitney_p']:.2e} (original) "
          f"-> {v9_p:.2e} (augmented)")
    print(f"  Verdict: {r_v9['verdict']}")

    print(f"\nTotal elapsed: {elapsed_total:.1f}s")
    print(f"Reports saved to: {OUT_DIR}")
    print("=" * 60)
