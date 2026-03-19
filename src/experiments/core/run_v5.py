"""V5: Attack-Type Spectral Signatures.

Determine whether T1110, T1213, T1190, and Normal segments produce
distinguishable DWT + FFT spectral signatures using KNN classification.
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
from sklearn.metrics import classification_report, confusion_matrix
from scipy.spatial.distance import cosine as cosine_dist

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

OUTPUT_DIR = Path('/workspace/dbsignal/results/V5_attack_signatures')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TECHNIQUES = ['T1110', 'T1213', 'T1190', 'Normal']
BIN_SIZE = '60s'
# Window sizes tried per technique in order; first that yields >= MIN_WINDOWS wins
WINDOW_SIZES_CANDIDATES = [64, 32, 16, 8, 6, 4]
MIN_WINDOWS = 10          # minimum windows needed per technique
STEP = 1                  # stride (small to maximise windows from short segments)
DWT_LEVEL = 4             # 5-dim output (level+1)
N_FFT_BINS = 20           # 20-dim
TRAIN_RATIO = 0.70
KNN_K = 5
WAVELET = 'db4'


# ── helpers ──────────────────────────────────────────────────────────────────

def extract_signature(window: np.ndarray) -> np.ndarray:
    """25-dim: normalised DWT energies (5) + normalised FFT powers (20)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dwt = transforms.compute_dwt_features(window, wavelet=WAVELET, level=DWT_LEVEL)
    dwt_prof = dwt / (dwt.sum() + 1e-10)

    fft = transforms.compute_fft_features(window, n_bins=N_FFT_BINS)
    fft_prof = fft / (fft.sum() + 1e-10)

    return np.concatenate([dwt_prof, fft_prof])  # (25,)


def extract_dwt_profile(window: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        dwt = transforms.compute_dwt_features(window, wavelet=WAVELET, level=DWT_LEVEL)
    return dwt / (dwt.sum() + 1e-10)


def extract_fft_profile(window: np.ndarray) -> np.ndarray:
    fft = transforms.compute_fft_features(window, n_bins=N_FFT_BINS)
    return fft / (fft.sum() + 1e-10)


def get_contiguous_segments(labels: pd.Series, technique: str, min_len: int = 1):
    """Return list of (start_idx, end_idx) for contiguous runs >= min_len."""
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
    """Slide a window over each contiguous segment; return list of windows."""
    windows = []
    for (start, end) in segments:
        seg = ts[start:end]
        for w_start in range(0, len(seg) - window_size + 1, step):
            windows.append(seg[w_start : w_start + window_size])
    return windows


def pick_window_size(ts: np.ndarray, labels: pd.Series, technique: str) -> tuple[int, list]:
    """Pick the largest window_size that gives >= MIN_WINDOWS windows."""
    for wsize in WINDOW_SIZES_CANDIDATES:
        segs = get_contiguous_segments(labels, technique, min_len=wsize)
        wins = windows_from_segments(ts, segs, wsize, STEP)
        if len(wins) >= MIN_WINDOWS:
            return wsize, wins
    # fall back: use smallest candidate regardless
    wsize = WINDOW_SIZES_CANDIDATES[-1]
    segs = get_contiguous_segments(labels, technique, min_len=wsize)
    wins = windows_from_segments(ts, segs, wsize, STEP)
    return wsize, wins


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("=== V5: Attack-Type Spectral Signatures ===")

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\n[1/6] Loading labeled train data …")
    df = common.load_labeled_train()
    print(f"  Loaded {len(df):,} rows")

    # ── 2. Build per-bin labels + aggregate time series ───────────────────────
    print("\n[2/6] Building per-bin technique labels …")
    tech_labels = common.get_technique_labels(df, BIN_SIZE)
    print(f"  Bins: {len(tech_labels):,}  Distribution (top 10):")
    print(tech_labels.value_counts().head(10).to_string(header=False))

    ts_all = (
        df.groupby(pd.Grouper(key='timestamp', freq=BIN_SIZE))
        .size()
        .reindex(tech_labels.index, fill_value=0)
        .values.astype(np.float64)
    )

    # ── 3. Extract windows per technique (adaptive window size) ───────────────
    print("\n[3/6] Extracting sliding windows per technique (adaptive window size) …")
    all_windows: dict[str, list] = {}
    window_sizes_used: dict[str, int] = {}

    for tech in TECHNIQUES:
        wsize, wins = pick_window_size(ts_all, tech_labels, tech)
        window_sizes_used[tech] = wsize
        all_windows[tech] = wins
        segs = get_contiguous_segments(tech_labels, tech, min_len=wsize)
        print(f"  {tech}: window_size={wsize}, segments={len(segs)}, windows={len(wins)}")

    # Drop techniques with no windows at all
    available = {t: v for t, v in all_windows.items() if len(v) > 0}
    if len(available) < 2:
        print("ERROR: fewer than 2 techniques have data — cannot classify.")
        sys.exit(1)
    print(f"\n  Techniques with data: {list(available.keys())}")

    # ── 4. Compute signatures ─────────────────────────────────────────────────
    print("\n[4/6] Computing spectral signatures …")
    signatures: dict[str, np.ndarray] = {}
    dwt_profiles: dict[str, np.ndarray] = {}
    fft_profiles: dict[str, np.ndarray] = {}

    for tech, wins in available.items():
        feats = np.array([extract_signature(w) for w in wins])
        dwt_p = np.array([extract_dwt_profile(w) for w in wins])
        fft_p = np.array([extract_fft_profile(w) for w in wins])
        signatures[tech] = feats
        dwt_profiles[tech] = dwt_p
        fft_profiles[tech] = fft_p
        print(f"  {tech}: {feats.shape}")

    # ── 5. Train / test split + KNN ───────────────────────────────────────────
    print("\n[5/6] KNN classification (k=5) …")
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
    X_test  = np.array(X_test)
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    present_labels = sorted(set(y_test))
    clf = KNeighborsClassifier(n_neighbors=min(KNN_K, len(X_train)))
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    macro_f1 = report.get('macro avg', {}).get('f1-score', 0.0)
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"  Macro-F1 = {macro_f1:.4f}")

    # ── Cosine similarity between technique centroids ─────────────────────────
    techs_with_data = list(signatures.keys())
    centroids = {tech: feats.mean(axis=0) for tech, feats in signatures.items()}
    cosine_sims = {}
    print("\n  Centroid cosine similarities:")
    for i, a in enumerate(techs_with_data):
        for b in techs_with_data[i+1:]:
            ca, cb = centroids[a], centroids[b]
            if np.any(np.isnan(ca)) or np.any(np.isnan(cb)):
                continue
            sim = float(1.0 - cosine_dist(ca, cb))
            cosine_sims[f"{a}_vs_{b}"] = sim
            print(f"    {a} vs {b}: {sim:.4f}")

    n_distinguishable = sum(1 for v in cosine_sims.values() if v < 0.8)

    # ── 6. Plots ──────────────────────────────────────────────────────────────
    print("\n[6/6] Generating plots …")
    colors = {'T1110': '#e41a1c', 'T1213': '#377eb8', 'T1190': '#4daf4a', 'Normal': '#984ea3'}
    level_labels = [f'A{DWT_LEVEL}'] + [f'D{i}' for i in range(DWT_LEVEL, 0, -1)]

    # -- 6a. DWT heatmap -------------------------------------------------------
    mean_dwt = {tech: dwt_profiles[tech].mean(axis=0) for tech in techs_with_data}
    heatmap_data = pd.DataFrame(mean_dwt, index=level_labels).T

    fig, ax = plt.subplots(figsize=(8, max(3, len(techs_with_data))))
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd',
                linewidths=0.5, ax=ax)
    ax.set_title('V5: Mean DWT Energy Profile per Technique (Normalised)')
    ax.set_xlabel('DWT Level')
    ax.set_ylabel('Technique')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'spectral_signatures_heatmap.png', dpi=120)
    plt.close()
    print("  Saved spectral_signatures_heatmap.png")

    # -- 6b. FFT profiles -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    freq_bins = np.arange(N_FFT_BINS)
    for tech in techs_with_data:
        mean_fft = fft_profiles[tech].mean(axis=0)
        std_fft  = fft_profiles[tech].std(axis=0)
        c = colors.get(tech, 'grey')
        ax.plot(freq_bins, mean_fft, label=f"{tech} (n={len(fft_profiles[tech])})",
                color=c, linewidth=2)
        ax.fill_between(freq_bins, mean_fft - std_fft, mean_fft + std_fft,
                        alpha=0.15, color=c)
    ax.set_title('V5: FFT Power Profiles by Technique (Normalised, mean ± std)')
    ax.set_xlabel('Frequency Band')
    ax.set_ylabel('Normalised Power')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fft_profiles_by_technique.png', dpi=120)
    plt.close()
    print("  Saved fft_profiles_by_technique.png")

    # -- 6c. Confusion matrix --------------------------------------------------
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=present_labels, yticklabels=present_labels, ax=ax)
    ax.set_title(f'V5: KNN Confusion Matrix (macro-F1={macro_f1:.3f})')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'signature_confusion_matrix.png', dpi=120)
    plt.close()
    print("  Saved signature_confusion_matrix.png")

    # ── Verdict ───────────────────────────────────────────────────────────────
    n_classes = len(available)
    if macro_f1 > 0.50:
        verdict = 'PASS'
    elif macro_f1 >= 0.35:
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'

    elapsed = time.time() - t0

    # ── Save report ───────────────────────────────────────────────────────────
    report_out = {
        'experiment': 'V5_attack_signatures',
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
            'accuracy': float(report.get('accuracy', 0)),
            'weighted_avg_f1': float(report.get('weighted avg', {}).get('f1-score', 0)),
            'per_technique': {
                tech: {
                    'precision': float(report.get(tech, {}).get('precision', 0)),
                    'recall':    float(report.get(tech, {}).get('recall', 0)),
                    'f1':        float(report.get(tech, {}).get('f1-score', 0)),
                    'support':   int(report.get(tech, {}).get('support', 0)),
                }
                for tech in TECHNIQUES
            },
        },
        'cosine_similarities': cosine_sims,
        'n_distinguishable_pairs': n_distinguishable,
        'verdict': verdict,
        'note': (
            'T1213 and T1190 lacked contiguous 64-bin segments; '
            'adaptive window sizes used per technique.'
            if any(window_sizes_used.get(t, 64) < 64 for t in TECHNIQUES) else ''
        ),
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report_out, OUTPUT_DIR / 'v5_report.json')

    print(f"\n{'='*50}")
    print(f"VERDICT: {verdict}")
    print(f"Macro-F1 = {macro_f1:.4f} ({n_classes} classes)")
    print(f"Distinguishable pairs (cosine<0.8): {n_distinguishable}/{len(cosine_sims)}")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"{'='*50}")


if __name__ == '__main__':
    main()
