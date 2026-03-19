"""Hyperparameter tuning for V3 (Composite PCA) and V4 (Anomaly Metrics).

V3 Track A: DWT features from normal_only + labeled/train timeseries.
  Sweeps: window_size, pca_k, wavelet, scoring method.

V3 Track B: Pre-extracted features_v3 (46-dim).
  Sweeps: pca_k, normal_sample_size, feature_subset.

V4: Anomaly metrics comparison.
  Sweeps: pca_k, cusum_drift_multiplier, fft_n_bins, covariance_regularization.

Outputs:
  results/tuning/v3_tuning.json
  results/tuning/v4_tuning.json
"""
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.linalg import inv

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

OUT_DIR = Path('/workspace/dbsignal/results/tuning')
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEAT_DIR = Path('/workspace/dbsignal/data/features_v3')

# ── Channels (same as V4) ─────────────────────────────────────────────────────
CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']


# ─── Feature building helpers ─────────────────────────────────────────────────

def build_channel_matrix(df: pd.DataFrame, channels: list, bin_size: str = '60s') -> pd.DataFrame:
    ts = common.build_channel_timeseries(df, bin_size=bin_size)
    for ch in channels:
        if ch not in ts.columns:
            ts[ch] = 0
    return ts[channels].astype(float)


def extract_dwt_features(ts_matrix: pd.DataFrame, window_size: int, step: int,
                          wavelet: str = 'db4', level: int = 4) -> tuple:
    """Extract DWT features per channel, hstack. Returns (features, centers)."""
    all_channel_feats = []
    centers = None
    for ch in ts_matrix.columns:
        ch_signal = ts_matrix[ch].values.astype(float)
        feats, ch_centers = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step,
            method='dwt', wavelet=wavelet, level=level,
        )
        all_channel_feats.append(feats)
        if centers is None:
            centers = ch_centers

    if not all_channel_feats or all_channel_feats[0].shape[0] == 0:
        n_feat = len(ts_matrix.columns) * (level + 1)
        return np.empty((0, n_feat)), np.empty(0, dtype=int)

    return np.hstack(all_channel_feats), centers


def extract_fft_features(ts_matrix: pd.DataFrame, window_size: int, step: int,
                          n_fft_bins: int = 20) -> np.ndarray:
    """Extract FFT power features per channel, hstack."""
    all_channel_feats = []
    for ch in ts_matrix.columns:
        ch_signal = ts_matrix[ch].values.astype(float)
        feats, _ = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step,
            method='fft', n_bins=n_fft_bins,
        )
        all_channel_feats.append(feats)

    if not all_channel_feats or all_channel_feats[0].shape[0] == 0:
        return np.empty((0, len(ts_matrix.columns) * n_fft_bins))

    return np.hstack(all_channel_feats)


def get_attack_labels_for_windows(df_labeled: pd.DataFrame, bin_size: str,
                                   window_size: int, step: int) -> tuple:
    """Return (attack_labels, n_bins) aligned to sliding window extraction."""
    attack_mask = common.get_attack_mask(df_labeled, bin_size)
    labels, centers = transforms.window_attack_labels(
        attack_mask.values.astype(bool), window_size, step
    )
    return labels, centers


# ─── PCA scoring ──────────────────────────────────────────────────────────────

def pca_scores(normal_scaled: np.ndarray, test_scaled: np.ndarray,
               test_labels: np.ndarray, k: int) -> dict:
    """Fit PCA(k) on normal, compute SPE/T2/combined AUC on test.
    Returns dict with auc_spe, auc_t2, auc_combined, n_components_95pct.
    """
    max_k = min(k, normal_scaled.shape[0] - 1, normal_scaled.shape[1])
    if max_k < 1:
        return {'auc_spe': float('nan'), 'auc_t2': float('nan'),
                'auc_combined': float('nan'), 'n_components_95pct': -1}

    pca = PCA(n_components=max_k).fit(normal_scaled)

    # n_components_95pct from full PCA (cached on first call, but we recompute cheaply)
    pca_full = PCA().fit(normal_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n95 = int(np.searchsorted(cumvar, 0.95) + 1)

    # SPE
    normal_recon = pca.inverse_transform(pca.transform(normal_scaled))
    test_recon = pca.inverse_transform(pca.transform(test_scaled))
    normal_spe = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
    test_spe = np.mean((test_scaled - test_recon) ** 2, axis=1)

    # T²
    eigenvalues = np.maximum(pca.explained_variance_, 1e-10)
    normal_scores = pca.transform(normal_scaled)
    test_scores = pca.transform(test_scaled)
    normal_t2 = np.sum(normal_scores ** 2 / eigenvalues, axis=1)
    test_t2 = np.sum(test_scores ** 2 / eigenvalues, axis=1)
    test_t2 = np.nan_to_num(test_t2, nan=0.0, posinf=0.0)
    normal_t2 = np.nan_to_num(normal_t2, nan=0.0, posinf=0.0)

    # Combined
    spe_thresh = np.percentile(normal_spe, 99)
    t2_mean = float(normal_t2.mean()) if normal_t2.mean() > 0 else 1.0
    combined = test_t2 / t2_mean + test_spe / (spe_thresh if spe_thresh > 0 else 1.0)
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0)

    has_both = len(np.unique(test_labels)) == 2
    if has_both:
        try:
            auc_spe = float(roc_auc_score(test_labels, np.nan_to_num(test_spe)))
            auc_t2 = float(roc_auc_score(test_labels, np.nan_to_num(test_t2)))
            auc_combined = float(roc_auc_score(test_labels, combined))
        except ValueError:
            auc_spe = auc_t2 = auc_combined = 0.5
    else:
        auc_spe = auc_t2 = auc_combined = 0.5

    return {
        'auc_spe': auc_spe,
        'auc_t2': auc_t2,
        'auc_combined': auc_combined,
        'n_components_95pct': n95,
        'k_used': max_k,
    }


def pca_scores_fast(normal_scaled: np.ndarray, test_scaled: np.ndarray,
                    test_labels: np.ndarray, k: int,
                    pca_full_cached: PCA | None = None) -> dict:
    """Like pca_scores but reuses a pre-fitted full PCA for n95 computation."""
    max_k = min(k, normal_scaled.shape[0] - 1, normal_scaled.shape[1])
    if max_k < 1:
        return {'auc_spe': float('nan'), 'auc_t2': float('nan'),
                'auc_combined': float('nan'), 'n_components_95pct': -1, 'k_used': 0}

    pca = PCA(n_components=max_k).fit(normal_scaled)

    if pca_full_cached is not None:
        cumvar = np.cumsum(pca_full_cached.explained_variance_ratio_)
        n95 = int(np.searchsorted(cumvar, 0.95) + 1)
    else:
        pca_full = PCA().fit(normal_scaled)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        n95 = int(np.searchsorted(cumvar, 0.95) + 1)

    normal_recon = pca.inverse_transform(pca.transform(normal_scaled))
    test_recon = pca.inverse_transform(pca.transform(test_scaled))
    normal_spe = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
    test_spe = np.mean((test_scaled - test_recon) ** 2, axis=1)

    eigenvalues = np.maximum(pca.explained_variance_, 1e-10)
    normal_scores_t = pca.transform(normal_scaled)
    test_scores_t = pca.transform(test_scaled)
    normal_t2 = np.sum(normal_scores_t ** 2 / eigenvalues, axis=1)
    test_t2 = np.sum(test_scores_t ** 2 / eigenvalues, axis=1)
    # Replace any remaining NaN/inf with 0 before AUC
    test_t2 = np.nan_to_num(test_t2, nan=0.0, posinf=0.0)
    normal_t2 = np.nan_to_num(normal_t2, nan=0.0, posinf=0.0)

    spe_thresh = np.percentile(normal_spe, 99)
    t2_mean = float(normal_t2.mean()) if normal_t2.mean() > 0 else 1.0
    combined = test_t2 / t2_mean + test_spe / (spe_thresh if spe_thresh > 0 else 1.0)
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0)

    has_both = len(np.unique(test_labels)) == 2
    if has_both:
        try:
            auc_spe = float(roc_auc_score(test_labels, np.nan_to_num(test_spe)))
            auc_t2 = float(roc_auc_score(test_labels, np.nan_to_num(test_t2)))
            auc_combined = float(roc_auc_score(test_labels, combined))
        except ValueError:
            auc_spe = auc_t2 = auc_combined = 0.5
    else:
        auc_spe = auc_t2 = auc_combined = 0.5

    return {
        'auc_spe': auc_spe,
        'auc_t2': auc_t2,
        'auc_combined': auc_combined,
        'n_components_95pct': n95,
        'k_used': max_k,
    }


# ─────────────────────────────────────────────────────────────────────────────
# V3 TUNING
# ─────────────────────────────────────────────────────────────────────────────

def run_v3_track_a_sweep() -> dict:
    """V3 Track A: sweep window_size, pca_k, wavelet."""
    print("\n" + "=" * 60)
    print("V3 Track A: DWT Feature Sweeps")
    print("=" * 60)

    # Load data once
    print("  Loading normal_only data...")
    df_normal = common.load_normal_only()
    print("  Loading labeled/train data...")
    df_labeled = common.load_labeled_train()

    ts_normal_base = build_channel_matrix(df_normal, CHANNELS, bin_size='60s')
    ts_labeled_base = build_channel_matrix(df_labeled, CHANNELS, bin_size='60s')
    print(f"  Normal TS shape: {ts_normal_base.shape}  Labeled TS shape: {ts_labeled_base.shape}")

    WINDOW_SIZES = [16, 24, 32, 48, 64]
    PCA_KS = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25]
    WAVELETS = ['haar', 'db2', 'db4', 'db8']

    # ── Sweep A1: window_size ─────────────────────────────────────────────────
    print("\n  [A1] Sweeping window_size (pca_k=8, wavelet=db4)...")
    window_sweep = []
    for win in WINDOW_SIZES:
        step = win // 4
        t0 = time.time()
        nf, _ = extract_dwt_features(ts_normal_base, win, step, wavelet='db4')
        lf, _ = extract_dwt_features(ts_labeled_base, win, step, wavelet='db4')
        labels, _ = get_attack_labels_for_windows(df_labeled, '60s', win, step)
        n = min(len(lf), len(labels))
        lf, labels = lf[:n], labels[:n]

        if nf.shape[0] < 10 or lf.shape[0] < 10 or labels.sum() == 0:
            print(f"    win={win:3d}: skip (nf={nf.shape[0]}, lf={lf.shape[0]}, attacks={labels.sum()})")
            continue

        scaler = StandardScaler()
        ns = scaler.fit_transform(nf)
        ls = scaler.transform(lf)

        result = pca_scores_fast(ns, ls, labels, k=8)
        elapsed = time.time() - t0
        entry = {
            'window_size': win, 'step': step, 'wavelet': 'db4', 'pca_k': 8,
            'n_normal_windows': int(nf.shape[0]), 'n_test_windows': int(lf.shape[0]),
            'n_attack_windows': int(labels.sum()), 'feature_dim': int(nf.shape[1]),
            **result, 'elapsed_sec': round(elapsed, 2),
        }
        window_sweep.append(entry)
        print(f"    win={win:3d} step={step}: AUC_SPE={result['auc_spe']:.4f}  "
              f"AUC_T2={result['auc_t2']:.4f}  AUC_comb={result['auc_combined']:.4f}  "
              f"({elapsed:.1f}s)")

    # ── Sweep A2: pca_k (window=32, db4) ─────────────────────────────────────
    print("\n  [A2] Sweeping pca_k (window=32, step=8, wavelet=db4)...")
    WIN_REF, STEP_REF = 32, 8
    nf_ref, _ = extract_dwt_features(ts_normal_base, WIN_REF, STEP_REF, wavelet='db4')
    lf_ref, _ = extract_dwt_features(ts_labeled_base, WIN_REF, STEP_REF, wavelet='db4')
    labels_ref, _ = get_attack_labels_for_windows(df_labeled, '60s', WIN_REF, STEP_REF)
    n_ref = min(len(lf_ref), len(labels_ref))
    lf_ref, labels_ref = lf_ref[:n_ref], labels_ref[:n_ref]

    scaler_ref = StandardScaler()
    ns_ref = scaler_ref.fit_transform(nf_ref)
    ls_ref = scaler_ref.transform(lf_ref)
    pca_full_ref = PCA().fit(ns_ref)

    pca_k_sweep = []
    for k in PCA_KS:
        t0 = time.time()
        result = pca_scores_fast(ns_ref, ls_ref, labels_ref, k=k, pca_full_cached=pca_full_ref)
        elapsed = time.time() - t0
        entry = {
            'window_size': WIN_REF, 'step': STEP_REF, 'wavelet': 'db4', 'pca_k': k,
            **result, 'elapsed_sec': round(elapsed, 2),
        }
        pca_k_sweep.append(entry)
        print(f"    k={k:3d}: AUC_SPE={result['auc_spe']:.4f}  "
              f"AUC_T2={result['auc_t2']:.4f}  AUC_comb={result['auc_combined']:.4f}  "
              f"n95={result['n_components_95pct']}  ({elapsed:.1f}s)")

    # ── Sweep A3: wavelet (window=32, pca_k=8) ────────────────────────────────
    print("\n  [A3] Sweeping wavelet (window=32, step=8, pca_k=8)...")
    wavelet_sweep = []
    for wav in WAVELETS:
        t0 = time.time()
        try:
            nf, _ = extract_dwt_features(ts_normal_base, WIN_REF, STEP_REF, wavelet=wav)
            lf, _ = extract_dwt_features(ts_labeled_base, WIN_REF, STEP_REF, wavelet=wav)
            n = min(len(lf), len(labels_ref))
            lf_w = lf[:n]
            labels_w = labels_ref[:n]

            if nf.shape[0] < 10 or lf_w.shape[0] < 10 or labels_w.sum() == 0:
                print(f"    {wav}: skip")
                continue

            scaler_w = StandardScaler()
            ns_w = scaler_w.fit_transform(nf)
            ls_w = scaler_w.transform(lf_w)

            result = pca_scores_fast(ns_w, ls_w, labels_w, k=8)
            elapsed = time.time() - t0
            entry = {
                'window_size': WIN_REF, 'step': STEP_REF, 'wavelet': wav, 'pca_k': 8,
                'feature_dim': int(nf.shape[1]),
                **result, 'elapsed_sec': round(elapsed, 2),
            }
            wavelet_sweep.append(entry)
            print(f"    {wav:8s}: AUC_SPE={result['auc_spe']:.4f}  "
                  f"AUC_T2={result['auc_t2']:.4f}  AUC_comb={result['auc_combined']:.4f}  "
                  f"({elapsed:.1f}s)")
        except Exception as e:
            print(f"    {wav}: ERROR — {e}")

    # ── Sweep A4: scoring comparison (best window+wavelet, vary pca_k) ────────
    print("\n  [A4] Scoring method comparison across all pca_k (window=32, db4)...")
    scoring_sweep = []
    for k in PCA_KS:
        result = pca_scores_fast(ns_ref, ls_ref, labels_ref, k=k, pca_full_cached=pca_full_ref)
        for scoring in ['spe', 't2', 'combined']:
            auc_key = f'auc_{scoring}'
            entry = {
                'window_size': WIN_REF, 'step': STEP_REF, 'wavelet': 'db4',
                'pca_k': k, 'scoring': scoring,
                'auc': result[auc_key],
                'n_components_95pct': result['n_components_95pct'],
                'k_used': result['k_used'],
            }
            scoring_sweep.append(entry)
            print(f"    scoring={scoring:8s} k={k:3d}: AUC={result[auc_key]:.4f}")

    # Determine best overall for Track A
    all_entries = pca_k_sweep + window_sweep + wavelet_sweep
    valid = [e for e in all_entries if not (
        isinstance(e.get('auc_combined'), float) and
        (e['auc_combined'] != e['auc_combined'])  # nan check
    )]
    best_a = None
    if valid:
        best_a = max(valid, key=lambda e: e.get('auc_combined', 0.0))

    return {
        'sweeps': {
            'window_size': window_sweep,
            'pca_k': pca_k_sweep,
            'wavelet': wavelet_sweep,
            'scoring': scoring_sweep,
        },
        'best': best_a,
    }


def run_v3_track_b_sweep() -> dict:
    """V3 Track B: sweep pca_k, normal_sample_size, feature_subset on features_v3."""
    print("\n" + "=" * 60)
    print("V3 Track B: features_v3 Sweeps")
    print("=" * 60)

    print("  Loading features_v3/train_features.npy (mmap)...")
    feats_all = np.load(FEAT_DIR / 'train_features.npy', mmap_mode='r')
    labels_all = np.load(FEAT_DIR / 'train_labels.npy', mmap_mode='r')
    print(f"  Shape: {feats_all.shape}, labels: {labels_all.shape}")

    normal_idx = np.where(labels_all == 0)[0]
    attack_idx = np.where(labels_all != 0)[0]
    print(f"  Normal: {len(normal_idx)}, Attack: {len(attack_idx)}")

    rng = np.random.default_rng(42)

    # continuous_only: exclude one-hot dims 0-7 and 32-42
    one_hot_dims = list(range(0, 8)) + list(range(32, 43))
    continuous_dims = [i for i in range(46) if i not in one_hot_dims]
    feature_subsets = {
        'all_46': list(range(46)),
        'continuous_only': continuous_dims,
    }
    print(f"  continuous_only dims: {len(continuous_dims)} features (excluding one-hot dims 0-7, 32-42)")

    NORMAL_SAMPLE_SIZES = [10000, 50000, 100000, 200000]
    PCA_KS_B = [2, 3, 5, 8, 10, 15, 20, 25, 30, 35]
    ATTACK_EVAL_SIZE = 50000

    # Fixed eval attack set (same across all sweeps for comparability)
    sample_attack_idx = rng.choice(attack_idx, size=min(ATTACK_EVAL_SIZE, len(attack_idx)), replace=False)
    sample_attack_idx.sort()
    attack_feats_raw = feats_all[sample_attack_idx].copy()

    sweeps = {}

    # ── Sweep B1: pca_k × normal_sample_size × feature_subset ────────────────
    print("\n  [B1] Sweeping pca_k × normal_sample_size × feature_subset...")
    all_combos = list(product(NORMAL_SAMPLE_SIZES, feature_subsets.keys()))
    combo_results = {}

    for normal_sample_size, subset_name in all_combos:
        key = f"n{normal_sample_size}_{subset_name}"
        dims = feature_subsets[subset_name]
        print(f"\n    subset={subset_name} (d={len(dims)}), n_normal={normal_sample_size}")

        # Sample normal for PCA fit
        n_fit = min(normal_sample_size, len(normal_idx))
        fit_idx = rng.choice(normal_idx, size=n_fit, replace=False)
        fit_idx.sort()
        normal_feats = feats_all[fit_idx][:, dims].copy()

        # Build eval set from remaining normal + attack
        remaining_normal = np.setdiff1d(normal_idx, fit_idx)
        eval_n_size = min(ATTACK_EVAL_SIZE, len(remaining_normal))
        eval_normal_idx = rng.choice(remaining_normal, size=eval_n_size, replace=False)
        eval_normal_idx.sort()
        eval_normal_feats = feats_all[eval_normal_idx][:, dims].copy()

        attack_feats = attack_feats_raw[:, dims]
        test_feats = np.vstack([eval_normal_feats, attack_feats])
        test_labels = np.array([0] * len(eval_normal_feats) + [1] * len(attack_feats))

        scaler = StandardScaler()
        ns = scaler.fit_transform(normal_feats)
        ts_data = scaler.transform(test_feats)

        # Fit full PCA once for n95
        max_components = min(ns.shape[0] - 1, ns.shape[1])
        pca_full = PCA(n_components=max_components).fit(ns)

        pca_k_results = []
        for k in PCA_KS_B:
            t0 = time.time()
            result = pca_scores_fast(ns, ts_data, test_labels, k=k, pca_full_cached=pca_full)
            elapsed = time.time() - t0
            entry = {
                'pca_k': k, 'normal_sample_size': normal_sample_size,
                'feature_subset': subset_name, 'n_features': len(dims),
                'n_normal_fit': n_fit, 'n_test_normal': eval_n_size,
                'n_test_attack': len(attack_feats),
                **result, 'elapsed_sec': round(elapsed, 2),
            }
            pca_k_results.append(entry)
            print(f"      k={k:3d}: AUC_SPE={result['auc_spe']:.4f}  "
                  f"AUC_T2={result['auc_t2']:.4f}  AUC_comb={result['auc_combined']:.4f}  "
                  f"n95={result['n_components_95pct']}")

        combo_results[key] = pca_k_results

    sweeps['pca_k_by_sample_subset'] = combo_results

    # Flatten for best search
    all_b_entries = []
    for entries in combo_results.values():
        all_b_entries.extend(entries)

    valid_b = [e for e in all_b_entries
               if isinstance(e.get('auc_combined'), float) and
               e['auc_combined'] == e['auc_combined']]  # not nan
    best_b = None
    if valid_b:
        best_b = max(valid_b, key=lambda e: e.get('auc_combined', 0.0))

    return {
        'sweeps': sweeps,
        'best': best_b,
    }


def run_v3_tuning() -> dict:
    """Run full V3 tuning and save v3_tuning.json."""
    print("\n" + "#" * 70)
    print("V3 HYPERPARAMETER TUNING: Composite PCA")
    print("#" * 70)

    track_a = run_v3_track_a_sweep()
    track_b = run_v3_track_b_sweep()

    # Best overall
    candidates = []
    if track_a['best']:
        candidates.append(('track_a', track_a['best']))
    if track_b['best']:
        candidates.append(('track_b', track_b['best']))

    best_overall = None
    if candidates:
        best_track, best_entry = max(candidates,
            key=lambda x: x[1].get('auc_combined', 0.0)
                          if not (x[1].get('auc_combined', 0.0) != x[1].get('auc_combined', 0.0))
                          else 0.0)
        best_overall = {'track': best_track, 'params': best_entry,
                        'auc': best_entry.get('auc_combined', float('nan'))}
        print(f"\n>>> V3 Best overall: track={best_track}  AUC_combined={best_overall['auc']:.4f}")
        print(f"    params: {best_entry}")

    report = {
        'experiment': 'v3_tuning',
        'track_a': track_a,
        'track_b': track_b,
        'best_overall': best_overall,
    }

    out_path = OUT_DIR / 'v3_tuning.json'
    common.save_report(report, out_path)
    print(f"\nSaved: {out_path}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# V4 TUNING
# ─────────────────────────────────────────────────────────────────────────────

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


def cusum_detector(scores: np.ndarray, drift: float) -> np.ndarray:
    cusum_pos = np.zeros(len(scores))
    cusum_neg = np.zeros(len(scores))
    for i in range(1, len(scores)):
        cusum_pos[i] = max(0, cusum_pos[i - 1] + scores[i] - drift)
        cusum_neg[i] = max(0, cusum_neg[i - 1] - scores[i] - drift)
    return np.maximum(cusum_pos, cusum_neg)


def tpr_at_fpr_levels(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Return TPR at 1% and 5% FPR."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return {
        'tpr_at_1pct_fpr': float(np.interp(0.01, fpr, tpr)),
        'tpr_at_5pct_fpr': float(np.interp(0.05, fpr, tpr)),
    }


def compute_v4_baseline_data(window_size: int = 32, step: int = 8,
                              wavelet: str = 'db4', n_fft_bins: int = 20) -> dict:
    """Build normal and labeled features for V4. Returns reusable data dict."""
    print(f"  Building features: window={window_size}, step={step}, wavelet={wavelet}, "
          f"n_fft_bins={n_fft_bins}")

    df_normal = common.load_normal_only()
    df_labeled = common.load_labeled_train()

    ts_normal = build_channel_matrix(df_normal, CHANNELS, '60s')
    ts_labeled = build_channel_matrix(df_labeled, CHANNELS, '60s')

    normal_dwt, _ = extract_dwt_features(ts_normal, window_size, step, wavelet=wavelet)
    labeled_dwt, _ = extract_dwt_features(ts_labeled, window_size, step, wavelet=wavelet)
    normal_fft = extract_fft_features(ts_normal, window_size, step, n_fft_bins=n_fft_bins)
    labeled_fft = extract_fft_features(ts_labeled, window_size, step, n_fft_bins=n_fft_bins)

    attack_labels, centers = get_attack_labels_for_windows(df_labeled, '60s', window_size, step)
    n = min(len(labeled_dwt), len(labeled_fft), len(attack_labels))
    labeled_dwt = labeled_dwt[:n]
    labeled_fft = labeled_fft[:n]
    attack_labels = attack_labels[:n]
    centers = centers[:n]

    print(f"  Normal DWT: {normal_dwt.shape}, Labeled DWT: {labeled_dwt.shape}")
    print(f"  Attack windows: {int(attack_labels.sum())} / {n} "
          f"({float(attack_labels.mean()):.1%})")

    return {
        'normal_dwt': normal_dwt,
        'labeled_dwt': labeled_dwt,
        'normal_fft': normal_fft,
        'labeled_fft': labeled_fft,
        'attack_labels': attack_labels,
        'centers': centers,
        'window_size': window_size,
        'step': step,
        'wavelet': wavelet,
        'n_fft_bins': n_fft_bins,
    }


def evaluate_all_metrics(data: dict, pca_k: int, cusum_drift_mult: float,
                          cov_reg: float) -> dict:
    """Evaluate all 6 V4 metrics with given hyperparameters."""
    normal_dwt = data['normal_dwt']
    labeled_dwt = data['labeled_dwt']
    normal_fft = data['normal_fft']
    labeled_fft = data['labeled_fft']
    attack_labels = data['attack_labels']

    if attack_labels.sum() == 0 or len(np.unique(attack_labels)) < 2:
        nan_result = {'auc': float('nan'), 'tpr_at_1pct_fpr': float('nan'),
                      'tpr_at_5pct_fpr': float('nan')}
        return {m: nan_result for m in
                ['zscore', 'mahalanobis', 'hotelling_t2',
                 'itakura_saito', 'log_spectral_distance', 'cusum']}

    # Scale DWT features
    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_dwt)
    labeled_scaled = scaler.transform(labeled_dwt)

    mu_dwt = normal_scaled.mean(axis=0)
    sigma_dwt = normal_scaled.std(axis=0)

    # Covariance with regularization
    cov = np.cov(normal_scaled.T)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    d = cov.shape[0]
    cov_reg_mat = cov + cov_reg * np.eye(d)
    try:
        cov_inv = inv(cov_reg_mat)
    except Exception:
        cov_inv = np.linalg.pinv(cov_reg_mat)

    mu_fft = normal_fft.mean(axis=0)
    n_test = len(labeled_scaled)

    # Z-score
    zscores = np.array([zscore_anomaly(labeled_scaled[i], mu_dwt, sigma_dwt)
                        for i in range(n_test)])

    # Mahalanobis
    mahal = np.array([mahalanobis_anomaly(labeled_scaled[i], mu_dwt, cov_inv)
                      for i in range(n_test)])

    # Hotelling T²  (PCA-reduced version when pca_k > 0)
    max_k = min(pca_k, normal_scaled.shape[0] - 1, normal_scaled.shape[1])
    if max_k >= 1:
        pca = PCA(n_components=max_k).fit(normal_scaled)
        ns_pca = pca.transform(normal_scaled)
        ls_pca = pca.transform(labeled_scaled)
        eigenvalues = pca.explained_variance_
        t2_scores = np.sum(ls_pca ** 2 / eigenvalues, axis=1)
        # SPE from PCA
        normal_recon = pca.inverse_transform(ns_pca)
        labeled_recon = pca.inverse_transform(ls_pca)
        normal_spe = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
        spe_scores = np.mean((labeled_scaled - labeled_recon) ** 2, axis=1)
    else:
        t2_scores = np.zeros(n_test)
        spe_scores = np.zeros(n_test)
        normal_spe = np.zeros(len(normal_scaled))

    # Itakura-Saito
    is_div = np.array([itakura_saito(labeled_fft[i], mu_fft) for i in range(n_test)])

    # Log Spectral Distance
    lsd = np.array([log_spectral_distance(labeled_fft[i], mu_fft) for i in range(n_test)])

    # CUSUM on Z-score
    normal_zscores = np.array([zscore_anomaly(normal_scaled[i], mu_dwt, sigma_dwt)
                                for i in range(len(normal_scaled))])
    zscore_std_normal = float(normal_zscores.std())
    drift = cusum_drift_mult * zscore_std_normal
    cusum = cusum_detector(zscores, drift=drift)

    all_scores = {
        'zscore': zscores,
        'mahalanobis': mahal,
        'hotelling_t2': t2_scores,
        'itakura_saito': is_div,
        'log_spectral_distance': lsd,
        'cusum': cusum,
    }

    results = {}
    for metric_name, scores in all_scores.items():
        try:
            auc = float(roc_auc_score(attack_labels, scores))
            tpr_vals = tpr_at_fpr_levels(attack_labels, scores)
        except Exception:
            auc = float('nan')
            tpr_vals = {'tpr_at_1pct_fpr': float('nan'), 'tpr_at_5pct_fpr': float('nan')}
        results[metric_name] = {'auc': auc, **tpr_vals}

    return results


def run_v4_tuning() -> dict:
    """Run full V4 tuning and save v4_tuning.json."""
    print("\n" + "#" * 70)
    print("V4 HYPERPARAMETER TUNING: Anomaly Metrics")
    print("#" * 70)

    # Load baseline data once (window=32, db4, n_fft_bins=20 as reference)
    print("\n[Loading baseline data with window=32, db4, n_fft_bins=20]")
    baseline_data = compute_v4_baseline_data(
        window_size=32, step=8, wavelet='db4', n_fft_bins=20
    )

    METRIC_NAMES = ['zscore', 'mahalanobis', 'hotelling_t2',
                    'itakura_saito', 'log_spectral_distance', 'cusum']

    PCA_KS = [5, 8, 10, 15, 20]
    CUSUM_DRIFT_MULTS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
    FFT_N_BINS = [10, 20, 30, 50]
    COV_REGS = [1e-8, 1e-6, 1e-4, 1e-2]

    # metric_sweeps structure: {metric: {sweep_name: [results]}}
    metric_sweeps = {m: {} for m in METRIC_NAMES}

    # ── Sweep V4-1: pca_k (affects Mahalanobis, T2, SPE; others get same data) ──
    print("\n  [V4-1] Sweeping pca_k (cusum_drift_mult=0.5, fft_n_bins=20, cov_reg=1e-6)...")
    pca_k_sweep_results = []
    for k in PCA_KS:
        t0 = time.time()
        metrics = evaluate_all_metrics(
            baseline_data, pca_k=k,
            cusum_drift_mult=0.5, cov_reg=1e-6,
        )
        elapsed = time.time() - t0
        entry = {
            'pca_k': k, 'cusum_drift_mult': 0.5, 'fft_n_bins': 20, 'cov_reg': 1e-6,
            'elapsed_sec': round(elapsed, 2),
        }
        for m_name, m_result in metrics.items():
            entry[m_name] = m_result
        pca_k_sweep_results.append(entry)
        print(f"    k={k:3d}  ({elapsed:.1f}s): " +
              "  ".join(f"{m}={metrics[m]['auc']:.4f}" for m in METRIC_NAMES))

    for m in METRIC_NAMES:
        metric_sweeps[m]['pca_k'] = [
            {'params': {'pca_k': e['pca_k']}, **e[m]}
            for e in pca_k_sweep_results
        ]

    # ── Sweep V4-2: cusum_drift_multiplier ────────────────────────────────────
    print("\n  [V4-2] Sweeping cusum_drift_multiplier (pca_k=10, fft_n_bins=20, cov_reg=1e-6)...")
    cusum_sweep_results = []
    for drift_mult in CUSUM_DRIFT_MULTS:
        t0 = time.time()
        metrics = evaluate_all_metrics(
            baseline_data, pca_k=10,
            cusum_drift_mult=drift_mult, cov_reg=1e-6,
        )
        elapsed = time.time() - t0
        entry = {
            'pca_k': 10, 'cusum_drift_mult': drift_mult, 'fft_n_bins': 20, 'cov_reg': 1e-6,
            'elapsed_sec': round(elapsed, 2),
        }
        for m_name, m_result in metrics.items():
            entry[m_name] = m_result
        cusum_sweep_results.append(entry)
        # For cusum sweep, only cusum AUC changes meaningfully
        print(f"    drift_mult={drift_mult:.2f}  ({elapsed:.1f}s): "
              f"cusum_auc={metrics['cusum']['auc']:.4f}  "
              f"zscore_auc={metrics['zscore']['auc']:.4f}")

    metric_sweeps['cusum']['cusum_drift_mult'] = [
        {'params': {'cusum_drift_mult': e['cusum_drift_mult']}, **e['cusum']}
        for e in cusum_sweep_results
    ]
    # Also record for other metrics (unaffected, but record for completeness)
    for m in METRIC_NAMES:
        if m != 'cusum':
            metric_sweeps[m]['cusum_drift_mult'] = [
                {'params': {'cusum_drift_mult': e['cusum_drift_mult']}, **e[m]}
                for e in cusum_sweep_results
            ]

    # ── Sweep V4-3: fft_n_bins (affects IS and LSD — need to rebuild FFT feats) ──
    print("\n  [V4-3] Sweeping fft_n_bins (window=32, pca_k=10, drift_mult=0.5, cov_reg=1e-6)...")
    fft_bins_sweep_results = []
    for n_bins in FFT_N_BINS:
        t0 = time.time()
        # Need to rebuild FFT features with different n_bins
        fft_data = dict(baseline_data)  # shallow copy
        fft_data['normal_fft'] = extract_fft_features(
            build_channel_matrix(common.load_normal_only(), CHANNELS, '60s'),
            window_size=32, step=8, n_fft_bins=n_bins,
        )
        df_labeled_tmp = common.load_labeled_train()
        ts_lab_tmp = build_channel_matrix(df_labeled_tmp, CHANNELS, '60s')
        labeled_fft_new = extract_fft_features(ts_lab_tmp, 32, 8, n_fft_bins=n_bins)
        n = min(len(labeled_fft_new), len(fft_data['labeled_dwt']))
        fft_data['labeled_fft'] = labeled_fft_new[:n]
        fft_data['labeled_dwt'] = fft_data['labeled_dwt'][:n]
        fft_data['attack_labels'] = fft_data['attack_labels'][:n]
        fft_data['n_fft_bins'] = n_bins

        metrics = evaluate_all_metrics(fft_data, pca_k=10,
                                       cusum_drift_mult=0.5, cov_reg=1e-6)
        elapsed = time.time() - t0
        entry = {
            'pca_k': 10, 'cusum_drift_mult': 0.5, 'fft_n_bins': n_bins, 'cov_reg': 1e-6,
            'elapsed_sec': round(elapsed, 2),
        }
        for m_name, m_result in metrics.items():
            entry[m_name] = m_result
        fft_bins_sweep_results.append(entry)
        print(f"    n_bins={n_bins:3d}  ({elapsed:.1f}s): "
              f"IS={metrics['itakura_saito']['auc']:.4f}  "
              f"LSD={metrics['log_spectral_distance']['auc']:.4f}")

    for m in METRIC_NAMES:
        metric_sweeps[m]['fft_n_bins'] = [
            {'params': {'fft_n_bins': e['fft_n_bins']}, **e[m]}
            for e in fft_bins_sweep_results
        ]

    # ── Sweep V4-4: covariance_regularization ────────────────────────────────
    print("\n  [V4-4] Sweeping cov_reg (pca_k=10, drift_mult=0.5, fft_n_bins=20)...")
    cov_reg_sweep_results = []
    for cov_reg in COV_REGS:
        t0 = time.time()
        metrics = evaluate_all_metrics(
            baseline_data, pca_k=10,
            cusum_drift_mult=0.5, cov_reg=cov_reg,
        )
        elapsed = time.time() - t0
        entry = {
            'pca_k': 10, 'cusum_drift_mult': 0.5, 'fft_n_bins': 20, 'cov_reg': cov_reg,
            'elapsed_sec': round(elapsed, 2),
        }
        for m_name, m_result in metrics.items():
            entry[m_name] = m_result
        cov_reg_sweep_results.append(entry)
        print(f"    cov_reg={cov_reg:.0e}  ({elapsed:.1f}s): "
              f"mahal={metrics['mahalanobis']['auc']:.4f}  "
              f"t2={metrics['hotelling_t2']['auc']:.4f}")

    for m in METRIC_NAMES:
        metric_sweeps[m]['cov_reg'] = [
            {'params': {'cov_reg': e['cov_reg']}, **e[m]}
            for e in cov_reg_sweep_results
        ]

    # ── Best per metric ───────────────────────────────────────────────────────
    print("\n  [V4] Finding best params per metric...")
    best_per_metric = {}
    all_sweep_entries = (
        pca_k_sweep_results + cusum_sweep_results +
        fft_bins_sweep_results + cov_reg_sweep_results
    )

    for m in METRIC_NAMES:
        valid_entries = [e for e in all_sweep_entries
                         if isinstance(e.get(m, {}).get('auc'), float)
                         and e[m]['auc'] == e[m]['auc']]  # not nan
        if valid_entries:
            best = max(valid_entries, key=lambda e: e[m]['auc'])
            best_per_metric[m] = {
                'auc': best[m]['auc'],
                'tpr_at_1pct_fpr': best[m]['tpr_at_1pct_fpr'],
                'tpr_at_5pct_fpr': best[m]['tpr_at_5pct_fpr'],
                'best_params': {
                    'pca_k': best['pca_k'],
                    'cusum_drift_mult': best['cusum_drift_mult'],
                    'fft_n_bins': best['fft_n_bins'],
                    'cov_reg': best['cov_reg'],
                },
            }
            print(f"    {m:25s}: best_AUC={best[m]['auc']:.4f}  "
                  f"TPR@1%FPR={best[m]['tpr_at_1pct_fpr']:.4f}  "
                  f"params={best_per_metric[m]['best_params']}")
        else:
            best_per_metric[m] = None

    report = {
        'experiment': 'v4_tuning',
        'metric_sweeps': metric_sweeps,
        'best_per_metric': best_per_metric,
        'sweep_configs': {
            'baseline': {'window_size': 32, 'step': 8, 'wavelet': 'db4',
                         'bin_size': '60s', 'channels': CHANNELS},
            'pca_k_values': PCA_KS,
            'cusum_drift_mult_values': CUSUM_DRIFT_MULTS,
            'fft_n_bins_values': FFT_N_BINS,
            'cov_reg_values': [str(v) for v in COV_REGS],
        },
    }

    out_path = OUT_DIR / 'v4_tuning.json'
    common.save_report(report, out_path)
    print(f"\nSaved: {out_path}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import json
    t_start = time.time()

    print("DBSignal Hyperparameter Tuning: V3 + V4")
    print("=" * 70)
    print(f"Output directory: {OUT_DIR}")

    v3_report = run_v3_tuning()
    v4_report = run_v4_tuning()

    elapsed_total = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"TUNING COMPLETE  (total time: {elapsed_total:.0f}s = {elapsed_total/60:.1f}min)")
    print(f"  v3_tuning.json -> {OUT_DIR / 'v3_tuning.json'}")
    print(f"  v4_tuning.json -> {OUT_DIR / 'v4_tuning.json'}")

    if v3_report.get('best_overall'):
        b = v3_report['best_overall']
        print(f"  V3 best: track={b['track']}  AUC_combined={b['auc']:.4f}")

    if v4_report.get('best_per_metric'):
        valid = {m: v for m, v in v4_report['best_per_metric'].items() if v}
        if valid:
            best_m = max(valid, key=lambda m: valid[m]['auc'])
            print(f"  V4 best metric: {best_m}  AUC={valid[best_m]['auc']:.4f}")


if __name__ == '__main__':
    main()
