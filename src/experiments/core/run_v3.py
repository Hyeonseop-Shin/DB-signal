"""V3: Composite Signal and PCA.

Test whether normal traffic lives in a low-dimensional PCA subspace
and whether anomalies project outside it.

Track A: Constructed 6-channel DWT time-series features (30-dim)
Track B: Pre-extracted features_v3 (46-dim, 6.3M events)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common
import transforms

OUT_DIR = Path('/workspace/dbsignal/results/V3_composite_pca')
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_COMPONENTS_TEST = [2, 3, 5, 10, 15]

CHANNELS = ['QUERY', 'CONNECT', 'CONNECT_FAILED', 'QUIT', 'SERVER_WARNING']


# ─── Track A helpers ─────────────────────────────────────────────────────────

def build_channel_matrix(df: pd.DataFrame, channels: list[str], bin_size: str = '60s') -> pd.DataFrame:
    """Build (n_bins, n_channels) time series, filling missing channels with 0."""
    ts = common.build_channel_timeseries(df, bin_size=bin_size)
    for ch in channels:
        if ch not in ts.columns:
            ts[ch] = 0
    return ts[channels].astype(float)


def extract_dwt_features(ts_matrix: pd.DataFrame, window_size: int = 32, step: int = 8) -> np.ndarray:
    """Sliding-window DWT energy per channel, concatenated.

    Returns shape (n_windows, n_channels * (dwt_level+1)).
    """
    data = ts_matrix.values  # (n_bins, n_channels)
    n_channels = data.shape[1]

    # Collect per-channel features then zip windows
    all_channel_feats = []
    n_windows = None
    for ch_idx in range(n_channels):
        ch_signal = data[:, ch_idx]
        feats, _ = transforms.sliding_window_features(
            ch_signal, window_size=window_size, step=step, method='dwt',
            wavelet='db4', level=4
        )
        # feats shape: (n_windows, 5)
        all_channel_feats.append(feats)
        if n_windows is None:
            n_windows = feats.shape[0]

    if n_windows == 0:
        return np.empty((0, n_channels * 5))

    # Stack channels -> (n_windows, n_channels * 5)
    return np.hstack(all_channel_feats)


def window_attack_labels_from_ts(attack_mask: np.ndarray, window_size: int = 32, step: int = 8) -> np.ndarray:
    """Return per-window attack labels (True if any bin in window is attack)."""
    labels, _ = transforms.window_attack_labels(attack_mask, window_size=window_size, step=step)
    return labels


# ─── PCA scoring ─────────────────────────────────────────────────────────────

def compute_pca_scores(
    normal_scaled: np.ndarray,
    test_scaled: np.ndarray,
    test_labels: np.ndarray,
    n_components_test: list[int],
    track_name: str,
) -> dict:
    """Fit full PCA on normal, then test each k. Returns result dict."""
    pca_full = PCA().fit(normal_scaled)
    evr = pca_full.explained_variance_ratio_
    cumvar = np.cumsum(evr)
    n95 = int(np.searchsorted(cumvar, 0.95) + 1)

    print(f"  [{track_name}] 95% variance in {n95} components")
    print(f"  [{track_name}] Explained variance ratio (first 10): {evr[:10].round(3)}")

    subspace_tests = {}
    for k in n_components_test:
        if k > normal_scaled.shape[1]:
            continue
        if k > normal_scaled.shape[0]:
            continue
        pca_k = PCA(n_components=k).fit(normal_scaled)

        # SPE
        normal_recon = pca_k.inverse_transform(pca_k.transform(normal_scaled))
        test_recon = pca_k.inverse_transform(pca_k.transform(test_scaled))
        normal_spe = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
        test_spe = np.mean((test_scaled - test_recon) ** 2, axis=1)

        # T²
        eigenvalues = pca_k.explained_variance_
        normal_scores = pca_k.transform(normal_scaled)
        test_scores = pca_k.transform(test_scaled)
        normal_t2 = np.sum(normal_scores ** 2 / eigenvalues, axis=1)
        test_t2 = np.sum(test_scores ** 2 / eigenvalues, axis=1)

        # Combined
        spe_thresh = np.percentile(normal_spe, 99)
        t2_mean = np.mean(normal_t2) if np.mean(normal_t2) > 0 else 1.0
        combined = test_t2 / t2_mean + test_spe / (spe_thresh if spe_thresh > 0 else 1.0)

        has_both_classes = len(np.unique(test_labels)) == 2
        if has_both_classes:
            auc_spe = roc_auc_score(test_labels, test_spe)
            auc_t2 = roc_auc_score(test_labels, test_t2)
            auc_combined = roc_auc_score(test_labels, combined)
        else:
            auc_spe = auc_t2 = auc_combined = float('nan')

        attack_mask = test_labels.astype(bool)
        attack_spe_mean = float(test_spe[attack_mask].mean()) if attack_mask.any() else float('nan')
        normal_spe_mean = float(normal_spe.mean())
        spe_ratio = attack_spe_mean / normal_spe_mean if normal_spe_mean > 0 else float('nan')

        subspace_tests[k] = {
            'auc_spe': float(auc_spe),
            'auc_t2': float(auc_t2),
            'auc_combined': float(auc_combined),
            'normal_spe_mean': normal_spe_mean,
            'attack_spe_mean': attack_spe_mean,
            'spe_ratio': float(spe_ratio),
        }
        print(f"  [{track_name}] k={k:2d}: AUC_SPE={auc_spe:.3f}  AUC_T2={auc_t2:.3f}  "
              f"AUC_combined={auc_combined:.3f}  SPE_ratio={spe_ratio:.2f}")

    best_k = max(
        (k for k in subspace_tests if not np.isnan(subspace_tests[k]['auc_combined'])),
        key=lambda k: subspace_tests[k]['auc_combined'],
        default=None,
    )

    return {
        'explained_variance_ratio': evr.tolist(),
        'cumulative_variance': cumvar.tolist(),
        'n_components_95pct': n95,
        'subspace_tests': subspace_tests,
        'best_k': best_k,
        'best_auc_combined': float(subspace_tests[best_k]['auc_combined']) if best_k is not None else float('nan'),
        # Store arrays for plotting
        '_normal_scaled': normal_scaled,
        '_test_scaled': test_scaled,
        '_test_labels': test_labels,
        '_pca_full': pca_full,
    }


# ─── Track A ─────────────────────────────────────────────────────────────────

def run_track_a() -> dict:
    print("\n=== Track A: Constructed DWT features ===")
    WINDOW_SIZE = 32
    STEP = 8

    print("  Loading normal_only data...")
    df_normal = common.load_normal_only()
    ts_normal = build_channel_matrix(df_normal, CHANNELS)
    print(f"  Normal time series shape: {ts_normal.shape}")

    normal_feats = extract_dwt_features(ts_normal, window_size=WINDOW_SIZE, step=STEP)
    print(f"  Normal DWT features shape: {normal_feats.shape}")

    print("  Loading labeled/train data...")
    df_labeled = common.load_labeled_train()
    ts_labeled = build_channel_matrix(df_labeled, CHANNELS)
    print(f"  Labeled time series shape: {ts_labeled.shape}")

    labeled_feats = extract_dwt_features(ts_labeled, window_size=WINDOW_SIZE, step=STEP)

    # Attack labels per window
    attack_mask_bins = common.get_attack_mask(df_labeled).values.astype(bool)
    attack_labels_windows = window_attack_labels_from_ts(attack_mask_bins, WINDOW_SIZE, STEP)

    # Align lengths (window_attack_labels might differ slightly from extract_dwt_features)
    n = min(len(labeled_feats), len(attack_labels_windows))
    labeled_feats = labeled_feats[:n]
    attack_labels_windows = attack_labels_windows[:n]

    print(f"  Labeled DWT features shape: {labeled_feats.shape}")
    print(f"  Attack windows: {attack_labels_windows.sum()} / {len(attack_labels_windows)}")

    if normal_feats.shape[0] < 5:
        print("  WARNING: Too few normal windows for PCA, skipping Track A")
        return {'error': 'insufficient_normal_windows', 'n_normal_windows': int(normal_feats.shape[0])}

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_feats)
    labeled_scaled = scaler.transform(labeled_feats)

    result = compute_pca_scores(
        normal_scaled, labeled_scaled, attack_labels_windows,
        N_COMPONENTS_TEST, track_name='TrackA'
    )
    result['n_normal_windows'] = int(normal_feats.shape[0])
    result['n_labeled_windows'] = int(labeled_feats.shape[0])
    result['feature_dim'] = int(normal_feats.shape[1])
    result['window_size'] = WINDOW_SIZE
    result['step'] = STEP
    return result


# ─── Track B ─────────────────────────────────────────────────────────────────

def run_track_b() -> dict:
    print("\n=== Track B: Pre-extracted features_v3 ===")
    FEAT_DIR = Path('/workspace/dbsignal/data/features_v3')
    NORMAL_SAMPLE = 100_000
    ATTACK_SAMPLE = 50_000
    rng = np.random.default_rng(42)

    print("  Loading train_features.npy (mmap)...")
    feats = np.load(FEAT_DIR / 'train_features.npy', mmap_mode='r')
    labels = np.load(FEAT_DIR / 'train_labels.npy', mmap_mode='r')
    print(f"  Features shape: {feats.shape}, Labels shape: {labels.shape}")

    normal_idx = np.where(labels == 0)[0]
    attack_idx = np.where(labels != 0)[0]
    print(f"  Normal: {len(normal_idx)}, Attack: {len(attack_idx)}")

    # Sample normal for PCA fit
    sample_normal_idx = rng.choice(normal_idx, size=min(NORMAL_SAMPLE, len(normal_idx)), replace=False)
    sample_normal_idx.sort()
    normal_feats = feats[sample_normal_idx].copy()

    # Sample attack for evaluation; build test set = sampled normal + sampled attack
    sample_attack_idx = rng.choice(attack_idx, size=min(ATTACK_SAMPLE, len(attack_idx)), replace=False)
    sample_attack_idx.sort()
    attack_feats = feats[sample_attack_idx].copy()

    # Test set: equal-ish mix of normal (from a different sample) and attack
    remaining_normal = np.setdiff1d(normal_idx, sample_normal_idx)
    eval_normal_idx = rng.choice(remaining_normal, size=min(ATTACK_SAMPLE, len(remaining_normal)), replace=False)
    eval_normal_idx.sort()
    eval_normal_feats = feats[eval_normal_idx].copy()

    test_feats = np.vstack([eval_normal_feats, attack_feats])
    test_labels = np.array([0] * len(eval_normal_feats) + [1] * len(attack_feats))

    print(f"  PCA fit on {len(normal_feats)} normal samples")
    print(f"  Test set: {len(eval_normal_feats)} normal + {len(attack_feats)} attack")

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_feats)
    test_scaled = scaler.transform(test_feats)

    result = compute_pca_scores(
        normal_scaled, test_scaled, test_labels,
        N_COMPONENTS_TEST, track_name='TrackB'
    )
    result['n_normal_fit'] = int(len(normal_feats))
    result['n_test_normal'] = int(len(eval_normal_feats))
    result['n_test_attack'] = int(len(attack_feats))
    result['feature_dim'] = int(feats.shape[1])
    return result


# ─── Plotting ─────────────────────────────────────────────────────────────────

def plot_variance_explained(result_a: dict, result_b: dict):
    fig, ax = plt.subplots(figsize=(8, 5))

    for result, label, color in [
        (result_a, 'Track A (DWT 30-dim)', 'steelblue'),
        (result_b, 'Track B (features_v3 46-dim)', 'darkorange'),
    ]:
        if 'error' in result:
            continue
        cumvar = result['cumulative_variance']
        ax.plot(range(1, len(cumvar) + 1), cumvar, marker='o', markersize=3,
                label=label, color=color)
        n95 = result['n_components_95pct']
        ax.axvline(n95, linestyle='--', color=color, alpha=0.5,
                   label=f'{label}: 95% @ k={n95}')

    ax.axhline(0.95, linestyle=':', color='gray', alpha=0.7, label='95% threshold')
    ax.set_xlabel('Number of PCA Components')
    ax.set_ylabel('Cumulative Explained Variance')
    ax.set_title('V3: PCA Scree Plot — Cumulative Explained Variance')
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUT_DIR / 'pca_variance_explained.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_2d_projection(result_a: dict, result_b: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, result, title in [
        (axes[0], result_a, 'Track A (DWT features)'),
        (axes[1], result_b, 'Track B (features_v3)'),
    ]:
        if 'error' in result:
            ax.set_title(f'{title}\n(skipped)')
            ax.axis('off')
            continue

        pca2 = PCA(n_components=2).fit(result['_normal_scaled'])
        normal_proj = pca2.transform(result['_normal_scaled'])
        test_proj = pca2.transform(result['_test_scaled'])
        test_labels = result['_test_labels'].astype(bool)

        # Subsample for readability
        max_pts = 2000
        norm_idx = np.random.default_rng(0).choice(
            len(normal_proj), size=min(max_pts, len(normal_proj)), replace=False)
        test_norm_idx = np.where(~test_labels)[0]
        test_att_idx = np.where(test_labels)[0]
        test_norm_sample = np.random.default_rng(1).choice(
            test_norm_idx, size=min(max_pts, len(test_norm_idx)), replace=False)
        test_att_sample = np.random.default_rng(2).choice(
            test_att_idx, size=min(max_pts, len(test_att_idx)), replace=False)

        ax.scatter(normal_proj[norm_idx, 0], normal_proj[norm_idx, 1],
                   alpha=0.3, s=5, color='steelblue', label='Normal (fit)', zorder=1)
        ax.scatter(test_proj[test_norm_sample, 0], test_proj[test_norm_sample, 1],
                   alpha=0.4, s=5, color='green', label='Normal (test)', zorder=2)
        ax.scatter(test_proj[test_att_sample, 0], test_proj[test_att_sample, 1],
                   alpha=0.6, s=8, color='red', label='Attack', zorder=3)

        var2 = pca2.explained_variance_ratio_
        ax.set_xlabel(f'PC1 ({var2[0]:.1%} var)')
        ax.set_ylabel(f'PC2 ({var2[1]:.1%} var)')
        ax.set_title(title)
        ax.legend(fontsize=7, markerscale=2)
        ax.grid(True, alpha=0.2)

    fig.suptitle('V3: Normal vs Attack — PCA 2D Projection', fontsize=12)
    plt.tight_layout()
    out = OUT_DIR / 'normal_vs_anomaly_projection.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_reconstruction_error(result_a: dict, result_b: dict):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, result, title in [
        (axes[0], result_a, 'Track A (DWT features)'),
        (axes[1], result_b, 'Track B (features_v3)'),
    ]:
        if 'error' in result:
            ax.set_title(f'{title}\n(skipped)')
            ax.axis('off')
            continue

        # Use best_k for SPE computation
        best_k = result['best_k']
        if best_k is None:
            ax.set_title(f'{title}\n(no best_k)')
            ax.axis('off')
            continue

        pca_k = PCA(n_components=best_k).fit(result['_normal_scaled'])
        normal_recon = pca_k.inverse_transform(pca_k.transform(result['_normal_scaled']))
        test_recon = pca_k.inverse_transform(pca_k.transform(result['_test_scaled']))
        normal_spe = np.mean((result['_normal_scaled'] - normal_recon) ** 2, axis=1)
        test_spe = np.mean((result['_test_scaled'] - test_recon) ** 2, axis=1)

        test_labels = result['_test_labels'].astype(bool)
        attack_spe = test_spe[test_labels]
        normal_test_spe = test_spe[~test_labels]

        # Log-scale histogram
        all_vals = np.concatenate([normal_spe, test_spe])
        lo = np.percentile(all_vals[all_vals > 0], 1) if (all_vals > 0).any() else 1e-6
        hi = np.percentile(all_vals, 99.5)
        bins = np.logspace(np.log10(max(lo, 1e-10)), np.log10(max(hi, lo * 10)), 60)

        ax.hist(normal_spe, bins=bins, alpha=0.5, color='steelblue',
                label=f'Normal (fit, n={len(normal_spe)})', density=True)
        ax.hist(normal_test_spe, bins=bins, alpha=0.4, color='green',
                label=f'Normal (test, n={len(normal_test_spe)})', density=True)
        ax.hist(attack_spe, bins=bins, alpha=0.5, color='red',
                label=f'Attack (n={len(attack_spe)})', density=True)

        ax.set_xscale('log')
        ax.set_xlabel('SPE (log scale)')
        ax.set_ylabel('Density')
        ax.set_title(f'{title}\n(k={best_k}, AUC_SPE={result["subspace_tests"][best_k]["auc_spe"]:.3f})')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.2)

    fig.suptitle('V3: Reconstruction Error (SPE) Distribution — Normal vs Attack', fontsize=12)
    plt.tight_layout()
    out = OUT_DIR / 'reconstruction_error_dist.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─── Verdict ──────────────────────────────────────────────────────────────────

def determine_verdict(result_a: dict, result_b: dict) -> str:
    a_ok = 'error' not in result_a
    b_ok = 'error' not in result_b

    a_n95 = result_a.get('n_components_95pct', 999) if a_ok else 999
    b_n95 = result_b.get('n_components_95pct', 999) if b_ok else 999

    best_auc_a = result_a.get('best_auc_combined', 0.0) if a_ok else 0.0
    best_auc_b = result_b.get('best_auc_combined', 0.0) if b_ok else 0.0
    best_auc = max(best_auc_a, best_auc_b)

    lowdim_a = a_n95 <= 10
    lowdim_b = b_n95 <= 20

    print(f"\n--- Verdict ---")
    print(f"  Track A: n95={a_n95} (<=10? {lowdim_a}), best_AUC={best_auc_a:.3f}")
    print(f"  Track B: n95={b_n95} (<=20? {lowdim_b}), best_AUC={best_auc_b:.3f}")
    print(f"  Best AUC overall: {best_auc:.3f}")

    if a_ok and lowdim_a and best_auc > 0.65:
        return 'PASS'
    elif (lowdim_a or lowdim_b) and 0.55 <= best_auc <= 0.65:
        return 'PARTIAL_PASS'
    elif best_auc > 0.65:
        return 'PARTIAL_PASS'  # good AUC but maybe not strict low-dim
    else:
        return 'FAIL'


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("V3: Composite Signal and PCA")
    print("=" * 50)

    result_a = run_track_a()
    result_b = run_track_b()

    print("\n=== Generating plots ===")
    plot_variance_explained(result_a, result_b)
    plot_2d_projection(result_a, result_b)
    plot_reconstruction_error(result_a, result_b)

    verdict = determine_verdict(result_a, result_b)
    print(f"\nVerdict: {verdict}")

    # Strip private plotting arrays before saving
    def clean_result(r: dict) -> dict:
        return {k: v for k, v in r.items() if not k.startswith('_')}

    report = {
        'experiment': 'V3_composite_pca',
        'verdict': verdict,
        'track_a': clean_result(result_a),
        'track_b': clean_result(result_b),
        'n_components_test': N_COMPONENTS_TEST,
        'channels': CHANNELS,
    }

    common.save_report(report, OUT_DIR / 'v3_report.json')
    print(f"\nDone. Verdict: {verdict}")


if __name__ == '__main__':
    main()
