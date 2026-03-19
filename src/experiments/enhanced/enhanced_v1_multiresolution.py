"""Enhanced Pipeline: Multi-Resolution + Transfer Entropy Fusion.

Core idea: Learn normal signal thoroughly across multiple time scales,
transform to multiple domains, then detect anomalies via reconstruction error.

Approach:
1. Multi-resolution: 10s (fast bursts) + 60s (standard) + 300s (slow trends)
2. Multi-domain: DWT energy + SampEn + TE causal features per resolution
3. Fusion: Concatenate all → PCA → SPE scoring
4. Also try: Ensemble of per-resolution scores
"""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import pywt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

import common
import transforms

OUT_DIR = common.RESULTS_DIR / 'enhanced_pipeline'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
RESOLUTIONS = [
    {'bin': '10s', 'window': 64, 'step': 16, 'label': '10s (fast)'},
    {'bin': '60s', 'window': 32, 'step': 8,  'label': '60s (standard)'},
    {'bin': '300s', 'window': 16, 'step': 4, 'label': '300s (slow)'},
]


# === Transfer Entropy as Features ===

def transfer_entropy(source, target, k=1, l=1, n_bins=8):
    """TE(source -> target) using histogram estimation."""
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

    h_ft = entropy_from_counts(np.array(list(Counter(zip(tgt_future, tgt_past)).values())))
    h_t = entropy_from_counts(np.array(list(Counter(tgt_past).values())))
    h_fts = entropy_from_counts(np.array(list(Counter(zip(tgt_future, tgt_past, src_past)).values())))
    h_ts = entropy_from_counts(np.array(list(Counter(zip(tgt_past, src_past)).values())))

    return max(0.0, h_ft - h_t - h_fts + h_ts)


def compute_te_features(ts_df, n_bins=8):
    """Compute pairwise TE matrix as a flat feature vector.
    For N channels, returns N*(N-1) features (off-diagonal TE values).
    """
    channels = ts_df.columns.tolist()
    n = len(channels)
    te_vec = []
    for i in range(n):
        for j in range(n):
            if i != j:
                te = transfer_entropy(
                    ts_df[channels[j]].values.astype(float),
                    ts_df[channels[i]].values.astype(float),
                    k=1, l=1, n_bins=n_bins,
                )
                te_vec.append(te)
    return np.array(te_vec)


def sliding_te_features(ts_df, window_size, step, n_bins=4):
    """Extract TE features from sliding windows."""
    N = len(ts_df)
    features, centers = [], []
    for start in range(0, N - window_size + 1, step):
        window = ts_df.iloc[start:start + window_size]
        te_feat = compute_te_features(window, n_bins=n_bins)
        features.append(te_feat)
        centers.append(start + window_size // 2)
    if not features:
        return np.empty((0, 0)), np.empty(0, dtype=int)
    return np.array(features), np.array(centers)


# === Multi-Resolution Feature Extraction ===

def extract_features_at_resolution(normal_ts, labeled_ts, attack_mask,
                                   window_size, step, include_te=False):
    """Extract DWT + SampEn (+ optional TE) features at one resolution."""
    n_channels = len(CHANNELS)

    # DWT features per channel
    dwt_normal_all, dwt_labeled_all = [], []
    for ch in CHANNELS:
        x_n = normal_ts[ch].values.astype(float) if ch in normal_ts.columns else np.zeros(len(normal_ts))
        x_l = labeled_ts[ch].values.astype(float) if ch in labeled_ts.columns else np.zeros(len(labeled_ts))

        fn, _ = transforms.sliding_window_features(x_n, window_size, step, 'dwt', wavelet='db4', level=4)
        fl, _ = transforms.sliding_window_features(x_l, window_size, step, 'dwt', wavelet='db4', level=4)
        dwt_normal_all.append(fn)
        dwt_labeled_all.append(fl)

    # SampEn features per channel
    se_normal_all, se_labeled_all = [], []
    for ch in CHANNELS:
        x_n = normal_ts[ch].values.astype(float) if ch in normal_ts.columns else np.zeros(len(normal_ts))
        x_l = labeled_ts[ch].values.astype(float) if ch in labeled_ts.columns else np.zeros(len(labeled_ts))

        fn, _ = transforms.sliding_window_features(x_n, window_size, step, 'sampen', r_factor=0.5)
        fl, centers = transforms.sliding_window_features(x_l, window_size, step, 'sampen', r_factor=0.5)
        se_normal_all.append(fn)
        se_labeled_all.append(fl)

    # Combine DWT + SampEn
    if dwt_normal_all[0].shape[0] == 0:
        return None, None, None, None

    normal_feats = np.hstack(dwt_normal_all + se_normal_all)
    labeled_feats = np.hstack(dwt_labeled_all + se_labeled_all)

    # TE features (optional, slower)
    if include_te:
        print(f"    Computing TE features (normal)...", end='', flush=True)
        te_normal, _ = sliding_te_features(normal_ts[CHANNELS], window_size, step, n_bins=4)
        print(f" labeled...", end='', flush=True)
        te_labeled, _ = sliding_te_features(labeled_ts[CHANNELS], window_size, step, n_bins=4)
        print(f" done ({te_normal.shape[1]}d)")

        # Align sizes
        min_n = min(normal_feats.shape[0], te_normal.shape[0])
        min_l = min(labeled_feats.shape[0], te_labeled.shape[0])
        normal_feats = np.hstack([normal_feats[:min_n], te_normal[:min_n]])
        labeled_feats = np.hstack([labeled_feats[:min_l], te_labeled[:min_l]])
        centers = centers[:min_l]

    # Window labels
    labels, _ = transforms.window_attack_labels(attack_mask.values, window_size, step)
    min_len = min(len(labels), labeled_feats.shape[0])
    labels = labels[:min_len]
    labeled_feats = labeled_feats[:min_len]

    return normal_feats, labeled_feats, labels, centers


def pca_spe_score(normal_feats, labeled_feats, k):
    """PCA + SPE anomaly scoring."""
    scaler = StandardScaler()
    n_scaled = scaler.fit_transform(normal_feats)
    l_scaled = scaler.transform(labeled_feats)

    k_actual = min(k, n_scaled.shape[1], n_scaled.shape[0] - 1)
    if k_actual < 1:
        return np.zeros(l_scaled.shape[0]), np.zeros(n_scaled.shape[0])

    pca = PCA(n_components=k_actual).fit(n_scaled)

    n_recon = pca.inverse_transform(pca.transform(n_scaled))
    l_recon = pca.inverse_transform(pca.transform(l_scaled))

    normal_spe = np.mean((n_scaled - n_recon) ** 2, axis=1)
    labeled_spe = np.mean((l_scaled - l_recon) ** 2, axis=1)

    return labeled_spe, normal_spe


def cusum(scores, drift):
    """CUSUM on anomaly scores."""
    pos = np.zeros(len(scores))
    for i in range(1, len(scores)):
        pos[i] = max(0, pos[i - 1] + scores[i] - drift)
    return pos


# === Main Pipeline ===

def run_enhanced():
    t_start = time.time()
    print("=" * 70)
    print("Enhanced Pipeline: Multi-Resolution + Transfer Entropy")
    print("=" * 70)

    print("\nLoading data...")
    normal_df = common.load_normal_only()
    labeled_df = common.load_labeled_train()

    results = {}

    # =====================================================
    # Step 1: Per-resolution features (without TE)
    # =====================================================
    print("\n--- Step 1: Per-resolution DWT+SampEn features ---")
    per_res_features = {}
    per_res_labels = {}

    for res in RESOLUTIONS:
        print(f"\n  Resolution: {res['label']}")
        normal_ts = common.build_channel_timeseries(normal_df, res['bin'], channels=CHANNELS)
        labeled_ts = common.build_channel_timeseries(labeled_df, res['bin'], channels=CHANNELS)
        attack_mask = common.get_attack_mask(labeled_df, res['bin'])

        for ch in CHANNELS:
            if ch not in normal_ts.columns:
                normal_ts[ch] = 0
            if ch not in labeled_ts.columns:
                labeled_ts[ch] = 0
        normal_ts = normal_ts[CHANNELS]
        labeled_ts = labeled_ts[CHANNELS]
        attack_mask = attack_mask.reindex(labeled_ts.index, fill_value=False)

        nf, lf, labels, centers = extract_features_at_resolution(
            normal_ts, labeled_ts, attack_mask,
            res['window'], res['step'], include_te=False,
        )

        if nf is None:
            print(f"    Skipped (insufficient data)")
            continue

        print(f"    Features: normal={nf.shape}, labeled={lf.shape}, attack_frac={labels.mean():.2%}")

        per_res_features[res['bin']] = {'normal': nf, 'labeled': lf}
        per_res_labels[res['bin']] = labels

        # Per-resolution AUC
        if labels.sum() > 0 and labels.sum() < len(labels):
            for k in [5, 8, 10, 15]:
                l_spe, n_spe = pca_spe_score(nf, lf, k)
                auc = roc_auc_score(labels, l_spe)
                key = f"{res['bin']}_k{k}"
                results[key] = {'resolution': res['bin'], 'pca_k': k, 'method': 'DWT+SampEn',
                                'auc_spe': float(auc), 'feature_dim': nf.shape[1]}
                print(f"    k={k}: SPE AUC={auc:.4f} (dim={nf.shape[1]})")

    # =====================================================
    # Step 2: Multi-resolution fusion (concatenate)
    # =====================================================
    print("\n--- Step 2: Multi-resolution fusion ---")

    # Find common window count (use the smallest)
    common_bins = sorted(per_res_features.keys())
    if len(common_bins) >= 2:
        min_normal = min(per_res_features[b]['normal'].shape[0] for b in common_bins)
        min_labeled = min(per_res_features[b]['labeled'].shape[0] for b in common_bins)
        min_labels = min(len(per_res_labels[b]) for b in common_bins)
        min_len = min(min_labeled, min_labels)

        fused_normal = np.hstack([per_res_features[b]['normal'][:min_normal] for b in common_bins])
        fused_labeled = np.hstack([per_res_features[b]['labeled'][:min_len] for b in common_bins])
        fused_labels = per_res_labels[common_bins[0]][:min_len]  # use first resolution's labels

        print(f"  Fused features: normal={fused_normal.shape}, labeled={fused_labeled.shape}")

        for k in [5, 8, 10, 15, 20, 30]:
            l_spe, n_spe = pca_spe_score(fused_normal, fused_labeled, k)
            auc = roc_auc_score(fused_labels, l_spe)
            results[f"fused_k{k}"] = {'method': 'multi-res fusion', 'pca_k': k,
                                       'auc_spe': float(auc), 'feature_dim': fused_normal.shape[1]}
            print(f"  Fused k={k}: SPE AUC={auc:.4f} (dim={fused_normal.shape[1]})")

        # CUSUM on best fused SPE
        best_k = max([5, 8, 10, 15, 20, 30],
                     key=lambda k: results.get(f"fused_k{k}", {}).get('auc_spe', 0))
        l_spe, n_spe = pca_spe_score(fused_normal, fused_labeled, best_k)
        drift = 0.5 * np.std(n_spe)
        cusum_scores = cusum(l_spe, drift)
        auc_cusum = roc_auc_score(fused_labels, cusum_scores)
        results['fused_cusum'] = {'method': 'multi-res fusion + CUSUM', 'pca_k': best_k,
                                   'auc_cusum': float(auc_cusum)}
        print(f"  Fused + CUSUM: AUC={auc_cusum:.4f}")

    # =====================================================
    # Step 3: Ensemble scoring (average per-resolution scores)
    # =====================================================
    print("\n--- Step 3: Ensemble scoring ---")
    if len(common_bins) >= 2:
        min_len_ens = min(len(per_res_labels[b]) for b in common_bins)
        ensemble_labels = per_res_labels[common_bins[0]][:min_len_ens]

        per_res_scores = {}
        for b in common_bins:
            nf = per_res_features[b]['normal']
            lf = per_res_features[b]['labeled'][:min_len_ens]
            l_spe, _ = pca_spe_score(nf, lf, k=10)
            # Z-normalize
            mu, std = l_spe.mean(), l_spe.std() + 1e-10
            per_res_scores[b] = (l_spe - mu) / std

        ensemble = np.mean([per_res_scores[b] for b in common_bins], axis=0)
        auc_ens = roc_auc_score(ensemble_labels, ensemble)
        results['ensemble_avg'] = {'method': 'ensemble (avg Z-scores)', 'auc': float(auc_ens)}
        print(f"  Ensemble average: AUC={auc_ens:.4f}")

        # Weighted ensemble (weight by per-resolution AUC)
        weights = []
        for b in common_bins:
            w = results.get(f"{b}_k10", {}).get('auc_spe', 0.5)
            weights.append(w)
        weights = np.array(weights) / sum(weights)
        ensemble_w = sum(w * per_res_scores[b] for w, b in zip(weights, common_bins))
        auc_ens_w = roc_auc_score(ensemble_labels, ensemble_w)
        results['ensemble_weighted'] = {'method': 'ensemble (AUC-weighted)', 'auc': float(auc_ens_w),
                                         'weights': {b: float(w) for b, w in zip(common_bins, weights)}}
        print(f"  Ensemble weighted: AUC={auc_ens_w:.4f} (weights={dict(zip(common_bins, [f'{w:.2f}' for w in weights]))})")

        # CUSUM on ensemble
        drift_ens = 0.5 * ensemble[:min(100, len(ensemble))].std()
        cusum_ens = cusum(ensemble_w, drift_ens)
        auc_ens_cusum = roc_auc_score(ensemble_labels, cusum_ens)
        results['ensemble_cusum'] = {'method': 'ensemble + CUSUM', 'auc': float(auc_ens_cusum)}
        print(f"  Ensemble + CUSUM: AUC={auc_ens_cusum:.4f}")

    # =====================================================
    # Step 4: Add TE features at 60s resolution
    # =====================================================
    print("\n--- Step 4: DWT+SampEn+TE fusion (60s) ---")
    normal_ts_60 = common.build_channel_timeseries(normal_df, '60s', channels=CHANNELS)
    labeled_ts_60 = common.build_channel_timeseries(labeled_df, '60s', channels=CHANNELS)
    mask_60 = common.get_attack_mask(labeled_df, '60s')
    for ch in CHANNELS:
        if ch not in normal_ts_60.columns:
            normal_ts_60[ch] = 0
        if ch not in labeled_ts_60.columns:
            labeled_ts_60[ch] = 0
    normal_ts_60 = normal_ts_60[CHANNELS]
    labeled_ts_60 = labeled_ts_60[CHANNELS]
    mask_60 = mask_60.reindex(labeled_ts_60.index, fill_value=False)

    nf_te, lf_te, labels_te, _ = extract_features_at_resolution(
        normal_ts_60, labeled_ts_60, mask_60, 32, 8, include_te=True,
    )

    if nf_te is not None and labels_te.sum() > 0:
        for k in [5, 8, 10, 15, 20]:
            l_spe, n_spe = pca_spe_score(nf_te, lf_te, k)
            auc = roc_auc_score(labels_te, l_spe)
            results[f"te_60s_k{k}"] = {'method': 'DWT+SampEn+TE (60s)', 'pca_k': k,
                                        'auc_spe': float(auc), 'feature_dim': nf_te.shape[1]}
            print(f"  DWT+SampEn+TE k={k}: SPE AUC={auc:.4f} (dim={nf_te.shape[1]})")

        # CUSUM on best
        best_k_te = max([5, 8, 10, 15, 20],
                        key=lambda k: results.get(f"te_60s_k{k}", {}).get('auc_spe', 0))
        l_spe_te, n_spe_te = pca_spe_score(nf_te, lf_te, best_k_te)
        drift_te = 0.5 * np.std(n_spe_te)
        cusum_te = cusum(l_spe_te, drift_te)
        auc_cusum_te = roc_auc_score(labels_te, cusum_te)
        results['te_60s_cusum'] = {'method': 'DWT+SampEn+TE + CUSUM', 'pca_k': best_k_te,
                                    'auc': float(auc_cusum_te)}
        print(f"  DWT+SampEn+TE + CUSUM: AUC={auc_cusum_te:.4f}")

    # =====================================================
    # Step 5: Full fusion (multi-res + TE)
    # =====================================================
    print("\n--- Step 5: Full fusion (multi-res DWT+SampEn + TE) ---")
    if nf_te is not None and len(common_bins) >= 2:
        # Merge: multi-res features + TE features at 60s
        min_n_full = min(fused_normal.shape[0], nf_te.shape[0])
        min_l_full = min(fused_labeled.shape[0], lf_te.shape[0])
        min_labels_full = min(len(fused_labels), len(labels_te))
        min_full = min(min_l_full, min_labels_full)

        full_normal = np.hstack([fused_normal[:min_n_full], nf_te[:min_n_full]])
        full_labeled = np.hstack([fused_labeled[:min_full], lf_te[:min_full]])
        full_labels = fused_labels[:min_full]

        print(f"  Full features: normal={full_normal.shape}, labeled={full_labeled.shape}")

        for k in [5, 10, 15, 20, 30]:
            l_spe, n_spe = pca_spe_score(full_normal, full_labeled, k)
            auc = roc_auc_score(full_labels, l_spe)
            results[f"full_k{k}"] = {'method': 'full fusion (multi-res+TE)', 'pca_k': k,
                                      'auc_spe': float(auc), 'feature_dim': full_normal.shape[1]}
            print(f"  Full fusion k={k}: SPE AUC={auc:.4f} (dim={full_normal.shape[1]})")

        # CUSUM on best full
        best_k_full = max([5, 10, 15, 20, 30],
                          key=lambda k: results.get(f"full_k{k}", {}).get('auc_spe', 0))
        l_spe_full, n_spe_full = pca_spe_score(full_normal, full_labeled, best_k_full)
        drift_full = 0.5 * np.std(n_spe_full)
        cusum_full = cusum(l_spe_full, drift_full)
        auc_cusum_full = roc_auc_score(full_labels, cusum_full)
        results['full_cusum'] = {'method': 'full fusion + CUSUM', 'pca_k': best_k_full,
                                  'auc': float(auc_cusum_full)}
        print(f"  Full fusion + CUSUM: AUC={auc_cusum_full:.4f}")

    # =====================================================
    # Summary
    # =====================================================
    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"RESULTS SUMMARY (elapsed: {elapsed:.0f}s)")
    print(f"{'=' * 70}")

    # Baseline comparisons
    baselines = {
        'V2 SampEn (default)': 0.814,
        'V2 SampEn (tuned)': 0.846,
        'V3 PCA+SPE Track A': 0.769,
        'V3 PCA+SPE Track B': 0.937,
        'V4 CUSUM': 0.847,
    }

    print(f"\n{'Method':<45} {'AUC':>8}")
    print("-" * 55)
    for name, auc in baselines.items():
        print(f"  [baseline] {name:<40} {auc:.4f}")
    print()

    sorted_results = sorted(results.items(),
                            key=lambda x: max(x[1].get('auc_spe', 0), x[1].get('auc_cusum', 0), x[1].get('auc', 0)),
                            reverse=True)
    for key, r in sorted_results[:15]:
        auc = max(r.get('auc_spe', 0), r.get('auc_cusum', 0), r.get('auc', 0))
        print(f"  {r['method']:<40} {auc:.4f}  ({key})")

    best_key, best_r = sorted_results[0]
    best_auc = max(best_r.get('auc_spe', 0), best_r.get('auc_cusum', 0), best_r.get('auc', 0))
    print(f"\n  BEST: {best_r['method']} → AUC={best_auc:.4f}")
    print(f"  vs Track B baseline (0.937): {'+' if best_auc > 0.937 else ''}{(best_auc - 0.937)*100:.2f}%")

    # Save report
    report = {
        'experiment': 'enhanced_pipeline',
        'description': 'Multi-resolution + Transfer Entropy fusion',
        'elapsed_seconds': elapsed,
        'baselines': baselines,
        'results': results,
        'best': {'key': best_key, 'method': best_r['method'], 'auc': best_auc},
    }
    common.save_report(report, OUT_DIR / 'enhanced_report.json')

    # === Plot: ROC comparison ===
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot top methods
    plot_methods = {}
    for key, r in sorted_results[:6]:
        auc = max(r.get('auc_spe', 0), r.get('auc_cusum', 0), r.get('auc', 0))
        plot_methods[r['method']] = auc

    # We need to recompute ROC curves for the top methods
    # Just plot the AUC comparison as a bar chart instead
    fig, ax = plt.subplots(figsize=(12, 6))
    methods = list(baselines.keys()) + [r['method'] for _, r in sorted_results[:6]]
    aucs = list(baselines.values()) + [max(r.get('auc_spe', 0), r.get('auc_cusum', 0), r.get('auc', 0)) for _, r in sorted_results[:6]]
    colors = ['#cccccc'] * len(baselines) + ['#4CAF50'] * 6

    bars = ax.barh(range(len(methods)), aucs, color=colors)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=9)
    ax.set_xlabel('AUC')
    ax.set_title('Enhanced Pipeline vs Baselines')
    ax.axvline(x=0.937, color='red', linestyle='--', alpha=0.7, label='V3 Track B (0.937)')
    ax.legend()
    for i, v in enumerate(aucs):
        ax.text(v + 0.005, i, f'{v:.4f}', va='center', fontsize=8)
    ax.set_xlim(0.5, 1.05)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'enhanced_vs_baselines.png', dpi=150)
    plt.close()
    print(f"\nSaved: {OUT_DIR / 'enhanced_vs_baselines.png'}")

    return report


if __name__ == '__main__':
    run_enhanced()
