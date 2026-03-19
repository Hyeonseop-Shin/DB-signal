"""Enhanced Pipeline v2: Time-aligned Multi-Resolution + TE Fusion.

Fix: Align scores by timestamp, not by array index.
Each resolution produces scores on its own time grid.
Resample all to 60s grid, then combine.
"""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
import json, time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

import common
import transforms

OUT_DIR = common.RESULTS_DIR / 'enhanced_pipeline'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']


def transfer_entropy(source, target, k=1, l=1, n_bins=8):
    N = len(source)
    if N < k + l + 1:
        return 0.0
    def discretize(x, nb):
        if x.std() == 0: return np.zeros_like(x, dtype=int)
        edges = np.linspace(x.min()-1e-10, x.max()+1e-10, nb+1)
        return np.digitize(x, edges) - 1
    src_d, tgt_d = discretize(source, n_bins), discretize(target, n_bins)
    ml = max(k, l)
    tf, tp, sp = tgt_d[ml:], tgt_d[ml-1:N-1], src_d[ml-1:N-1]
    def H(counts):
        p = counts/counts.sum(); p = p[p>0]; return -np.sum(p*np.log2(p))
    h_ft = H(np.array(list(Counter(zip(tf, tp)).values())))
    h_t = H(np.array(list(Counter(tp).values())))
    h_fts = H(np.array(list(Counter(zip(tf, tp, sp)).values())))
    h_ts = H(np.array(list(Counter(zip(tp, sp)).values())))
    return max(0.0, h_ft - h_t - h_fts + h_ts)


def te_features_for_window(ts_df, n_bins=4):
    """TE matrix as flat vector for one window."""
    chs = ts_df.columns.tolist()
    n = len(chs)
    vec = []
    for i in range(n):
        for j in range(n):
            if i != j:
                vec.append(transfer_entropy(ts_df[chs[j]].values, ts_df[chs[i]].values, n_bins=n_bins))
    return np.array(vec)


def pca_spe_pipeline(normal_feats, labeled_feats, k):
    """Returns (labeled_spe, normal_spe)."""
    scaler = StandardScaler()
    ns = scaler.fit_transform(normal_feats)
    ls = scaler.transform(labeled_feats)
    k_actual = min(k, ns.shape[1], ns.shape[0]-1)
    if k_actual < 1:
        return np.zeros(ls.shape[0]), np.zeros(ns.shape[0])
    pca = PCA(n_components=k_actual).fit(ns)
    nr = pca.inverse_transform(pca.transform(ns))
    lr = pca.inverse_transform(pca.transform(ls))
    return np.mean((ls-lr)**2, axis=1), np.mean((ns-nr)**2, axis=1)


def cusum(scores, drift):
    pos = np.zeros(len(scores))
    for i in range(1, len(scores)):
        pos[i] = max(0, pos[i-1] + scores[i] - drift)
    return pos


def build_ts_and_mask(normal_df, labeled_df, bin_size):
    nts = common.build_channel_timeseries(normal_df, bin_size, channels=CHANNELS)
    lts = common.build_channel_timeseries(labeled_df, bin_size, channels=CHANNELS)
    mask = common.get_attack_mask(labeled_df, bin_size)
    for ch in CHANNELS:
        if ch not in nts.columns: nts[ch] = 0
        if ch not in lts.columns: lts[ch] = 0
    nts, lts = nts[CHANNELS], lts[CHANNELS]
    mask = mask.reindex(lts.index, fill_value=False)
    return nts, lts, mask


def extract_and_score(nts, lts, mask, window, step, k=10, include_te=False):
    """Extract features, score, return (timestamps, scores, labels)."""
    # DWT + SampEn features
    dwt_n, dwt_l, se_n, se_l = [], [], [], []
    for ch in CHANNELS:
        xn = nts[ch].values.astype(float)
        xl = lts[ch].values.astype(float)
        fn, _ = transforms.sliding_window_features(xn, window, step, 'dwt', wavelet='db4', level=4)
        fl, _ = transforms.sliding_window_features(xl, window, step, 'dwt', wavelet='db4', level=4)
        dwt_n.append(fn); dwt_l.append(fl)
        sn, _ = transforms.sliding_window_features(xn, window, step, 'sampen', r_factor=0.5)
        sl, cl = transforms.sliding_window_features(xl, window, step, 'sampen', r_factor=0.5)
        se_n.append(sn); se_l.append(sl)

    if dwt_n[0].shape[0] == 0:
        return None, None, None, None

    nf = np.hstack(dwt_n + se_n)
    lf = np.hstack(dwt_l + se_l)

    # TE features
    if include_te:
        te_n_list, te_l_list = [], []
        N_n, N_l = len(nts), len(lts)
        for start in range(0, N_n - window + 1, step):
            te_n_list.append(te_features_for_window(nts.iloc[start:start+window], n_bins=4))
        for start in range(0, N_l - window + 1, step):
            te_l_list.append(te_features_for_window(lts.iloc[start:start+window], n_bins=4))
        if te_n_list and te_l_list:
            te_n = np.array(te_n_list)
            te_l = np.array(te_l_list)
            min_n = min(nf.shape[0], te_n.shape[0])
            min_l = min(lf.shape[0], te_l.shape[0])
            nf = np.hstack([nf[:min_n], te_n[:min_n]])
            lf = np.hstack([lf[:min_l], te_l[:min_l]])

    # Labels and timestamps
    labels, centers = transforms.window_attack_labels(mask.values, window, step)
    min_len = min(len(labels), lf.shape[0])
    labels = labels[:min_len]
    lf = lf[:min_len]

    # Timestamps for center of each window
    timestamps = lts.index[np.array([min(c, len(lts)-1) for c in centers[:min_len]])]

    # PCA + SPE scoring
    l_spe, n_spe = pca_spe_pipeline(nf, lf, k)

    # Z-normalize scores using normal distribution
    mu, std = n_spe.mean(), n_spe.std() + 1e-10
    l_spe_z = (l_spe - mu) / std

    return timestamps, l_spe_z, labels, nf.shape[1]


def run():
    t0 = time.time()
    print("=" * 70)
    print("Enhanced Pipeline v2: Time-Aligned Multi-Resolution + TE")
    print("=" * 70)

    normal_df = common.load_normal_only()
    labeled_df = common.load_labeled_train()

    results = {}

    # === Step 1: Per-resolution scoring ===
    print("\n--- Step 1: Per-resolution scoring ---")
    resolution_scores = {}  # bin -> (timestamps, z_scores, labels)

    configs = [
        ('10s',  64, 16, False, 10),
        ('30s',  32,  8, False, 10),
        ('60s',  32,  8, False, 10),
        ('60s',  32,  8, True,  10),  # with TE
        ('300s', 16,  4, False,  8),
    ]

    for bin_size, win, step, use_te, k in configs:
        label = f"{bin_size}" + ("+TE" if use_te else "")
        print(f"\n  {label}: win={win}, step={step}, k={k}", end='', flush=True)

        nts, lts, mask = build_ts_and_mask(normal_df, labeled_df, bin_size)
        ts, scores, labels, dim = extract_and_score(nts, lts, mask, win, step, k, include_te=use_te)

        if ts is None or labels.sum() == 0 or labels.sum() == len(labels):
            print(f" → skipped (labels={labels.sum() if labels is not None else 'None'})")
            continue

        auc = roc_auc_score(labels, scores)
        print(f" → AUC={auc:.4f} (dim={dim}, windows={len(labels)}, attack={labels.mean():.1%})")

        resolution_scores[label] = (ts, scores, labels)
        results[f"single_{label}"] = {'method': f'PCA+SPE ({label})', 'auc': float(auc), 'dim': dim}

    # === Step 2: Time-aligned fusion ===
    print("\n--- Step 2: Time-aligned ensemble ---")

    # Reference grid: 60s bins
    ref_key = '60s'
    if ref_key not in resolution_scores:
        print("  No 60s baseline. Skipping fusion.")
        return

    ref_ts, ref_scores, ref_labels = resolution_scores[ref_key]
    ref_index = pd.DatetimeIndex(ref_ts)

    # For each resolution, resample scores to 60s grid
    ensemble_scores = {}
    for label, (ts, scores, labels) in resolution_scores.items():
        # Create a Series with timestamp index, resample to 60s by taking mean
        score_series = pd.Series(scores, index=pd.DatetimeIndex(ts))
        # Reindex to reference grid using nearest interpolation
        resampled = score_series.reindex(ref_index, method='nearest', tolerance=pd.Timedelta('5min'))
        resampled = resampled.fillna(0)
        ensemble_scores[label] = resampled.values

    # Simple average ensemble
    all_keys = list(ensemble_scores.keys())
    no_te_keys = [k for k in all_keys if '+TE' not in k]
    te_keys = [k for k in all_keys if '+TE' in k]

    combos = {
        'all': all_keys,
        'multi-res (no TE)': no_te_keys,
        '60s+TE only': [k for k in all_keys if '60s' in k],
        '10s+60s': [k for k in no_te_keys if '10s' in k or k == '60s'],
        '10s+60s+TE': [k for k in all_keys if '10s' in k or '60s' in k],
    }

    print(f"\n  Available scores: {all_keys}")

    for combo_name, keys in combos.items():
        if len(keys) < 1:
            continue
        avg = np.mean([ensemble_scores[k] for k in keys], axis=0)
        try:
            auc_avg = roc_auc_score(ref_labels, avg)
        except:
            continue

        # CUSUM on ensemble
        drift = 0.3 * avg[:50].std() if len(avg) > 50 else 0.1
        cusum_scores = cusum(avg, max(drift, 0.01))
        try:
            auc_cusum = roc_auc_score(ref_labels, cusum_scores)
        except:
            auc_cusum = 0.5

        print(f"  {combo_name:<25} → avg AUC={auc_avg:.4f}, +CUSUM AUC={auc_cusum:.4f}  (components: {keys})")
        results[f"ensemble_{combo_name}"] = {
            'method': f'ensemble ({combo_name})',
            'auc_avg': float(auc_avg), 'auc_cusum': float(auc_cusum),
            'components': keys,
        }

    # === Summary ===
    print(f"\n{'=' * 70}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 70}")

    baselines = {
        'V2 SampEn (tuned)': 0.846,
        'V3 PCA+SPE Track A': 0.769,
        'V3 PCA+SPE Track B': 0.937,
        'V4 CUSUM (tuned)': 0.847,
    }

    all_results = []
    for k, v in results.items():
        auc = max(v.get('auc', 0), v.get('auc_avg', 0), v.get('auc_cusum', 0))
        all_results.append((k, v.get('method', k), auc))
    all_results.sort(key=lambda x: x[2], reverse=True)

    print(f"\n{'Method':<50} {'AUC':>8}")
    print("-" * 60)
    for name, auc in baselines.items():
        print(f"  [baseline] {name:<45} {auc:.4f}")
    print()
    for key, method, auc in all_results:
        marker = " ★" if auc > 0.937 else ""
        print(f"  {method:<50} {auc:.4f}{marker}")

    best = all_results[0]
    print(f"\n  BEST: {best[1]} → AUC={best[2]:.4f}")
    print(f"  vs V3 Track B (0.937): {(best[2]-0.937)*100:+.2f}%")
    print(f"  vs V3 Track A (0.769): {(best[2]-0.769)*100:+.2f}%")

    # Save
    report = {
        'experiment': 'enhanced_pipeline_v2',
        'elapsed': time.time() - t0,
        'baselines': baselines,
        'results': results,
        'best': {'key': best[0], 'method': best[1], 'auc': best[2]},
    }
    common.save_report(report, OUT_DIR / 'enhanced_v2_report.json')

    # Plot
    fig, ax = plt.subplots(figsize=(12, 7))
    methods = [n for n, _ in baselines.items()] + [m for _, m, _ in all_results]
    aucs = [a for _, a in baselines.items()] + [a for _, _, a in all_results]
    colors = ['#cccccc']*len(baselines) + ['#4CAF50' if a > 0.937 else '#2196F3' for _, _, a in all_results]
    bars = ax.barh(range(len(methods)), aucs, color=colors)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    ax.set_xlabel('AUC')
    ax.set_title('Enhanced Multi-Resolution + TE Pipeline vs Baselines')
    ax.axvline(x=0.937, color='red', linestyle='--', alpha=0.7, label='V3 Track B (0.937)')
    ax.axvline(x=0.769, color='orange', linestyle='--', alpha=0.5, label='V3 Track A (0.769)')
    ax.legend(fontsize=8)
    for i, v in enumerate(aucs):
        ax.text(v+0.005, i, f'{v:.4f}', va='center', fontsize=7)
    ax.set_xlim(0.5, 1.05)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'enhanced_v2_comparison.png', dpi=150)
    plt.close()
    print(f"\nSaved plot: {OUT_DIR / 'enhanced_v2_comparison.png'}")


if __name__ == '__main__':
    run()
