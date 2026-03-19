"""Enhanced Pipeline v3: Hybrid (per-event features + time-series + TE).

Strategy:
- Channel A: features_v3 per-event PCA+SPE → aggregate per time bin
- Channel B: parquet time-series DWT+SampEn at 10s/60s → PCA+SPE
- Channel C: TE causal disruption score per time window
- Combine all channels at 60s time grid → weighted ensemble + CUSUM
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


# === Channel A: Per-event PCA+SPE aggregated to time bins ===

def channel_a_event_spe(bin_size='60s'):
    """Per-event PCA+SPE scores aggregated into time bins."""
    print("  [Channel A] Loading features_v3 + timestamps...")
    base = common.DATA_DIR / 'features_v3'
    feats = np.load(base / 'train_features.npy', mmap_mode='r')
    anom_labels = np.load(base / 'train_anomaly_labels.npy')

    # Load timestamps from parquet (need to match features_v3 rows)
    # features_v3 is a subset with T1110 capped at 50K
    # Load full labeled data to get timestamps
    df = common.load_labeled_train(columns=['timestamp', 'is_attack', 'mitre_technique'])

    # Reconstruct which rows were kept in features_v3
    # T1110 was capped at 50K, all others kept
    # Replicate the sampling logic
    rng = np.random.RandomState(42)
    t1110_mask = df['mitre_technique'] == 'T1110'
    t1110_idx = np.where(t1110_mask)[0]
    non_t1110_idx = np.where(~t1110_mask)[0]

    if len(t1110_idx) > 50000:
        kept_t1110 = rng.choice(t1110_idx, 50000, replace=False)
        kept_t1110.sort()
    else:
        kept_t1110 = t1110_idx

    kept_idx = np.sort(np.concatenate([non_t1110_idx, kept_t1110]))

    # Verify size matches
    if len(kept_idx) != len(feats):
        print(f"    WARNING: index mismatch {len(kept_idx)} vs {len(feats)}, using positional fallback")
        # Fallback: sample features_v3 events and use per-event scoring without time binning
        return _channel_a_fallback(feats, anom_labels)

    timestamps = df['timestamp'].values[kept_idx]
    print(f"    Matched {len(kept_idx)} events to timestamps")

    # Fit PCA on normal events
    normal_mask = anom_labels == 0
    n_sample = min(100000, normal_mask.sum())
    rng2 = np.random.RandomState(42)
    normal_idx = rng2.choice(np.where(normal_mask)[0], n_sample, replace=False)
    normal_feats = np.array(feats[normal_idx])

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_feats)
    pca = PCA(n_components=15).fit(normal_scaled)

    # Score ALL events
    print(f"    Scoring {len(feats)} events with PCA(k=15)...")
    BATCH = 500000
    all_spe = np.zeros(len(feats))
    for i in range(0, len(feats), BATCH):
        batch = np.array(feats[i:i+BATCH])
        batch_scaled = scaler.transform(batch)
        recon = pca.inverse_transform(pca.transform(batch_scaled))
        all_spe[i:i+BATCH] = np.mean((batch_scaled - recon)**2, axis=1)

    # Aggregate SPE into time bins
    print(f"    Aggregating to {bin_size} bins...")
    score_df = pd.DataFrame({'timestamp': timestamps, 'spe': all_spe, 'is_attack': anom_labels})
    score_df['timestamp'] = pd.to_datetime(score_df['timestamp'], utc=True)

    binned = score_df.groupby(pd.Grouper(key='timestamp', freq=bin_size)).agg(
        spe_mean=('spe', 'mean'),
        spe_max=('spe', 'max'),
        spe_std=('spe', 'std'),
        spe_p95=('spe', lambda x: np.percentile(x, 95) if len(x) > 0 else 0),
        attack_frac=('is_attack', 'mean'),
        count=('spe', 'count'),
    ).fillna(0)

    binned['is_attack'] = binned['attack_frac'] > 0
    scores = binned['spe_mean'].values
    labels = binned['is_attack'].values

    print(f"    Bins: {len(binned)}, attack_frac={labels.mean():.1%}")
    return binned.index, scores, labels, binned


def _channel_a_fallback(feats, anom_labels):
    """Fallback: per-event scoring without time bins."""
    print("    Using per-event fallback (no time binning)")
    rng = np.random.RandomState(42)
    normal_mask = anom_labels == 0
    normal_idx = rng.choice(np.where(normal_mask)[0], min(100000, normal_mask.sum()), replace=False)

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(np.array(feats[normal_idx]))
    pca = PCA(n_components=15).fit(normal_scaled)

    # Sample for eval
    test_n = rng.choice(np.where(normal_mask)[0], 50000, replace=False)
    test_a = rng.choice(np.where(~normal_mask)[0], min(50000, (~normal_mask).sum()), replace=False)
    test_idx = np.sort(np.concatenate([test_n, test_a]))
    test_feats = np.array(feats[test_idx])
    test_labels = anom_labels[test_idx]

    test_scaled = scaler.transform(test_feats)
    recon = pca.inverse_transform(pca.transform(test_scaled))
    spe = np.mean((test_scaled - recon)**2, axis=1)
    auc = roc_auc_score(test_labels, spe)
    print(f"    Fallback AUC: {auc:.4f}")
    return None, spe, test_labels, None


# === Channel B: Time-series DWT+SampEn ===

def channel_b_timeseries(normal_df, labeled_df, bin_size='60s', window=32, step=8, k=10):
    """Time-series DWT+SampEn PCA+SPE at given resolution."""
    nts = common.build_channel_timeseries(normal_df, bin_size, channels=CHANNELS)
    lts = common.build_channel_timeseries(labeled_df, bin_size, channels=CHANNELS)
    mask = common.get_attack_mask(labeled_df, bin_size)
    for ch in CHANNELS:
        if ch not in nts.columns: nts[ch] = 0
        if ch not in lts.columns: lts[ch] = 0
    nts, lts = nts[CHANNELS], lts[CHANNELS]
    mask = mask.reindex(lts.index, fill_value=False)

    # DWT + SampEn features per channel
    nf_list, lf_list = [], []
    for ch in CHANNELS:
        xn = nts[ch].values.astype(float)
        xl = lts[ch].values.astype(float)
        fn, _ = transforms.sliding_window_features(xn, window, step, 'dwt', wavelet='db4', level=4)
        fl, _ = transforms.sliding_window_features(xl, window, step, 'dwt', wavelet='db4', level=4)
        nf_list.append(fn); lf_list.append(fl)
        fn2, _ = transforms.sliding_window_features(xn, window, step, 'sampen', r_factor=0.5)
        fl2, centers = transforms.sliding_window_features(xl, window, step, 'sampen', r_factor=0.5)
        nf_list.append(fn2); lf_list.append(fl2)

    nf = np.hstack(nf_list)
    lf = np.hstack(lf_list)
    labels, win_centers = transforms.window_attack_labels(mask.values, window, step)
    min_len = min(len(labels), lf.shape[0])
    labels, lf = labels[:min_len], lf[:min_len]
    win_centers = win_centers[:min_len]

    # PCA + SPE
    scaler = StandardScaler()
    ns = scaler.fit_transform(nf)
    ls = scaler.transform(lf)
    k_actual = min(k, ns.shape[1], ns.shape[0]-1)
    pca = PCA(n_components=k_actual).fit(ns)
    recon = pca.inverse_transform(pca.transform(ls))
    spe = np.mean((ls - recon)**2, axis=1)

    # Z-normalize
    n_recon = pca.inverse_transform(pca.transform(ns))
    n_spe = np.mean((ns - n_recon)**2, axis=1)
    mu, std = n_spe.mean(), n_spe.std() + 1e-10
    spe_z = (spe - mu) / std

    timestamps = lts.index[np.clip(win_centers, 0, len(lts)-1)]
    return timestamps, spe_z, labels


# === Channel C: Transfer Entropy ===

def transfer_entropy(source, target, k=1, l=1, n_bins=8):
    N = len(source)
    if N < k+l+1: return 0.0
    def disc(x, nb):
        if x.std()==0: return np.zeros_like(x, dtype=int)
        edges = np.linspace(x.min()-1e-10, x.max()+1e-10, nb+1)
        return np.digitize(x, edges)-1
    sd, td = disc(source, n_bins), disc(target, n_bins)
    ml = max(k,l)
    tf,tp,sp = td[ml:], td[ml-1:N-1], sd[ml-1:N-1]
    def H(c): p=c/c.sum(); p=p[p>0]; return -np.sum(p*np.log2(p))
    hft = H(np.array(list(Counter(zip(tf,tp)).values())))
    ht = H(np.array(list(Counter(tp).values())))
    hfts = H(np.array(list(Counter(zip(tf,tp,sp)).values())))
    hts = H(np.array(list(Counter(zip(tp,sp)).values())))
    return max(0.0, hft-ht-hfts+hts)


def channel_c_te(normal_df, labeled_df, bin_size='60s', window=32, step=8):
    """TE-based anomaly scoring: compare window TE to normal baseline TE."""
    nts = common.build_channel_timeseries(normal_df, bin_size, channels=CHANNELS)
    lts = common.build_channel_timeseries(labeled_df, bin_size, channels=CHANNELS)
    mask = common.get_attack_mask(labeled_df, bin_size)
    for ch in CHANNELS:
        if ch not in nts.columns: nts[ch] = 0
        if ch not in lts.columns: lts[ch] = 0
    nts, lts = nts[CHANNELS], lts[CHANNELS]
    mask = mask.reindex(lts.index, fill_value=False)

    # Normal baseline TE matrix
    def te_matrix(df, nb=8):
        chs = df.columns.tolist()
        n = len(chs)
        mat = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    mat[i,j] = transfer_entropy(df[chs[j]].values, df[chs[i]].values, n_bins=nb)
        return mat

    print("    Computing normal TE baseline...", end='', flush=True)
    te_normal = te_matrix(nts, nb=8)
    te_normal_flat = te_normal[te_normal != 0]  # off-diagonal
    print(f" total_TE={te_normal.sum():.3f}")

    # Per-window TE divergence from normal
    labels, centers = transforms.window_attack_labels(mask.values, window, step)
    scores = []
    for start in range(0, len(lts) - window + 1, step):
        w = lts.iloc[start:start+window]
        te_w = te_matrix(w, nb=4)
        # Distance from normal: Frobenius norm of difference
        diff = np.abs(te_w - te_normal).sum()
        scores.append(diff)

    scores = np.array(scores)
    min_len = min(len(scores), len(labels))
    scores, labels = scores[:min_len], labels[:min_len]
    timestamps = lts.index[np.clip(centers[:min_len], 0, len(lts)-1)]

    return timestamps, scores, labels


def cusum(scores, drift):
    pos = np.zeros(len(scores))
    for i in range(1, len(scores)):
        pos[i] = max(0, pos[i-1] + scores[i] - drift)
    return pos


def safe_auc(labels, scores):
    try:
        return roc_auc_score(labels, np.nan_to_num(scores))
    except:
        return 0.5


# === Main ===

def run():
    t0 = time.time()
    print("=" * 70)
    print("Enhanced v3: Hybrid (Per-Event + Time-Series + TE)")
    print("=" * 70)

    normal_df = common.load_normal_only()
    labeled_df = common.load_labeled_train()
    results = {}

    # --- Channel A: Per-event PCA+SPE ---
    print("\n--- Channel A: Per-event PCA+SPE (features_v3) ---")
    ts_a, scores_a, labels_a, binned_a = channel_a_event_spe('60s')

    if ts_a is not None:
        auc_a = safe_auc(labels_a, scores_a)
        # Also try max and p95
        auc_a_max = safe_auc(labels_a, binned_a['spe_max'].values)
        auc_a_p95 = safe_auc(labels_a, binned_a['spe_p95'].values)
        print(f"  Channel A AUC: mean={auc_a:.4f}, max={auc_a_max:.4f}, p95={auc_a_p95:.4f}")
        results['channel_a_mean'] = {'method': 'Per-event SPE (mean/bin)', 'auc': float(auc_a)}
        results['channel_a_max'] = {'method': 'Per-event SPE (max/bin)', 'auc': float(auc_a_max)}
        results['channel_a_p95'] = {'method': 'Per-event SPE (p95/bin)', 'auc': float(auc_a_p95)}

    # --- Channel B: Time-series at multiple resolutions ---
    print("\n--- Channel B: Time-series DWT+SampEn ---")
    channel_b_results = {}
    for bin_s, win, step, k in [('10s', 64, 16, 10), ('60s', 32, 8, 10)]:
        label = f"ts_{bin_s}"
        print(f"  {label}: ", end='', flush=True)
        ts_b, scores_b, labels_b = channel_b_timeseries(normal_df, labeled_df, bin_s, win, step, k)
        auc_b = safe_auc(labels_b, scores_b)
        print(f"AUC={auc_b:.4f}")
        channel_b_results[label] = (ts_b, scores_b, labels_b)
        results[label] = {'method': f'Time-series PCA+SPE ({bin_s})', 'auc': float(auc_b)}

    # --- Channel C: Transfer Entropy ---
    print("\n--- Channel C: Transfer Entropy ---")
    print("  Computing TE windows...", end='', flush=True)
    ts_c, scores_c, labels_c = channel_c_te(normal_df, labeled_df, '60s', 32, 8)
    auc_c = safe_auc(labels_c, scores_c)
    print(f" AUC={auc_c:.4f}")
    results['channel_c_te'] = {'method': 'TE divergence', 'auc': float(auc_c)}

    # --- Ensemble: Combine all channels on 60s grid ---
    print("\n--- Ensemble: Combining channels ---")

    # Reference: 60s grid from Channel B
    ref_ts, ref_scores_b60, ref_labels = channel_b_results['ts_60s']
    ref_index = pd.DatetimeIndex(ref_ts)

    def resample_to_ref(ts, scores):
        s = pd.Series(scores, index=pd.DatetimeIndex(ts))
        resampled = s.reindex(ref_index, method='nearest', tolerance=pd.Timedelta('5min'))
        return resampled.fillna(0).values

    def z_norm(x):
        mu, std = np.mean(x), np.std(x) + 1e-10
        return (x - mu) / std

    # Resample all to 60s grid
    all_scores = {'B_60s': z_norm(ref_scores_b60)}

    if ts_a is not None:
        for agg_name, col in [('A_mean', 'spe_mean'), ('A_max', 'spe_max'), ('A_p95', 'spe_p95')]:
            vals = binned_a[col].values
            ts_vals = binned_a.index
            all_scores[agg_name] = z_norm(resample_to_ref(ts_vals, vals))

    if 'ts_10s' in channel_b_results:
        ts_10, sc_10, _ = channel_b_results['ts_10s']
        all_scores['B_10s'] = z_norm(resample_to_ref(ts_10, sc_10))

    all_scores['C_TE'] = z_norm(resample_to_ref(ts_c, scores_c))

    # Try various combinations
    combos = {
        'A_mean only': ['A_mean'],
        'A_p95 only': ['A_p95'],
        'B_60s only': ['B_60s'],
        'A+B (mean+60s)': ['A_mean', 'B_60s'],
        'A+B (p95+60s)': ['A_p95', 'B_60s'],
        'A+B+C (mean)': ['A_mean', 'B_60s', 'C_TE'],
        'A+B+C (p95)': ['A_p95', 'B_60s', 'C_TE'],
        'A+B multi-res': ['A_mean', 'B_10s', 'B_60s'],
        'A+B multi-res+C': ['A_mean', 'B_10s', 'B_60s', 'C_TE'],
        'Full (p95+10s+60s+TE)': ['A_p95', 'B_10s', 'B_60s', 'C_TE'],
    }

    print(f"\n  {'Combination':<35} {'Avg AUC':>8} {'CUSUM AUC':>10} {'Best':>8}")
    print("  " + "-" * 65)

    for name, keys in combos.items():
        valid_keys = [k for k in keys if k in all_scores]
        if not valid_keys:
            continue
        avg = np.mean([all_scores[k] for k in valid_keys], axis=0)
        auc_avg = safe_auc(ref_labels, avg)

        # CUSUM
        drift = 0.3 * np.std(avg[~ref_labels]) if (~ref_labels).sum() > 0 else 0.1
        cs = cusum(avg, max(drift, 0.01))
        auc_cusum = safe_auc(ref_labels, cs)

        best = max(auc_avg, auc_cusum)
        marker = " ★" if best > 0.937 else ""
        print(f"  {name:<35} {auc_avg:>8.4f} {auc_cusum:>10.4f} {best:>8.4f}{marker}")

        results[f"ens_{name}"] = {
            'method': f'Ensemble: {name}', 'auc_avg': float(auc_avg),
            'auc_cusum': float(auc_cusum), 'components': valid_keys,
        }

    # --- Summary ---
    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"FINAL SUMMARY (elapsed: {elapsed:.0f}s)")
    print(f"{'=' * 70}")

    baselines = {
        'V3 Track B per-event (baseline)': 0.937,
        'V3 Track A time-series': 0.769,
        'V4 CUSUM': 0.847,
    }

    all_aucs = []
    for k, r in results.items():
        auc = max(r.get('auc', 0), r.get('auc_avg', 0), r.get('auc_cusum', 0))
        all_aucs.append((k, r.get('method', k), auc))
    all_aucs.sort(key=lambda x: x[2], reverse=True)

    print(f"\n  {'Method':<50} {'AUC':>8}")
    print("  " + "-" * 60)
    for n, a in baselines.items():
        print(f"  [baseline] {n:<45} {a:.4f}")
    print()
    for k, m, a in all_aucs[:10]:
        marker = " ★" if a > 0.937 else ""
        print(f"  {m:<50} {a:.4f}{marker}")

    best = all_aucs[0]
    print(f"\n  BEST: {best[1]} → AUC={best[2]:.4f}")
    print(f"  vs V3 Track B (0.937): {(best[2]-0.937)*100:+.2f}%")

    # Save
    report = {
        'experiment': 'enhanced_v3_hybrid',
        'elapsed': elapsed, 'baselines': baselines,
        'results': results,
        'best': {'key': best[0], 'method': best[1], 'auc': best[2]},
    }
    common.save_report(report, OUT_DIR / 'enhanced_v3_report.json')

    # Plot
    fig, ax = plt.subplots(figsize=(13, 8))
    methods = list(baselines.keys()) + [m for _, m, _ in all_aucs[:10]]
    aucs = list(baselines.values()) + [a for _, _, a in all_aucs[:10]]
    colors = ['#cccccc']*len(baselines) + ['#4CAF50' if a > 0.937 else '#2196F3' for _, _, a in all_aucs[:10]]
    ax.barh(range(len(methods)), aucs, color=colors)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=7)
    ax.set_xlabel('AUC')
    ax.set_title('Enhanced v3: Hybrid Pipeline')
    ax.axvline(x=0.937, color='red', linestyle='--', alpha=0.7, label='V3 Track B (0.937)')
    ax.legend()
    for i, v in enumerate(aucs):
        ax.text(v+0.003, i, f'{v:.4f}', va='center', fontsize=7)
    ax.set_xlim(0.5, 1.05)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'enhanced_v3_comparison.png', dpi=150)
    plt.close()
    print(f"\nSaved: {OUT_DIR / 'enhanced_v3_comparison.png'}")


if __name__ == '__main__':
    run()
