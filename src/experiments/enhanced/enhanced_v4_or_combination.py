"""Enhanced Pipeline v4: OR-combined Independent Detection Channels.

Production-style architecture:
- Channel A: Per-event PCA+SPE (features_v3) → per-event binary decision
- Channel B: Time-series DWT+SampEn+CUSUM (10s + 60s) → per-bin binary decision
- Channel C: TE causal divergence → per-window binary decision
- OR combination: alarm if ANY channel fires

Evaluation: map all decisions to 60s bins, measure combined detection.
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
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, f1_score

import common
import transforms

OUT_DIR = common.RESULTS_DIR / 'enhanced_pipeline'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']


def transfer_entropy(source, target, k=1, l=1, n_bins=8):
    N = len(source)
    if N < k + l + 1: return 0.0
    def disc(x, nb):
        if x.std() == 0: return np.zeros_like(x, dtype=int)
        edges = np.linspace(x.min()-1e-10, x.max()+1e-10, nb+1)
        return np.digitize(x, edges) - 1
    sd, td = disc(source, n_bins), disc(target, n_bins)
    ml = max(k, l)
    tf, tp, sp = td[ml:], td[ml-1:N-1], sd[ml-1:N-1]
    def H(c): p = c/c.sum(); p = p[p>0]; return -np.sum(p*np.log2(p))
    hft = H(np.array(list(Counter(zip(tf, tp)).values())))
    ht = H(np.array(list(Counter(tp).values())))
    hfts = H(np.array(list(Counter(zip(tf, tp, sp)).values())))
    hts = H(np.array(list(Counter(zip(tp, sp)).values())))
    return max(0.0, hft - ht - hfts + hts)


def cusum(scores, drift):
    pos = np.zeros(len(scores))
    for i in range(1, len(scores)):
        pos[i] = max(0, pos[i-1] + scores[i] - drift)
    return pos


def safe_auc(labels, scores):
    try:
        return float(roc_auc_score(labels, np.nan_to_num(scores)))
    except:
        return 0.5


# =====================================================
# Channel A: Per-event PCA+SPE
# =====================================================
def run_channel_a():
    """Per-event anomaly scoring using features_v3."""
    print("\n" + "=" * 60)
    print("Channel A: Per-event PCA+SPE (features_v3)")
    print("=" * 60)

    base = common.DATA_DIR / 'features_v3'
    feats = np.load(base / 'train_features.npy', mmap_mode='r')
    anom = np.load(base / 'train_anomaly_labels.npy')

    # Fit PCA on normal events
    rng = np.random.RandomState(42)
    normal_idx = np.where(anom == 0)[0]
    fit_idx = rng.choice(normal_idx, 100000, replace=False)
    normal_feats = np.array(feats[fit_idx])

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_feats)
    pca = PCA(n_components=15).fit(normal_scaled)

    # Compute threshold from normal distribution
    n_recon = pca.inverse_transform(pca.transform(normal_scaled))
    n_spe = np.mean((normal_scaled - n_recon)**2, axis=1)
    thresholds = {
        'p99': np.percentile(n_spe, 99),
        'p99.5': np.percentile(n_spe, 99.5),
        'p99.9': np.percentile(n_spe, 99.9),
    }
    print(f"  Normal SPE: mean={n_spe.mean():.4f}, std={n_spe.std():.4f}")
    print(f"  Thresholds: {thresholds}")

    # Score test set (separate normal + attack samples)
    remaining_normal = np.setdiff1d(normal_idx, fit_idx)
    test_normal_idx = rng.choice(remaining_normal, min(50000, len(remaining_normal)), replace=False)
    attack_idx = np.where(anom == 1)[0]
    test_attack_idx = rng.choice(attack_idx, min(50000, len(attack_idx)), replace=False)

    test_idx = np.sort(np.concatenate([test_normal_idx, test_attack_idx]))
    test_feats = np.array(feats[test_idx])
    test_labels = anom[test_idx]

    test_scaled = scaler.transform(test_feats)
    test_recon = pca.inverse_transform(pca.transform(test_scaled))
    test_spe = np.mean((test_scaled - test_recon)**2, axis=1)

    auc = roc_auc_score(test_labels, test_spe)
    print(f"  AUC: {auc:.4f}")

    # Per-threshold detection rates
    for thr_name, thr_val in thresholds.items():
        preds = (test_spe > thr_val).astype(int)
        tp = ((preds == 1) & (test_labels == 1)).sum()
        fp = ((preds == 1) & (test_labels == 0)).sum()
        fn = ((preds == 0) & (test_labels == 1)).sum()
        tn = ((preds == 0) & (test_labels == 0)).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        print(f"  {thr_name}: TPR={tpr:.4f}, FPR={fpr:.4f}")

    return {
        'auc': float(auc), 'thresholds': {k: float(v) for k, v in thresholds.items()},
        'scaler_mean': scaler.mean_.tolist(), 'pca_components': pca.n_components_,
        'pca_explained_var_ratio': pca.explained_variance_ratio_.tolist(),
    }


# =====================================================
# Channel B: Time-series DWT+SampEn+CUSUM
# =====================================================
def run_channel_b(normal_df, labeled_df):
    """Multi-resolution time-series anomaly detection."""
    print("\n" + "=" * 60)
    print("Channel B: Time-series DWT+SampEn+CUSUM")
    print("=" * 60)

    results = {}
    all_bin_scores = {}  # bin_label -> (timestamps, scores, labels)

    for bin_size, win, step, k in [('10s', 64, 16, 10), ('60s', 32, 8, 10)]:
        nts = common.build_channel_timeseries(normal_df, bin_size, channels=CHANNELS)
        lts = common.build_channel_timeseries(labeled_df, bin_size, channels=CHANNELS)
        mask = common.get_attack_mask(labeled_df, bin_size)
        for ch in CHANNELS:
            if ch not in nts.columns: nts[ch] = 0
            if ch not in lts.columns: lts[ch] = 0
        nts, lts = nts[CHANNELS], lts[CHANNELS]
        mask = mask.reindex(lts.index, fill_value=False)

        # Extract features
        nf_list, lf_list = [], []
        for ch in CHANNELS:
            xn, xl = nts[ch].values.astype(float), lts[ch].values.astype(float)
            fn, _ = transforms.sliding_window_features(xn, win, step, 'dwt', wavelet='db4', level=4)
            fl, _ = transforms.sliding_window_features(xl, win, step, 'dwt', wavelet='db4', level=4)
            nf_list.append(fn); lf_list.append(fl)
            fn2, _ = transforms.sliding_window_features(xn, win, step, 'sampen', r_factor=0.5)
            fl2, _ = transforms.sliding_window_features(xl, win, step, 'sampen', r_factor=0.5)
            nf_list.append(fn2); lf_list.append(fl2)

        nf, lf = np.hstack(nf_list), np.hstack(lf_list)
        labels, centers = transforms.window_attack_labels(mask.values, win, step)
        min_len = min(len(labels), lf.shape[0])
        labels, lf, centers = labels[:min_len], lf[:min_len], centers[:min_len]

        # PCA + SPE
        scaler = StandardScaler()
        ns, ls = scaler.fit_transform(nf), scaler.transform(lf)
        k_act = min(k, ns.shape[1], ns.shape[0]-1)
        pca = PCA(n_components=k_act).fit(ns)
        nr = pca.inverse_transform(pca.transform(ns))
        lr = pca.inverse_transform(pca.transform(ls))
        n_spe = np.mean((ns - nr)**2, axis=1)
        l_spe = np.mean((ls - lr)**2, axis=1)

        # Z-normalize + CUSUM
        mu, std = n_spe.mean(), n_spe.std() + 1e-10
        l_spe_z = (l_spe - mu) / std
        drift = 0.3 * std
        cusum_scores = cusum(l_spe_z, max(drift, 0.01))

        auc_spe = safe_auc(labels, l_spe_z)
        auc_cusum = safe_auc(labels, cusum_scores)

        timestamps = lts.index[np.clip(centers, 0, len(lts)-1)]
        all_bin_scores[bin_size] = (timestamps, l_spe_z, cusum_scores, labels)

        print(f"  {bin_size}: SPE AUC={auc_spe:.4f}, CUSUM AUC={auc_cusum:.4f}")
        results[bin_size] = {'auc_spe': float(auc_spe), 'auc_cusum': float(auc_cusum)}

    return results, all_bin_scores


# =====================================================
# Channel C: Transfer Entropy
# =====================================================
def run_channel_c(normal_df, labeled_df):
    """TE-based causal disruption detection."""
    print("\n" + "=" * 60)
    print("Channel C: Transfer Entropy Divergence")
    print("=" * 60)

    nts = common.build_channel_timeseries(normal_df, '60s', channels=CHANNELS)
    lts = common.build_channel_timeseries(labeled_df, '60s', channels=CHANNELS)
    mask = common.get_attack_mask(labeled_df, '60s')
    for ch in CHANNELS:
        if ch not in nts.columns: nts[ch] = 0
        if ch not in lts.columns: lts[ch] = 0
    nts, lts = nts[CHANNELS], lts[CHANNELS]
    mask = mask.reindex(lts.index, fill_value=False)

    # Normal TE baseline
    def te_matrix(df, nb=8):
        chs = df.columns.tolist()
        n = len(chs)
        mat = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    mat[i,j] = transfer_entropy(df[chs[j]].values, df[chs[i]].values, n_bins=nb)
        return mat

    te_normal = te_matrix(nts, nb=8)
    print(f"  Normal TE total: {te_normal.sum():.3f}")

    # Per-window TE divergence
    win, step = 32, 8
    labels, centers = transforms.window_attack_labels(mask.values, win, step)
    scores = []
    for start in range(0, len(lts) - win + 1, step):
        te_w = te_matrix(lts.iloc[start:start+win], nb=4)
        scores.append(np.abs(te_w - te_normal).sum())

    scores = np.array(scores)
    min_len = min(len(scores), len(labels))
    scores, labels, centers = scores[:min_len], labels[:min_len], centers[:min_len]
    timestamps = lts.index[np.clip(centers, 0, len(lts)-1)]

    # Z-normalize using normal windows
    normal_scores = scores[~labels]
    if len(normal_scores) > 0:
        mu, std = normal_scores.mean(), normal_scores.std() + 1e-10
        scores_z = (scores - mu) / std
    else:
        scores_z = scores

    auc = safe_auc(labels, scores_z)
    print(f"  TE AUC: {auc:.4f}")

    return {'auc': float(auc)}, (timestamps, scores_z, labels)


# =====================================================
# OR Combination + Evaluation
# =====================================================
def run_or_combination(ch_a_result, ch_b_scores, ch_c_data):
    """Combine all channels with OR logic at various thresholds."""
    print("\n" + "=" * 60)
    print("OR Combination: Multi-Channel Fusion")
    print("=" * 60)

    # Reference grid: 60s from Channel B
    ref_ts, ref_spe_z, ref_cusum, ref_labels = ch_b_scores['60s']
    ref_index = pd.DatetimeIndex(ref_ts)

    def resample_to_ref(ts, scores):
        s = pd.Series(scores, index=pd.DatetimeIndex(ts))
        return s.reindex(ref_index, method='nearest', tolerance=pd.Timedelta('5min')).fillna(0).values

    # Collect all score channels (Z-normalized)
    def z_norm(x):
        mu, std = np.median(x), np.std(x) + 1e-10
        return (x - mu) / std

    score_channels = {}

    # B: time-series scores
    score_channels['B_spe_60s'] = z_norm(ref_spe_z)
    score_channels['B_cusum_60s'] = z_norm(ref_cusum)

    if '10s' in ch_b_scores:
        ts10, spe10, cusum10, _ = ch_b_scores['10s']
        score_channels['B_spe_10s'] = z_norm(resample_to_ref(ts10, spe10))
        score_channels['B_cusum_10s'] = z_norm(resample_to_ref(ts10, cusum10))

    # C: TE
    ts_c, scores_c, _ = ch_c_data
    score_channels['C_te'] = z_norm(resample_to_ref(ts_c, scores_c))

    # Evaluate individual channels
    print(f"\n  Individual channel AUCs:")
    for name, sc in score_channels.items():
        auc = safe_auc(ref_labels, sc)
        print(f"    {name:<20}: AUC={auc:.4f}")

    # === OR combination at various percentile thresholds ===
    results = {}

    # For each channel, compute binary decisions at various thresholds
    # Then OR-combine

    # Method 1: Score-level MAX fusion (continuous)
    print(f"\n  --- Score-level MAX fusion ---")
    combos = {
        'B_spe(60s) + B_cusum(60s)': ['B_spe_60s', 'B_cusum_60s'],
        'B_spe(10s) + B_cusum(60s)': ['B_spe_10s', 'B_cusum_60s'],
        'B_all': ['B_spe_10s', 'B_spe_60s', 'B_cusum_60s'],
        'B_all + C_te': ['B_spe_10s', 'B_spe_60s', 'B_cusum_60s', 'C_te'],
        'B_cusum(10s) + C_te': ['B_cusum_10s', 'C_te'],
        'B_cusum(10s+60s) + C_te': ['B_cusum_10s', 'B_cusum_60s', 'C_te'],
    }

    for combo_name, keys in combos.items():
        valid = [score_channels[k] for k in keys if k in score_channels]
        if not valid:
            continue

        # MAX fusion (most aggressive OR)
        max_score = np.max(valid, axis=0)
        auc_max = safe_auc(ref_labels, max_score)

        # Mean fusion
        mean_score = np.mean(valid, axis=0)
        auc_mean = safe_auc(ref_labels, mean_score)

        # CUSUM on max
        drift = 0.3 * np.std(max_score[~ref_labels]) if (~ref_labels).sum() > 0 else 0.1
        cusum_on_max = cusum(max_score, max(drift, 0.01))
        auc_cusum = safe_auc(ref_labels, cusum_on_max)

        best = max(auc_max, auc_mean, auc_cusum)
        print(f"    {combo_name:<35}: MAX={auc_max:.4f} MEAN={auc_mean:.4f} CUSUM={auc_cusum:.4f} best={best:.4f}")
        results[combo_name] = {
            'auc_max': float(auc_max), 'auc_mean': float(auc_mean),
            'auc_cusum': float(auc_cusum), 'components': keys,
        }

    # Method 2: Binary OR at fixed FPR thresholds
    print(f"\n  --- Binary OR at fixed FPR ---")
    for target_fpr in [0.01, 0.05, 0.10]:
        # Per-channel threshold at target FPR (from normal windows)
        normal_mask = ~ref_labels
        channel_decisions = {}

        for name, sc in score_channels.items():
            if normal_mask.sum() > 0:
                threshold = np.percentile(sc[normal_mask], (1 - target_fpr) * 100)
            else:
                threshold = np.percentile(sc, 95)
            channel_decisions[name] = sc > threshold

        # OR combinations
        for combo_name, keys in combos.items():
            valid = [channel_decisions[k] for k in keys if k in channel_decisions]
            if not valid:
                continue
            or_decision = np.any(valid, axis=0)
            tp = (or_decision & ref_labels).sum()
            fp = (or_decision & ~ref_labels).sum()
            fn = (~or_decision & ref_labels).sum()
            tn = (~or_decision & ~ref_labels).sum()
            tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
            actual_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

            key = f"or_{combo_name}_fpr{target_fpr}"
            results[key] = {
                'target_fpr': target_fpr, 'actual_fpr': float(actual_fpr),
                'tpr': float(tpr), 'f1': float(f1),
                'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
            }

        # Best OR at this FPR
        best_combo = max(
            [(k, r) for k, r in results.items() if k.startswith('or_') and r.get('target_fpr') == target_fpr],
            key=lambda x: x[1]['tpr'],
            default=(None, None),
        )
        if best_combo[0]:
            r = best_combo[1]
            print(f"    FPR={target_fpr}: best={best_combo[0].replace('or_','').replace(f'_fpr{target_fpr}','')} → TPR={r['tpr']:.4f}, actual_FPR={r['actual_fpr']:.4f}, F1={r['f1']:.4f}")

    return results


# =====================================================
# Main
# =====================================================
def run():
    t0 = time.time()
    print("=" * 70)
    print("Enhanced v4: OR-Combined Multi-Channel Detection")
    print("=" * 70)

    # Load data
    normal_df = common.load_normal_only()
    labeled_df = common.load_labeled_train()

    # Run channels
    ch_a_result = run_channel_a()
    ch_b_result, ch_b_scores = run_channel_b(normal_df, labeled_df)
    ch_c_result, ch_c_data = run_channel_c(normal_df, labeled_df)

    # OR combination
    or_results = run_or_combination(ch_a_result, ch_b_scores, ch_c_data)

    # === Final Summary ===
    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"FINAL SUMMARY (elapsed: {elapsed:.0f}s)")
    print(f"{'=' * 70}")

    print(f"\n  Channel A (Per-event PCA+SPE):  AUC = {ch_a_result['auc']:.4f}")
    for b, r in ch_b_result.items():
        print(f"  Channel B ({b} DWT+SampEn):     SPE AUC = {r['auc_spe']:.4f}, CUSUM AUC = {r['auc_cusum']:.4f}")
    print(f"  Channel C (TE divergence):      AUC = {ch_c_result['auc']:.4f}")

    print(f"\n  --- Continuous score fusion (AUC) ---")
    score_results = {k: v for k, v in or_results.items() if 'auc_max' in v}
    sorted_score = sorted(score_results.items(), key=lambda x: max(x[1]['auc_max'], x[1]['auc_cusum']), reverse=True)
    for k, v in sorted_score:
        best = max(v['auc_max'], v['auc_mean'], v['auc_cusum'])
        print(f"    {k:<35}: {best:.4f} (max={v['auc_max']:.4f}, cusum={v['auc_cusum']:.4f})")

    print(f"\n  --- Binary OR detection rates ---")
    for fpr in [0.01, 0.05, 0.10]:
        or_at_fpr = {k: v for k, v in or_results.items() if v.get('target_fpr') == fpr}
        if or_at_fpr:
            best = max(or_at_fpr.items(), key=lambda x: x[1]['tpr'])
            r = best[1]
            name = best[0].replace('or_', '').replace(f'_fpr{fpr}', '')
            print(f"    FPR={fpr}: {name:<30} TPR={r['tpr']:.4f} F1={r['f1']:.4f}")

    # Save
    report = {
        'experiment': 'enhanced_v4_or_combination',
        'elapsed': elapsed,
        'channel_a': ch_a_result,
        'channel_b': ch_b_result,
        'channel_c': ch_c_result,
        'or_combination': or_results,
    }
    common.save_report(report, OUT_DIR / 'enhanced_v4_report.json')

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: AUC comparison
    ax = axes[0]
    methods = ['Ch.A Per-event', 'Ch.B SPE 10s', 'Ch.B SPE 60s', 'Ch.B CUSUM 60s', 'Ch.C TE']
    aucs = [ch_a_result['auc'], ch_b_result['10s']['auc_spe'], ch_b_result['60s']['auc_spe'],
            ch_b_result['60s']['auc_cusum'], ch_c_result['auc']]
    # Add best fusion results
    for k, v in sorted_score[:3]:
        methods.append(f"Fusion: {k[:30]}")
        aucs.append(max(v['auc_max'], v['auc_cusum']))
    colors = ['#FF9800'] + ['#2196F3']*3 + ['#9C27B0'] + ['#4CAF50']*3
    ax.barh(range(len(methods)), aucs, color=colors[:len(methods)])
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=8)
    ax.set_xlabel('AUC')
    ax.set_title('Per-Channel + Fusion AUC')
    ax.axvline(x=0.937, color='red', linestyle='--', alpha=0.5, label='V3 Track B')
    ax.legend(fontsize=8)
    for i, v in enumerate(aucs):
        ax.text(v+0.005, i, f'{v:.4f}', va='center', fontsize=8)

    # Right: TPR at various FPR for OR combination
    ax2 = axes[1]
    for fpr in [0.01, 0.05, 0.10]:
        or_at_fpr = {k: v for k, v in or_results.items() if v.get('target_fpr') == fpr}
        if or_at_fpr:
            combo_names = [k.replace('or_','').replace(f'_fpr{fpr}','')[:25] for k in or_at_fpr]
            tprs = [v['tpr'] for v in or_at_fpr.values()]
            ax2.barh([f"FPR={fpr}\n{n}" for n in combo_names], tprs, alpha=0.7, label=f'FPR={fpr}')
    ax2.set_xlabel('TPR (Detection Rate)')
    ax2.set_title('OR Combination: TPR at Fixed FPR')
    ax2.set_xlim(0, 1.05)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'enhanced_v4_or_combination.png', dpi=150)
    plt.close()
    print(f"\nSaved: {OUT_DIR / 'enhanced_v4_or_combination.png'}")
    print(f"Saved: {OUT_DIR / 'enhanced_v4_report.json'}")


if __name__ == '__main__':
    run()
