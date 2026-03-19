"""Hyperparameter tuning sweep on the best-performing pipeline (PCA+SPE).

Tests: bin_size, window_size, PCA k, DWT wavelet, SampEn r_factor, CUSUM drift.
"""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from itertools import product
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import pywt

import common
import transforms

OUT_DIR = common.RESULTS_DIR / 'tuning'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_dwt_features(ts_df, window_size, step, wavelet, level):
    """Build composite DWT features from multi-channel time series."""
    all_features = []
    for ch in ts_df.columns:
        x = ts_df[ch].values.astype(float)
        feats, centers = transforms.sliding_window_features(
            x, window_size=window_size, step=step,
            method='dwt', wavelet=wavelet, level=level,
        )
        all_features.append(feats)
    if not all_features or all_features[0].shape[0] == 0:
        return np.empty((0, 0)), np.empty(0)
    composite = np.hstack(all_features)
    return composite, centers


def build_sampen_features(ts_df, window_size, step, r_factor):
    """Build SampEn features from multi-channel time series."""
    all_features = []
    for ch in ts_df.columns:
        x = ts_df[ch].values.astype(float)
        feats, centers = transforms.sliding_window_features(
            x, window_size=window_size, step=step,
            method='sampen', r_factor=r_factor,
        )
        all_features.append(feats)
    if not all_features or all_features[0].shape[0] == 0:
        return np.empty((0, 0)), np.empty(0)
    composite = np.hstack(all_features)
    return composite, centers


def cusum_score(scores, drift):
    """Apply CUSUM to an anomaly score sequence."""
    pos = np.zeros(len(scores))
    neg = np.zeros(len(scores))
    for i in range(1, len(scores)):
        pos[i] = max(0, pos[i-1] + scores[i] - drift)
        neg[i] = max(0, neg[i-1] - scores[i] - drift)
    return np.maximum(pos, neg)


def evaluate_pipeline(normal_features, labeled_features, attack_labels,
                      pca_k, cusum_drift=None):
    """Evaluate PCA+SPE pipeline with optional CUSUM."""
    if normal_features.shape[0] < pca_k or labeled_features.shape[0] < 5:
        return {'auc_spe': 0.5, 'auc_cusum': 0.5}

    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_features)
    labeled_scaled = scaler.transform(labeled_features)

    pca = PCA(n_components=min(pca_k, normal_scaled.shape[1], normal_scaled.shape[0]))
    pca.fit(normal_scaled)

    # SPE
    normal_recon = pca.inverse_transform(pca.transform(normal_scaled))
    labeled_recon = pca.inverse_transform(pca.transform(labeled_scaled))
    normal_spe = np.mean((normal_scaled - normal_recon)**2, axis=1)
    labeled_spe = np.mean((labeled_scaled - labeled_recon)**2, axis=1)

    auc_spe = roc_auc_score(attack_labels, labeled_spe)

    # CUSUM on SPE
    auc_cusum = 0.5
    if cusum_drift is not None:
        cusum = cusum_score(labeled_spe, cusum_drift)
        try:
            auc_cusum = roc_auc_score(attack_labels, cusum)
        except:
            pass

    return {'auc_spe': float(auc_spe), 'auc_cusum': float(auc_cusum)}


CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']


def run_tuning():
    print("Loading data...")
    normal_df = common.load_normal_only()
    labeled_df = common.load_labeled_train()
    attack_mask = common.get_attack_mask(labeled_df, '60s')

    # =====================================================
    # Sweep 1: Bin size (most impactful, changes data)
    # =====================================================
    print("\n=== SWEEP 1: Bin size ===")
    bin_results = []
    for bin_size in ['10s', '30s', '60s', '120s']:
        t0 = time.time()
        normal_ts = common.build_channel_timeseries(normal_df, bin_size, channels=CHANNELS)
        labeled_ts = common.build_channel_timeseries(labeled_df, bin_size, channels=CHANNELS)
        mask = common.get_attack_mask(labeled_df, bin_size)
        for ch in CHANNELS:
            if ch not in normal_ts.columns:
                normal_ts[ch] = 0
            if ch not in labeled_ts.columns:
                labeled_ts[ch] = 0
        normal_ts = normal_ts[CHANNELS]
        labeled_ts = labeled_ts[CHANNELS]
        mask = mask.reindex(labeled_ts.index, fill_value=False)

        win = 64 if bin_size in ['10s', '30s'] else 32
        step = win // 4
        nf, nc = build_dwt_features(normal_ts, win, step, 'db4', 4)
        lf, lc = build_dwt_features(labeled_ts, win, step, 'db4', 4)
        if nf.shape[0] < 10 or lf.shape[0] < 10:
            print(f"  {bin_size}: insufficient windows (normal={nf.shape[0]}, labeled={lf.shape[0]})")
            continue
        labels, _ = transforms.window_attack_labels(mask.values, win, step)
        labels = labels[:lf.shape[0]]
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue

        res = evaluate_pipeline(nf, lf, labels, pca_k=8)
        elapsed = time.time() - t0
        res['bin_size'] = bin_size
        res['n_normal_windows'] = nf.shape[0]
        res['n_labeled_windows'] = lf.shape[0]
        res['feature_dim'] = nf.shape[1]
        bin_results.append(res)
        print(f"  {bin_size}: SPE AUC={res['auc_spe']:.4f} (windows: {nf.shape[0]}/{lf.shape[0]}, {elapsed:.1f}s)")

    # =====================================================
    # Sweep 2: Window size + step (at 60s bins)
    # =====================================================
    print("\n=== SWEEP 2: Window size ===")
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

    win_results = []
    for win in [16, 32, 48, 64, 96, 128]:
        step = max(4, win // 4)
        nf, _ = build_dwt_features(normal_ts_60, win, step, 'db4', 4)
        lf, lc = build_dwt_features(labeled_ts_60, win, step, 'db4', 4)
        if nf.shape[0] < 10 or lf.shape[0] < 10:
            continue
        labels, _ = transforms.window_attack_labels(mask_60.values, win, step)
        labels = labels[:lf.shape[0]]
        if labels.sum() == 0 or labels.sum() == len(labels):
            continue
        res = evaluate_pipeline(nf, lf, labels, pca_k=8)
        res['window_size'] = win
        win_results.append(res)
        print(f"  win={win}: SPE AUC={res['auc_spe']:.4f} (windows: {nf.shape[0]}/{lf.shape[0]})")

    # =====================================================
    # Sweep 3: PCA k
    # =====================================================
    print("\n=== SWEEP 3: PCA components ===")
    nf_base, _ = build_dwt_features(normal_ts_60, 32, 8, 'db4', 4)
    lf_base, lc_base = build_dwt_features(labeled_ts_60, 32, 8, 'db4', 4)
    labels_base, _ = transforms.window_attack_labels(mask_60.values, 32, 8)
    labels_base = labels_base[:lf_base.shape[0]]

    pca_results = []
    for k in [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25]:
        if k > min(nf_base.shape):
            continue
        res = evaluate_pipeline(nf_base, lf_base, labels_base, pca_k=k)
        res['pca_k'] = k
        pca_results.append(res)
        print(f"  k={k}: SPE AUC={res['auc_spe']:.4f}")

    # =====================================================
    # Sweep 4: DWT wavelet
    # =====================================================
    print("\n=== SWEEP 4: DWT wavelet ===")
    wavelet_results = []
    for wavelet in ['haar', 'db2', 'db4', 'db6', 'db8', 'sym4', 'sym6', 'coif2']:
        try:
            nf, _ = build_dwt_features(normal_ts_60, 32, 8, wavelet, 4)
            lf, _ = build_dwt_features(labeled_ts_60, 32, 8, wavelet, 4)
            if nf.shape[0] < 10 or lf.shape[0] < 10:
                continue
            res = evaluate_pipeline(nf, lf, labels_base, pca_k=8)
            res['wavelet'] = wavelet
            wavelet_results.append(res)
            print(f"  {wavelet}: SPE AUC={res['auc_spe']:.4f}")
        except Exception as e:
            print(f"  {wavelet}: error ({e})")

    # =====================================================
    # Sweep 5: SampEn r_factor
    # =====================================================
    print("\n=== SWEEP 5: SampEn r_factor ===")
    sampen_results = []
    for r in [0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
        nf, _ = build_sampen_features(normal_ts_60, 32, 8, r)
        lf, _ = build_sampen_features(labeled_ts_60, 32, 8, r)
        if nf.shape[0] < 10 or lf.shape[0] < 10:
            continue
        res = evaluate_pipeline(nf, lf, labels_base, pca_k=min(5, nf.shape[1]))
        res['r_factor'] = r
        sampen_results.append(res)
        print(f"  r={r}: SPE AUC={res['auc_spe']:.4f}")

    # =====================================================
    # Sweep 6: CUSUM drift
    # =====================================================
    print("\n=== SWEEP 6: CUSUM drift on best SPE ===")
    # Use the best pipeline so far for CUSUM tuning
    scaler = StandardScaler()
    nf_s = scaler.fit_transform(nf_base)
    lf_s = scaler.transform(lf_base)
    pca = PCA(n_components=8).fit(nf_s)
    lf_recon = pca.inverse_transform(pca.transform(lf_s))
    spe = np.mean((lf_s - lf_recon)**2, axis=1)
    normal_spe_std = np.std(np.mean((nf_s - pca.inverse_transform(pca.transform(nf_s)))**2, axis=1))

    cusum_results = []
    for drift_mult in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
        drift = drift_mult * normal_spe_std
        cusum = cusum_score(spe, drift)
        try:
            auc = roc_auc_score(labels_base, cusum)
        except:
            auc = 0.5
        cusum_results.append({'drift_mult': drift_mult, 'auc_cusum': float(auc)})
        print(f"  drift={drift_mult}*std: CUSUM AUC={auc:.4f}")

    # =====================================================
    # Summary
    # =====================================================
    print("\n" + "="*60)
    print("TUNING SUMMARY")
    print("="*60)

    baseline_auc = 0.769  # V3 Track A original
    best_overall = baseline_auc

    summaries = {}

    if bin_results:
        best_bin = max(bin_results, key=lambda x: x['auc_spe'])
        summaries['bin_size'] = {'best': best_bin['bin_size'], 'auc': best_bin['auc_spe']}
        best_overall = max(best_overall, best_bin['auc_spe'])
        print(f"  Bin size: best={best_bin['bin_size']} AUC={best_bin['auc_spe']:.4f}")

    if win_results:
        best_win = max(win_results, key=lambda x: x['auc_spe'])
        summaries['window_size'] = {'best': best_win['window_size'], 'auc': best_win['auc_spe']}
        best_overall = max(best_overall, best_win['auc_spe'])
        print(f"  Window: best={best_win['window_size']} AUC={best_win['auc_spe']:.4f}")

    if pca_results:
        best_pca = max(pca_results, key=lambda x: x['auc_spe'])
        summaries['pca_k'] = {'best': best_pca['pca_k'], 'auc': best_pca['auc_spe']}
        best_overall = max(best_overall, best_pca['auc_spe'])
        print(f"  PCA k: best={best_pca['pca_k']} AUC={best_pca['auc_spe']:.4f}")

    if wavelet_results:
        best_wav = max(wavelet_results, key=lambda x: x['auc_spe'])
        summaries['wavelet'] = {'best': best_wav['wavelet'], 'auc': best_wav['auc_spe']}
        best_overall = max(best_overall, best_wav['auc_spe'])
        print(f"  Wavelet: best={best_wav['wavelet']} AUC={best_wav['auc_spe']:.4f}")

    if sampen_results:
        best_se = max(sampen_results, key=lambda x: x['auc_spe'])
        summaries['sampen_r'] = {'best': best_se['r_factor'], 'auc': best_se['auc_spe']}
        print(f"  SampEn r: best={best_se['r_factor']} AUC={best_se['auc_spe']:.4f}")

    if cusum_results:
        best_cu = max(cusum_results, key=lambda x: x['auc_cusum'])
        summaries['cusum_drift'] = {'best': best_cu['drift_mult'], 'auc': best_cu['auc_cusum']}
        best_overall = max(best_overall, best_cu['auc_cusum'])
        print(f"  CUSUM drift: best={best_cu['drift_mult']}*std AUC={best_cu['auc_cusum']:.4f}")

    improvement = best_overall - baseline_auc
    print(f"\n  Baseline (V3 Track A, default params): AUC={baseline_auc:.4f}")
    print(f"  Best after tuning: AUC={best_overall:.4f}")
    print(f"  Improvement: +{improvement:.4f} ({improvement/baseline_auc*100:.1f}%)")

    report = {
        'experiment': 'hyperparameter_tuning',
        'baseline_auc': baseline_auc,
        'best_tuned_auc': best_overall,
        'improvement': improvement,
        'sweeps': {
            'bin_size': bin_results,
            'window_size': win_results,
            'pca_k': pca_results,
            'wavelet': wavelet_results,
            'sampen_r': sampen_results,
            'cusum_drift': cusum_results,
        },
        'best_params': summaries,
    }
    common.save_report(report, OUT_DIR / 'tuning_report.json')
    return report


if __name__ == '__main__':
    run_tuning()
