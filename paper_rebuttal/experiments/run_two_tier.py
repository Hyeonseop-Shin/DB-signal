#!/usr/bin/env python3
"""Two-tier deployment strategy evaluation for DBSignal RAID paper.

Strategy:
  Tier 1 (Baseline): 46-dim PCA+SPE (k=30) -- captures rare-attack anomalies
  Tier 2 (Ensemble): 0.9*Ch.A_ext(14-dim,k=3) + 0.1*Ch.B -- dominates T1110/T1190/T1213

Combined: flag as anomaly if EITHER tier flags it (OR at respective Max-F1 thresholds).

Goal: show that two-tier gets BOTH high aggregate AUC AND preserved rare-attack TPR.
"""
import sys
import os
import time
import json
import warnings
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, f1_score, roc_curve,
    precision_score, recall_score,
)

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

# ── Paths ────────────────────────────────────────────────────────────────────
OUT_DIR = Path('/workspace/dbsignal/paper_rebuttal/results/two_tier')
OUT_DIR.mkdir(parents=True, exist_ok=True)
BREAKTHROUGH_REPORT = Path('/workspace/dbsignal/results/breakthrough/breakthrough_report.json')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── Label mapping (from features_v3) ─────────────────────────────────────────
LABEL_NAMES = {
    0: 'Normal', 1: 'T1190', 2: 'T1110', 3: 'T1078', 4: 'T1059.004',
    5: 'T1136', 6: 'T1098', 7: 'T1546', 8: 'T1213', 9: 'T1005',
    10: 'T1029', 11: 'T1041', 12: 'T1486', 13: 'T1485', 14: 'T1070',
}
ATTACK_NAMES = {k: v for k, v in LABEL_NAMES.items() if k != 0}

# ── Column lists (from run_evasion.py) ────────────────────────────────────────
LOAD_COLS = [
    'timestamp', 'event_type', 'user', 'thread_id', 'db', 'query',
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received', 'error_code',
    'is_attack', 'mitre_technique',
]

RAW_NUMERIC = ['query_time', 'lock_time', 'rows_examined', 'rows_sent',
               'bytes_sent', 'bytes_received']

CHANNEL_A_EXTENDED_FEATURES = [
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received',
    'is_auth_failure', 'is_connect_failed', 'is_connect', 'is_query',
    'session_length', 'session_pattern',
    'is_dictionary_user', 'has_my010926',
]

DICTIONARY_USERS = {
    'root', 'administrator', 'admin', 'guest', 'mysql', 'dba', 'dbadmin',
    'postgres', 'oracle', 'sa', 'test', 'user', 'backup', 'ftp', 'www',
    'web', 'apache', 'nginx', 'nobody', 'daemon', 'bin', 'sys', 'sync',
    'games', 'man', 'lp', 'mail', 'news', 'uucp', 'proxy', 'list',
    'irc', 'gnats', 'sshd', 'systemd', 'operator', 'adm', 'shutdown',
    'halt', 'reboot', 'service', 'manager', 'supervisor', 'monitor',
    'nagios', 'zabbix', 'cacti', 'snmp', 'tomcat', 'jboss', 'jenkins',
    'git', 'svn', 'deploy', 'release', 'staging', 'production', 'dev',
    'development', 'qa', 'support', 'helpdesk', 'info', 'sales',
    'marketing', 'hr', 'finance', 'accounting', 'audit', 'security',
    'network', 'sysadmin', 'webmaster', 'postmaster',
    'abuse', 'noc', 'tech', 'staff', 'intern', 'temp', 'contractor',
    'vendor', 'partner', 'client', 'customer', 'demo', 'sample',
    'example', 'default', 'anonymous', 'public', 'private', 'shared',
    'common', 'general', 'global', 'local', 'remote', 'external',
    'internal', 'vpn', 'ssl', 'cache', 'cdn', 'dns', 'dhcp',
    'ldap', 'radius', 'kerberos', 'saml', 'oauth',
}


# ══════════════════════════════════════════════════════════════════════════════
# Feature engineering (from run_evasion.py)
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer all features for the multi-channel pipeline."""
    print("  Engineering features...")
    t0 = time.time()

    for col in RAW_NUMERIC:
        df[col] = df[col].fillna(0).astype(np.float64)

    df['is_auth_failure'] = (df['event_type'] == 'AUTH_FAILURE').astype(np.float64)
    df['is_connect_failed'] = (df['event_type'] == 'CONNECT_FAILED').astype(np.float64)
    df['is_connect'] = (df['event_type'] == 'CONNECT').astype(np.float64)
    df['is_query'] = (df['event_type'] == 'QUERY').astype(np.float64)

    session_sizes = df.groupby('thread_id').size()
    df['session_length'] = df['thread_id'].map(session_sizes).fillna(1).astype(np.float64)

    def _session_pattern(grp):
        types = grp['event_type'].tolist()
        if len(types) == 1:
            return 0
        if len(types) == 3 and types == ['CONNECT', 'CONNECT_FAILED', 'AUTH_FAILURE']:
            return 1
        return 2

    session_patterns = df.groupby('thread_id').apply(_session_pattern)
    df['session_pattern'] = df['thread_id'].map(session_patterns).fillna(0).astype(np.float64)

    ts_min = df['timestamp'].min()
    df['ts_sec'] = (df['timestamp'] - ts_min).dt.total_seconds()
    df['bin_10s'] = (df['ts_sec'] // 10).astype(np.int64)

    bin_agg = df.groupby('bin_10s').agg(
        events_10s=('timestamp', 'count'),
        auth_failures_10s=('is_auth_failure', 'sum'),
        connect_failed_10s=('is_connect_failed', 'sum'),
        unique_users_10s=('user', 'nunique'),
    ).reset_index()
    df = df.merge(bin_agg, on='bin_10s', how='left')

    bin_agg_sorted = bin_agg.sort_values('bin_10s').set_index('bin_10s')
    for col in ['events_10s', 'auth_failures_10s', 'connect_failed_10s', 'unique_users_10s']:
        col_60s = col.replace('10s', '60s')
        rolling = bin_agg_sorted[col].rolling(6, min_periods=1).sum()
        bin_agg_sorted[col_60s] = rolling
    cols_60s = ['events_60s', 'auth_failures_60s', 'connect_failed_60s', 'unique_users_60s']
    bin_60s = bin_agg_sorted[cols_60s].reset_index()
    df = df.merge(bin_60s, on='bin_10s', how='left')

    df['is_dictionary_user'] = df['user'].str.lower().isin(DICTIONARY_USERS).astype(np.float64)
    df['has_my010926'] = (df['error_code'] == 'MY-010926').astype(np.float64)

    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.1f}s")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Scoring functions (from run_evasion.py)
# ══════════════════════════════════════════════════════════════════════════════

def score_channel_b(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Score events based on temporal burst and session patterns."""
    af_10s = df['auth_failures_10s'].values.astype(np.float64)
    af_mean = normal_stats.get('auth_failures_10s_mean', 0.5)
    af_std = normal_stats.get('auth_failures_10s_std', 1.0)
    z_af = (af_10s - af_mean) / (af_std + 1e-12)

    ev_10s = df['events_10s'].values.astype(np.float64)
    ev_mean = normal_stats.get('events_10s_mean', 10.0)
    ev_std = normal_stats.get('events_10s_std', 5.0)
    z_ev = (ev_10s - ev_mean) / (ev_std + 1e-12)

    uu_60s = df['unique_users_60s'].values.astype(np.float64)
    uu_mean = normal_stats.get('unique_users_60s_mean', 2.0)
    uu_std = normal_stats.get('unique_users_60s_std', 1.0)
    z_uu = (uu_60s - uu_mean) / (uu_std + 1e-12)

    is_t1110_pattern = (df['session_pattern'].values == 1).astype(np.float64)
    dict_auth = (df['is_dictionary_user'].values * df['is_auth_failure'].values)
    has_err = df['has_my010926'].values.astype(np.float64)

    temporal_z = np.maximum(z_af, z_ev)
    temporal_z = np.maximum(temporal_z, z_uu)
    pattern_score = is_t1110_pattern * 5.0 + dict_auth * 3.0 + has_err * 2.0
    scores = np.maximum(temporal_z, pattern_score)

    return scores


def train_pca_spe(X_normal: np.ndarray, n_components: int = 3) -> dict:
    """Fit PCA on normal data, return model dict for SPE scoring."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_normal)
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_scaled)
    X_proj = pca.transform(X_scaled)
    X_recon = pca.inverse_transform(X_proj)
    spe_normal = np.sum((X_scaled - X_recon) ** 2, axis=1)
    return {
        'scaler': scaler,
        'pca': pca,
        'spe_mean': float(np.mean(spe_normal)),
        'spe_std': float(np.std(spe_normal)),
        'n_components': n_components,
        'explained_variance': float(np.sum(pca.explained_variance_ratio_)),
    }


def score_pca_spe(X: np.ndarray, model: dict) -> np.ndarray:
    """Score events using PCA+SPE model, return z-normalized SPE scores."""
    X_scaled = model['scaler'].transform(X)
    X_proj = model['pca'].transform(X_scaled)
    X_recon = model['pca'].inverse_transform(X_proj)
    spe = np.sum((X_scaled - X_recon) ** 2, axis=1)
    z = (spe - model['spe_mean']) / (model['spe_std'] + 1e-12)
    return z


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation helpers
# ══════════════════════════════════════════════════════════════════════════════

def find_max_f1_threshold(y_true, scores):
    """Find threshold maximising F1 via precision-recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    f1s = 2 * precisions * recalls / (precisions + recalls + 1e-12)
    best_idx = np.argmax(f1s)
    return float(thresholds[best_idx]), float(f1s[best_idx])


def per_attack_stats(predictions, test_labels_arr):
    """Per-attack TPR and counts from binary predictions array."""
    result = {}
    for lbl, name in ATTACK_NAMES.items():
        mask = (test_labels_arr == lbl)
        n = int(mask.sum())
        if n == 0:
            continue
        detected = int(predictions[mask].sum())
        tpr = round(float(detected / n), 4)
        result[name] = {'n_events': n, 'n_detected': detected, 'tpr': tpr}
    return result


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    t_total = time.time()

    print("=" * 70)
    print("TWO-TIER DEPLOYMENT STRATEGY EVALUATION")
    print("=" * 70)

    # ── Load features_v3 data (for Tier 1: Baseline 46-dim PCA+SPE) ──────────
    print("\n[Tier 1] Loading features_v3 data...")
    base = Path('/workspace/dbsignal/data/features_v3')
    train_feats = np.load(base / 'train_features.npy', mmap_mode='r')
    train_anom = np.load(base / 'train_anomaly_labels.npy')
    test_feats = np.load(base / 'test_features.npy', mmap_mode='r')
    test_anom = np.load(base / 'test_anomaly_labels.npy')
    test_labels = np.load(base / 'test_labels.npy')
    n_test = test_feats.shape[0]
    print(f"  Train: {train_feats.shape}, Test: {test_feats.shape}")
    print(f"  Test anomaly rate: {test_anom.mean():.4f}")

    # ── Tier 1: Baseline 46-dim PCA+SPE (k=30) ──────────────────────────────
    print("\n[Tier 1] Fitting 46-dim PCA (k=30) on normal training data...")
    rng = np.random.RandomState(RANDOM_STATE)
    normal_idx = np.where(train_anom == 0)[0]
    fit_idx = rng.choice(normal_idx, 100_000, replace=False)
    fit_data = np.array(train_feats[fit_idx])

    scaler_base = StandardScaler().fit(fit_data)
    pca_base = PCA(n_components=30, random_state=RANDOM_STATE).fit(scaler_base.transform(fit_data))
    print(f"  PCA explained variance: {pca_base.explained_variance_ratio_.sum():.4f}")

    # Score test set in chunks
    print("[Tier 1] Scoring test set (SPE)...")
    CHUNK = 500_000
    spe_baseline = np.zeros(n_test, dtype=np.float64)
    for start in range(0, n_test, CHUNK):
        end = min(start + CHUNK, n_test)
        X_chunk = np.array(test_feats[start:end])
        X_scaled = scaler_base.transform(X_chunk)
        X_recon = pca_base.inverse_transform(pca_base.transform(X_scaled))
        spe_baseline[start:end] = np.mean((X_scaled - X_recon) ** 2, axis=1)
        print(f"  Scored chunk {start:,}-{end:,}")

    # Find baseline Max-F1 threshold
    baseline_threshold, baseline_f1 = find_max_f1_threshold(test_anom, spe_baseline)
    baseline_auc = roc_auc_score(test_anom, spe_baseline)
    baseline_preds = (spe_baseline >= baseline_threshold).astype(int)
    baseline_fpr = float(baseline_preds[test_anom == 0].mean())
    print(f"  Baseline AUC: {baseline_auc:.6f}")
    print(f"  Baseline Max-F1: {baseline_f1:.4f} at threshold={baseline_threshold:.6f}")
    print(f"  Baseline FPR at Max-F1: {baseline_fpr:.4f}")

    del train_feats, train_anom, fit_data  # free memory

    # ── Tier 2: Ensemble (0.9*Ch.A_ext + 0.1*Ch.B) ──────────────────────────
    # Need to load parquet and engineer features for the ensemble channels
    print("\n[Tier 2] Loading breakthrough report for normal stats...")
    with open(BREAKTHROUGH_REPORT) as f:
        bt_report = json.load(f)
    normal_temporal_stats = bt_report['channels']['B_temporal']['normal_stats']

    print("\n[Tier 2] Loading test parquet for feature engineering...")
    t0 = time.time()
    test_df = pd.read_parquet(
        common.DATA_DIR / 'labeled' / 'test' / 'events.parquet',
        columns=LOAD_COLS,
    )
    test_df['timestamp'] = pd.to_datetime(test_df['timestamp'], utc=True)
    test_df = test_df.sort_values('timestamp').reset_index(drop=True)
    print(f"  Loaded: {len(test_df):,} events in {time.time()-t0:.1f}s")

    # Verify alignment: parquet and features_v3 must have same size
    assert len(test_df) == n_test, (
        f"Parquet ({len(test_df)}) != features_v3 ({n_test}) -- alignment issue"
    )

    test_df = engineer_features(test_df)
    parquet_labels = test_df['is_attack'].astype(int).values
    normal_mask = parquet_labels == 0

    # Train ensemble PCA on parquet train normal data
    print("\n[Tier 2] Loading train normal for Ch.A Extended PCA fitting...")
    t0 = time.time()
    train_cols_no_query = [c for c in LOAD_COLS if c != 'query']
    train_df = pd.read_parquet(
        common.DATA_DIR / 'labeled' / 'train' / 'events.parquet',
        columns=train_cols_no_query,
    )
    train_df['timestamp'] = pd.to_datetime(train_df['timestamp'], utc=True)
    train_df['query'] = None
    train_normal = train_df[train_df['is_attack'] == False].copy()
    train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
    del train_df
    MAX_TRAIN = 2_000_000
    if len(train_normal) > MAX_TRAIN:
        train_normal = train_normal.sample(MAX_TRAIN, random_state=RANDOM_STATE)
        train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
    print(f"  Train normal: {len(train_normal):,} events in {time.time()-t0:.1f}s")

    train_normal = engineer_features(train_normal)

    print("\n[Tier 2] Training Ch.A Extended PCA (14-dim, k=3)...")
    X_train_ext = train_normal[CHANNEL_A_EXTENDED_FEATURES].values.astype(np.float64)
    X_train_ext = np.nan_to_num(X_train_ext, nan=0.0, posinf=0.0, neginf=0.0)
    pca_ext_model = train_pca_spe(X_train_ext, n_components=3)
    print(f"  Explained variance: {pca_ext_model['explained_variance']:.4f}")
    del train_normal, X_train_ext

    print("\n[Tier 2] Computing ensemble scores...")
    X_test_ext = test_df[CHANNEL_A_EXTENDED_FEATURES].values.astype(np.float64)
    X_test_ext = np.nan_to_num(X_test_ext, nan=0.0, posinf=0.0, neginf=0.0)
    z_ext = score_pca_spe(X_test_ext, pca_ext_model)

    z_b = score_channel_b(test_df, normal_temporal_stats)
    z_b_norm = (z_b - np.mean(z_b[normal_mask])) / (np.std(z_b[normal_mask]) + 1e-12)

    ensemble_scores = 0.9 * z_ext + 0.1 * z_b_norm

    # Find ensemble Max-F1 threshold
    ensemble_threshold, ensemble_f1 = find_max_f1_threshold(parquet_labels, ensemble_scores)
    ensemble_auc = roc_auc_score(parquet_labels, ensemble_scores)
    ensemble_preds = (ensemble_scores >= ensemble_threshold).astype(int)
    ensemble_fpr = float(ensemble_preds[normal_mask].mean())
    print(f"  Ensemble AUC: {ensemble_auc:.6f}")
    print(f"  Ensemble Max-F1: {ensemble_f1:.4f} at threshold={ensemble_threshold:.6f}")
    print(f"  Ensemble FPR at Max-F1: {ensemble_fpr:.4f}")

    del test_df, X_test_ext  # free memory

    # ══════════════════════════════════════════════════════════════════════════
    # Alignment check: the features_v3 and parquet test sets are the same
    # events but may differ in order. We use features_v3 labels as the ground
    # truth since both score arrays are computed on the same index order.
    #
    # Baseline uses features_v3 ordering (spe_baseline, test_anom, test_labels).
    # Ensemble uses parquet ordering (ensemble_scores, parquet_labels).
    # Both have n_test events. Verify they agree on label distribution.
    # ══════════════════════════════════════════════════════════════════════════
    print(f"\n[Alignment] features_v3 attack rate: {test_anom.mean():.6f}")
    print(f"[Alignment] parquet attack rate:     {parquet_labels.mean():.6f}")
    print(f"[Alignment] Label agreement:         {(test_anom == parquet_labels).mean():.6f}")

    # Use features_v3 labels (test_anom, test_labels) as ground truth
    y_true = test_anom
    y_labels = test_labels

    # ══════════════════════════════════════════════════════════════════════════
    # Two-tier combined: OR at respective Max-F1 thresholds
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("COMBINED TWO-TIER SYSTEM")
    print("=" * 70)

    combined_preds = np.maximum(baseline_preds, ensemble_preds)  # OR

    combined_f1 = f1_score(y_true, combined_preds)
    combined_precision = precision_score(y_true, combined_preds)
    combined_recall = recall_score(y_true, combined_preds)
    combined_fpr = float(combined_preds[y_true == 0].mean())

    # For combined AUC, use max of the two normalized scores
    # Normalize both score arrays to [0,1] range for fair combination
    def normalize_01(arr):
        lo, hi = arr.min(), arr.max()
        if hi - lo < 1e-12:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    spe_norm = normalize_01(spe_baseline)
    ens_norm = normalize_01(ensemble_scores)
    combined_scores = np.maximum(spe_norm, ens_norm)
    combined_auc = roc_auc_score(y_true, combined_scores)

    print(f"  Combined AUC:       {combined_auc:.6f}")
    print(f"  Combined F1:        {combined_f1:.4f}")
    print(f"  Combined Precision: {combined_precision:.4f}")
    print(f"  Combined Recall:    {combined_recall:.4f}")
    print(f"  Combined FPR:       {combined_fpr:.4f}")

    # ── Per-attack TPR for all three systems ──────────────────────────────────
    print("\n[Per-attack TPR comparison]")
    baseline_pa = per_attack_stats(baseline_preds, y_labels)
    ensemble_pa = per_attack_stats(ensemble_preds, y_labels)
    combined_pa = per_attack_stats(combined_preds, y_labels)

    attack_order = [
        'T1110', 'T1190', 'T1213', 'T1078', 'T1059.004', 'T1136',
        'T1098', 'T1546', 'T1005', 'T1029', 'T1041', 'T1486',
        'T1485', 'T1070',
    ]

    print(f"\n{'Attack':<12} {'N':>8} {'Baseline':>10} {'Ensemble':>10} {'Two-Tier':>10} {'Improve':>10}")
    print("-" * 65)
    baseline_tprs = []
    ensemble_tprs = []
    combined_tprs = []
    for atk in attack_order:
        b = baseline_pa.get(atk, {})
        e = ensemble_pa.get(atk, {})
        c = combined_pa.get(atk, {})
        n = b.get('n_events', e.get('n_events', 0))
        if n == 0:
            continue
        b_tpr = b.get('tpr', 0.0)
        e_tpr = e.get('tpr', 0.0)
        c_tpr = c.get('tpr', 0.0)
        best_single = max(b_tpr, e_tpr)
        improve = c_tpr - best_single
        baseline_tprs.append(b_tpr)
        ensemble_tprs.append(e_tpr)
        combined_tprs.append(c_tpr)
        print(f"{atk:<12} {n:>8} {b_tpr*100:>9.1f}% {e_tpr*100:>9.1f}% "
              f"{c_tpr*100:>9.1f}% {improve*100:>+9.1f}%")

    # Macro-averaged TPR
    macro_baseline = np.mean(baseline_tprs)
    macro_ensemble = np.mean(ensemble_tprs)
    macro_combined = np.mean(combined_tprs)

    print(f"\n{'Macro-TPR':<12} {'':>8} {macro_baseline*100:>9.1f}% "
          f"{macro_ensemble*100:>9.1f}% {macro_combined*100:>9.1f}%")

    # ── Per-attack AUC (using continuous scores) ──────────────────────────────
    print("\n[Per-attack AUC comparison]")
    print(f"\n{'Attack':<12} {'N':>8} {'Baseline':>10} {'Ensemble':>10} {'Two-Tier':>10}")
    print("-" * 55)
    baseline_aucs_pa = {}
    ensemble_aucs_pa = {}
    combined_aucs_pa = {}
    for atk in attack_order:
        lbl = [k for k, v in LABEL_NAMES.items() if v == atk][0]
        mask_atk = (y_labels == lbl)
        mask_norm = (y_labels == 0)
        n_atk = int(mask_atk.sum())
        if n_atk == 0:
            continue
        # Binary: normal=0, this_attack=1
        sub_mask = mask_atk | mask_norm
        sub_y = y_true[sub_mask]
        if sub_y.sum() == 0 or sub_y.sum() == len(sub_y):
            continue
        b_auc = roc_auc_score(sub_y, spe_baseline[sub_mask])
        e_auc = roc_auc_score(sub_y, ensemble_scores[sub_mask])
        c_auc = roc_auc_score(sub_y, combined_scores[sub_mask])
        baseline_aucs_pa[atk] = round(b_auc, 4)
        ensemble_aucs_pa[atk] = round(e_auc, 4)
        combined_aucs_pa[atk] = round(c_auc, 4)
        print(f"{atk:<12} {n_atk:>8} {b_auc:>10.4f} {e_auc:>10.4f} {c_auc:>10.4f}")

    # ── Uniquely detected events analysis ─────────────────────────────────────
    print("\n[Unique detection analysis]")
    only_baseline = (baseline_preds == 1) & (ensemble_preds == 0)
    only_ensemble = (ensemble_preds == 1) & (baseline_preds == 0)
    both_detect = (baseline_preds == 1) & (ensemble_preds == 1)
    neither = (baseline_preds == 0) & (ensemble_preds == 0)

    # Among true attacks
    atk_mask = (y_true == 1)
    n_atk_total = int(atk_mask.sum())
    n_only_base = int((only_baseline & atk_mask).sum())
    n_only_ens = int((only_ensemble & atk_mask).sum())
    n_both = int((both_detect & atk_mask).sum())
    n_neither = int((neither & atk_mask).sum())

    print(f"  Total attacks:           {n_atk_total:>10,}")
    print(f"  Detected by both:        {n_both:>10,} ({n_both/n_atk_total*100:.1f}%)")
    print(f"  Only baseline detected:  {n_only_base:>10,} ({n_only_base/n_atk_total*100:.1f}%)")
    print(f"  Only ensemble detected:  {n_only_ens:>10,} ({n_only_ens/n_atk_total*100:.1f}%)")
    print(f"  Missed by both:          {n_neither:>10,} ({n_neither/n_atk_total*100:.1f}%)")

    # Per-attack unique detection breakdown
    print(f"\n{'Attack':<12} {'Only-Base':>10} {'Only-Ens':>10} {'Both':>10} {'Missed':>10}")
    print("-" * 55)
    unique_detection = {}
    for atk in attack_order:
        lbl = [k for k, v in LABEL_NAMES.items() if v == atk][0]
        mask_a = (y_labels == lbl)
        n = int(mask_a.sum())
        if n == 0:
            continue
        ob = int((only_baseline & mask_a).sum())
        oe = int((only_ensemble & mask_a).sum())
        bt = int((both_detect & mask_a).sum())
        ms = int((neither & mask_a).sum())
        unique_detection[atk] = {
            'n_events': n,
            'only_baseline': ob,
            'only_ensemble': oe,
            'both': bt,
            'missed': ms,
        }
        print(f"{atk:<12} {ob:>10,} {oe:>10,} {bt:>10,} {ms:>10,}")

    # ── False positive analysis ───────────────────────────────────────────────
    print("\n[False positive analysis]")
    norm_mask = (y_true == 0)
    n_norm_total = int(norm_mask.sum())
    fp_base = int(baseline_preds[norm_mask].sum())
    fp_ens = int(ensemble_preds[norm_mask].sum())
    fp_combined = int(combined_preds[norm_mask].sum())
    fp_only_base = int((only_baseline & norm_mask).sum())
    fp_only_ens = int((only_ensemble & norm_mask).sum())
    fp_both = int((both_detect & norm_mask).sum())

    print(f"  Total normals:       {n_norm_total:>10,}")
    print(f"  FP baseline:         {fp_base:>10,} ({fp_base/n_norm_total*100:.2f}%)")
    print(f"  FP ensemble:         {fp_ens:>10,} ({fp_ens/n_norm_total*100:.2f}%)")
    print(f"  FP combined (OR):    {fp_combined:>10,} ({fp_combined/n_norm_total*100:.2f}%)")
    print(f"  FP only baseline:    {fp_only_base:>10,}")
    print(f"  FP only ensemble:    {fp_only_ens:>10,}")
    print(f"  FP both:             {fp_both:>10,}")

    # ══════════════════════════════════════════════════════════════════════════
    # Build report
    # ══════════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t_total

    report = {
        'experiment': 'Two-Tier Deployment Strategy',
        'description': (
            'Tier 1 (Baseline 46-dim PCA+SPE k=30) handles rare-attack detection; '
            'Tier 2 (Ensemble 0.9*ChA_ext + 0.1*ChB) targets dominant T1110/T1190/T1213. '
            'Combined = OR at respective Max-F1 thresholds.'
        ),
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'elapsed_seconds': round(elapsed, 1),
        'data': {
            'n_test': int(n_test),
            'n_normal': int((y_true == 0).sum()),
            'n_attack': int((y_true == 1).sum()),
            'label_alignment': round(float((test_anom == parquet_labels).mean()), 6),
        },
        'tier1_baseline': {
            'model': '46-dim PCA+SPE (k=30)',
            'auc': round(baseline_auc, 6),
            'max_f1': round(baseline_f1, 4),
            'threshold': round(baseline_threshold, 6),
            'fpr_at_maxf1': round(baseline_fpr, 4),
            'per_attack_tpr': baseline_pa,
            'macro_tpr': round(macro_baseline, 4),
        },
        'tier2_ensemble': {
            'model': '0.9*ChA_ext(14-dim,k=3) + 0.1*ChB',
            'auc': round(ensemble_auc, 6),
            'max_f1': round(ensemble_f1, 4),
            'threshold': round(ensemble_threshold, 6),
            'fpr_at_maxf1': round(ensemble_fpr, 4),
            'per_attack_tpr': ensemble_pa,
            'macro_tpr': round(macro_ensemble, 4),
        },
        'combined_two_tier': {
            'method': 'OR at respective Max-F1 thresholds',
            'auc': round(combined_auc, 6),
            'f1': round(combined_f1, 4),
            'precision': round(combined_precision, 4),
            'recall': round(combined_recall, 4),
            'fpr': round(combined_fpr, 4),
            'per_attack_tpr': combined_pa,
            'macro_tpr': round(macro_combined, 4),
        },
        'per_attack_auc': {
            'baseline': baseline_aucs_pa,
            'ensemble': ensemble_aucs_pa,
            'combined': combined_aucs_pa,
        },
        'unique_detection': unique_detection,
        'false_positives': {
            'n_normal': n_norm_total,
            'fp_baseline': fp_base,
            'fp_ensemble': fp_ens,
            'fp_combined': fp_combined,
            'fpr_baseline': round(fp_base / n_norm_total, 6),
            'fpr_ensemble': round(fp_ens / n_norm_total, 6),
            'fpr_combined': round(fp_combined / n_norm_total, 6),
        },
        'summary': {
            'baseline_auc': round(baseline_auc, 4),
            'ensemble_auc': round(ensemble_auc, 4),
            'combined_auc': round(combined_auc, 4),
            'baseline_macro_tpr': round(macro_baseline, 4),
            'ensemble_macro_tpr': round(macro_ensemble, 4),
            'combined_macro_tpr': round(macro_combined, 4),
            'auc_improvement_over_baseline': round(combined_auc - baseline_auc, 4),
            'auc_improvement_over_ensemble': round(combined_auc - ensemble_auc, 4),
            'macro_tpr_improvement_over_baseline': round(macro_combined - macro_baseline, 4),
            'macro_tpr_improvement_over_ensemble': round(macro_combined - macro_ensemble, 4),
        },
    }

    report_path = OUT_DIR / 'two_tier_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, cls=NpEncoder)
    print(f"\n[Report] Saved: {report_path}")

    # ══════════════════════════════════════════════════════════════════════════
    # Plots
    # ══════════════════════════════════════════════════════════════════════════

    # -- Plot 1: Per-attack TPR comparison bar chart --
    fig, ax = plt.subplots(figsize=(16, 6))
    x = np.arange(len(attack_order))
    width = 0.25

    b_vals = [baseline_pa.get(a, {}).get('tpr', 0) * 100 for a in attack_order]
    e_vals = [ensemble_pa.get(a, {}).get('tpr', 0) * 100 for a in attack_order]
    c_vals = [combined_pa.get(a, {}).get('tpr', 0) * 100 for a in attack_order]

    bars1 = ax.bar(x - width, b_vals, width, label='Baseline (46-dim)', color='#2196F3', alpha=0.85)
    bars2 = ax.bar(x, e_vals, width, label='Ensemble (A+B)', color='#FF9800', alpha=0.85)
    bars3 = ax.bar(x + width, c_vals, width, label='Two-Tier (OR)', color='#4CAF50', alpha=0.85)

    ax.set_ylabel('TPR (%)')
    ax.set_title('Per-Attack TPR: Baseline vs Ensemble vs Two-Tier Combined')
    ax.set_xticks(x)
    ax.set_xticklabels(attack_order, rotation=45, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 110)
    ax.axhline(50, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                        f'{h:.0f}', ha='center', va='bottom', fontsize=6)

    plt.tight_layout()
    fig.savefig(OUT_DIR / 'per_attack_tpr_comparison.png', dpi=150)
    plt.close(fig)
    print("  Saved per_attack_tpr_comparison.png")

    # -- Plot 2: Aggregate metrics comparison --
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    systems = ['Baseline\n(46-dim)', 'Ensemble\n(A+B)', 'Two-Tier\n(OR)']
    colors = ['#2196F3', '#FF9800', '#4CAF50']

    # AUC
    ax = axes[0]
    aucs = [baseline_auc, ensemble_auc, combined_auc]
    bars = ax.bar(systems, aucs, color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    ax.set_ylim(0.85, 1.01)
    ax.set_ylabel('AUC-ROC')
    ax.set_title('Aggregate AUC-ROC')

    # Macro-TPR
    ax = axes[1]
    mtprs = [macro_baseline, macro_ensemble, macro_combined]
    bars = ax.bar(systems, [m * 100 for m in mtprs], color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, mtprs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 100 + 0.5,
                f'{val*100:.1f}%', ha='center', va='bottom', fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Macro-TPR (%)')
    ax.set_title('Macro-Averaged TPR\n(equal weight per attack type)')

    # F1 / FPR
    ax = axes[2]
    f1s = [baseline_f1, ensemble_f1, combined_f1]
    bars = ax.bar(systems, f1s, color=colors, alpha=0.85, width=0.5)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('F1 Score')
    ax.set_title('F1 Score')

    plt.tight_layout()
    fig.savefig(OUT_DIR / 'aggregate_metrics.png', dpi=150)
    plt.close(fig)
    print("  Saved aggregate_metrics.png")

    # -- Plot 3: Venn-style detection overlap --
    fig, ax = plt.subplots(figsize=(8, 6))
    categories = ['Both detect', 'Only Baseline', 'Only Ensemble', 'Missed']
    counts = [n_both, n_only_base, n_only_ens, n_neither]
    pcts = [c / n_atk_total * 100 for c in counts]
    colors_venn = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
    bars = ax.barh(categories, pcts, color=colors_venn, alpha=0.85)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{cnt:,} ({pct:.1f}%)', va='center', fontsize=10)
    ax.set_xlabel('% of attack events')
    ax.set_title('Attack Detection Overlap: Baseline vs Ensemble')
    ax.set_xlim(0, max(pcts) * 1.3)
    plt.tight_layout()
    fig.savefig(OUT_DIR / 'detection_overlap.png', dpi=150)
    plt.close(fig)
    print("  Saved detection_overlap.png")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("TWO-TIER EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  {'Metric':<25} {'Baseline':>12} {'Ensemble':>12} {'Two-Tier':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'AUC-ROC':<25} {baseline_auc:>12.4f} {ensemble_auc:>12.4f} {combined_auc:>12.4f}")
    print(f"  {'Max-F1':<25} {baseline_f1:>12.4f} {ensemble_f1:>12.4f} {combined_f1:>12.4f}")
    print(f"  {'Macro-TPR':<25} {macro_baseline*100:>11.1f}% {macro_ensemble*100:>11.1f}% {macro_combined*100:>11.1f}%")
    print(f"  {'FPR':<25} {baseline_fpr*100:>11.2f}% {ensemble_fpr*100:>11.2f}% {combined_fpr*100:>11.2f}%")
    print(f"\n  Total elapsed: {elapsed:.1f}s")
    print(f"  Output dir: {OUT_DIR}")


if __name__ == '__main__':
    main()
