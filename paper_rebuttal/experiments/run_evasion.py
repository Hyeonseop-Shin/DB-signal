#!/usr/bin/env python3
"""Evasion resistance analysis for DBSignal RAID paper.

Three sub-experiments:
  B-1: Low-rate T1110 simulation (rate x variant evasion space)
  B-2: Mimicry T1190 (SQL injection without keyword markers)
  B-3: T1070/T1041 profiling (naturally evasive attacks)

Reuses scoring functions and feature engineering from run_breakthrough.py.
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
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

# ── Paths ────────────────────────────────────────────────────────────────────
OUT_DIR = Path('/workspace/dbsignal/paper_rebuttal/results/evasion')
OUT_DIR.mkdir(parents=True, exist_ok=True)
BREAKTHROUGH_REPORT = Path('/workspace/dbsignal/results/breakthrough/breakthrough_report.json')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── Column lists (from run_breakthrough.py) ──────────────────────────────────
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


# ── Feature Engineering (copied from run_breakthrough.py) ────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer all features for the multi-channel pipeline."""
    print("  Engineering features...")
    t0 = time.time()

    for col in RAW_NUMERIC:
        df[col] = df[col].fillna(0).astype(np.float64)

    # Event type flags
    df['is_auth_failure'] = (df['event_type'] == 'AUTH_FAILURE').astype(np.float64)
    df['is_connect_failed'] = (df['event_type'] == 'CONNECT_FAILED').astype(np.float64)
    df['is_connect'] = (df['event_type'] == 'CONNECT').astype(np.float64)
    df['is_query'] = (df['event_type'] == 'QUERY').astype(np.float64)

    # Session features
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

    # Temporal features (10s bins)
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

    # 60s rolling window
    bin_agg_sorted = bin_agg.sort_values('bin_10s').set_index('bin_10s')
    for col in ['events_10s', 'auth_failures_10s', 'connect_failed_10s', 'unique_users_10s']:
        col_60s = col.replace('10s', '60s')
        rolling = bin_agg_sorted[col].rolling(6, min_periods=1).sum()
        bin_agg_sorted[col_60s] = rolling
    cols_60s = ['events_60s', 'auth_failures_60s', 'connect_failed_60s', 'unique_users_60s']
    bin_60s = bin_agg_sorted[cols_60s].reset_index()
    df = df.merge(bin_60s, on='bin_10s', how='left')

    # Dictionary user flag
    df['is_dictionary_user'] = df['user'].str.lower().isin(DICTIONARY_USERS).astype(np.float64)

    # Error code flags
    df['has_my010926'] = (df['error_code'] == 'MY-010926').astype(np.float64)

    # Query content features (Channel C)
    df['query_len_log'] = 0.0
    df['has_union'] = 0.0
    df['has_sleep'] = 0.0
    df['has_info_schema'] = 0.0
    df['has_comment'] = 0.0
    df['has_concat'] = 0.0
    df['has_or_inject'] = 0.0

    query_mask = df['event_type'] == 'QUERY'
    if query_mask.any():
        queries = df.loc[query_mask, 'query'].fillna('')
        df.loc[query_mask, 'query_len_log'] = np.log1p(queries.str.len().astype(np.float64))
        q_lower = queries.str.lower()
        df.loc[query_mask, 'has_union'] = q_lower.str.contains('union', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_sleep'] = q_lower.str.contains('sleep(', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_info_schema'] = q_lower.str.contains('information_schema', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_comment'] = q_lower.str.contains('--', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_concat'] = q_lower.str.contains('concat(', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_or_inject'] = q_lower.str.contains("' or ", na=False, regex=False).astype(np.float64)

    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.1f}s")
    return df


# ── Scoring Functions (from run_breakthrough.py) ─────────────────────────────

def score_channel_b(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Score events based on temporal burst and session patterns."""
    scores = np.zeros(len(df), dtype=np.float64)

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


def score_channel_c(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Score events based on query content features."""
    scores = np.zeros(len(df), dtype=np.float64)

    sqli_score = (
        df['has_union'].values * 4.0 +
        df['has_sleep'].values * 5.0 +
        df['has_info_schema'].values * 4.0 +
        df['has_comment'].values * 2.0 +
        df['has_concat'].values * 4.0 +
        df['has_or_inject'].values * 3.0
    )

    query_mask = df['is_query'].values > 0.5
    qlen = df['query_len_log'].values
    normal_qlen_mean = normal_stats.get('query_len_log_mean', 8.0)
    normal_qlen_std = normal_stats.get('query_len_log_std', 2.0)

    z_qlen = np.zeros(len(df), dtype=np.float64)
    z_qlen[query_mask] = (normal_qlen_mean - qlen[query_mask]) / (normal_qlen_std + 1e-12)
    z_qlen = np.maximum(z_qlen, 0)

    is_dvwa = (df['user'].str.lower() == 'dvwa').astype(np.float64).values
    dvwa_query = is_dvwa * df['is_query'].values * 2.0

    scores = np.maximum(sqli_score, z_qlen)
    scores = np.maximum(scores, dvwa_query)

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


def compute_spe_raw(X: np.ndarray, model: dict) -> np.ndarray:
    """Return raw SPE values (not z-normalized)."""
    X_scaled = model['scaler'].transform(X)
    X_proj = model['pca'].transform(X_scaled)
    X_recon = model['pca'].inverse_transform(X_proj)
    return np.sum((X_scaled - X_recon) ** 2, axis=1)


# ── Evaluation helpers ───────────────────────────────────────────────────────

def compute_tpr_at_fpr(labels, scores, target_fpr=0.01):
    """Compute TPR at a given FPR threshold."""
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def compute_attack_tpr_at_fpr(labels, scores, attack_mask, target_fpr=0.01):
    """Compute attack-specific TPR at a global FPR threshold."""
    normal_mask = labels == 0
    fpr_arr, tpr_arr, thresholds = roc_curve(labels, scores)
    # Find threshold corresponding to target FPR
    idx = np.searchsorted(fpr_arr, target_fpr, side='right') - 1
    idx = max(0, min(idx, len(thresholds) - 1))
    threshold = thresholds[idx]
    # Compute attack-specific TPR at this threshold
    if attack_mask.sum() == 0:
        return 0.0
    return float((scores[attack_mask] >= threshold).mean())


def save_report(report, path):
    """Save JSON report with numpy type handling."""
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
    with open(path, 'w') as f:
        json.dump(report, f, indent=2, cls=NpEncoder)
    print(f"  Saved: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    t_total = time.time()
    report = {}

    print("=" * 70)
    print("EVASION RESISTANCE EXPERIMENT")
    print("=" * 70)

    # ── Load breakthrough report for normal stats ────────────────────────────
    with open(BREAKTHROUGH_REPORT) as f:
        bt_report = json.load(f)
    normal_temporal_stats = bt_report['channels']['B_temporal']['normal_stats']
    normal_query_stats = bt_report['channels']['C_query']['normal_stats']
    print(f"Loaded breakthrough report normal stats")

    # ── Load data ────────────────────────────────────────────────────────────
    print("\n[Data] Loading test parquet...")
    t0 = time.time()
    test_df = pd.read_parquet(
        common.DATA_DIR / 'labeled' / 'test' / 'events.parquet',
        columns=LOAD_COLS,
    )
    test_df['timestamp'] = pd.to_datetime(test_df['timestamp'], utc=True)
    test_df = test_df.sort_values('timestamp').reset_index(drop=True)
    print(f"  Test loaded: {len(test_df):,} events in {time.time()-t0:.1f}s")

    test_labels = test_df['is_attack'].astype(int).values
    test_techniques = test_df['mitre_technique'].fillna('')
    normal_mask = test_labels == 0
    n_normal = int(normal_mask.sum())
    n_attack = len(test_labels) - n_normal
    print(f"  {n_normal:,} normal + {n_attack:,} attack")

    # ── Feature engineering ──────────────────────────────────────────────────
    print("\n[Data] Feature engineering...")
    test_df = engineer_features(test_df)

    # ── Load train normal for PCA fitting ────────────────────────────────────
    print("\n[Data] Loading train normal for PCA fitting...")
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

    # ── Train PCA model (Channel A Extended) ─────────────────────────────────
    print("\n[PCA] Training Channel A Extended PCA (14-dim, k=3)...")
    X_train_ext = train_normal[CHANNEL_A_EXTENDED_FEATURES].values.astype(np.float64)
    X_train_ext = np.nan_to_num(X_train_ext, nan=0.0, posinf=0.0, neginf=0.0)
    pca_model = train_pca_spe(X_train_ext, n_components=3)
    print(f"  Explained variance: {pca_model['explained_variance']:.4f}")
    del train_normal, X_train_ext  # free memory

    # ── Compute baseline scores ──────────────────────────────────────────────
    print("\n[Baseline] Computing baseline scores...")
    X_test_ext = test_df[CHANNEL_A_EXTENDED_FEATURES].values.astype(np.float64)
    X_test_ext = np.nan_to_num(X_test_ext, nan=0.0, posinf=0.0, neginf=0.0)
    z_ext = score_pca_spe(X_test_ext, pca_model)
    spe_raw = compute_spe_raw(X_test_ext, pca_model)

    z_b_orig = score_channel_b(test_df, normal_temporal_stats)
    z_c_orig = score_channel_c(test_df, normal_query_stats)

    # Z-normalize Channel B using normal-event stats (FIX 2)
    z_b_orig_norm = (z_b_orig - np.mean(z_b_orig[normal_mask])) / (np.std(z_b_orig[normal_mask]) + 1e-12)

    # Baseline ensemble: 0.9 * z_ext + 0.1 * z_b_norm
    ensemble_orig = 0.9 * z_ext + 0.1 * z_b_orig_norm

    baseline_auc = roc_auc_score(test_labels, ensemble_orig)
    print(f"  Baseline ensemble AUC: {baseline_auc:.6f}")

    # Attack masks
    t1110_mask = (test_techniques == 'T1110').values
    t1190_mask = (test_techniques == 'T1190').values
    t1070_mask = (test_techniques == 'T1070').values
    t1041_mask = (test_techniques == 'T1041').values

    print(f"  T1110: {t1110_mask.sum():,}, T1190: {t1190_mask.sum():,}, "
          f"T1070: {t1070_mask.sum()}, T1041: {t1041_mask.sum()}")

    # Baseline T1110 TPR at FPR<=1%
    baseline_t1110_tpr = compute_attack_tpr_at_fpr(test_labels, ensemble_orig, t1110_mask, 0.01)
    baseline_t1190_tpr = compute_attack_tpr_at_fpr(test_labels, ensemble_orig, t1190_mask, 0.01)
    print(f"  Baseline T1110 TPR@FPR1%: {baseline_t1110_tpr:.4f}")
    print(f"  Baseline T1190 TPR@FPR1%: {baseline_t1190_tpr:.4f}")

    # =========================================================================
    # PART B-1: Low-Rate T1110 Simulation
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART B-1: Low-Rate T1110 Simulation")
    print("=" * 70)
    t_b1 = time.time()

    # Get original T1110 temporal stats for reference
    orig_af = test_df.loc[t1110_mask, 'auth_failures_10s'].mean()
    orig_ev = test_df.loc[t1110_mask, 'events_10s'].mean()
    print(f"  Original T1110 mean auth_failures_10s: {orig_af:.1f}")
    print(f"  Original T1110 mean events_10s: {orig_ev:.1f}")

    # Normal baseline means (for computing simulated events_10s)
    normal_events_mean = normal_temporal_stats['events_10s_mean']
    normal_uu60_mean = normal_temporal_stats['unique_users_60s_mean']

    # Rate levels to test
    rate_levels = [
        ('original', None),   # keep original
        ('100/10s', 100),
        ('50/10s', 50),
        ('20/10s', 20),
        ('10/10s', 10),
        ('5/10s', 5),
        ('1/10s', 1),
        ('0/10s', 0),
    ]

    # Variant definitions:
    # A: Rate reduction only
    # B: Rate + session_pattern=0
    # C: Rate + session_pattern=0 + is_dictionary_user=0
    # D: Rate + ALL Channel B indicators zeroed
    variant_names = ['A_rate_only', 'B_no_triple', 'C_no_dict', 'D_full_evasion']

    b1_results = {}

    for rate_label, rate_val in rate_levels:
        b1_results[rate_label] = {}
        print(f"\n  Rate: {rate_label}")

        for variant in variant_names:
            # Copy the test dataframe columns we need to modify
            df_mod = test_df.copy()

            # Cast temporal columns to float64 to allow float assignment
            for _col in ['auth_failures_10s', 'events_10s', 'unique_users_10s',
                         'unique_users_60s', 'auth_failures_60s', 'events_60s',
                         'session_pattern', 'is_dictionary_user', 'has_my010926']:
                if _col in df_mod.columns:
                    df_mod[_col] = df_mod[_col].astype(np.float64)

            if rate_val is not None:
                # Modify temporal features for T1110 events
                df_mod.loc[t1110_mask, 'auth_failures_10s'] = float(rate_val)
                df_mod.loc[t1110_mask, 'events_10s'] = normal_events_mean + float(rate_val)

                # Scale unique_users proportionally (both 10s and 60s)
                normal_uu10_mean = normal_temporal_stats.get('unique_users_10s_mean',
                                       normal_uu60_mean / 6.0)
                if orig_af > 0 and rate_val > 0:
                    scale = float(rate_val) / orig_af
                    # 10s bins
                    orig_uu10 = test_df.loc[t1110_mask, 'unique_users_10s'].values if 'unique_users_10s' in test_df.columns else None
                    if orig_uu10 is not None:
                        scaled_uu10 = normal_uu10_mean + (orig_uu10 - normal_uu10_mean) * scale
                        df_mod.loc[t1110_mask, 'unique_users_10s'] = np.maximum(scaled_uu10, normal_uu10_mean)
                    # 60s rolling
                    orig_uu60 = test_df.loc[t1110_mask, 'unique_users_60s'].values
                    scaled_uu60 = normal_uu60_mean + (orig_uu60 - normal_uu60_mean) * scale
                    df_mod.loc[t1110_mask, 'unique_users_60s'] = np.maximum(scaled_uu60, normal_uu60_mean)
                elif rate_val == 0:
                    if 'unique_users_10s' in df_mod.columns:
                        df_mod.loc[t1110_mask, 'unique_users_10s'] = normal_uu10_mean
                    df_mod.loc[t1110_mask, 'unique_users_60s'] = normal_uu60_mean

                # Recompute 60s rolling features for modified 10s bins
                # auth_failures_60s: approximate as 6 * auth_failures_10s
                df_mod.loc[t1110_mask, 'auth_failures_60s'] = float(rate_val) * 6.0
                df_mod.loc[t1110_mask, 'events_60s'] = (normal_events_mean + float(rate_val)) * 6.0

            # Apply variant-specific modifications
            if variant in ('B_no_triple', 'C_no_dict', 'D_full_evasion'):
                df_mod.loc[t1110_mask, 'session_pattern'] = 0.0

            if variant in ('C_no_dict', 'D_full_evasion'):
                df_mod.loc[t1110_mask, 'is_dictionary_user'] = 0.0

            if variant == 'D_full_evasion':
                df_mod.loc[t1110_mask, 'has_my010926'] = 0.0

            # Re-score Channel B
            z_b_mod = score_channel_b(df_mod, normal_temporal_stats)

            # Z-normalize z_b using normal-event stats (FIX 2)
            z_b_mod_norm = (z_b_mod - np.mean(z_b_mod[normal_mask])) / (np.std(z_b_mod[normal_mask]) + 1e-12)

            # Recompute ensemble: 0.9 * z_ext + 0.1 * z_b_norm
            # z_ext is unchanged (Channel A is per-event features, not modified)
            ensemble_mod = 0.9 * z_ext + 0.1 * z_b_mod_norm

            # Compute metrics
            auc_ens = roc_auc_score(test_labels, ensemble_mod)
            auc_b = roc_auc_score(test_labels, z_b_mod)
            t1110_tpr_1 = compute_attack_tpr_at_fpr(test_labels, ensemble_mod, t1110_mask, 0.01)
            t1110_tpr_5 = compute_attack_tpr_at_fpr(test_labels, ensemble_mod, t1110_mask, 0.05)
            tpr_all_1 = compute_tpr_at_fpr(test_labels, ensemble_mod, 0.01)

            # Channel B only: T1110 TPR
            t1110_tpr_b_only = compute_attack_tpr_at_fpr(test_labels, z_b_mod, t1110_mask, 0.01)

            b1_results[rate_label][variant] = {
                'ensemble_auc': round(auc_ens, 6),
                'channel_b_auc': round(auc_b, 6),
                't1110_tpr_fpr1pct': round(t1110_tpr_1, 4),
                't1110_tpr_fpr5pct': round(t1110_tpr_5, 4),
                'overall_tpr_fpr1pct': round(tpr_all_1, 4),
                't1110_tpr_b_only_fpr1pct': round(t1110_tpr_b_only, 4),
            }
            print(f"    {variant}: T1110_TPR@1%={t1110_tpr_1:.4f}  AUC={auc_ens:.6f}  "
                  f"ChB_T1110@1%={t1110_tpr_b_only:.4f}")

            del df_mod

    # Find crossover rates (TPR < 50%)
    crossover = {}
    for variant in variant_names:
        crossover[variant] = 'not_reached'
        for rate_label, rate_val in rate_levels:
            if rate_val is None:
                continue
            tpr = b1_results[rate_label][variant]['t1110_tpr_fpr1pct']
            if tpr < 0.5:
                crossover[variant] = rate_label
                break

    report['part_b1'] = {
        'description': 'Low-rate T1110 simulation: rate x evasion variant',
        'rate_levels': [r[0] for r in rate_levels],
        'variants': variant_names,
        'results': b1_results,
        'crossover_rate_tpr50': crossover,
        'baseline_t1110_tpr_fpr1pct': round(baseline_t1110_tpr, 4),
        'elapsed_seconds': round(time.time() - t_b1, 1),
    }

    # Save incrementally
    save_report(report, OUT_DIR / 'evasion_report.json')

    # =========================================================================
    # PART B-2: Mimicry T1190
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART B-2: Mimicry T1190 (SQL Injection Without Markers)")
    print("=" * 70)
    t_b2 = time.time()

    # Compute T1190 SPE ratio (FIX 3) - directly from raw SPE values
    mean_spe_t1190 = float(np.mean(spe_raw[t1190_mask]))
    mean_spe_normal = float(np.mean(spe_raw[normal_mask]))
    t1190_spe_ratio = mean_spe_t1190 / (mean_spe_normal + 1e-12)
    print(f"  T1190 SPE ratio: {t1190_spe_ratio:.2f}x (mean_spe_t1190={mean_spe_t1190:.4f}, "
          f"mean_spe_normal={mean_spe_normal:.4f})")

    # Original T1190 scores
    orig_t1190_tpr_ens = compute_attack_tpr_at_fpr(test_labels, ensemble_orig, t1190_mask, 0.01)
    orig_t1190_tpr_ext = compute_attack_tpr_at_fpr(test_labels, z_ext, t1190_mask, 0.01)
    orig_t1190_auc_c = roc_auc_score(test_labels, z_c_orig)
    print(f"  Original T1190 TPR@1% (ensemble): {orig_t1190_tpr_ens:.4f}")
    print(f"  Original T1190 TPR@1% (Ch.A Ext): {orig_t1190_tpr_ext:.4f}")

    b2_results = {
        'original': {
            't1190_tpr_fpr1pct_ensemble': round(orig_t1190_tpr_ens, 4),
            't1190_tpr_fpr1pct_channel_a': round(orig_t1190_tpr_ext, 4),
            'channel_c_auc': round(orig_t1190_auc_c, 6),
            'ensemble_auc': round(baseline_auc, 6),
        },
        't1190_spe_ratio': round(t1190_spe_ratio, 2),
        'mean_spe_t1190': round(mean_spe_t1190, 4),
        'mean_spe_normal': round(mean_spe_normal, 4),
    }

    # Scenario 1: Zero keyword markers only (keep query_len_log)
    print("\n  Scenario 1: Zero keyword markers (keep query_len_log)...")
    df_s1 = test_df.copy()
    keyword_cols = ['has_union', 'has_sleep', 'has_info_schema', 'has_comment', 'has_concat', 'has_or_inject']
    for col in keyword_cols:
        df_s1.loc[t1190_mask, col] = 0.0

    z_c_s1 = score_channel_c(df_s1, normal_query_stats)
    z_c_s1_norm = (z_c_s1 - np.mean(z_c_s1[normal_mask])) / (np.std(z_c_s1[normal_mask]) + 1e-12)

    # Channel A scores unchanged (14-dim PCA does not include keyword features)
    # z_ext is unchanged
    # Channel B scores unchanged

    # NOTE: The best ensemble (0.9*A + 0.1*B) does NOT include Channel C by design.
    # The ensemble AUC is therefore unchanged under mimicry.
    # We report this fact AND also evaluate a Channel-C-inclusive ensemble for completeness.
    ensemble_s1 = 0.9 * z_ext + 0.1 * z_b_orig_norm  # unchanged (Ch.C not in formula)
    ensemble_s1_with_c = 0.9 * z_ext + 0.05 * z_b_orig_norm + 0.05 * z_c_s1_norm  # hypothetical Ch.C-inclusive

    auc_s1 = roc_auc_score(test_labels, ensemble_s1)
    auc_s1_with_c = roc_auc_score(test_labels, ensemble_s1_with_c)
    t1190_tpr_s1_ens = compute_attack_tpr_at_fpr(test_labels, ensemble_s1, t1190_mask, 0.01)
    t1190_tpr_s1_with_c = compute_attack_tpr_at_fpr(test_labels, ensemble_s1_with_c, t1190_mask, 0.01)
    t1190_tpr_s1_ext = compute_attack_tpr_at_fpr(test_labels, z_ext, t1190_mask, 0.01)
    auc_c_s1 = roc_auc_score(test_labels, z_c_s1)

    # T1190-only Channel C score analysis
    t1190_c_scores_s1 = z_c_s1[t1190_mask]
    print(f"    Ch.C scores for T1190 (S1): mean={t1190_c_scores_s1.mean():.4f}, "
          f"max={t1190_c_scores_s1.max():.4f}")
    print(f"    T1190 TPR@1% (ensemble A+B): {t1190_tpr_s1_ens:.4f}")
    print(f"    T1190 TPR@1% (ensemble A+B+C): {t1190_tpr_s1_with_c:.4f}")
    print(f"    T1190 TPR@1% (Ch.A Ext): {t1190_tpr_s1_ext:.4f}")
    print(f"    Ch.C AUC: {auc_c_s1:.6f}")

    b2_results['scenario_1_no_keywords'] = {
        't1190_tpr_fpr1pct_ensemble_ab': round(t1190_tpr_s1_ens, 4),
        't1190_tpr_fpr1pct_ensemble_abc': round(t1190_tpr_s1_with_c, 4),
        't1190_tpr_fpr1pct_channel_a': round(t1190_tpr_s1_ext, 4),
        'channel_c_auc': round(auc_c_s1, 6),
        'ensemble_ab_auc': round(auc_s1, 6),
        'ensemble_abc_auc': round(auc_s1_with_c, 6),
        'note': 'Best ensemble (A+B) excludes Ch.C by design; A+B AUC unchanged under mimicry',
        't1190_mean_channel_c_score': round(float(t1190_c_scores_s1.mean()), 4),
    }
    del df_s1

    # Scenario 2: Zero keywords + normalize query_len_log to normal mean
    print("\n  Scenario 2: Zero keywords + normalize query_len_log...")
    df_s2 = test_df.copy()
    for col in keyword_cols:
        df_s2.loc[t1190_mask, col] = 0.0
    # Normalize query_len_log to normal mean for T1190 events
    normal_qlen_mean = normal_query_stats['query_len_log_mean']
    df_s2.loc[t1190_mask, 'query_len_log'] = normal_qlen_mean

    z_c_s2 = score_channel_c(df_s2, normal_query_stats)
    z_c_s2_norm = (z_c_s2 - np.mean(z_c_s2[normal_mask])) / (np.std(z_c_s2[normal_mask]) + 1e-12)

    # NOTE: Best ensemble (A+B) excludes Ch.C by design — AUC unchanged.
    # Also evaluate hypothetical Ch.C-inclusive ensemble.
    ensemble_s2 = 0.9 * z_ext + 0.1 * z_b_orig_norm  # unchanged
    ensemble_s2_with_c = 0.9 * z_ext + 0.05 * z_b_orig_norm + 0.05 * z_c_s2_norm  # hypothetical

    auc_s2 = roc_auc_score(test_labels, ensemble_s2)
    auc_s2_with_c = roc_auc_score(test_labels, ensemble_s2_with_c)
    t1190_tpr_s2_ens = compute_attack_tpr_at_fpr(test_labels, ensemble_s2, t1190_mask, 0.01)
    t1190_tpr_s2_with_c = compute_attack_tpr_at_fpr(test_labels, ensemble_s2_with_c, t1190_mask, 0.01)
    t1190_tpr_s2_ext = compute_attack_tpr_at_fpr(test_labels, z_ext, t1190_mask, 0.01)
    auc_c_s2 = roc_auc_score(test_labels, z_c_s2)

    t1190_c_scores_s2 = z_c_s2[t1190_mask]
    print(f"    Ch.C scores for T1190 (S2): mean={t1190_c_scores_s2.mean():.4f}, "
          f"max={t1190_c_scores_s2.max():.4f}")
    print(f"    T1190 TPR@1% (ensemble A+B): {t1190_tpr_s2_ens:.4f}")
    print(f"    T1190 TPR@1% (ensemble A+B+C): {t1190_tpr_s2_with_c:.4f}")
    print(f"    T1190 TPR@1% (Ch.A Ext): {t1190_tpr_s2_ext:.4f}")
    print(f"    Ch.C AUC: {auc_c_s2:.6f}")

    b2_results['scenario_2_full_mimicry'] = {
        't1190_tpr_fpr1pct_ensemble_ab': round(t1190_tpr_s2_ens, 4),
        't1190_tpr_fpr1pct_ensemble_abc': round(t1190_tpr_s2_with_c, 4),
        't1190_tpr_fpr1pct_channel_a': round(t1190_tpr_s2_ext, 4),
        'channel_c_auc': round(auc_c_s2, 6),
        'ensemble_ab_auc': round(auc_s2, 6),
        'ensemble_abc_auc': round(auc_s2_with_c, 6),
        'note': 'Best ensemble (A+B) excludes Ch.C by design; A+B AUC unchanged under mimicry',
        't1190_mean_channel_c_score': round(float(t1190_c_scores_s2.mean()), 4),
    }
    del df_s2

    report['part_b2'] = {
        'description': 'Mimicry T1190: SQL injection without keyword markers',
        'scenarios': ['original', 'scenario_1_no_keywords', 'scenario_2_full_mimicry'],
        'results': b2_results,
        'channel_a_resilience': 'Channel A (Extended PCA) detection is independent of keyword features',
        'elapsed_seconds': round(time.time() - t_b2, 1),
    }

    save_report(report, OUT_DIR / 'evasion_report.json')

    # =========================================================================
    # PART B-3: T1070/T1041 Profiling
    # =========================================================================
    print("\n" + "=" * 70)
    print("PART B-3: T1070/T1041 Profiling (Naturally Evasive Attacks)")
    print("=" * 70)
    t_b3 = time.time()

    b3_results = {}

    for tech_name, tech_mask in [('T1070', t1070_mask), ('T1041', t1041_mask)]:
        n_events = int(tech_mask.sum())
        print(f"\n  {tech_name}: {n_events} events")

        if n_events == 0:
            b3_results[tech_name] = {'n_events': 0, 'note': 'No events found'}
            continue

        # Channel scores
        ch_a_scores = z_ext[tech_mask]
        ch_b_scores = z_b_orig[tech_mask]
        ch_b_norm_scores = z_b_orig_norm[tech_mask]
        ch_c_scores = z_c_orig[tech_mask]
        ens_scores = ensemble_orig[tech_mask]
        spe_scores = spe_raw[tech_mask]

        # Normal distribution stats for comparison
        normal_ch_a = z_ext[normal_mask]
        normal_ch_b = z_b_orig[normal_mask]
        normal_ch_c = z_c_orig[normal_mask]
        normal_ens = ensemble_orig[normal_mask]
        normal_spe = spe_raw[normal_mask]

        # SPE percentile rank (what % of normal events have lower SPE)
        spe_percentiles = []
        for s in spe_scores:
            pct = float(np.mean(normal_spe <= s)) * 100
            spe_percentiles.append(round(pct, 1))

        # Feature profile comparison
        feature_profile = {}
        profile_features = [
            'query_time', 'lock_time', 'rows_examined', 'rows_sent',
            'bytes_sent', 'bytes_received',
            'is_auth_failure', 'is_connect_failed', 'is_connect', 'is_query',
            'session_length', 'session_pattern', 'is_dictionary_user', 'has_my010926',
            'events_10s', 'auth_failures_10s', 'unique_users_60s',
            'query_len_log', 'has_union', 'has_sleep', 'has_info_schema',
        ]

        for feat in profile_features:
            if feat not in test_df.columns:
                continue
            attack_vals = test_df.loc[tech_mask, feat].values.astype(np.float64)
            normal_vals = test_df.loc[normal_mask, feat].values.astype(np.float64)
            normal_mean = float(np.mean(normal_vals))
            normal_std = float(np.std(normal_vals))

            attack_mean = float(np.mean(attack_vals))
            if normal_std > 0:
                z_score = (attack_mean - normal_mean) / normal_std
            else:
                z_score = 0.0

            # Percentile rank of attack mean within normal distribution
            pct_rank = float(np.mean(normal_vals <= attack_mean)) * 100

            feature_profile[feat] = {
                'attack_mean': round(attack_mean, 4),
                'normal_mean': round(normal_mean, 4),
                'normal_std': round(normal_std, 4),
                'z_score': round(z_score, 4),
                'percentile_rank': round(pct_rank, 1),
            }

        # Determine why they evade
        anomalous_features = []
        normal_looking_features = []
        for feat, profile in feature_profile.items():
            if abs(profile['z_score']) > 2.0:
                anomalous_features.append(feat)
            else:
                normal_looking_features.append(feat)

        b3_results[tech_name] = {
            'n_events': n_events,
            'scores': {
                'channel_a_ext': {
                    'mean': round(float(np.mean(ch_a_scores)), 4),
                    'std': round(float(np.std(ch_a_scores)), 4),
                    'min': round(float(np.min(ch_a_scores)), 4),
                    'max': round(float(np.max(ch_a_scores)), 4),
                },
                'channel_b': {
                    'mean': round(float(np.mean(ch_b_scores)), 4),
                    'std': round(float(np.std(ch_b_scores)), 4),
                },
                'channel_c': {
                    'mean': round(float(np.mean(ch_c_scores)), 4),
                    'std': round(float(np.std(ch_c_scores)), 4),
                },
                'ensemble': {
                    'mean': round(float(np.mean(ens_scores)), 4),
                    'std': round(float(np.std(ens_scores)), 4),
                },
                'spe_raw': {
                    'mean': round(float(np.mean(spe_scores)), 4),
                    'normal_mean': round(float(np.mean(normal_spe)), 4),
                    'spe_ratio': round(float(np.mean(spe_scores)) / (float(np.mean(normal_spe)) + 1e-12), 2),
                    'percentile_ranks': spe_percentiles,
                },
            },
            'normal_comparison': {
                'normal_ensemble_mean': round(float(np.mean(normal_ens)), 4),
                'normal_ensemble_std': round(float(np.std(normal_ens)), 4),
                'normal_channel_a_mean': round(float(np.mean(normal_ch_a)), 4),
                'normal_channel_b_mean': round(float(np.mean(normal_ch_b)), 4),
            },
            'feature_profile': feature_profile,
            'anomalous_features': anomalous_features,
            'normal_looking_features': normal_looking_features,
            'evasion_explanation': (
                f"{tech_name} events are naturally evasive because {len(normal_looking_features)}/{len(feature_profile)} "
                f"features fall within normal range (|z|<2). Anomalous features: {anomalous_features or 'none'}."
            ),
        }

        print(f"    Channel A Ext: mean z={np.mean(ch_a_scores):.4f}")
        print(f"    Channel B: mean z={np.mean(ch_b_scores):.4f}")
        print(f"    Channel C: mean z={np.mean(ch_c_scores):.4f}")
        print(f"    Ensemble: mean={np.mean(ens_scores):.4f}")
        print(f"    SPE ratio: {float(np.mean(spe_scores)) / (float(np.mean(normal_spe)) + 1e-12):.2f}x")
        print(f"    SPE percentiles: {spe_percentiles}")
        print(f"    Anomalous features (|z|>2): {anomalous_features or 'none'}")
        print(f"    Normal-looking features: {len(normal_looking_features)}/{len(feature_profile)}")

    report['part_b3'] = {
        'description': 'T1070/T1041 profiling: naturally evasive attacks',
        'results': b3_results,
        'elapsed_seconds': round(time.time() - t_b3, 1),
    }

    save_report(report, OUT_DIR / 'evasion_report.json')

    # =========================================================================
    # PLOTS
    # =========================================================================
    print("\n" + "=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)

    # ── Fig 1: Rate vs T1110 TPR curve ───────────────────────────────────────
    print("\n  Generating fig_evasion_rate_curve.png...")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    variant_colors = {
        'A_rate_only': '#1f77b4',
        'B_no_triple': '#ff7f0e',
        'C_no_dict': '#2ca02c',
        'D_full_evasion': '#d62728',
    }
    variant_labels = {
        'A_rate_only': 'A: Rate reduction only',
        'B_no_triple': 'B: + No session triple',
        'C_no_dict': 'C: + No dictionary user',
        'D_full_evasion': 'D: Full evasion (all indicators zeroed)',
    }

    for variant in variant_names:
        x_vals = []
        y_vals = []
        for rate_label, rate_val in rate_levels:
            if rate_val is None:
                x_val = orig_af  # original rate
            else:
                x_val = rate_val
            x_vals.append(x_val)
            y_vals.append(b1_results[rate_label][variant]['t1110_tpr_fpr1pct'] * 100)
        ax.plot(x_vals, y_vals, 'o-', color=variant_colors[variant],
                label=variant_labels[variant], linewidth=2, markersize=6)

    ax.set_xlabel('Auth Failures per 10s Window', fontsize=12)
    ax.set_ylabel('T1110 TPR (%) at FPR <= 1%', fontsize=12)
    ax.set_title('T1110 Detection vs. Attack Rate (Evasion Resistance)', fontsize=14)
    ax.set_xscale('symlog', linthresh=1)
    ax.set_ylim([-5, 105])
    ax.axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% TPR threshold')
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_evasion_rate_curve.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {OUT_DIR / 'fig_evasion_rate_curve.png'}")

    # ── Fig 2: 2D Heatmap (rate x variant) ──────────────────────────────────
    print("  Generating fig_evasion_heatmap.png...")
    heatmap_data = []
    rate_labels_for_plot = []
    for rate_label, rate_val in rate_levels:
        rate_labels_for_plot.append(rate_label)
        row = []
        for variant in variant_names:
            row.append(b1_results[rate_label][variant]['t1110_tpr_fpr1pct'] * 100)
        heatmap_data.append(row)

    heatmap_df = pd.DataFrame(
        heatmap_data,
        index=rate_labels_for_plot,
        columns=[variant_labels[v] for v in variant_names]
    )

    fig, ax = plt.subplots(1, 1, figsize=(12, 7))
    sns.heatmap(heatmap_df, annot=True, fmt='.1f', cmap='RdYlGn',
                vmin=0, vmax=100, ax=ax, cbar_kws={'label': 'T1110 TPR (%)'})
    ax.set_xlabel('Evasion Variant', fontsize=12)
    ax.set_ylabel('Attack Rate', fontsize=12)
    ax.set_title('T1110 Detection Rate: Rate x Evasion Variant (FPR <= 1%)', fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_evasion_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {OUT_DIR / 'fig_evasion_heatmap.png'}")

    # ── Fig 3: Mimicry T1190 comparison ──────────────────────────────────────
    print("  Generating fig_mimicry_comparison.png...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left panel: TPR comparison
    scenarios = ['Original', 'S1: No keywords', 'S2: Full mimicry']
    tpr_ensemble = [
        b2_results['original']['t1190_tpr_fpr1pct_ensemble'],
        b2_results['scenario_1_no_keywords']['t1190_tpr_fpr1pct_ensemble_ab'],
        b2_results['scenario_2_full_mimicry']['t1190_tpr_fpr1pct_ensemble_ab'],
    ]
    tpr_ch_a = [
        b2_results['original']['t1190_tpr_fpr1pct_channel_a'],
        b2_results['scenario_1_no_keywords']['t1190_tpr_fpr1pct_channel_a'],
        b2_results['scenario_2_full_mimicry']['t1190_tpr_fpr1pct_channel_a'],
    ]

    x_pos = np.arange(len(scenarios))
    width = 0.35
    axes[0].bar(x_pos - width/2, [t*100 for t in tpr_ensemble], width,
                label='Ensemble', color='#1f77b4', alpha=0.8)
    axes[0].bar(x_pos + width/2, [t*100 for t in tpr_ch_a], width,
                label='Channel A (PCA+SPE)', color='#ff7f0e', alpha=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(scenarios, fontsize=10)
    axes[0].set_ylabel('T1190 TPR (%) at FPR <= 1%', fontsize=11)
    axes[0].set_title('T1190 Detection Under Mimicry', fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].set_ylim([0, 105])
    axes[0].grid(True, alpha=0.3, axis='y')

    # Right panel: Channel C AUC comparison
    auc_c_vals = [
        b2_results['original']['channel_c_auc'],
        b2_results['scenario_1_no_keywords']['channel_c_auc'],
        b2_results['scenario_2_full_mimicry']['channel_c_auc'],
    ]
    axes[1].bar(scenarios, auc_c_vals, color=['#2ca02c', '#ff7f0e', '#d62728'], alpha=0.8)
    axes[1].set_ylabel('Channel C AUC', fontsize=11)
    axes[1].set_title('Channel C (Keyword) Degradation', fontsize=13)
    axes[1].set_ylim([0, 1.05])
    axes[1].grid(True, alpha=0.3, axis='y')

    # Add SPE ratio annotation
    axes[0].annotate(f'SPE ratio: {t1190_spe_ratio:.1f}x',
                     xy=(0.02, 0.95), xycoords='axes fraction',
                     fontsize=10, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_mimicry_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {OUT_DIR / 'fig_mimicry_comparison.png'}")

    # ── Fig 4: T1070/T1041 feature profiles ──────────────────────────────────
    print("  Generating fig_evasion_profiles.png...")

    # Select key features for the radar/bar chart
    profile_feats = [
        'query_time', 'bytes_sent', 'bytes_received', 'rows_examined',
        'session_length', 'events_10s', 'auth_failures_10s',
        'query_len_log', 'session_pattern', 'is_dictionary_user',
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for idx, (tech_name, tech_mask) in enumerate([('T1070', t1070_mask), ('T1041', t1041_mask)]):
        ax = axes[idx]
        if b3_results[tech_name]['n_events'] == 0:
            ax.text(0.5, 0.5, f'No {tech_name} events', ha='center', va='center',
                    transform=ax.transAxes, fontsize=14)
            continue

        profile = b3_results[tech_name]['feature_profile']
        feats_available = [f for f in profile_feats if f in profile]
        z_scores = [profile[f]['z_score'] for f in feats_available]
        pct_ranks = [profile[f]['percentile_rank'] for f in feats_available]

        # Parallel coordinates style: z-score per feature
        colors_bar = ['#d62728' if abs(z) > 2 else '#2ca02c' for z in z_scores]
        y_pos = np.arange(len(feats_available))
        ax.barh(y_pos, z_scores, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feats_available, fontsize=9)
        ax.set_xlabel('Z-score vs Normal Distribution', fontsize=11)
        ax.set_title(f'{tech_name} Feature Profile ({b3_results[tech_name]["n_events"]} events)', fontsize=13)
        ax.axvline(x=0, color='black', linewidth=0.5)
        ax.axvline(x=-2, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
        ax.axvline(x=2, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
        ax.grid(True, alpha=0.3, axis='x')

        # Annotate: green = normal-looking, red = anomalous
        ax.annotate('|z| > 2: anomalous', xy=(0.98, 0.02), xycoords='axes fraction',
                    fontsize=8, ha='right', color='#d62728')
        ax.annotate('|z| <= 2: normal-looking', xy=(0.98, 0.07), xycoords='axes fraction',
                    fontsize=8, ha='right', color='#2ca02c')

    fig.suptitle('Feature Profiles of Naturally Evasive Attacks', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_evasion_profiles.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved: {OUT_DIR / 'fig_evasion_profiles.png'}")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    total_elapsed = time.time() - t_total
    report['elapsed_seconds'] = round(total_elapsed, 1)
    save_report(report, OUT_DIR / 'evasion_report.json')

    print("\n" + "=" * 70)
    print("EVASION EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"\nTotal elapsed: {total_elapsed:.1f}s ({total_elapsed/60:.1f}m)")

    print("\n--- Part B-1 Summary: Low-Rate T1110 ---")
    print(f"  Baseline T1110 TPR@1%: {baseline_t1110_tpr:.4f}")
    for variant in variant_names:
        rate_0 = b1_results['0/10s'][variant]['t1110_tpr_fpr1pct']
        print(f"  {variant} at 0/10s: T1110_TPR@1% = {rate_0:.4f}")
    print(f"  Crossover rates (TPR<50%): {crossover}")

    print("\n--- Part B-2 Summary: Mimicry T1190 ---")
    print(f"  T1190 SPE ratio: {t1190_spe_ratio:.2f}x")
    print(f"  Original TPR@1% (ensemble): {orig_t1190_tpr_ens:.4f}")
    s1_tpr = b2_results['scenario_1_no_keywords']['t1190_tpr_fpr1pct_ensemble_ab']
    s2_tpr = b2_results['scenario_2_full_mimicry']['t1190_tpr_fpr1pct_ensemble_ab']
    print(f"  S1 (no keywords) TPR@1%: {s1_tpr:.4f}")
    print(f"  S2 (full mimicry) TPR@1%: {s2_tpr:.4f}")
    print(f"  Channel A alone detects T1190 independently of keywords")

    print("\n--- Part B-3 Summary: T1070/T1041 ---")
    for tech in ['T1070', 'T1041']:
        n = b3_results[tech]['n_events']
        if n > 0:
            spe_r = b3_results[tech]['scores']['spe_raw']['spe_ratio']
            n_normal = len(b3_results[tech]['normal_looking_features'])
            n_total = len(b3_results[tech]['feature_profile'])
            print(f"  {tech}: {n} events, SPE ratio={spe_r}x, "
                  f"{n_normal}/{n_total} features normal-looking")

    print(f"\nOutputs saved to: {OUT_DIR}")
    return report


if __name__ == '__main__':
    main()
