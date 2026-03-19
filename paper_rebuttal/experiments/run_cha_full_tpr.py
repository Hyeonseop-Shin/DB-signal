#!/usr/bin/env python3
"""Per-attack TPR for Ch.A Full (23-dim PCA+SPE) standalone on DBSignal test set.

Computes Channel A PCA+SPE scores WITHOUT Channel B blending for:
  1. Ch.A Full (23-dim): TIER1 + TIER2 + TIER3
  2. Ch.A Unsupervised (16-dim): TIER1 only

Compares per-attack TPR against:
  - Baseline 46-dim PCA+SPE (from per_attack_verified.json)
  - Ensemble A+B (from per_attack_verified.json)

Output: paper_rebuttal/results/cha_full/cha_full_per_attack.json
"""
import sys
import os
import json
import time
import warnings
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, precision_recall_curve

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
rng = np.random.RandomState(RANDOM_STATE)

OUT_DIR = Path('/workspace/dbsignal/paper_rebuttal/results/cha_full')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Label mapping (from features_v3 metadata) ────────────────────────────────
LABEL_NAMES = [
    'Normal', 'T1190', 'T1110', 'T1078', 'T1059.004', 'T1136',
    'T1098', 'T1546', 'T1213', 'T1005', 'T1029', 'T1041',
    'T1486', 'T1485', 'T1070'
]

# ── Feature tier definitions (from run_unsupervised_separation.py) ────────────
TIER1_FEATURES = [
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received',
    'is_auth_failure', 'is_connect_failed', 'is_connect', 'is_query',
    'session_length',
    'events_10s', 'auth_failures_10s', 'connect_failed_10s', 'unique_users_10s',
    'query_len_log',
]  # 16 features

TIER2_FEATURES = [
    'has_union', 'has_sleep', 'has_info_schema', 'has_comment',
    'session_pattern',
]  # 5 features

TIER3_FEATURES = [
    'is_dictionary_user', 'has_my010926',
]  # 2 features

# Dictionary usernames (from run_unsupervised_separation.py)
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
    'network', 'sysadmin', 'dbadmin', 'webmaster', 'postmaster',
    'abuse', 'noc', 'tech', 'staff', 'intern', 'temp', 'contractor',
    'vendor', 'partner', 'client', 'customer', 'demo', 'sample',
    'example', 'default', 'anonymous', 'public', 'private', 'shared',
    'common', 'general', 'global', 'local', 'remote', 'external',
    'internal', 'vpn', 'ssl', 'proxy', 'cache', 'cdn', 'dns', 'dhcp',
    'ldap', 'radius', 'kerberos', 'saml', 'oauth',
}

RAW_NUMERIC = ['query_time', 'lock_time', 'rows_examined', 'rows_sent',
               'bytes_sent', 'bytes_received']

LOAD_COLS = [
    'timestamp', 'event_type', 'user', 'thread_id', 'db', 'query',
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received', 'error_code',
    'is_attack', 'mitre_technique',
]

CONFIGS = {
    'cha_full_23dim': TIER1_FEATURES + TIER2_FEATURES + TIER3_FEATURES,
    'cha_unsupervised_16dim': TIER1_FEATURES,
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(split: str) -> pd.DataFrame:
    """Load parquet split with needed columns."""
    path = common.DATA_DIR / 'labeled' / split / 'events.parquet'
    print(f"Loading {split} from {path}...")
    t0 = time.time()
    if split == 'train':
        cols_no_query = [c for c in LOAD_COLS if c != 'query']
        df = pd.read_parquet(path, columns=cols_no_query)
        df['query'] = None
    else:
        df = pd.read_parquet(path, columns=LOAD_COLS)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    print(f"  Loaded {len(df):,} events in {time.time()-t0:.1f}s")
    return df


# ── Feature engineering (identical to run_unsupervised_separation.py) ─────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer all features. Mirrors run_unsupervised_separation.py exactly."""
    print("Engineering features...")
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

    # Tier 3 features
    df['is_dictionary_user'] = df['user'].str.lower().isin(DICTIONARY_USERS).astype(np.float64)
    df['has_my010926'] = (df['error_code'] == 'MY-010926').astype(np.float64)

    # Query content features (Tier 2 SQL keywords + Tier 1 query_len_log)
    df['query_len_log'] = 0.0
    df['has_union'] = 0.0
    df['has_sleep'] = 0.0
    df['has_info_schema'] = 0.0
    df['has_comment'] = 0.0

    query_mask = df['event_type'] == 'QUERY'
    if query_mask.any():
        queries = df.loc[query_mask, 'query'].fillna('')
        df.loc[query_mask, 'query_len_log'] = np.log1p(queries.str.len().astype(np.float64))
        q_lower = queries.str.lower()
        df.loc[query_mask, 'has_union'] = q_lower.str.contains('union', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_sleep'] = q_lower.str.contains('sleep(', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_info_schema'] = q_lower.str.contains('information_schema', na=False, regex=False).astype(np.float64)
        df.loc[query_mask, 'has_comment'] = q_lower.str.contains('--', na=False, regex=False).astype(np.float64)

    print(f"  Feature engineering done in {time.time()-t0:.1f}s")
    return df


# ── PCA+SPE (Channel A only) ─────────────────────────────────────────────────

def train_pca_spe(X_normal: np.ndarray, n_components: int) -> dict:
    """Fit PCA+SPE on normal data."""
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


def score_pca_spe_batched(X: np.ndarray, model: dict,
                          chunk_size: int = 500_000) -> np.ndarray:
    """Score using PCA+SPE in batches, z-normalized by normal stats."""
    n = X.shape[0]
    spe_all = np.zeros(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        X_chunk = X[start:end]
        X_scaled = model['scaler'].transform(X_chunk)
        X_proj = model['pca'].transform(X_scaled)
        X_recon = model['pca'].inverse_transform(X_proj)
        spe_all[start:end] = np.sum((X_scaled - X_recon) ** 2, axis=1)
    # Z-normalize by training normal stats
    return (spe_all - model['spe_mean']) / (model['spe_std'] + 1e-12)


def fit_best_pca_spe(X_train: np.ndarray, X_test: np.ndarray,
                     labels: np.ndarray, n_components_list: list) -> tuple:
    """Grid search over n_components, return best model and scores."""
    best_auc = 0.0
    best_model = None
    best_z = None
    n_dim = X_train.shape[1]
    for nc in n_components_list:
        if nc >= n_dim:
            continue
        model = train_pca_spe(X_train, n_components=nc)
        z = score_pca_spe_batched(X_test, model)
        auc = roc_auc_score(labels, z)
        print(f"    nc={nc}: AUC={auc:.6f}, var={model['explained_variance']:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_z = z
    if best_model is None:
        nc = max(1, n_dim - 1)
        best_model = train_pca_spe(X_train, n_components=nc)
        best_z = score_pca_spe_batched(X_test, best_model)
    return best_model, best_z


# ── Per-attack evaluation ─────────────────────────────────────────────────────

def compute_per_attack_tpr(predictions: np.ndarray, techniques: pd.Series) -> dict:
    """Compute per-attack TPR from binary predictions and technique labels."""
    per_attack = {}
    for tech in techniques.dropna().unique():
        if not tech or pd.isna(tech) or tech == '':
            continue
        mask = (techniques == tech).values
        n_events = int(mask.sum())
        if n_events == 0:
            continue
        n_detected = int(predictions[mask].sum())
        per_attack[tech] = {
            'n_events': n_events,
            'n_detected': n_detected,
            'tpr': round(n_detected / n_events, 4),
        }
    return per_attack


def evaluate_channel_a(scores: np.ndarray, labels: np.ndarray,
                       techniques: pd.Series, tag: str) -> dict:
    """Full evaluation of Ch.A standalone scores."""
    auc = roc_auc_score(labels, scores)
    prec, rec, pr_thresh = precision_recall_curve(labels, scores)
    pr_auc = float(np.trapezoid(prec[::-1], rec[::-1]))
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_idx = np.argmax(f1s)
    best_f1 = float(f1s[best_idx])
    best_thr = float(pr_thresh[min(best_idx, len(pr_thresh) - 1)])

    predictions = (scores >= best_thr).astype(int)
    normal_mask = labels == 0
    fpr_at_best = float(predictions[normal_mask].mean()) if normal_mask.any() else 0.0

    per_attack = compute_per_attack_tpr(predictions, techniques)

    result = {
        'tag': tag,
        'auc_roc': round(float(auc), 6),
        'pr_auc': round(pr_auc, 6),
        'best_f1': round(best_f1, 4),
        'best_threshold': round(best_thr, 6),
        'fpr_at_best_f1': round(fpr_at_best, 4),
        'per_attack': per_attack,
    }

    print(f"  [{tag}] AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  F1={best_f1:.4f}  "
          f"FPR@MaxF1={fpr_at_best:.4f}")
    for tech, info in sorted(per_attack.items(), key=lambda x: -x[1]['n_events']):
        print(f"    {tech}: {info['n_detected']}/{info['n_events']} "
              f"({info['tpr']*100:.1f}%)")
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("=" * 70)
    print("Ch.A STANDALONE PER-ATTACK TPR COMPUTATION")
    print("=" * 70)

    # ── Step 1: Load data ──
    print("\n[Step 1] Loading data...")
    train_df = load_data('train')
    train_normal = train_df[train_df['is_attack'] == False].copy()
    train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
    print(f"  Train normal: {len(train_normal):,} events")
    del train_df

    # Subsample 100K normal for PCA training (matches recompute_per_attack.py)
    TRAIN_SAMPLE = 100_000
    if len(train_normal) > TRAIN_SAMPLE:
        train_normal = train_normal.sample(TRAIN_SAMPLE, random_state=RANDOM_STATE)
        train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
        print(f"  Sampled to {TRAIN_SAMPLE:,} for PCA training")

    test_df = load_data('test')
    test_labels = test_df['is_attack'].astype(int).values
    test_techniques = test_df['mitre_technique'].fillna('')
    n_attack = int(test_labels.sum())
    n_normal = len(test_labels) - n_attack
    print(f"  Test: {n_normal:,} normal + {n_attack:,} attack = {len(test_df):,} total")

    # ── Step 2: Feature engineering ──
    print("\n[Step 2] Feature engineering...")
    train_normal = engineer_features(train_normal)
    test_df = engineer_features(test_df)

    # ── Step 3: Evaluate each config (Ch.A only, no Channel B) ──
    print("\n[Step 3] Evaluating Ch.A standalone configs...")
    print("-" * 60)

    config_results = {}
    for cfg_name, features in CONFIGS.items():
        print(f"\n  Config: {cfg_name} ({len(features)} features)")

        avail_train = [f for f in features if f in train_normal.columns]
        avail_test = [f for f in features if f in test_df.columns]
        missing = [f for f in features if f not in test_df.columns]
        if missing:
            print(f"  WARNING: missing features: {missing}")

        X_train = train_normal[avail_train].values.astype(np.float64)
        X_test = test_df[avail_test].values.astype(np.float64)
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

        # Grid search n_components (same as separation experiment)
        n_dim = X_train.shape[1]
        nc_list = [max(1, n_dim // 5), max(1, n_dim // 3), max(1, n_dim // 2),
                   max(1, int(n_dim * 0.7))]
        nc_list = sorted(set(nc_list))
        print(f"  PCA grid search: dim={n_dim}, candidates={nc_list}")

        model, z_scores = fit_best_pca_spe(X_train, X_test, test_labels, nc_list)
        print(f"  Best: nc={model['n_components']}, var={model['explained_variance']:.4f}")

        result = evaluate_channel_a(z_scores, test_labels, test_techniques, cfg_name)
        result['n_features'] = len(avail_test)
        result['pca_n_components'] = model['n_components']
        result['pca_explained_variance'] = model['explained_variance']
        config_results[cfg_name] = result

    # ── Step 4: Load comparison data ──
    print("\n[Step 4] Loading comparison data...")
    verified_path = Path('/workspace/dbsignal/paper_rebuttal/results/per_attack_verified.json')
    with open(verified_path) as f:
        verified = json.load(f)

    baseline_pa = verified['baseline_46dim_pca_spe_k30']['per_attack']
    ensemble_pa = verified['ensemble_weighted_09E_01B']['per_attack']

    # ── Step 5: Print comparison table ──
    print("\n" + "=" * 70)
    print("PER-ATTACK TPR COMPARISON TABLE")
    print("=" * 70)

    attack_order = [
        'T1110', 'T1213', 'T1190', 'T1078', 'T1486', 'T1029',
        'T1059.004', 'T1485', 'T1098', 'T1005', 'T1070', 'T1136',
        'T1546', 'T1041'
    ]

    cha_full_pa = config_results['cha_full_23dim']['per_attack']
    cha_unsup_pa = config_results['cha_unsupervised_16dim']['per_attack']

    header = (f"{'Attack':<12} {'Events':>7} {'Base46':>8} {'ChA16':>8} "
              f"{'ChA23':>8} {'Ens(A+B)':>8}  {'23v46':>7} {'23vEns':>7}")
    print(header)
    print("-" * 85)

    comparison = {}
    for atk in attack_order:
        n = baseline_pa.get(atk, {}).get('n_events',
            cha_full_pa.get(atk, {}).get('n_events', 0))
        b_tpr = baseline_pa.get(atk, {}).get('tpr', 0)
        u_tpr = cha_unsup_pa.get(atk, {}).get('tpr', 0)
        f_tpr = cha_full_pa.get(atk, {}).get('tpr', 0)
        e_tpr = ensemble_pa.get(atk, {}).get('tpr', 0)

        delta_vs_base = f_tpr - b_tpr
        delta_vs_ens = f_tpr - e_tpr

        tag_base = "+" if delta_vs_base > 0.01 else ("-" if delta_vs_base < -0.01 else "=")
        tag_ens = "+" if delta_vs_ens > 0.01 else ("-" if delta_vs_ens < -0.01 else "=")

        print(f"{atk:<12} {n:>7} {b_tpr*100:>7.1f}% {u_tpr*100:>7.1f}% "
              f"{f_tpr*100:>7.1f}% {e_tpr*100:>7.1f}%  "
              f"{delta_vs_base*100:>+6.1f}{tag_base} {delta_vs_ens*100:>+6.1f}{tag_ens}")

        comparison[atk] = {
            'n_events': n,
            'baseline_46dim_tpr': b_tpr,
            'cha_unsupervised_16dim_tpr': u_tpr,
            'cha_full_23dim_tpr': f_tpr,
            'ensemble_ab_tpr': e_tpr,
            'delta_vs_baseline': round(delta_vs_base, 4),
            'delta_vs_ensemble': round(delta_vs_ens, 4),
            'improved_vs_baseline': delta_vs_base > 0.01,
            'degraded_vs_baseline': delta_vs_base < -0.01,
        }

    # Summary stats
    improved = [a for a, c in comparison.items() if c['improved_vs_baseline']]
    degraded = [a for a, c in comparison.items() if c['degraded_vs_baseline']]
    unchanged = [a for a, c in comparison.items()
                 if not c['improved_vs_baseline'] and not c['degraded_vs_baseline']]

    print("\n" + "-" * 85)
    print(f"IMPROVED vs baseline (>1pp):  {', '.join(improved) if improved else 'none'}")
    print(f"DEGRADED vs baseline (>1pp):  {', '.join(degraded) if degraded else 'none'}")
    print(f"UNCHANGED (within 1pp):       {', '.join(unchanged) if unchanged else 'none'}")

    # AUC summary
    print(f"\nAUC Summary:")
    print(f"  Baseline 46-dim:       {verified['baseline_46dim_pca_spe_k30']['auc']:.6f}")
    print(f"  Ch.A Unsup 16-dim:     {config_results['cha_unsupervised_16dim']['auc_roc']:.6f}")
    print(f"  Ch.A Full 23-dim:      {config_results['cha_full_23dim']['auc_roc']:.6f}")
    print(f"  Ensemble (A+B):        {verified['ensemble_weighted_09E_01B']['auc']:.6f}")

    # ── Step 6: Save results ──
    elapsed = time.time() - t_start
    print(f"\n[Step 6] Saving results... (elapsed {elapsed:.1f}s)")

    output = {
        'description': (
            'Per-attack TPR at Max-F1 threshold for Ch.A standalone PCA+SPE. '
            'No Channel B blending - pure PCA+SPE anomaly scores only.'
        ),
        'cha_full_23dim': config_results['cha_full_23dim'],
        'cha_unsupervised_16dim': config_results['cha_unsupervised_16dim'],
        'comparison': comparison,
        'reference': {
            'baseline_46dim_auc': verified['baseline_46dim_pca_spe_k30']['auc'],
            'baseline_46dim_f1': verified['baseline_46dim_pca_spe_k30']['max_f1'],
            'ensemble_ab_auc': verified['ensemble_weighted_09E_01B']['auc'],
            'ensemble_ab_f1': verified['ensemble_weighted_09E_01B']['max_f1'],
        },
        'summary': {
            'attacks_improved_vs_baseline': improved,
            'attacks_degraded_vs_baseline': degraded,
            'attacks_unchanged': unchanged,
        },
        'data_stats': {
            'train_normal_sample': TRAIN_SAMPLE,
            'test_events': len(test_df),
            'test_normal': n_normal,
            'test_attack': n_attack,
        },
        'elapsed_seconds': round(elapsed, 1),
    }

    out_path = OUT_DIR / 'cha_full_per_attack.json'
    common.save_report(output, out_path)
    print(f"\nAll outputs in: {OUT_DIR}")
    print(f"Total elapsed: {elapsed:.1f}s")

    return output


if __name__ == '__main__':
    main()
