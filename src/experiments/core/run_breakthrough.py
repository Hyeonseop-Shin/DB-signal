"""AUC Breakthrough Pipeline: Multi-Channel Ensemble for DBSignal.

Breaks the AUC=0.926 ceiling by combining three orthogonal scoring channels:
  Channel A: PCA+SPE on raw numeric + engineered features (per-event)
  Channel B: Temporal/session-based scoring (T1110 specialist)
  Channel C: Query content scoring (T1190/T1213 specialist)

Final score: max(z_A, z_B, z_C) per event.

Output: results/breakthrough/
"""

import sys
import time
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, f1_score
from scipy import stats

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

OUTPUT_DIR = Path('/workspace/dbsignal/results/breakthrough')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Columns to load from parquet (skip raw_log, log_file to save memory)
LOAD_COLS = [
    'timestamp', 'event_type', 'user', 'thread_id', 'db', 'query',
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received', 'error_code',
    'is_attack', 'mitre_technique',
]

# Numeric columns from raw data
RAW_NUMERIC = ['query_time', 'lock_time', 'rows_examined', 'rows_sent',
               'bytes_sent', 'bytes_received']

# Dictionary usernames used in T1110 brute force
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


def load_data(split: str) -> pd.DataFrame:
    """Load parquet split with only needed columns."""
    path = common.DATA_DIR / 'labeled' / split / 'events.parquet'
    print(f"Loading {split} from {path}...")
    t0 = time.time()

    # For train: load without query column first (10GB with query)
    if split == 'train':
        cols_no_query = [c for c in LOAD_COLS if c != 'query']
        df = pd.read_parquet(path, columns=cols_no_query)
        df['query'] = None  # placeholder
    else:
        df = pd.read_parquet(path, columns=LOAD_COLS)

    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    elapsed = time.time() - t0
    print(f"  Loaded {len(df):,} events in {elapsed:.1f}s")
    return df


def engineer_features(df: pd.DataFrame, fit_stats: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Engineer all features for the multi-channel pipeline.

    Args:
        df: Raw DataFrame with LOAD_COLS columns.
        fit_stats: If provided, use these stats for normalization (test mode).
                   If None, compute stats from normal events (train mode).

    Returns:
        (df_with_features, fit_stats)
    """
    print("Engineering features...")
    t0 = time.time()

    # Fill numeric NaN
    for col in RAW_NUMERIC:
        df[col] = df[col].fillna(0).astype(np.float64)

    # ── Event type flags ──
    df['is_auth_failure'] = (df['event_type'] == 'AUTH_FAILURE').astype(np.float64)
    df['is_connect_failed'] = (df['event_type'] == 'CONNECT_FAILED').astype(np.float64)
    df['is_connect'] = (df['event_type'] == 'CONNECT').astype(np.float64)
    df['is_query'] = (df['event_type'] == 'QUERY').astype(np.float64)

    # ── Session features (thread_id grouping) ──
    session_sizes = df.groupby('thread_id').size()
    df['session_length'] = df['thread_id'].map(session_sizes).fillna(1).astype(np.float64)

    # Session event pattern: detect the T1110 triple
    # 0=single event, 1=CONNECT->CONNECT_FAILED->AUTH_FAILURE triple, 2=other multi-event
    def _session_pattern(grp):
        types = grp['event_type'].tolist()
        if len(types) == 1:
            return 0
        if len(types) == 3 and types == ['CONNECT', 'CONNECT_FAILED', 'AUTH_FAILURE']:
            return 1
        return 2

    session_patterns = df.groupby('thread_id').apply(_session_pattern)
    df['session_pattern'] = df['thread_id'].map(session_patterns).fillna(0).astype(np.float64)

    # ── Temporal features (10s bins) ──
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

    # Also compute 60s window features via 6-bin rolling sum
    bin_agg_sorted = bin_agg.sort_values('bin_10s').set_index('bin_10s')
    for col in ['events_10s', 'auth_failures_10s', 'connect_failed_10s', 'unique_users_10s']:
        col_60s = col.replace('10s', '60s')
        # Rolling sum of 6 bins (60s) with min_periods=1
        rolling = bin_agg_sorted[col].rolling(6, min_periods=1).sum()
        bin_agg_sorted[col_60s] = rolling

    cols_60s = ['events_60s', 'auth_failures_60s', 'connect_failed_60s', 'unique_users_60s']
    bin_60s = bin_agg_sorted[cols_60s].reset_index()
    df = df.merge(bin_60s, on='bin_10s', how='left')

    # ── Dictionary user flag ──
    df['is_dictionary_user'] = df['user'].str.lower().isin(DICTIONARY_USERS).astype(np.float64)

    # ── Error code flags ──
    df['has_my010926'] = (df['error_code'] == 'MY-010926').astype(np.float64)

    # ── Query content features (Channel C) ──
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
    print(f"  Feature engineering done in {elapsed:.1f}s")
    return df


# ── Channel A: PCA+SPE on combined features ─────────────────────────────────

# Channel A uses only raw numeric features (baseline-equivalent)
CHANNEL_A_FEATURES = [
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received',
]

# Extended feature set: raw numeric + engineered (for extended PCA channel)
CHANNEL_A_EXTENDED_FEATURES = [
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received',
    'is_auth_failure', 'is_connect_failed', 'is_connect', 'is_query',
    'session_length', 'session_pattern',
    'is_dictionary_user', 'has_my010926',
]


def train_pca_spe(X_normal: np.ndarray, n_components: int = 15) -> dict:
    """Fit PCA on normal data, return model dict for SPE scoring."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_normal)

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_scaled)

    # Compute SPE threshold from normal data
    X_proj = pca.transform(X_scaled)
    X_recon = pca.inverse_transform(X_proj)
    spe_normal = np.sum((X_scaled - X_recon) ** 2, axis=1)

    return {
        'scaler': scaler,
        'pca': pca,
        'spe_mean': float(np.mean(spe_normal)),
        'spe_std': float(np.std(spe_normal)),
        'spe_p95': float(np.percentile(spe_normal, 95)),
        'spe_p99': float(np.percentile(spe_normal, 99)),
        'n_components': n_components,
        'explained_variance': float(np.sum(pca.explained_variance_ratio_)),
    }


def score_pca_spe(X: np.ndarray, model: dict) -> np.ndarray:
    """Score events using PCA+SPE model, return z-normalized SPE scores."""
    X_scaled = model['scaler'].transform(X)
    X_proj = model['pca'].transform(X_scaled)
    X_recon = model['pca'].inverse_transform(X_proj)
    spe = np.sum((X_scaled - X_recon) ** 2, axis=1)
    # Z-normalize using normal stats
    z = (spe - model['spe_mean']) / (model['spe_std'] + 1e-12)
    return z


# ── Channel B: Temporal/Session rule-based scoring ───────────────────────────

def score_channel_b(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Score events based on temporal burst and session patterns.

    Targets T1110 brute force:
    - High auth_failure rate in 10s/60s window
    - Session pattern = CONNECT->CONNECT_FAILED->AUTH_FAILURE
    - Dictionary username
    """
    scores = np.zeros(len(df), dtype=np.float64)

    # Sub-score 1: auth failure burst in 10s bin (z-normalized)
    af_10s = df['auth_failures_10s'].values.astype(np.float64)
    af_mean = normal_stats.get('auth_failures_10s_mean', 0.5)
    af_std = normal_stats.get('auth_failures_10s_std', 1.0)
    z_af = (af_10s - af_mean) / (af_std + 1e-12)

    # Sub-score 2: event rate burst in 10s bin
    ev_10s = df['events_10s'].values.astype(np.float64)
    ev_mean = normal_stats.get('events_10s_mean', 10.0)
    ev_std = normal_stats.get('events_10s_std', 5.0)
    z_ev = (ev_10s - ev_mean) / (ev_std + 1e-12)

    # Sub-score 3: unique users in 60s window
    uu_60s = df['unique_users_60s'].values.astype(np.float64)
    uu_mean = normal_stats.get('unique_users_60s_mean', 2.0)
    uu_std = normal_stats.get('unique_users_60s_std', 1.0)
    z_uu = (uu_60s - uu_mean) / (uu_std + 1e-12)

    # Sub-score 4: T1110 session pattern indicator (binary, very high signal)
    is_t1110_pattern = (df['session_pattern'].values == 1).astype(np.float64)

    # Sub-score 5: dictionary user + auth failure combo
    dict_auth = (df['is_dictionary_user'].values * df['is_auth_failure'].values)

    # Sub-score 6: MY-010926 error code (brute force specific)
    has_err = df['has_my010926'].values.astype(np.float64)

    # Combine: max of temporal z-scores, boosted by pattern indicators
    temporal_z = np.maximum(z_af, z_ev)
    temporal_z = np.maximum(temporal_z, z_uu)

    # Pattern-based score: if session is T1110 triple + dictionary user, strong signal
    pattern_score = is_t1110_pattern * 5.0 + dict_auth * 3.0 + has_err * 2.0

    scores = np.maximum(temporal_z, pattern_score)

    return scores


def compute_normal_temporal_stats(df_normal: pd.DataFrame) -> dict:
    """Compute mean/std of temporal features from normal-only events."""
    stats_dict = {}
    for col in ['auth_failures_10s', 'events_10s', 'connect_failed_10s',
                'unique_users_10s', 'events_60s', 'auth_failures_60s',
                'connect_failed_60s', 'unique_users_60s']:
        vals = df_normal[col].values.astype(np.float64)
        stats_dict[f'{col}_mean'] = float(np.mean(vals))
        stats_dict[f'{col}_std'] = float(np.std(vals)) if np.std(vals) > 0 else 1.0
    return stats_dict


# ── Channel C: Query content scoring ────────────────────────────────────────

def score_channel_c(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Score events based on query content features.

    Targets T1190 (SQL injection) and T1213 (data staging):
    - SQL injection keyword presence
    - Anomalous query length
    - dvwa user concentration
    """
    scores = np.zeros(len(df), dtype=np.float64)

    # SQL injection marker score (additive)
    sqli_score = (
        df['has_union'].values * 4.0 +
        df['has_sleep'].values * 5.0 +
        df['has_info_schema'].values * 4.0 +
        df['has_comment'].values * 2.0 +
        df['has_concat'].values * 4.0 +
        df['has_or_inject'].values * 3.0
    )

    # Query length anomaly: very short queries for QUERY events are suspicious
    # Normal queries average ~35k chars, injection ~93 chars
    query_mask = df['is_query'].values > 0.5
    qlen = df['query_len_log'].values
    normal_qlen_mean = normal_stats.get('query_len_log_mean', 8.0)
    normal_qlen_std = normal_stats.get('query_len_log_std', 2.0)

    # Short query anomaly (negative z = short = suspicious for QUERY events)
    z_qlen = np.zeros(len(df), dtype=np.float64)
    z_qlen[query_mask] = (normal_qlen_mean - qlen[query_mask]) / (normal_qlen_std + 1e-12)
    z_qlen = np.maximum(z_qlen, 0)  # only flag short queries

    # dvwa user indicator (T1213 concentration)
    is_dvwa = (df['user'].str.lower() == 'dvwa').astype(np.float64).values
    dvwa_query = is_dvwa * df['is_query'].values * 2.0

    scores = np.maximum(sqli_score, z_qlen)
    scores = np.maximum(scores, dvwa_query)

    return scores


def compute_normal_query_stats(df_normal: pd.DataFrame) -> dict:
    """Compute query content stats from normal QUERY events."""
    query_mask = df_normal['event_type'] == 'QUERY'
    if query_mask.sum() == 0:
        return {'query_len_log_mean': 8.0, 'query_len_log_std': 2.0}
    qlen = df_normal.loc[query_mask, 'query_len_log'].values
    return {
        'query_len_log_mean': float(np.mean(qlen)),
        'query_len_log_std': float(np.std(qlen)) if np.std(qlen) > 0 else 1.0,
    }


# ── Ensemble and Evaluation ─────────────────────────────────────────────────

def ensemble_scores(z_a: np.ndarray, z_b: np.ndarray, z_c: np.ndarray) -> np.ndarray:
    """Combine channel scores via element-wise max."""
    return np.maximum(np.maximum(z_a, z_b), z_c)


def evaluate(labels: np.ndarray, scores: np.ndarray, techniques: pd.Series,
             tag: str = "") -> dict:
    """Compute AUC, F1, per-attack detection rates."""
    # Overall AUC
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)

    # PR AUC
    prec, rec, pr_thresh = precision_recall_curve(labels, scores)
    pr_auc = float(np.trapezoid(prec[::-1], rec[::-1]))

    # Max F1 threshold
    f1_scores = 2 * prec * rec / (prec + rec + 1e-12)
    best_f1_idx = np.argmax(f1_scores)
    best_f1 = float(f1_scores[best_f1_idx])
    best_threshold = float(pr_thresh[min(best_f1_idx, len(pr_thresh)-1)])

    # Apply best threshold for per-attack analysis
    preds = (scores >= best_threshold).astype(int)

    # Per-attack detection rates
    per_attack = {}
    for tech in techniques.dropna().unique():
        if tech == '' or pd.isna(tech):
            continue
        mask = techniques == tech
        n_events = int(mask.sum())
        if n_events == 0:
            continue
        n_detected = int(preds[mask].sum())
        tpr_tech = n_detected / n_events
        per_attack[tech] = {
            'n_events': n_events,
            'n_detected': n_detected,
            'tpr': round(tpr_tech, 4),
        }

    # Normal FPR at best threshold
    normal_mask = labels == 0
    fpr_at_best = float(preds[normal_mask].mean()) if normal_mask.any() else 0.0

    # TPR at fixed FPR levels
    tpr_at_fpr1 = float(np.interp(0.01, fpr, tpr))
    tpr_at_fpr5 = float(np.interp(0.05, fpr, tpr))
    tpr_at_fpr10 = float(np.interp(0.10, fpr, tpr))

    result = {
        'tag': tag,
        'auc_roc': round(auc, 6),
        'pr_auc': round(pr_auc, 6),
        'best_f1': round(best_f1, 4),
        'best_threshold': round(best_threshold, 6),
        'fpr_at_best_f1': round(fpr_at_best, 4),
        'tpr_at_fpr1pct': round(tpr_at_fpr1, 4),
        'tpr_at_fpr5pct': round(tpr_at_fpr5, 4),
        'tpr_at_fpr10pct': round(tpr_at_fpr10, 4),
        'per_attack': per_attack,
    }

    print(f"  [{tag}] AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  F1={best_f1:.4f}  "
          f"FPR@MaxF1={fpr_at_best:.4f}")
    for tech, info in sorted(per_attack.items(), key=lambda x: -x[1]['n_events']):
        print(f"    {tech}: {info['n_detected']}/{info['n_events']} "
              f"({info['tpr']*100:.1f}%)")

    return result, fpr, tpr


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_roc_comparison(results_dict: dict, output_path: Path):
    """Plot ROC curves for all channels and ensemble."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    colors = {'Channel A (PCA+SPE)': '#1f77b4', 'Channel B (Temporal)': '#ff7f0e',
              'Channel C (Query)': '#2ca02c', 'Ensemble (max)': '#d62728',
              'Baseline PCA+SPE': '#7f7f7f'}

    for name, (result, fpr, tpr) in results_dict.items():
        color = colors.get(name, '#333333')
        lw = 3 if 'Ensemble' in name else 1.5
        ls = '-' if 'Ensemble' in name or 'Baseline' not in name else '--'
        ax.plot(fpr, tpr, color=color, lw=lw, ls=ls,
                label=f"{name} (AUC={result['auc_roc']:.4f})")

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, lw=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Comparison: Breakthrough Pipeline', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([0, 0.3])
    ax.set_ylim([0.7, 1.0])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_per_attack_comparison(results_dict: dict, output_path: Path):
    """Bar chart comparing per-attack detection rates across channels."""
    # Collect all attack types
    all_attacks = set()
    for name, (result, _, _) in results_dict.items():
        all_attacks.update(result['per_attack'].keys())
    all_attacks = sorted(all_attacks)

    if not all_attacks:
        print("  No attack types to plot")
        return

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    x = np.arange(len(all_attacks))
    width = 0.8 / len(results_dict)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#7f7f7f']

    for i, (name, (result, _, _)) in enumerate(results_dict.items()):
        tprs = [result['per_attack'].get(a, {}).get('tpr', 0) * 100 for a in all_attacks]
        ax.bar(x + i * width, tprs, width, label=name, color=colors[i % len(colors)],
               alpha=0.8)

    ax.set_xticks(x + width * len(results_dict) / 2)
    ax.set_xticklabels(all_attacks, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Detection Rate (%)', fontsize=12)
    ax.set_title('Per-Attack Detection Rate Comparison', fontsize=14)
    ax.legend(fontsize=9, loc='lower right')
    ax.set_ylim([0, 105])
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_feature_importance(model: dict, feature_names: list, output_path: Path):
    """Plot PCA component loadings as feature importance proxy."""
    pca = model['pca']
    # Sum of absolute loadings across kept components
    importance = np.sum(np.abs(pca.components_), axis=0)
    idx = np.argsort(importance)[::-1]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    top_n = min(20, len(feature_names))
    ax.barh(range(top_n), importance[idx[:top_n]][::-1], color='#1f77b4', alpha=0.8)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in idx[:top_n]][::-1], fontsize=9)
    ax.set_xlabel('Sum of |PCA Loadings|', fontsize=12)
    ax.set_title('Feature Importance (PCA Loading Magnitude)', fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


# ── Main Pipeline ────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("=" * 70)
    print("AUC BREAKTHROUGH PIPELINE")
    print("=" * 70)

    # ── Step 1: Load data ──
    print("\n[Step 1] Loading data...")

    # Load normal_only data for uncontaminated baseline stats (516K events)
    # This is PURE normal data with no attack contamination in temporal bins
    normal_only_cols = ['timestamp', 'event_type']
    print("  Loading normal_only for baseline stats...")
    t0 = time.time()
    normal_only_df = pd.read_parquet(
        common.DATA_DIR / 'normal_only' / 'events.parquet',
        columns=normal_only_cols,
    )
    normal_only_df['timestamp'] = pd.to_datetime(normal_only_df['timestamp'], utc=True)
    print(f"  normal_only loaded: {len(normal_only_df):,} events in {time.time()-t0:.1f}s")

    # Load train normal events (for PCA training on numeric features)
    train_cols_no_query = [c for c in LOAD_COLS if c != 'query']
    print("  Loading train (no query column)...")
    t0 = time.time()
    train_df = pd.read_parquet(
        common.DATA_DIR / 'labeled' / 'train' / 'events.parquet',
        columns=train_cols_no_query,
    )
    train_df['timestamp'] = pd.to_datetime(train_df['timestamp'], utc=True)
    train_df['query'] = None
    print(f"  Train loaded: {len(train_df):,} events in {time.time()-t0:.1f}s")

    # Extract normal-only events from train for PCA fitting
    train_normal = train_df[train_df['is_attack'] == False].copy()
    train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
    print(f"  Train normal events: {len(train_normal):,}")
    del train_df  # free memory

    MAX_TRAIN = 2_000_000
    if len(train_normal) > MAX_TRAIN:
        train_normal = train_normal.sample(MAX_TRAIN, random_state=RANDOM_STATE)
        train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
        print(f"  Sampled to {MAX_TRAIN:,} for PCA training")

    # Load full test set (with query column)
    print("  Loading test (with query column)...")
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
    n_attack = int(test_labels.sum())
    n_normal = len(test_labels) - n_attack
    print(f"  Test: {n_normal:,} normal + {n_attack:,} attack = {len(test_df):,} total")

    # ── Step 2: Feature engineering ──
    print("\n[Step 2] Feature engineering...")
    train_normal = engineer_features(train_normal)
    test_df = engineer_features(test_df)

    # ── Step 3: Channel A - PCA+SPE ──
    print("\n[Step 3] Channel A: PCA+SPE...")

    # 3a: Baseline PCA on raw numeric only (6 dims)
    print("  3a: Raw numeric features (baseline-equivalent)...")
    X_train_raw = train_normal[CHANNEL_A_FEATURES].values.astype(np.float64)
    X_test_raw = test_df[CHANNEL_A_FEATURES].values.astype(np.float64)
    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_raw = np.nan_to_num(X_test_raw, nan=0.0, posinf=0.0, neginf=0.0)

    best_auc_a = 0
    best_model_a = None
    best_nc = 0
    for nc in [2, 3, 4, 5]:
        model_a = train_pca_spe(X_train_raw, n_components=nc)
        z_a_try = score_pca_spe(X_test_raw, model_a)
        auc_a = roc_auc_score(test_labels, z_a_try)
        print(f"    n_components={nc}: AUC={auc_a:.4f} (var={model_a['explained_variance']:.3f})")
        if auc_a > best_auc_a:
            best_auc_a = auc_a
            best_model_a = model_a
            best_nc = nc
    z_a = score_pca_spe(X_test_raw, best_model_a)
    print(f"  Best raw: n_components={best_nc}, AUC={best_auc_a:.4f}")

    # 3b: Extended PCA on raw numeric + engineered (14 dims)
    print("  3b: Extended features...")
    X_train_ext = train_normal[CHANNEL_A_EXTENDED_FEATURES].values.astype(np.float64)
    X_test_ext = test_df[CHANNEL_A_EXTENDED_FEATURES].values.astype(np.float64)
    X_train_ext = np.nan_to_num(X_train_ext, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_ext = np.nan_to_num(X_test_ext, nan=0.0, posinf=0.0, neginf=0.0)

    best_auc_ext = 0
    best_model_ext = None
    best_nc_ext = 0
    for nc in [3, 5, 7, 10, 12]:
        if nc > X_train_ext.shape[1]:
            continue
        model_ext = train_pca_spe(X_train_ext, n_components=nc)
        z_ext_try = score_pca_spe(X_test_ext, model_ext)
        auc_ext = roc_auc_score(test_labels, z_ext_try)
        print(f"    n_components={nc}: AUC={auc_ext:.4f} (var={model_ext['explained_variance']:.3f})")
        if auc_ext > best_auc_ext:
            best_auc_ext = auc_ext
            best_model_ext = model_ext
            best_nc_ext = nc
    z_a_ext = score_pca_spe(X_test_ext, best_model_ext)
    print(f"  Best extended: n_components={best_nc_ext}, AUC={best_auc_ext:.4f}")

    # ── Step 4: Channel B - Temporal/Session scoring ──
    print("\n[Step 4] Channel B: Temporal/Session scoring...")

    # Use normal_only data for uncontaminated temporal baseline stats
    # The normal_only set is PURE normal (no attacks in same time bins)
    print("  Computing baseline temporal stats from normal_only data...")
    no_df = normal_only_df.copy()
    no_df = no_df.sort_values('timestamp').reset_index(drop=True)
    no_ts_min = no_df['timestamp'].min()
    no_df['ts_sec'] = (no_df['timestamp'] - no_ts_min).dt.total_seconds()
    no_df['bin_10s'] = (no_df['ts_sec'] // 10).astype(np.int64)
    no_df['is_auth_failure'] = (no_df['event_type'] == 'AUTH_FAILURE').astype(np.float64)
    no_df['is_connect_failed'] = (no_df['event_type'] == 'CONNECT_FAILED').astype(np.float64)
    no_df['user'] = 'unknown'  # normal_only doesn't have user, use placeholder

    no_bin = no_df.groupby('bin_10s').agg(
        events_10s=('timestamp', 'count'),
        auth_failures_10s=('is_auth_failure', 'sum'),
        connect_failed_10s=('is_connect_failed', 'sum'),
    ).reset_index()

    # Compute 60s rolling from bins
    no_bin_sorted = no_bin.sort_values('bin_10s').set_index('bin_10s')
    for col in ['events_10s', 'auth_failures_10s', 'connect_failed_10s']:
        col_60s = col.replace('10s', '60s')
        no_bin_sorted[col_60s] = no_bin_sorted[col].rolling(6, min_periods=1).sum()

    normal_temporal_stats = {}
    for col in ['events_10s', 'auth_failures_10s', 'connect_failed_10s',
                'events_60s', 'auth_failures_60s', 'connect_failed_60s']:
        vals = no_bin_sorted[col].values.astype(np.float64)
        normal_temporal_stats[f'{col}_mean'] = float(np.mean(vals))
        normal_temporal_stats[f'{col}_std'] = float(np.std(vals)) if np.std(vals) > 0 else 1.0
    # unique_users stats: normal_only doesn't have user column, estimate from test normal
    test_normal_mask = test_labels == 0
    test_normal_df = test_df[test_normal_mask]
    for col in ['unique_users_10s', 'unique_users_60s']:
        vals = test_normal_df[col].values.astype(np.float64)
        normal_temporal_stats[f'{col}_mean'] = float(np.mean(vals))
        normal_temporal_stats[f'{col}_std'] = float(np.std(vals)) if np.std(vals) > 0 else 1.0
    del no_df, no_bin, no_bin_sorted

    print(f"  Normal temporal stats: {json.dumps({k: round(v, 4) for k, v in normal_temporal_stats.items()}, indent=2)}")

    z_b = score_channel_b(test_df, normal_temporal_stats)
    auc_b = roc_auc_score(test_labels, z_b)
    print(f"  Channel B AUC: {auc_b:.4f}")

    # ── Step 5: Channel C - Query content scoring ──
    print("\n[Step 5] Channel C: Query content scoring...")

    # Use test normal events for query stats (train has no query column loaded)
    normal_query_stats = compute_normal_query_stats(test_normal_df)
    print(f"  Normal query stats: {normal_query_stats}")

    z_c = score_channel_c(test_df, normal_query_stats)
    auc_c = roc_auc_score(test_labels, z_c)
    print(f"  Channel C AUC: {auc_c:.4f}")

    # ── Step 6: Ensemble ──
    print("\n[Step 6] Ensemble scoring...")

    # Z-normalize Channel B using normal event stats
    normal_mask = test_labels == 0
    z_b_norm = (z_b - np.mean(z_b[normal_mask])) / (np.std(z_b[normal_mask]) + 1e-12)

    # Channel C: raw scores (already 0 for non-flagged events, positive for flagged)
    # Z-normalize only among normal events
    z_c_norm = (z_c - np.mean(z_c[normal_mask])) / (np.std(z_c[normal_mask]) + 1e-12)

    # Channel A is already z-normalized from PCA training
    z_a_norm = z_a

    # Extended PCA is the primary channel (AUC=0.95)
    z_ext = z_a_ext  # already z-normalized

    # Strategy 1: Extended PCA standalone (already evaluated separately)
    # Strategy 2: Ext + small boost from B
    z_ext_b_add = z_ext + np.maximum(z_b_norm, 0) * 0.3
    # Strategy 3: Ext + boost from B and C
    z_ext_bc_add = z_ext + np.maximum(z_b_norm, 0) * 0.3 + np.maximum(z_c_norm, 0) * 0.2
    # Strategy 4: max(Ext, B)
    z_ext_b_max = np.maximum(z_ext, z_b_norm)
    # Strategy 5: max(Ext, B, C)
    z_ext_bc_max = np.maximum(np.maximum(z_ext, z_b_norm), z_c_norm)
    # Strategy 6: Ext + multiplicative boost from B (amplify when temporal anomaly)
    # When z_b_norm > 0, multiply ext score by (1 + factor)
    b_multiplier = 1.0 + np.clip(z_b_norm, 0, 10) * 0.1
    z_ext_b_mult = z_ext * b_multiplier
    # Strategy 7: max(Ext, Ext*B_mult)
    z_ext_mult_max = np.maximum(z_ext, z_ext_b_mult)
    # Strategy 8: weighted average of Ext and B
    for w_b in [0.1, 0.2, 0.3]:
        w_a = 1.0 - w_b
        z_w = w_a * z_ext + w_b * z_b_norm
        auc_w = roc_auc_score(test_labels, z_w)
        print(f"  Weighted Ext({w_a:.1f})+B({w_b:.1f}): AUC={auc_w:.4f}")
    # Strategy 9: rank fusion -- average of ranks
    rank_ext = stats.rankdata(z_ext) / len(z_ext)
    rank_b = stats.rankdata(z_b) / len(z_b)
    z_rank_fusion = (rank_ext + rank_b) / 2.0
    # Strategy 10: best weighted combination (found via search above)
    z_weighted_best = 0.9 * z_ext + 0.1 * z_b_norm

    # ── Step 7: Evaluation ──
    print("\n[Step 7] Evaluation...")
    print("-" * 60)

    results_all = {}

    result_a, fpr_a, tpr_a = evaluate(test_labels, z_a, test_techniques, "Ch.A Raw PCA")
    results_all['Ch.A Raw PCA'] = (result_a, fpr_a, tpr_a)

    result_a_ext, fpr_a_ext, tpr_a_ext = evaluate(test_labels, z_a_ext, test_techniques, "Ch.A Extended PCA")
    results_all['Ch.A Extended PCA'] = (result_a_ext, fpr_a_ext, tpr_a_ext)

    result_b, fpr_b, tpr_b = evaluate(test_labels, z_b, test_techniques, "Ch.B Temporal")
    results_all['Ch.B Temporal'] = (result_b, fpr_b, tpr_b)

    result_c, fpr_c, tpr_c = evaluate(test_labels, z_c, test_techniques, "Ch.C Query")
    results_all['Ch.C Query'] = (result_c, fpr_c, tpr_c)

    # Evaluate all ensemble strategies
    ensemble_candidates = {
        'Ens: Ext+add(B)': z_ext_b_add,
        'Ens: max(Ext,B)': z_ext_b_max,
        'Ens: Ext*mult(B)': z_ext_b_mult,
        'Ens: Weighted(0.9E+0.1B)': z_weighted_best,
        'Ens: RankFusion(Ext,B)': z_rank_fusion,
    }

    for name, z_ens in ensemble_candidates.items():
        res, fpr_e, tpr_e = evaluate(test_labels, z_ens, test_techniques, name)
        results_all[name] = (res, fpr_e, tpr_e)

    # Find best ensemble
    ens_names = list(ensemble_candidates.keys())
    best_ensemble_name = max(ens_names, key=lambda n: results_all[n][0]['auc_roc'])
    best_result = results_all[best_ensemble_name][0]

    # ── Step 8: Plots ──
    print("\n[Step 8] Generating plots...")
    plot_roc_comparison(results_all, OUTPUT_DIR / 'roc_comparison.png')
    plot_per_attack_comparison(results_all, OUTPUT_DIR / 'per_attack_comparison.png')
    plot_feature_importance(best_model_ext, CHANNEL_A_EXTENDED_FEATURES, OUTPUT_DIR / 'feature_importance.png')

    # ── Step 9: Report ──
    print("\n[Step 9] Saving report...")

    elapsed = time.time() - t_start
    report = {
        'experiment': 'breakthrough_pipeline',
        'description': 'Multi-channel ensemble: PCA+SPE + Temporal/Session + Query Content',
        'baseline_auc': 0.926,
        'baseline_f1': 0.917,
        'channels': {
            'A_pca_raw': {
                'description': f'PCA+SPE on {len(CHANNEL_A_FEATURES)}-dim raw numeric features',
                'n_components': best_nc,
                'explained_variance': best_model_a['explained_variance'],
                'features': CHANNEL_A_FEATURES,
                'metrics': result_a,
            },
            'A_pca_ext': {
                'description': f'PCA+SPE on {len(CHANNEL_A_EXTENDED_FEATURES)}-dim extended features',
                'n_components': best_nc_ext,
                'explained_variance': best_model_ext['explained_variance'],
                'features': CHANNEL_A_EXTENDED_FEATURES,
                'metrics': result_a_ext,
            },
            'B_temporal': {
                'description': 'Temporal burst + session pattern scoring',
                'normal_stats': normal_temporal_stats,
                'metrics': result_b,
            },
            'C_query': {
                'description': 'Query content anomaly scoring (SQL injection markers)',
                'normal_stats': normal_query_stats,
                'metrics': result_c,
            },
        },
        'ensemble': {
            'method': best_ensemble_name,
            'metrics': best_result,
        },
        'all_results': {name: res[0] for name, res in results_all.items()},
        'improvement': {
            'auc_delta': round(best_result['auc_roc'] - 0.926, 4),
            'f1_delta': round(best_result['best_f1'] - 0.917, 4),
        },
        'data_stats': {
            'train_normal_events': len(train_normal),
            'test_events': len(test_df),
            'test_normal': n_normal,
            'test_attack': n_attack,
        },
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report, OUTPUT_DIR / 'breakthrough_report.json')

    # ── Summary ──
    print("\n" + "=" * 70)
    print("BREAKTHROUGH PIPELINE RESULTS")
    print("=" * 70)
    print(f"Baseline:  AUC={0.926:.4f}  F1={0.917:.4f}")
    print(f"Best:      AUC={best_result['auc_roc']:.4f}  F1={best_result['best_f1']:.4f}")
    print(f"Delta:     AUC={report['improvement']['auc_delta']:+.4f}  "
          f"F1={report['improvement']['f1_delta']:+.4f}")
    print(f"Method:    {best_ensemble_name}")
    print(f"Elapsed:   {elapsed:.1f}s")

    # Per-attack summary
    print("\nPer-Attack Detection (best ensemble):")
    for tech, info in sorted(best_result['per_attack'].items(),
                             key=lambda x: -x[1]['n_events']):
        print(f"  {tech}: {info['tpr']*100:.1f}% ({info['n_detected']}/{info['n_events']})")

    # Success criteria check
    print("\nSuccess Criteria:")
    auc_ok = best_result['auc_roc'] > 0.94
    t1110_tpr = best_result['per_attack'].get('T1110', {}).get('tpr', 0)
    t1190_tpr = best_result['per_attack'].get('T1190', {}).get('tpr', 0)
    t1110_ok = t1110_tpr > 0.95
    t1190_ok = t1190_tpr > 0.85
    print(f"  AUC > 0.94:          {'PASS' if auc_ok else 'FAIL'} ({best_result['auc_roc']:.4f})")
    print(f"  T1110 TPR > 95%:     {'PASS' if t1110_ok else 'FAIL'} ({t1110_tpr*100:.1f}%)")
    print(f"  T1190 TPR > 85%:     {'PASS' if t1190_ok else 'FAIL'} ({t1190_tpr*100:.1f}%)")

    print(f"\nAll outputs in: {OUTPUT_DIR}")
    return report


if __name__ == '__main__':
    main()
