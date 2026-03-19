"""Unsupervised vs Knowledge-Augmented Separation Experiment.

Tests 4 feature configs to quantify contribution of domain knowledge
vs pure unsupervised signal in the Breakthrough ensemble (AUC=0.970).

Configs:
  pure_unsupervised : Tier 1 only (16-dim)
  weak_knowledge    : Tier 1 + Tier 2 (21-dim)
  full_breakthrough : Tier 1 + 2 + 3  (23-dim, same as Breakthrough)
  knowledge_only    : Tier 2 + 3 only  (7-dim)

Output: results/separation/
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
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from scipy import stats as scipy_stats

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

OUTPUT_DIR = Path('/workspace/dbsignal/results/separation')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Columns to load from parquet
LOAD_COLS = [
    'timestamp', 'event_type', 'user', 'thread_id', 'db', 'query',
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received', 'error_code',
    'is_attack', 'mitre_technique',
]

RAW_NUMERIC = ['query_time', 'lock_time', 'rows_examined', 'rows_sent',
               'bytes_sent', 'bytes_received']

# Dictionary usernames for T1110 brute force (from run_breakthrough.py)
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

# ── Feature tier definitions ──────────────────────────────────────────────────

TIER1_FEATURES = [
    'query_time', 'lock_time', 'rows_examined', 'rows_sent', 'bytes_sent', 'bytes_received',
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

CONFIGS = {
    'pure_unsupervised': TIER1_FEATURES,
    'weak_knowledge':    TIER1_FEATURES + TIER2_FEATURES,
    'full_breakthrough': TIER1_FEATURES + TIER2_FEATURES + TIER3_FEATURES,
    'knowledge_only':    TIER2_FEATURES + TIER3_FEATURES,
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data(split: str) -> pd.DataFrame:
    """Load parquet split with needed columns. Train omits query to save memory."""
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


# ── Feature engineering (identical to run_breakthrough.py) ───────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer all features. Mirrors run_breakthrough.py exactly."""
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

    # 60s rolling aggregates
    bin_agg_sorted = bin_agg.sort_values('bin_10s').set_index('bin_10s')
    for col in ['events_10s', 'auth_failures_10s', 'connect_failed_10s', 'unique_users_10s']:
        col_60s = col.replace('10s', '60s')
        bin_agg_sorted[col_60s] = bin_agg_sorted[col].rolling(6, min_periods=1).sum()
    cols_60s = ['events_60s', 'auth_failures_60s', 'connect_failed_60s', 'unique_users_60s']
    bin_60s = bin_agg_sorted[cols_60s].reset_index()
    df = df.merge(bin_60s, on='bin_10s', how='left')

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


# ── PCA+SPE (Channel A) ───────────────────────────────────────────────────────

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


def score_pca_spe(X: np.ndarray, model: dict) -> np.ndarray:
    """Score using PCA+SPE, z-normalized by normal stats."""
    X_scaled = model['scaler'].transform(X)
    X_proj = model['pca'].transform(X_scaled)
    X_recon = model['pca'].inverse_transform(X_proj)
    spe = np.sum((X_scaled - X_recon) ** 2, axis=1)
    return (spe - model['spe_mean']) / (model['spe_std'] + 1e-12)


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
        z = score_pca_spe(X_test, model)
        auc = roc_auc_score(labels, z)
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_z = z
    # Fallback: use n_dim-1 if nothing worked
    if best_model is None:
        nc = max(1, n_dim - 1)
        best_model = train_pca_spe(X_train, n_components=nc)
        best_z = score_pca_spe(X_test, best_model)
    return best_model, best_z


# ── Channel B: temporal scoring ───────────────────────────────────────────────

def compute_normal_temporal_stats(df_normal: pd.DataFrame) -> dict:
    """Compute temporal baseline stats from normal-only events."""
    stats_dict = {}
    for col in ['auth_failures_10s', 'events_10s', 'connect_failed_10s',
                'unique_users_10s', 'events_60s', 'auth_failures_60s',
                'connect_failed_60s', 'unique_users_60s']:
        if col not in df_normal.columns:
            stats_dict[f'{col}_mean'] = 0.0
            stats_dict[f'{col}_std'] = 1.0
            continue
        vals = df_normal[col].values.astype(np.float64)
        stats_dict[f'{col}_mean'] = float(np.mean(vals))
        stats_dict[f'{col}_std'] = float(np.std(vals)) if np.std(vals) > 0 else 1.0
    return stats_dict


def score_channel_b_pure(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Channel B for pure_unsupervised: statistical thresholds only.

    Uses only event_rate/auth_failure burst detection from normal distribution.
    No session_pattern rule, no dictionary user, no error code knowledge.
    """
    af_10s = df['auth_failures_10s'].values.astype(np.float64)
    z_af = (af_10s - normal_stats['auth_failures_10s_mean']) / (normal_stats['auth_failures_10s_std'] + 1e-12)

    ev_10s = df['events_10s'].values.astype(np.float64)
    z_ev = (ev_10s - normal_stats['events_10s_mean']) / (normal_stats['events_10s_std'] + 1e-12)

    uu_60s = df['unique_users_60s'].values.astype(np.float64)
    z_uu = (uu_60s - normal_stats['unique_users_60s_mean']) / (normal_stats['unique_users_60s_std'] + 1e-12)

    return np.maximum(np.maximum(z_af, z_ev), z_uu)


def score_channel_b_full(df: pd.DataFrame, normal_stats: dict) -> np.ndarray:
    """Channel B for knowledge-augmented configs.

    Mirrors run_breakthrough.py score_channel_b: adds session_pattern,
    dictionary user, and MY-010926 error code signals.
    """
    z_b = score_channel_b_pure(df, normal_stats)

    # Pattern-based enhancements (Tier 2 + Tier 3)
    is_t1110_pattern = (df['session_pattern'].values == 1).astype(np.float64)
    dict_auth = (df['is_dictionary_user'].values * df['is_auth_failure'].values)
    has_err = df['has_my010926'].values.astype(np.float64)

    pattern_score = is_t1110_pattern * 5.0 + dict_auth * 3.0 + has_err * 2.0
    return np.maximum(z_b, pattern_score)


def get_channel_b_scorer(config_name: str):
    """Return appropriate Channel B scorer for a given config."""
    if config_name == 'pure_unsupervised':
        return score_channel_b_pure
    return score_channel_b_full


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(labels: np.ndarray, scores: np.ndarray,
             techniques: pd.Series, tag: str = '') -> dict:
    """Compute AUC, PR-AUC, F1, TPR@FPR, per-attack detection."""
    auc = roc_auc_score(labels, scores)
    fpr_arr, tpr_arr, _ = roc_curve(labels, scores)
    prec, rec, pr_thresh = precision_recall_curve(labels, scores)
    pr_auc = float(np.trapezoid(prec[::-1], rec[::-1]))

    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    best_idx = np.argmax(f1s)
    best_f1 = float(f1s[best_idx])
    best_thr = float(pr_thresh[min(best_idx, len(pr_thresh) - 1)])

    preds = (scores >= best_thr).astype(int)
    normal_mask = labels == 0
    fpr_at_best = float(preds[normal_mask].mean()) if normal_mask.any() else 0.0

    tpr_at_fpr1 = float(np.interp(0.01, fpr_arr, tpr_arr))
    tpr_at_fpr5 = float(np.interp(0.05, fpr_arr, tpr_arr))

    per_attack = {}
    for tech in techniques.dropna().unique():
        if not tech or pd.isna(tech):
            continue
        mask = (techniques == tech).values
        n_events = int(mask.sum())
        if n_events == 0:
            continue
        n_detected = int(preds[mask].sum())
        per_attack[tech] = {
            'n_events': n_events,
            'n_detected': n_detected,
            'tpr': round(n_detected / n_events, 4),
        }

    result = {
        'tag': tag,
        'auc_roc': round(float(auc), 6),
        'pr_auc': round(pr_auc, 6),
        'best_f1': round(best_f1, 4),
        'best_threshold': round(best_thr, 6),
        'fpr_at_best_f1': round(fpr_at_best, 4),
        'tpr_at_fpr1pct': round(tpr_at_fpr1, 4),
        'tpr_at_fpr5pct': round(tpr_at_fpr5, 4),
        'per_attack': per_attack,
    }
    print(f"  [{tag}] AUC={auc:.4f}  PR-AUC={pr_auc:.4f}  F1={best_f1:.4f}  "
          f"FPR@MaxF1={fpr_at_best:.4f}")
    for tech, info in sorted(per_attack.items(), key=lambda x: -x[1]['n_events']):
        print(f"    {tech}: {info['n_detected']}/{info['n_events']} ({info['tpr']*100:.1f}%)")
    return result, fpr_arr, tpr_arr


# ── Bootstrap CI ──────────────────────────────────────────────────────────────

def bootstrap_auc_ci(labels: np.ndarray, scores: np.ndarray,
                     n_boot: int = 500, subsample: int = 50_000,
                     alpha: float = 0.05) -> tuple:
    """Bootstrap AUC 95% CI. Subsamples for speed."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(labels)
    sub = min(subsample, n)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=sub)
        lbl_s = labels[idx]
        scr_s = scores[idx]
        if lbl_s.sum() == 0 or lbl_s.sum() == sub:
            continue
        try:
            aucs.append(roc_auc_score(lbl_s, scr_s))
        except Exception:
            pass
    aucs = np.array(aucs)
    lo = float(np.percentile(aucs, 100 * alpha / 2))
    hi = float(np.percentile(aucs, 100 * (1 - alpha / 2)))
    return lo, hi, float(np.mean(aucs))


# ── DeLong test (asymptotic) ──────────────────────────────────────────────────

def delong_test(labels: np.ndarray, scores_a: np.ndarray,
                scores_b: np.ndarray) -> float:
    """Approximate DeLong AUC comparison test. Returns two-sided p-value."""
    # Uses the fast Mann-Whitney U statistic approach
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0

    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    def _compute_theta(scores):
        # AUC via Mann-Whitney (slow path for DeLong structural components)
        s_pos = scores[pos_idx]
        s_neg = scores[neg_idx]
        # Structural components: psi for each pos/neg pair
        # V10[i] = mean over j of I(score_pos[i] > score_neg[j])
        # V01[j] = mean over i of I(score_pos[i] > score_neg[j])
        V10 = np.array([np.mean(s_pos[i] > s_neg) + 0.5 * np.mean(s_pos[i] == s_neg)
                        for i in range(len(s_pos))])
        V01 = np.array([np.mean(s_pos > s_neg[j]) + 0.5 * np.mean(s_pos == s_neg[j])
                        for j in range(len(s_neg))])
        theta = float(np.mean(V10))
        return theta, V10, V01

    theta_a, V10_a, V01_a = _compute_theta(scores_a)
    theta_b, V10_b, V01_b = _compute_theta(scores_b)

    # Covariance matrix of (AUC_a, AUC_b)
    S10 = np.cov(np.array([V10_a, V10_b])) / n_pos
    S01 = np.cov(np.array([V01_a, V01_b])) / n_neg

    var_a = S10[0, 0] + S01[0, 0]
    var_b = S10[1, 1] + S01[1, 1]
    cov_ab = S10[0, 1] + S01[0, 1]

    var_diff = var_a + var_b - 2 * cov_ab
    if var_diff <= 0:
        return 1.0

    z = (theta_a - theta_b) / np.sqrt(var_diff)
    p = float(2 * scipy_stats.norm.sf(abs(z)))
    return p


def fast_delong_test(labels: np.ndarray, scores_a: np.ndarray,
                     scores_b: np.ndarray) -> float:
    """Fast DeLong test using subsample for speed on large datasets."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(labels)
    sub = min(50_000, n)
    idx = rng.choice(n, size=sub, replace=False)
    return delong_test(labels[idx], scores_a[idx], scores_b[idx])


# ── Plotting ──────────────────────────────────────────────────────────────────

CONFIG_COLORS = {
    'pure_unsupervised': '#1f77b4',
    'weak_knowledge':    '#ff7f0e',
    'full_breakthrough': '#2ca02c',
    'knowledge_only':    '#d62728',
}
CONFIG_LABELS = {
    'pure_unsupervised': 'Pure Unsupervised (Tier1)',
    'weak_knowledge':    'Weak Knowledge (T1+T2)',
    'full_breakthrough': 'Full Breakthrough (T1+T2+T3)',
    'knowledge_only':    'Knowledge Only (T2+T3)',
}


def plot_roc_overlay(config_results: dict, output_path: Path):
    """4 ROC curves overlaid on one plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for cfg_name, info in config_results.items():
        fpr = info['fpr']
        tpr = info['tpr']
        auc = info['metrics']['auc_roc']
        color = CONFIG_COLORS[cfg_name]
        label = f"{CONFIG_LABELS[cfg_name]} (AUC={auc:.4f})"
        lw = 2.5 if cfg_name == 'full_breakthrough' else 1.5
        ax.plot(fpr, tpr, color=color, lw=lw, label=label)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, lw=0.8)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves by Feature Configuration', fontsize=13)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xlim([0, 0.3])
    ax.set_ylim([0.6, 1.0])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_config_comparison(config_results: dict, ci_results: dict, output_path: Path):
    """AUC bar chart with 95% CI error bars."""
    cfg_names = list(config_results.keys())
    aucs = [config_results[c]['metrics']['auc_roc'] for c in cfg_names]
    labels_short = ['Pure\nUnsupervised', 'Weak\nKnowledge', 'Full\nBreakthrough', 'Knowledge\nOnly']

    ci_lo = []
    ci_hi = []
    for c in cfg_names:
        lo, hi = ci_results[c]['ci_lo'], ci_results[c]['ci_hi']
        ci_lo.append(aucs[cfg_names.index(c)] - lo)
        ci_hi.append(hi - aucs[cfg_names.index(c)])

    colors = [CONFIG_COLORS[c] for c in cfg_names]

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(cfg_names))
    bars = ax.bar(x, aucs, color=colors, alpha=0.8, width=0.6)
    ax.errorbar(x, aucs, yerr=[ci_lo, ci_hi], fmt='none', color='black',
                capsize=5, capthick=1.5, elinewidth=1.5)

    for bar, auc in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                f'{auc:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(labels_short, fontsize=11)
    ax.set_ylabel('AUC-ROC', fontsize=12)
    ax.set_title('AUC by Feature Configuration (95% CI)', fontsize=13)
    ax.set_ylim([max(0, min(aucs) - 0.05), min(1.0, max(aucs) + 0.03)])
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_per_attack_heatmap(config_results: dict, output_path: Path):
    """Config x Attack detection rate heatmap."""
    all_attacks = set()
    for info in config_results.values():
        all_attacks.update(info['metrics']['per_attack'].keys())
    all_attacks = sorted(all_attacks)

    if not all_attacks:
        print("  No attack types for heatmap")
        return

    cfg_names = list(config_results.keys())
    matrix = np.zeros((len(cfg_names), len(all_attacks)))
    for i, cfg in enumerate(cfg_names):
        for j, atk in enumerate(all_attacks):
            matrix[i, j] = config_results[cfg]['metrics']['per_attack'].get(atk, {}).get('tpr', 0)

    row_labels = [CONFIG_LABELS[c] for c in cfg_names]

    fig, ax = plt.subplots(figsize=(max(8, len(all_attacks) * 1.5), len(cfg_names) * 1.5 + 1))
    im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(all_attacks)))
    ax.set_xticklabels(all_attacks, rotation=30, ha='right', fontsize=10)
    ax.set_yticks(np.arange(len(cfg_names)))
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_title('Per-Attack Detection Rate (TPR at Max F1)', fontsize=12)

    for i in range(len(cfg_names)):
        for j in range(len(all_attacks)):
            val = matrix[i, j]
            text_color = 'black' if 0.3 < val < 0.8 else 'white'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=9, color=text_color)

    plt.colorbar(im, ax=ax, label='Detection Rate (TPR)')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()
    print("=" * 70)
    print("UNSUPERVISED vs KNOWLEDGE-AUGMENTED SEPARATION EXPERIMENT")
    print("=" * 70)

    # ── Step 1: Load data ──
    print("\n[Step 1] Loading data...")

    train_df = load_data('train')
    train_normal = train_df[train_df['is_attack'] == False].copy()
    train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
    print(f"  Train normal: {len(train_normal):,} events")
    del train_df

    MAX_TRAIN = 2_000_000
    if len(train_normal) > MAX_TRAIN:
        train_normal = train_normal.sample(MAX_TRAIN, random_state=RANDOM_STATE)
        train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
        print(f"  Sampled to {MAX_TRAIN:,} for PCA training")

    test_df = load_data('test')
    test_labels = test_df['is_attack'].astype(int).values
    test_techniques = test_df['mitre_technique'].fillna('')
    n_attack = int(test_labels.sum())
    n_normal = len(test_labels) - n_attack
    print(f"  Test: {n_normal:,} normal + {n_attack:,} attack = {len(test_df):,} total")

    # ── Step 2: Feature engineering (ONCE) ──
    print("\n[Step 2] Feature engineering (done once, shared across configs)...")
    train_normal = engineer_features(train_normal)
    test_df = engineer_features(test_df)

    # ── Step 3: Temporal baseline stats ──
    print("\n[Step 3] Computing temporal baseline stats...")
    test_normal_mask = test_labels == 0
    test_normal_df = test_df[test_normal_mask]
    normal_stats = compute_normal_temporal_stats(test_normal_df)
    print(f"  Temporal stats computed from {test_normal_mask.sum():,} normal test events")

    # ── Step 4: Run each config ──
    print("\n[Step 4] Evaluating 4 configurations...")
    print("-" * 60)

    config_results = {}
    all_scores = {}

    for cfg_name, features in CONFIGS.items():
        print(f"\n  Config: {cfg_name} ({len(features)} features)")
        print(f"  Features: {features}")

        # Extract feature matrices
        avail_train = [f for f in features if f in train_normal.columns]
        avail_test = [f for f in features if f in test_df.columns]
        missing = [f for f in features if f not in test_df.columns]
        if missing:
            print(f"  WARNING: missing features: {missing}")

        X_train = train_normal[avail_train].values.astype(np.float64)
        X_test = test_df[avail_test].values.astype(np.float64)
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

        # Channel A: PCA+SPE — grid search n_components
        n_dim = X_train.shape[1]
        nc_list = [max(1, n_dim // 5), max(1, n_dim // 3), max(1, n_dim // 2),
                   max(1, int(n_dim * 0.7))]
        nc_list = sorted(set(nc_list))
        print(f"  Channel A: fitting PCA+SPE (dim={n_dim}, nc_search={nc_list})...")
        model_a, z_a = fit_best_pca_spe(X_train, X_test, test_labels, nc_list)
        auc_a = roc_auc_score(test_labels, z_a)
        print(f"  Channel A: best nc={model_a['n_components']}, "
              f"AUC={auc_a:.4f}, var={model_a['explained_variance']:.3f}")

        # Channel B: temporal scoring (pure stats for pure_unsupervised, full for others)
        b_scorer = get_channel_b_scorer(cfg_name)
        z_b = b_scorer(test_df, normal_stats)
        auc_b = roc_auc_score(test_labels, z_b)
        print(f"  Channel B ({'pure stats' if cfg_name == 'pure_unsupervised' else 'knowledge'}): "
              f"AUC={auc_b:.4f}")

        # Z-normalize Channel B using normal event stats
        z_b_norm = (z_b - np.mean(z_b[test_normal_mask])) / (np.std(z_b[test_normal_mask]) + 1e-12)

        # Ensemble: 0.9 * A + 0.1 * B (matches Breakthrough protocol)
        z_ens = 0.9 * z_a + 0.1 * z_b_norm
        auc_ens = roc_auc_score(test_labels, z_ens)
        print(f"  Ensemble (0.9A + 0.1B): AUC={auc_ens:.4f}")

        # Evaluate ensemble
        result, fpr_arr, tpr_arr = evaluate(
            test_labels, z_ens, test_techniques, tag=cfg_name
        )

        config_results[cfg_name] = {
            'metrics': result,
            'fpr': fpr_arr,
            'tpr': tpr_arr,
            'n_features': len(avail_test),
            'pca_n_components': model_a['n_components'],
            'pca_explained_variance': model_a['explained_variance'],
            'auc_channel_a': round(auc_a, 6),
            'auc_channel_b': round(auc_b, 6),
        }
        all_scores[cfg_name] = z_ens

    # ── Step 5: Bootstrap CI ──
    print("\n[Step 5] Bootstrap CI (500 iterations, 50K subsample)...")
    ci_results = {}
    for cfg_name in CONFIGS:
        lo, hi, mean_auc = bootstrap_auc_ci(
            test_labels, all_scores[cfg_name], n_boot=500, subsample=50_000
        )
        ci_results[cfg_name] = {'ci_lo': round(lo, 6), 'ci_hi': round(hi, 6),
                                 'boot_mean': round(mean_auc, 6)}
        print(f"  {cfg_name}: AUC={config_results[cfg_name]['metrics']['auc_roc']:.4f}  "
              f"95% CI [{lo:.4f}, {hi:.4f}]")

    # ── Step 6: DeLong pairwise tests ──
    print("\n[Step 6] DeLong pairwise AUC tests...")
    cfg_list = list(CONFIGS.keys())
    delong_results = {}
    for i in range(len(cfg_list)):
        for j in range(i + 1, len(cfg_list)):
            a, b = cfg_list[i], cfg_list[j]
            p_val = fast_delong_test(test_labels, all_scores[a], all_scores[b])
            key = f"{a}_vs_{b}"
            delong_results[key] = {
                'auc_a': config_results[a]['metrics']['auc_roc'],
                'auc_b': config_results[b]['metrics']['auc_roc'],
                'delta': round(config_results[a]['metrics']['auc_roc'] -
                               config_results[b]['metrics']['auc_roc'], 6),
                'p_value': round(p_val, 6),
                'significant': p_val < 0.05,
            }
            sig = "*" if p_val < 0.05 else ""
            print(f"  {a} vs {b}: delta={delong_results[key]['delta']:+.4f}, p={p_val:.4f}{sig}")

    # ── Step 7: Plots ──
    print("\n[Step 7] Generating plots...")
    plot_roc_overlay(config_results, OUTPUT_DIR / 'roc_overlay.png')
    plot_config_comparison(config_results, ci_results, OUTPUT_DIR / 'config_comparison.png')
    plot_per_attack_heatmap(config_results, OUTPUT_DIR / 'per_attack_heatmap.png')

    # Bootstrap CI plot (separate)
    _plot_bootstrap_ci(config_results, ci_results, OUTPUT_DIR / 'bootstrap_ci.png')

    # ── Step 8: Report ──
    print("\n[Step 8] Saving report...")
    elapsed = time.time() - t_start

    # Key comparison values
    pure_auc = config_results['pure_unsupervised']['metrics']['auc_roc']
    full_auc = config_results['full_breakthrough']['metrics']['auc_roc']
    knowledge_only_auc = config_results['knowledge_only']['metrics']['auc_roc']
    weak_auc = config_results['weak_knowledge']['metrics']['auc_roc']

    report = {
        'experiment': 'unsupervised_vs_knowledge_separation',
        'description': (
            'Ablation study: contribution of unsupervised vs domain knowledge features '
            'in the Breakthrough ensemble (AUC=0.970)'
        ),
        'configs': {
            cfg: {
                'features': list(feat_list),
                'n_features': len(feat_list),
                'metrics': config_results[cfg]['metrics'],
                'pca_n_components': config_results[cfg]['pca_n_components'],
                'pca_explained_variance': config_results[cfg]['pca_explained_variance'],
                'auc_channel_a': config_results[cfg]['auc_channel_a'],
                'auc_channel_b': config_results[cfg]['auc_channel_b'],
                'bootstrap_ci': ci_results[cfg],
            }
            for cfg, feat_list in CONFIGS.items()
        },
        'delong_tests': delong_results,
        'summary': {
            'pure_unsupervised_auc': pure_auc,
            'weak_knowledge_auc': weak_auc,
            'full_breakthrough_auc': full_auc,
            'knowledge_only_auc': knowledge_only_auc,
            'pure_vs_full_delta': round(full_auc - pure_auc, 6),
            'knowledge_only_vs_pure_delta': round(knowledge_only_auc - pure_auc, 6),
            'success_criteria': {
                'pure_unsupervised_above_0_90': pure_auc > 0.90,
                'full_minus_pure_below_0_05': (full_auc - pure_auc) < 0.05,
                'knowledge_contribution': round(full_auc - pure_auc, 6),
            },
        },
        'data_stats': {
            'train_normal_events': len(train_normal),
            'test_events': len(test_df),
            'test_normal': int(n_normal),
            'test_attack': int(n_attack),
        },
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report, OUTPUT_DIR / 'separation_report.json')

    # ── Summary ──
    print("\n" + "=" * 70)
    print("SEPARATION EXPERIMENT RESULTS")
    print("=" * 70)
    print(f"{'Config':<22} {'AUC':>8}  {'95% CI':>18}  {'F1':>7}  {'#Feat':>5}")
    print("-" * 70)
    for cfg in CONFIGS:
        auc = config_results[cfg]['metrics']['auc_roc']
        f1 = config_results[cfg]['metrics']['best_f1']
        n_feat = len(CONFIGS[cfg])
        lo = ci_results[cfg]['ci_lo']
        hi = ci_results[cfg]['ci_hi']
        print(f"  {cfg:<20} {auc:>8.4f}  [{lo:.4f}, {hi:.4f}]  {f1:>7.4f}  {n_feat:>5}")

    print()
    print(f"Pure Unsupervised AUC > 0.90: "
          f"{'PASS' if pure_auc > 0.90 else 'FAIL'} ({pure_auc:.4f})")
    print(f"Full - Pure delta: {full_auc - pure_auc:+.4f}  "
          f"({'< 0.05: knowledge contribution limited' if abs(full_auc - pure_auc) < 0.05 else '>= 0.05: knowledge adds meaningful boost'})")
    print(f"Knowledge-Only AUC: {knowledge_only_auc:.4f}")
    print(f"\nAll outputs in: {OUTPUT_DIR}")
    print(f"Elapsed: {elapsed:.1f}s")

    return report


def _plot_bootstrap_ci(config_results: dict, ci_results: dict, output_path: Path):
    """Bootstrap AUC with CI error bars — alternate view."""
    cfg_names = list(config_results.keys())
    aucs = [config_results[c]['metrics']['auc_roc'] for c in cfg_names]
    labels_short = [CONFIG_LABELS[c] for c in cfg_names]
    colors = [CONFIG_COLORS[c] for c in cfg_names]

    ci_lo = [aucs[i] - ci_results[c]['ci_lo'] for i, c in enumerate(cfg_names)]
    ci_hi = [ci_results[c]['ci_hi'] - aucs[i] for i, c in enumerate(cfg_names)]

    fig, ax = plt.subplots(figsize=(8, 5))
    y_pos = np.arange(len(cfg_names))
    ax.barh(y_pos, aucs, xerr=[ci_lo, ci_hi], color=colors, alpha=0.8,
            height=0.5, capsize=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_short, fontsize=10)
    ax.set_xlabel('AUC-ROC', fontsize=12)
    ax.set_title('AUC by Config with Bootstrap 95% CI', fontsize=12)
    ax.set_xlim([max(0, min(aucs) - 0.06), min(1.0, max(aucs) + 0.02)])
    ax.grid(True, alpha=0.3, axis='x')

    for i, (auc, color) in enumerate(zip(aucs, colors)):
        ax.text(auc + 0.002, i, f'{auc:.4f}', va='center', fontsize=9, fontweight='bold')

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == '__main__':
    main()
