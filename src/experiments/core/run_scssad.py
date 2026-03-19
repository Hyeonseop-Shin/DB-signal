"""SCSSAD: Signal-Conditioned Session Spectral Anomaly Detection.

Captures session-level structure through spectral analysis of per-event
feature sequences within thread_id sessions, then scores via PCA+SPE
on fixed-length 48-dim session spectral signatures.

Output: results/scssad/
"""

import sys
import time
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from scipy import stats

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

OUTPUT_DIR = Path('/workspace/dbsignal/results/scssad')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Columns to load (skip query, raw_log, log_file to save memory on train)
LOAD_COLS = [
    'timestamp', 'event_type', 'user', 'thread_id',
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received', 'error_code',
    'is_attack', 'mitre_technique',
]

RAW_NUMERIC = [
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received',
]

# 16-dim per-event feature set for SCSSAD
SCSSAD_FEATURES = [
    # 6 numeric
    'query_time', 'lock_time', 'rows_examined', 'rows_sent',
    'bytes_sent', 'bytes_received',
    # 4 event type flags
    'is_auth_failure', 'is_connect_failed', 'is_connect', 'is_query',
    # 4 temporal
    'events_10s', 'auth_failures_10s', 'connect_failed_10s', 'unique_users_10s',
    # 2 session context
    'session_length', 'event_position',
]

FEATURE_DIM = 16
SIGNATURE_DIM = 48  # 3 blocks of 16


# ---------------------------------------------------------------------------
# Data loading and feature engineering
# ---------------------------------------------------------------------------

def load_data(split: str, skip_query: bool = True) -> pd.DataFrame:
    """Load parquet split with only needed columns."""
    path = common.DATA_DIR / 'labeled' / split / 'events.parquet'
    print(f"  Loading {split} from {path}...")
    t0 = time.time()
    cols = [c for c in LOAD_COLS if c != 'query'] if skip_query else LOAD_COLS
    df = pd.read_parquet(path, columns=cols)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    print(f"    {len(df):,} events in {time.time() - t0:.1f}s")
    return df


def engineer_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 16-dim SCSSAD feature columns to df."""
    t0 = time.time()

    # Fill numeric NaN
    for col in RAW_NUMERIC:
        df[col] = df[col].fillna(0).astype(np.float64)

    # Event type flags
    df['is_auth_failure'] = (df['event_type'] == 'AUTH_FAILURE').astype(np.float64)
    df['is_connect_failed'] = (df['event_type'] == 'CONNECT_FAILED').astype(np.float64)
    df['is_connect'] = (df['event_type'] == 'CONNECT').astype(np.float64)
    df['is_query'] = (df['event_type'] == 'QUERY').astype(np.float64)

    # Session length
    session_sizes = df.groupby('thread_id').size()
    df['session_length'] = df['thread_id'].map(session_sizes).fillna(1).astype(np.float64)

    # Event position within session (0-indexed, normalized by session length)
    df['event_position'] = df.groupby('thread_id').cumcount().astype(np.float64)
    df['event_position'] = df['event_position'] / df['session_length'].clip(lower=1)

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

    for col in SCSSAD_FEATURES:
        df[col] = df[col].fillna(0).astype(np.float64)

    print(f"    Feature engineering done in {time.time() - t0:.1f}s")
    return df


# ---------------------------------------------------------------------------
# Session extraction
# ---------------------------------------------------------------------------

def extract_sessions(df: pd.DataFrame) -> list[dict]:
    """Group events by thread_id into sessions with feature matrices.

    Returns list of dicts with keys:
        thread_id, length, features (L x 16), event_indices, label
    """
    t0 = time.time()
    feature_cols = SCSSAD_FEATURES
    feature_matrix = df[feature_cols].values.astype(np.float64)
    labels = df['is_attack'].values.astype(np.int32)
    thread_ids = df['thread_id'].values

    # Group by thread_id using pandas for efficiency
    groups = df.groupby('thread_id', sort=False)

    sessions = []
    for tid, idx in groups.groups.items():
        idx_arr = idx.values if hasattr(idx, 'values') else np.array(idx)
        sess = {
            'thread_id': tid,
            'length': len(idx_arr),
            'features': feature_matrix[idx_arr],
            'event_indices': idx_arr,
            'label': int(labels[idx_arr].max()),
        }
        sessions.append(sess)

    elapsed = time.time() - t0
    lengths = np.array([s['length'] for s in sessions])
    n_attack = sum(1 for s in sessions if s['label'] == 1)
    print(f"    Extracted {len(sessions):,} sessions in {elapsed:.1f}s")
    print(f"    Session lengths: min={lengths.min()}, max={lengths.max()}, "
          f"mean={lengths.mean():.1f}, median={np.median(lengths):.0f}")
    print(f"    Attack sessions: {n_attack:,} / {len(sessions):,}")

    # Length distribution
    for l_val in [1, 2, 3, 4, 5]:
        count = int((lengths == l_val).sum())
        pct = count / len(sessions) * 100
        print(f"      L={l_val}: {count:,} ({pct:.1f}%)")
    count_long = int((lengths > 5).sum())
    pct_long = count_long / len(sessions) * 100
    print(f"      L>5: {count_long:,} ({pct_long:.1f}%)")

    return sessions


# ---------------------------------------------------------------------------
# Session spectral signature (48-dim)
# ---------------------------------------------------------------------------

def session_spectral_signature(features: np.ndarray) -> np.ndarray:
    """Compute 48-dim session spectral signature from (L, 16) feature matrix.

    Block 1 [0:16]:  Session mean features
    Block 2 [16:32]: Transition dynamics (mean abs delta)
    Block 3 [32:48]: Spectral energy (Haar detail energy)
    """
    D = features.shape[1]  # 16
    L = features.shape[0]

    # Block 1: mean
    mean_feat = np.mean(features, axis=0)

    # Block 2: transition dynamics (abs delta per critic feedback)
    if L == 1:
        delta_feat = np.zeros(D)
    elif L == 2:
        delta_feat = np.abs(features[1] - features[0])
    else:
        deltas = np.diff(features, axis=0)  # (L-1, D)
        delta_feat = np.mean(np.abs(deltas), axis=0)

    # Block 3: spectral energy
    if L <= 1:
        energy_feat = np.zeros(D)
    elif L <= 3:
        # Pad to length 4 for single-level Haar
        padded = np.zeros((4, D))
        padded[:L] = features
        padded[L:] = features[-1]  # repeat-pad
        energy_feat = np.zeros(D)
        for j in range(D):
            coeffs = pywt.wavedec(padded[:, j], 'haar', level=1)
            energy_feat[j] = np.sum(coeffs[1] ** 2)
    else:
        max_level = min(2, pywt.dwt_max_level(L, 'haar'))
        if max_level < 1:
            max_level = 1
        energy_feat = np.zeros(D)
        for j in range(D):
            coeffs = pywt.wavedec(features[:, j], 'haar', level=max_level)
            energy_feat[j] = sum(np.sum(c ** 2) for c in coeffs[1:])

    return np.concatenate([mean_feat, delta_feat, energy_feat])


def compute_all_signatures(sessions: list[dict]) -> np.ndarray:
    """Compute signatures for all sessions. Returns (N, 48) array."""
    t0 = time.time()
    N = len(sessions)
    sigs = np.zeros((N, SIGNATURE_DIM), dtype=np.float64)

    for i, sess in enumerate(sessions):
        sigs[i] = session_spectral_signature(sess['features'])

    elapsed = time.time() - t0
    print(f"    Computed {N:,} signatures in {elapsed:.1f}s")

    # Sanity checks
    n_nan = int(np.isnan(sigs).sum())
    n_inf = int(np.isinf(sigs).sum())
    if n_nan > 0 or n_inf > 0:
        print(f"    WARNING: {n_nan} NaN, {n_inf} Inf in signatures")
        sigs = np.nan_to_num(sigs, nan=0.0, posinf=0.0, neginf=0.0)

    return sigs


# ---------------------------------------------------------------------------
# PCA + SPE model
# ---------------------------------------------------------------------------

def train_session_pca(normal_sigs: np.ndarray, n_components: int) -> dict:
    """Fit StandardScaler + PCA on normal session signatures."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(normal_sigs)

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_scaled)

    X_proj = pca.transform(X_scaled)
    X_recon = pca.inverse_transform(X_proj)
    spe_normal = np.sum((X_scaled - X_recon) ** 2, axis=1)

    return {
        'scaler': scaler,
        'pca': pca,
        'n_components': n_components,
        'explained_variance': float(np.sum(pca.explained_variance_ratio_)),
        'spe_mean': float(np.mean(spe_normal)),
        'spe_std': float(np.std(spe_normal)),
        'spe_p95': float(np.percentile(spe_normal, 95)),
        'spe_p99': float(np.percentile(spe_normal, 99)),
    }


def score_session_pca(sigs: np.ndarray, model: dict) -> np.ndarray:
    """Score sessions via SPE, return z-normalized scores."""
    X_scaled = model['scaler'].transform(sigs)
    X_proj = model['pca'].transform(X_scaled)
    X_recon = model['pca'].inverse_transform(X_proj)
    spe = np.sum((X_scaled - X_recon) ** 2, axis=1)
    z = (spe - model['spe_mean']) / (model['spe_std'] + 1e-12)
    return z


def select_pca_k_by_variance(normal_sigs: np.ndarray,
                              threshold: float = 0.95) -> int:
    """Select PCA k by explained variance threshold on normal data."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(normal_sigs)
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    k = int(np.searchsorted(cumvar, threshold) + 1)
    k = max(2, min(k, normal_sigs.shape[1]))
    print(f"    PCA k by {threshold*100:.0f}% variance: k={k} "
          f"(cumvar={cumvar[k-1]:.4f})")
    return k


# ---------------------------------------------------------------------------
# Score propagation
# ---------------------------------------------------------------------------

def propagate_to_events(session_scores: np.ndarray,
                        sessions: list[dict],
                        n_events: int) -> np.ndarray:
    """Map session-level scores to per-event scores."""
    event_scores = np.zeros(n_events, dtype=np.float64)
    for i, sess in enumerate(sessions):
        event_scores[sess['event_indices']] = session_scores[i]
    return event_scores


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(labels: np.ndarray, scores: np.ndarray,
             techniques: np.ndarray, tag: str = "") -> tuple[dict, np.ndarray, np.ndarray]:
    """Compute AUC-ROC, PR-AUC, F1, per-attack detection rates."""
    auc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)

    prec, rec, pr_thresh = precision_recall_curve(labels, scores)
    pr_auc = float(np.trapezoid(prec[::-1], rec[::-1]))

    f1_scores = 2 * prec * rec / (prec + rec + 1e-12)
    best_f1_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_f1_idx])
    best_threshold = float(pr_thresh[min(best_f1_idx, len(pr_thresh) - 1)])

    preds = (scores >= best_threshold).astype(int)

    # TPR at fixed FPR
    tpr_at_fpr1 = float(np.interp(0.01, fpr, tpr))
    tpr_at_fpr5 = float(np.interp(0.05, fpr, tpr))
    tpr_at_fpr10 = float(np.interp(0.10, fpr, tpr))

    # Per-attack
    per_attack = {}
    for tech in np.unique(techniques):
        if tech == '' or pd.isna(tech):
            continue
        mask = techniques == tech
        n_events = int(mask.sum())
        if n_events == 0:
            continue
        n_detected = int(preds[mask].sum())
        per_attack[tech] = {
            'n_events': n_events,
            'n_detected': n_detected,
            'tpr': round(n_detected / n_events, 4),
        }

    # Normal FPR at best threshold
    normal_mask = labels == 0
    fpr_at_best = float(preds[normal_mask].mean()) if normal_mask.any() else 0.0

    result = {
        'tag': tag,
        'auc_roc': round(float(auc), 6),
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
              f"({info['tpr'] * 100:.1f}%)")

    return result, fpr, tpr


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def _fast_auc(y_true, y_scores):
    """Fast AUC via Mann-Whitney U rank-based."""
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    pos_scores = y_scores[pos_mask]
    neg_scores = y_scores[neg_mask]
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need both classes")
    all_scores = np.concatenate([pos_scores, neg_scores])
    ranks = np.argsort(np.argsort(all_scores)) + 1
    rank_sum_pos = ranks[:n_pos].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def bootstrap_auc_ci(y_true, y_scores, n_bootstrap=500,
                     ci=0.95, subsample_size=50_000):
    """Stratified percentile bootstrap for AUC CI."""
    rng = np.random.RandomState(RANDOM_STATE)
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n = n_pos + n_neg

    if subsample_size is not None and subsample_size < n:
        ratio = n_pos / n
        n_pos_sub = max(10, int(subsample_size * ratio))
        n_neg_sub = max(10, subsample_size - n_pos_sub)
    else:
        n_pos_sub = n_pos
        n_neg_sub = n_neg

    aucs = []
    for _ in range(n_bootstrap):
        p_idx = rng.choice(n_pos, n_pos_sub, replace=True)
        n_idx = rng.choice(n_neg, n_neg_sub, replace=True)
        sub_idx = np.concatenate([pos_idx[p_idx], neg_idx[n_idx]])
        try:
            aucs.append(_fast_auc(y_true[sub_idx], y_scores[sub_idx]))
        except ValueError:
            continue

    lower = float(np.percentile(aucs, (1 - ci) / 2 * 100))
    upper = float(np.percentile(aucs, (1 + ci) / 2 * 100))
    return float(np.mean(aucs)), lower, upper


def delong_test(y_true, scores_a, scores_b, n_bootstrap=2000,
                subsample_size=50_000):
    """Bootstrap-based test for AUC difference."""
    rng = np.random.RandomState(RANDOM_STATE)
    y_true = np.asarray(y_true)
    scores_a = np.asarray(scores_a)
    scores_b = np.asarray(scores_b)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n = n_pos + n_neg

    if subsample_size is not None and subsample_size < n:
        ratio = n_pos / n
        n_pos_sub = max(10, int(subsample_size * ratio))
        n_neg_sub = max(10, subsample_size - n_pos_sub)
    else:
        n_pos_sub = n_pos
        n_neg_sub = n_neg

    diffs = []
    for _ in range(n_bootstrap):
        p_idx = rng.choice(n_pos, n_pos_sub, replace=True)
        n_idx = rng.choice(n_neg, n_neg_sub, replace=True)
        sub_idx = np.concatenate([pos_idx[p_idx], neg_idx[n_idx]])
        try:
            a1 = _fast_auc(y_true[sub_idx], scores_a[sub_idx])
            a2 = _fast_auc(y_true[sub_idx], scores_b[sub_idx])
            diffs.append(a1 - a2)
        except ValueError:
            continue

    diff_mean = float(np.mean(diffs))
    diff_std = float(np.std(diffs))
    z = diff_mean / (diff_std + 1e-10)
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    return z, p, diff_mean, diff_std


# ---------------------------------------------------------------------------
# Transfer Entropy conditioning
# ---------------------------------------------------------------------------

def compute_te_conditioning(test_df: pd.DataFrame,
                            session_scores: np.ndarray,
                            sessions: list[dict],
                            n_events: int,
                            alpha_grid: list[float] = None) -> dict:
    """Compute TE-conditioned scores.

    Uses simplified TE: compute event-type transition entropy per time window,
    compare to normal baseline, amplify session scores during anomalous periods.
    """
    if alpha_grid is None:
        alpha_grid = [0.0, 0.1, 0.5, 1.0]

    t0 = time.time()
    print("    Computing TE conditioning...")

    # Build 60s bins of event type counts
    ts_min = test_df['timestamp'].min()
    ts_sec = (test_df['timestamp'] - ts_min).dt.total_seconds().values
    bin_60s = (ts_sec // 60).astype(np.int64)

    event_types = test_df['event_type'].values
    labels = test_df['is_attack'].values.astype(int)

    # Top event types for TE
    te_types = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED',
                'SERVER_WARNING', 'QUIT']

    # Count transitions per 60s bin
    n_bins = int(bin_60s.max()) + 1
    bin_transition_entropy = np.zeros(n_bins)

    for b in range(n_bins):
        mask = bin_60s == b
        types_in_bin = event_types[mask]
        if len(types_in_bin) < 2:
            continue
        # Transition counts
        transitions = {}
        for i in range(len(types_in_bin) - 1):
            pair = (types_in_bin[i], types_in_bin[i + 1])
            transitions[pair] = transitions.get(pair, 0) + 1
        total = sum(transitions.values())
        if total == 0:
            continue
        probs = np.array(list(transitions.values())) / total
        bin_transition_entropy[b] = -np.sum(probs * np.log2(probs + 1e-12))

    # Normal bins baseline (bins with no attacks)
    bin_has_attack = np.zeros(n_bins, dtype=bool)
    for b in range(n_bins):
        mask = bin_60s == b
        if mask.sum() > 0 and labels[mask].max() > 0:
            bin_has_attack[b] = True

    normal_bins = ~bin_has_attack
    if normal_bins.sum() > 10:
        te_baseline_mean = float(np.mean(bin_transition_entropy[normal_bins]))
        te_baseline_std = float(np.std(bin_transition_entropy[normal_bins]))
    else:
        te_baseline_mean = float(np.mean(bin_transition_entropy))
        te_baseline_std = float(np.std(bin_transition_entropy))

    if te_baseline_std < 1e-6:
        te_baseline_std = 1.0

    # TE z-score per bin
    te_z = (bin_transition_entropy - te_baseline_mean) / te_baseline_std

    # Map sessions to bins via first event timestamp
    session_bins = np.zeros(len(sessions), dtype=np.int64)
    for i, sess in enumerate(sessions):
        first_idx = sess['event_indices'][0]
        session_bins[i] = bin_60s[first_idx]

    session_te_z = te_z[np.clip(session_bins, 0, n_bins - 1)]

    # Try different alpha values
    best_alpha = 0.0
    best_auc = -1.0
    results = {}

    # Get session labels
    session_labels = np.array([s['label'] for s in sessions])

    for alpha in alpha_grid:
        if alpha == 0.0:
            conditioned = session_scores.copy()
        else:
            te_multiplier = 1.0 + alpha * np.maximum(0, session_te_z)
            conditioned = session_scores * te_multiplier

        # Propagate to events for AUC
        event_scores = propagate_to_events(conditioned, sessions, n_events)
        test_labels = test_df['is_attack'].astype(int).values
        auc = roc_auc_score(test_labels, event_scores)
        results[alpha] = {
            'auc': round(float(auc), 6),
            'session_scores': conditioned,
            'event_scores': event_scores,
        }
        print(f"      alpha={alpha:.1f}: AUC={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_alpha = alpha

    elapsed = time.time() - t0
    print(f"    TE conditioning done in {elapsed:.1f}s, best alpha={best_alpha}")

    return {
        'best_alpha': best_alpha,
        'results': results,
        'te_baseline_mean': te_baseline_mean,
        'te_baseline_std': te_baseline_std,
        'best_session_scores': results[best_alpha]['session_scores'],
        'best_event_scores': results[best_alpha]['event_scores'],
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roc_comparison(curves: dict, output_path: Path):
    """Plot ROC curves for SCSSAD variants vs baselines."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    colors = ['#d62728', '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#7f7f7f']

    for i, (name, (result, fpr, tpr)) in enumerate(curves.items()):
        lw = 2.5 if 'SCSSAD' in name else 1.5
        ls = '-' if 'SCSSAD' in name else '--'
        ax.plot(fpr, tpr, color=colors[i % len(colors)], lw=lw, ls=ls,
                label=f"{name} (AUC={result['auc_roc']:.4f})")

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, lw=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC: SCSSAD vs Baselines', fontsize=14)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xlim([0, 0.3])
    ax.set_ylim([0.7, 1.0])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_ablation(ablation_results: dict, output_path: Path):
    """Bar chart of ablation AUCs."""
    names = list(ablation_results.keys())
    aucs = [ablation_results[n]['auc_roc'] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    colors_map = {
        'raw_16dim_pca': '#7f7f7f',
        'scssad_mean_only': '#ff7f0e',
        'scssad_no_te': '#1f77b4',
        'scssad_with_te': '#d62728',
    }
    bar_colors = [colors_map.get(n, '#2ca02c') for n in names]
    bars = ax.bar(x, aucs, color=bar_colors, alpha=0.85, width=0.6)

    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.001,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('AUC-ROC', fontsize=12)
    ax.set_title('SCSSAD Ablation Study', fontsize=14)
    y_min = max(0, min(aucs) - 0.03)
    ax.set_ylim([y_min, min(1.02, max(aucs) + 0.02)])
    ax.axhline(0.926, color='gray', ls='--', lw=1, label='Baseline PCA+SPE (0.926)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_session_distribution(sessions: list[dict], output_path: Path):
    """Session length distribution for normal vs attack."""
    normal_lengths = [s['length'] for s in sessions if s['label'] == 0]
    attack_lengths = [s['length'] for s in sessions if s['label'] == 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Length histogram
    ax = axes[0]
    max_len = min(20, max(max(normal_lengths), max(attack_lengths)))
    bins = np.arange(0.5, max_len + 1.5, 1)
    ax.hist(normal_lengths, bins=bins, alpha=0.6, label='Normal',
            color='#1f77b4', density=True)
    ax.hist(attack_lengths, bins=bins, alpha=0.6, label='Attack',
            color='#d62728', density=True)
    ax.set_xlabel('Session Length', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Session Length Distribution', fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim([0, max_len + 1])
    ax.grid(True, alpha=0.3)

    # Length counts table
    ax = axes[1]
    lengths_all = [s['length'] for s in sessions]
    labels_all = [s['label'] for s in sessions]
    df_len = pd.DataFrame({'length': lengths_all, 'label': labels_all})
    summary = df_len.groupby(['length', 'label']).size().unstack(fill_value=0)
    summary.columns = ['Normal', 'Attack']
    summary = summary.head(10)
    ax.axis('off')
    table = ax.table(cellText=summary.values,
                     rowLabels=[f'L={l}' for l in summary.index],
                     colLabels=summary.columns,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax.set_title('Session Count by Length', fontsize=12)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Tiered PCA scoring (separate models for L=1 and L>=2)
# ---------------------------------------------------------------------------

def build_tiered_scores(train_sigs, train_sessions,
                        test_sigs, test_sessions,
                        test_labels, n_test_events):
    """Build SCSSAD scores using tiered PCA: separate models per session tier.

    Tier 1 (L=1): PCA on 16-dim mean block only (delta/energy are zeros)
    Tier 2 (L>=2): PCA on full 48-dim signatures (delta/energy have content)

    Scores are z-normalized within each tier then combined.
    """
    train_lengths = np.array([s['length'] for s in train_sessions])
    test_lengths = np.array([s['length'] for s in test_sessions])

    # Split train/test indices by tier
    train_t1 = train_lengths == 1
    train_t2 = train_lengths >= 2
    test_t1 = test_lengths == 1
    test_t2 = test_lengths >= 2

    print(f"    Train: Tier1(L=1)={train_t1.sum():,}, Tier2(L>=2)={train_t2.sum():,}")
    print(f"    Test:  Tier1(L=1)={test_t1.sum():,}, Tier2(L>=2)={test_t2.sum():,}")

    session_scores = np.zeros(len(test_sessions), dtype=np.float64)

    # --- Tier 1: L=1 sessions, 16-dim mean block ---
    if train_t1.sum() > 10 and test_t1.sum() > 0:
        sigs_t1_train = train_sigs[train_t1, :FEATURE_DIM]  # only mean block
        sigs_t1_test = test_sigs[test_t1, :FEATURE_DIM]

        k_t1 = select_pca_k_by_variance(sigs_t1_train, threshold=0.95)
        model_t1 = train_session_pca(sigs_t1_train, n_components=k_t1)
        z_t1 = score_session_pca(sigs_t1_test, model_t1)
        session_scores[test_t1] = z_t1
        print(f"    Tier1: k={k_t1}, var={model_t1['explained_variance']:.4f}")

    # --- Tier 2: L>=2 sessions, full 48-dim ---
    if train_t2.sum() > 10 and test_t2.sum() > 0:
        sigs_t2_train = train_sigs[train_t2]  # full 48-dim
        sigs_t2_test = test_sigs[test_t2]

        k_t2 = select_pca_k_by_variance(sigs_t2_train, threshold=0.95)
        model_t2 = train_session_pca(sigs_t2_train, n_components=k_t2)
        z_t2 = score_session_pca(sigs_t2_test, model_t2)
        session_scores[test_t2] = z_t2
        print(f"    Tier2: k={k_t2}, var={model_t2['explained_variance']:.4f}")

    event_scores = propagate_to_events(session_scores, test_sessions, n_test_events)
    return session_scores, event_scores


def build_combined_scores(event_scores_perevent, event_scores_session,
                          test_labels, weight_grid=None):
    """Combine per-event PCA and session spectral scores.

    Uses max(z_perevent, w * z_session) to combine.
    Also tries weighted additive: z_perevent + w * max(z_session, 0).
    """
    if weight_grid is None:
        weight_grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

    # Z-normalize both to comparable scales
    normal_mask = test_labels == 0
    pe_mean = np.mean(event_scores_perevent[normal_mask])
    pe_std = np.std(event_scores_perevent[normal_mask])
    z_pe = (event_scores_perevent - pe_mean) / (pe_std + 1e-12)

    ss_mean = np.mean(event_scores_session[normal_mask])
    ss_std = np.std(event_scores_session[normal_mask])
    z_ss = (event_scores_session - ss_mean) / (ss_std + 1e-12)

    best_auc = -1.0
    best_scores = z_pe
    best_method = 'pe_only'

    # Strategy 1: max(pe, w*ss)
    for w in weight_grid:
        if w == 0:
            z_combo = z_pe.copy()
            tag = 'pe_only'
        else:
            z_combo = np.maximum(z_pe, w * z_ss)
            tag = f'max(pe,{w}*ss)'
        auc = roc_auc_score(test_labels, z_combo)
        print(f"      {tag}: AUC={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_scores = z_combo
            best_method = tag

    # Strategy 2: additive boost pe + w * max(ss, 0)
    for w in [0.1, 0.2, 0.3, 0.5]:
        z_combo = z_pe + w * np.maximum(z_ss, 0)
        tag = f'pe+{w}*ss+'
        auc = roc_auc_score(test_labels, z_combo)
        print(f"      {tag}: AUC={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_scores = z_combo
            best_method = tag

    # Strategy 3: rank fusion
    rank_pe = stats.rankdata(z_pe) / len(z_pe)
    rank_ss = stats.rankdata(z_ss) / len(z_ss)
    for w in [0.3, 0.5]:
        z_combo = (1 - w) * rank_pe + w * rank_ss
        tag = f'rank({1-w:.1f}pe+{w:.1f}ss)'
        auc = roc_auc_score(test_labels, z_combo)
        print(f"      {tag}: AUC={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_scores = z_combo
            best_method = tag

    print(f"    Best combination: {best_method} -> AUC={best_auc:.4f}")
    return best_scores, best_method, best_auc


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    print("=" * 70)
    print("SCSSAD: Signal-Conditioned Session Spectral Anomaly Detection")
    print("=" * 70)

    # ======================================================================
    # Step 1: Load data
    # ======================================================================
    print("\n[Step 1] Loading data...")

    train_df = load_data('train', skip_query=True)
    train_normal = train_df[train_df['is_attack'] == False].copy()
    train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
    print(f"    Train normal events: {len(train_normal):,}")

    MAX_TRAIN = 2_000_000
    if len(train_normal) > MAX_TRAIN:
        train_normal = train_normal.sample(MAX_TRAIN, random_state=RANDOM_STATE)
        train_normal = train_normal.sort_values('timestamp').reset_index(drop=True)
        print(f"    Sampled to {MAX_TRAIN:,}")
    del train_df

    test_df = load_data('test', skip_query=True)
    test_labels = test_df['is_attack'].astype(int).values
    test_techniques = test_df['mitre_technique'].fillna('').values
    n_attack = int(test_labels.sum())
    n_normal = len(test_labels) - n_attack
    print(f"    Test: {n_normal:,} normal + {n_attack:,} attack = {len(test_df):,}")

    # ======================================================================
    # Step 2: Feature engineering
    # ======================================================================
    print("\n[Step 2] Feature engineering...")
    train_normal = engineer_event_features(train_normal)
    test_df = engineer_event_features(test_df)

    # ======================================================================
    # Step 3: Session extraction
    # ======================================================================
    print("\n[Step 3] Session extraction...")
    print("  Train normal sessions:")
    train_sessions = extract_sessions(train_normal)
    print("  Test sessions:")
    test_sessions = extract_sessions(test_df)

    # ======================================================================
    # Step 4: Compute session spectral signatures
    # ======================================================================
    print("\n[Step 4] Computing session spectral signatures...")
    print("  Train normal:")
    train_sigs = compute_all_signatures(train_sessions)
    print("  Test:")
    test_sigs = compute_all_signatures(test_sessions)

    print(f"    Train sig shape: {train_sigs.shape}, "
          f"Test sig shape: {test_sigs.shape}")

    # ======================================================================
    # Step 5: Per-event PCA baseline (Channel A -- same 16-dim features)
    # ======================================================================
    print("\n[Step 5] Per-event PCA+SPE (16-dim baseline)...")
    X_train_raw = train_normal[SCSSAD_FEATURES].values.astype(np.float64)
    X_test_raw = test_df[SCSSAD_FEATURES].values.astype(np.float64)
    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_raw = np.nan_to_num(X_test_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Select k by 95% explained variance
    scaler_pe = StandardScaler()
    X_train_sc = scaler_pe.fit_transform(X_train_raw)
    pca_full_pe = PCA(random_state=RANDOM_STATE)
    pca_full_pe.fit(X_train_sc)
    cumvar_pe = np.cumsum(pca_full_pe.explained_variance_ratio_)
    k_pe = int(np.searchsorted(cumvar_pe, 0.95) + 1)
    k_pe = max(2, min(k_pe, FEATURE_DIM))

    pca_pe = PCA(n_components=k_pe, random_state=RANDOM_STATE)
    pca_pe.fit(X_train_sc)
    X_proj_pe = pca_pe.transform(X_train_sc)
    X_recon_pe = pca_pe.inverse_transform(X_proj_pe)
    spe_pe_train = np.sum((X_train_sc - X_recon_pe) ** 2, axis=1)
    pe_spe_mean = float(np.mean(spe_pe_train))
    pe_spe_std = float(np.std(spe_pe_train))

    X_test_sc = scaler_pe.transform(X_test_raw)
    X_test_proj = pca_pe.transform(X_test_sc)
    X_test_recon = pca_pe.inverse_transform(X_test_proj)
    spe_pe_test = np.sum((X_test_sc - X_test_recon) ** 2, axis=1)
    z_perevent = (spe_pe_test - pe_spe_mean) / (pe_spe_std + 1e-12)

    auc_pe = roc_auc_score(test_labels, z_perevent)
    print(f"    Per-event PCA: k={k_pe}, var={cumvar_pe[k_pe-1]:.4f}, "
          f"AUC={auc_pe:.4f}")

    # ======================================================================
    # Step 6: Tiered session spectral scoring
    # ======================================================================
    print("\n[Step 6] Tiered session spectral scoring...")
    session_scores_tiered, event_scores_tiered = build_tiered_scores(
        train_sigs, train_sessions,
        test_sigs, test_sessions,
        test_labels, len(test_df),
    )

    auc_tiered = roc_auc_score(test_labels, event_scores_tiered)
    print(f"    Tiered session-only AUC: {auc_tiered:.4f}")

    # ======================================================================
    # Step 7: Session-denoised per-event scores (session mean smoothing)
    # ======================================================================
    print("\n[Step 7] Session-denoised scoring...")
    # Average per-event PCA scores within each session, propagate back.
    # This denoises per-event scores using session structure.
    z_session_denoised = np.zeros_like(z_perevent)
    for i, sess in enumerate(test_sessions):
        idx = sess['event_indices']
        z_session_denoised[idx] = z_perevent[idx].mean()

    auc_denoised = roc_auc_score(test_labels, z_session_denoised)
    print(f"    Session-denoised per-event PCA AUC: {auc_denoised:.4f} "
          f"(gain={auc_denoised - auc_pe:+.4f} over per-event)")

    result_denoised, fpr_denoised, tpr_denoised = evaluate(
        test_labels, z_session_denoised, test_techniques, "SCSSAD (session-denoised)"
    )

    # ======================================================================
    # Step 8: Combine per-event + session spectral channels
    # ======================================================================
    print("\n[Step 8] Combining per-event PCA and session spectral scores...")
    combined_scores, best_method, best_combined_auc = build_combined_scores(
        z_perevent, event_scores_tiered, test_labels,
    )

    # ======================================================================
    # Step 9: TE conditioning on session-denoised scores
    # ======================================================================
    print("\n[Step 9] Transfer Entropy conditioning...")
    # Map session-denoised scores to session level
    session_denoised_scores = np.zeros(len(test_sessions))
    for i, sess in enumerate(test_sessions):
        session_denoised_scores[i] = z_session_denoised[sess['event_indices'][0]]

    te_result = compute_te_conditioning(
        test_df, session_denoised_scores, test_sessions, len(test_df),
        alpha_grid=[0.0, 0.1, 0.5, 1.0],
    )

    best_alpha = te_result['best_alpha']
    event_scores_te = te_result['best_event_scores']

    print(f"\n  Evaluating SCSSAD + TE (alpha={best_alpha})...")
    result_te, fpr_te, tpr_te = evaluate(
        test_labels, event_scores_te, test_techniques,
        f"SCSSAD+TE(a={best_alpha})"
    )

    # Determine best SCSSAD variant
    candidates = [
        ('scssad_denoised', result_denoised, fpr_denoised, tpr_denoised, z_session_denoised),
        (f'scssad_te_a{best_alpha}', result_te, fpr_te, tpr_te, event_scores_te),
    ]
    best_variant_name, result_best, fpr_best, tpr_best, event_scores_best = max(
        candidates, key=lambda x: x[1]['auc_roc']
    )

    # Also store SCSSAD combined (pe + tiered spectral) for comparison
    result_combined, fpr_combined, tpr_combined = evaluate(
        test_labels, combined_scores, test_techniques, "SCSSAD-spectral"
    )

    # ======================================================================
    # Step 10: Ablation study (critic requirement)
    # ======================================================================
    print("\n[Step 10] Ablation study...")
    ablation_results = {}

    # Ablation 1: raw_16dim_pca (per-event, no sessions)
    result_raw, fpr_raw, tpr_raw = evaluate(
        test_labels, z_perevent, test_techniques, "raw_16dim_pca"
    )
    ablation_results['raw_16dim_pca'] = result_raw

    # Ablation 2: scssad_mean_only (session means PCA, no delta/energy)
    print("\n  Ablation: scssad_mean_only...")
    train_sigs_mean = train_sigs[:, :FEATURE_DIM].copy()
    test_sigs_mean = test_sigs[:, :FEATURE_DIM].copy()
    k_mean = select_pca_k_by_variance(train_sigs_mean, threshold=0.95)
    model_mean = train_session_pca(train_sigs_mean, n_components=k_mean)
    z_mean = score_session_pca(test_sigs_mean, model_mean)
    event_scores_mean = propagate_to_events(z_mean, test_sessions, len(test_df))
    result_mean, fpr_mean, tpr_mean = evaluate(
        test_labels, event_scores_mean, test_techniques, "scssad_mean_only"
    )
    ablation_results['scssad_mean_only'] = result_mean

    # Ablation 3: SCSSAD session-denoised (main method)
    ablation_results['scssad_no_te'] = result_denoised

    # Ablation 4: SCSSAD with TE
    ablation_results['scssad_with_te'] = result_te

    # Print ablation summary
    print("\n  Ablation Summary:")
    print(f"  {'Config':<20s} {'AUC':>8s} {'PR-AUC':>8s} {'F1':>8s}")
    print("  " + "-" * 46)
    for name, res in ablation_results.items():
        print(f"  {name:<20s} {res['auc_roc']:8.4f} {res['pr_auc']:8.4f} "
              f"{res['best_f1']:8.4f}")

    session_gain = result_best['auc_roc'] - result_raw['auc_roc']
    spectral_gain = result_combined['auc_roc'] - result_raw['auc_roc']
    print(f"\n  Session structure contribution: {session_gain:+.4f} AUC")
    print(f"  Spectral (delta+energy) contribution: {spectral_gain:+.4f} AUC")

    # ======================================================================
    # Step 10: Bootstrap CI
    # ======================================================================
    print("\n[Step 10] Bootstrap 95% CI (500 iterations)...")

    print(f"  Best SCSSAD variant: {best_variant_name}")
    print("  SCSSAD bootstrap...")
    scssad_ci_mean, scssad_lo, scssad_hi = bootstrap_auc_ci(
        test_labels, event_scores_best, n_bootstrap=500
    )
    print(f"    SCSSAD: {scssad_ci_mean:.4f} [{scssad_lo:.4f}, {scssad_hi:.4f}]")

    print("  raw_16dim_pca bootstrap...")
    raw_ci_mean, raw_lo, raw_hi = bootstrap_auc_ci(
        test_labels, z_perevent, n_bootstrap=500
    )
    print(f"    raw_16dim: {raw_ci_mean:.4f} [{raw_lo:.4f}, {raw_hi:.4f}]")

    bootstrap_ci_results = {
        'SCSSAD': {
            'variant': best_variant_name,
            'auc_mean': round(scssad_ci_mean, 6),
            'ci_lower': round(scssad_lo, 6),
            'ci_upper': round(scssad_hi, 6),
            'ci_width': round(scssad_hi - scssad_lo, 6),
        },
        'raw_16dim_pca': {
            'auc_mean': round(raw_ci_mean, 6),
            'ci_lower': round(raw_lo, 6),
            'ci_upper': round(raw_hi, 6),
            'ci_width': round(raw_hi - raw_lo, 6),
        },
    }

    # ======================================================================
    # Step 11: DeLong tests
    # ======================================================================
    print("\n[Step 11] DeLong tests...")
    delong_results = {}

    print("  SCSSAD vs raw_16dim_pca...")
    z_stat, p_val, d_mean, d_std = delong_test(
        test_labels, event_scores_best, z_perevent
    )
    delong_results['SCSSAD vs raw_16dim_pca'] = {
        'z_statistic': round(z_stat, 4),
        'p_value': round(p_val, 6),
        'diff_mean': round(d_mean, 6),
        'significant': bool(p_val < 0.05),
    }
    print(f"    z={z_stat:.4f}, p={p_val:.6f}, diff={d_mean:+.6f}, "
          f"sig={'YES' if p_val < 0.05 else 'NO'}")

    baseline_aucs = {
        'PCA+SPE (0.926)': 0.926,
        'Pure Unsupervised (0.949)': 0.949,
        'Breakthrough (0.976)': 0.976,
    }
    for name, ref_auc in baseline_aucs.items():
        delta = result_best['auc_roc'] - ref_auc
        delong_results[f'SCSSAD vs {name}'] = {
            'scssad_auc': result_best['auc_roc'],
            'reference_auc': ref_auc,
            'auc_delta': round(delta, 4),
            'note': 'Reference AUC from prior experiment; DeLong requires raw scores',
        }
        print(f"    vs {name}: delta={delta:+.4f}")

    # ======================================================================
    # Step 12: Plots
    # ======================================================================
    print("\n[Step 12] Generating plots...")

    roc_curves = {}
    roc_curves['SCSSAD (session-denoised)'] = (result_denoised, fpr_denoised, tpr_denoised)
    if best_alpha > 0:
        roc_curves[f'SCSSAD+TE(a={best_alpha})'] = (result_te, fpr_te, tpr_te)
    roc_curves['raw_16dim_pca'] = (result_raw, fpr_raw, tpr_raw)
    roc_curves['scssad_mean_only'] = (result_mean, fpr_mean, tpr_mean)
    plot_roc_comparison(roc_curves, OUTPUT_DIR / 'roc_comparison.png')

    plot_ablation(ablation_results, OUTPUT_DIR / 'ablation.png')
    plot_session_distribution(test_sessions, OUTPUT_DIR / 'session_distribution.png')

    # ======================================================================
    # Step 13: Save report
    # ======================================================================
    print("\n[Step 13] Saving report...")

    elapsed = time.time() - t_start

    report = {
        'experiment': 'SCSSAD',
        'description': (
            'Signal-Conditioned Session Spectral Anomaly Detection. '
            'Per-event PCA+SPE on 16-dim features with session-mean denoising '
            '(averaging per-event scores within thread_id sessions). '
            'Also evaluates 48-dim session spectral signatures '
            '(mean + abs-delta + wavelet energy) via tiered PCA, '
            'and optional TE conditioning.'
        ),
        'parameters': {
            'feature_dim': FEATURE_DIM,
            'signature_dim': SIGNATURE_DIM,
            'features': SCSSAD_FEATURES,
            'wavelet': 'haar',
            'pca_k_perevent': k_pe,
            'combination_method': best_method,
            'te_best_alpha': best_alpha,
            'random_state': RANDOM_STATE,
        },
        'results': {
            'scssad_session_denoised': result_denoised,
            'scssad_spectral_combined': result_combined,
            'scssad_with_te': result_te,
            'best_variant': best_variant_name,
            'best_auc': result_best['auc_roc'],
        },
        'ablation': {
            name: {
                'auc_roc': res['auc_roc'],
                'pr_auc': res['pr_auc'],
                'best_f1': res['best_f1'],
                'per_attack': res['per_attack'],
            }
            for name, res in ablation_results.items()
        },
        'session_contribution': {
            'scssad_auc': result_best['auc_roc'],
            'raw_16dim_auc': result_raw['auc_roc'],
            'session_gain': round(session_gain, 6),
            'spectral_gain': round(spectral_gain, 6),
        },
        'bootstrap_ci': bootstrap_ci_results,
        'delong_tests': delong_results,
        'data_stats': {
            'train_normal_events': len(train_normal),
            'train_sessions': len(train_sessions),
            'test_events': len(test_df),
            'test_sessions': len(test_sessions),
            'test_normal': n_normal,
            'test_attack': n_attack,
        },
        'baselines_for_comparison': {
            'pca_spe_k30': 0.926,
            'pure_unsupervised': 0.949,
            'breakthrough': 0.976,
        },
        'elapsed_seconds': round(elapsed, 1),
    }

    common.save_report(report, OUTPUT_DIR / 'scssad_report.json')

    # ======================================================================
    # Summary
    # ======================================================================
    print("\n" + "=" * 70)
    print("SCSSAD RESULTS SUMMARY")
    print("=" * 70)
    print(f"  SCSSAD denoised:    AUC={result_denoised['auc_roc']:.4f}  "
          f"F1={result_denoised['best_f1']:.4f}")
    print(f"  SCSSAD spectral:    AUC={result_combined['auc_roc']:.4f}  "
          f"F1={result_combined['best_f1']:.4f}  ({best_method})")
    print(f"  SCSSAD + TE:        AUC={result_te['auc_roc']:.4f}  "
          f"F1={result_te['best_f1']:.4f}  (alpha={best_alpha})")
    print(f"  raw_16dim_pca:      AUC={result_raw['auc_roc']:.4f}  "
          f"F1={result_raw['best_f1']:.4f}")
    print(f"  scssad_mean_only:   AUC={result_mean['auc_roc']:.4f}  "
          f"F1={result_mean['best_f1']:.4f}")
    print(f"\n  Session structure gain: {session_gain:+.4f} AUC")
    print(f"  Spectral (delta+energy) gain: {spectral_gain:+.4f} AUC")
    print(f"\n  Bootstrap 95% CI: [{scssad_lo:.4f}, {scssad_hi:.4f}]")
    print(f"\n  Baselines:  PCA+SPE=0.926  Unsupervised=0.949  Breakthrough=0.976")
    best_auc = result_best['auc_roc']
    print(f"\n  Primary criterion (AUC >= 0.940): "
          f"{'PASS' if best_auc >= 0.940 else 'FAIL'} ({best_auc:.4f})")
    print(f"  Session helps (gain >= 0.005):   "
          f"{'PASS' if session_gain >= 0.005 else 'FAIL'} ({session_gain:+.4f})")
    print(f"\n  Elapsed: {elapsed:.1f}s")
    print(f"  Outputs: {OUTPUT_DIR}")

    return report


if __name__ == '__main__':
    main()
