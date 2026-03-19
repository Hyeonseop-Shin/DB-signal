"""Hyperparameter tuning sweep for V6, V7, V8, V9 experiments.

Outputs:
  results/tuning/v6_tuning.json
  results/tuning/v7_tuning.json
  results/tuning/v8_tuning.json
  results/tuning/v9_tuning.json
"""
import sys
import time
import json
import warnings
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from statsmodels.tsa.seasonal import STL

matplotlib_available = True
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib_available = False

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

warnings.filterwarnings('ignore')

TUNING_DIR = Path('/workspace/dbsignal/results/tuning')
TUNING_DIR.mkdir(parents=True, exist_ok=True)

TRANSITION_WINDOW = 60  # bins used for transition AUC in V7


# ============================================================
# Utility helpers
# ============================================================

def save_tuning_json(results: list, path: Path):
    """Save list of dicts to JSON, tolerating numpy types."""
    def _default(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if isinstance(obj, bool):
            return bool(obj)
        return str(obj)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=_default)
    print(f"  Saved {len(results)} records -> {path}")


def elapsed(t0):
    return f"{time.time() - t0:.1f}s"


# ============================================================
# V6 tuning: STL Decomposition
# ============================================================

def v6_zscore(x: np.ndarray, normal_mask: np.ndarray) -> np.ndarray:
    """Z-score using known-normal bins as baseline."""
    normal_vals = x[normal_mask]
    if len(normal_vals) < 2:
        normal_vals = x[:max(1, len(x) // 4)]
    mu = normal_vals.mean()
    sigma = normal_vals.std() + 1e-10
    return np.abs((x - mu) / sigma)


def v6_run_one(ts: np.ndarray, attack_mask: np.ndarray,
               period: int, robust: bool) -> dict:
    """Run STL on a single series, return metrics dict (no arrays)."""
    normal_mask = ~attack_mask
    series = pd.Series(ts)
    stl = STL(series, period=period, robust=robust)
    result = stl.fit()

    raw = ts.astype(np.float64)
    remainder = result.resid.astype(np.float64)
    trend = result.trend.astype(np.float64)
    seasonal = result.seasonal.astype(np.float64)

    scores_raw = v6_zscore(raw, normal_mask)
    scores_rem = v6_zscore(remainder, normal_mask)
    scores_raw = np.nan_to_num(scores_raw, nan=0.0, posinf=0.0, neginf=0.0)
    scores_rem = np.nan_to_num(scores_rem, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        auc_raw = float(roc_auc_score(attack_mask, scores_raw))
        auc_stl = float(roc_auc_score(attack_mask, scores_rem))
    except ValueError:
        return None

    var_detrended = np.var(raw - trend)
    seasonal_strength = float(max(0.0, 1 - np.var(remainder) / (var_detrended + 1e-10)))

    return {
        'auc_raw': auc_raw,
        'auc_stl_remainder': auc_stl,
        'improvement': auc_stl - auc_raw,
        'seasonal_strength': seasonal_strength,
    }


def tune_v6():
    print("\n" + "=" * 60)
    print("V6 TUNING: STL Decomposition")
    print("=" * 60)

    periods = [30, 45, 60, 90, 120, 180, 240]
    channels_cfg = ['aggregate', 'QUERY', 'CONNECT', 'AUTH_FAILURE']
    robust_opts = [True, False]
    bin_sizes = ['30s', '60s']

    total = len(periods) * len(channels_cfg) * len(robust_opts) * len(bin_sizes)
    print(f"Total combinations: {total}")

    # Load data once per bin_size (cache)
    data_cache = {}

    records = []
    combo_idx = 0

    for bin_size in bin_sizes:
        t_load = time.time()
        print(f"\nLoading data for bin_size={bin_size}...")
        if bin_size not in data_cache:
            df = common.load_labeled_train()
            ts_all = common.build_channel_timeseries(df, bin_size=bin_size)
            for ch in ['QUERY', 'CONNECT', 'AUTH_FAILURE']:
                if ch not in ts_all.columns:
                    ts_all[ch] = 0
            ts_agg = ts_all.sum(axis=1)
            attack_mask = common.get_attack_mask(df, bin_size)
            attack_mask = attack_mask.reindex(ts_all.index, fill_value=False)
            data_cache[bin_size] = {
                'ts_all': ts_all,
                'ts_agg': ts_agg,
                'attack_mask': attack_mask.values.astype(bool),
            }
            print(f"  Loaded: bins={len(ts_all)}, attack_frac={attack_mask.mean():.2%}  [{elapsed(t_load)}]")

        cache = data_cache[bin_size]
        ts_all = cache['ts_all']
        ts_agg = cache['ts_agg']
        attack_mask = cache['attack_mask']

        if attack_mask.sum() == 0 or attack_mask.sum() == len(attack_mask):
            print(f"  Skipping bin_size={bin_size}: single-class attack_mask")
            continue

        for channel, period, robust in itertools.product(channels_cfg, periods, robust_opts):
            combo_idx += 1
            t0 = time.time()

            if channel == 'aggregate':
                ts_vals = ts_agg.values.astype(np.float64)
            else:
                ts_vals = ts_all[channel].values.astype(np.float64)

            # period must be < len(ts)/2
            if period >= len(ts_vals) // 2:
                print(f"  [{combo_idx}/{total}] period={period} ch={channel} bin={bin_size} robust={robust} -> SKIP (period too large)")
                continue

            try:
                metrics = v6_run_one(ts_vals, attack_mask, period=period, robust=robust)
            except Exception as e:
                print(f"  [{combo_idx}/{total}] period={period} ch={channel} bin={bin_size} robust={robust} -> ERROR: {e}")
                continue

            if metrics is None:
                print(f"  [{combo_idx}/{total}] period={period} ch={channel} bin={bin_size} robust={robust} -> SKIP (single-class scores)")
                continue

            rec = {
                'period': period,
                'channel': channel,
                'robust': robust,
                'bin_size': bin_size,
                'auc_raw': metrics['auc_raw'],
                'auc_stl_remainder': metrics['auc_stl_remainder'],
                'improvement': metrics['improvement'],
                'seasonal_strength': metrics['seasonal_strength'],
            }
            records.append(rec)
            print(f"  [{combo_idx}/{total}] period={period:3d} ch={channel:15s} bin={bin_size} robust={robust!s:5s} "
                  f"AUC_raw={rec['auc_raw']:.4f} AUC_stl={rec['auc_stl_remainder']:.4f} "
                  f"delta={rec['improvement']:+.4f} ss={rec['seasonal_strength']:.4f}  [{elapsed(t0)}]")

    save_tuning_json(records, TUNING_DIR / 'v6_tuning.json')
    if records:
        best = max(records, key=lambda r: r['auc_stl_remainder'])
        print(f"\nV6 best combo: period={best['period']} ch={best['channel']} "
              f"bin={best['bin_size']} robust={best['robust']} "
              f"AUC_stl={best['auc_stl_remainder']:.4f} delta={best['improvement']:+.4f}")
    return records


# ============================================================
# V7 tuning: EWMA Baseline
# ============================================================

def v7_ewma_baseline(x: np.ndarray, lam: float, warmup: int):
    n = len(x)
    mu = np.zeros(n)
    var = np.zeros(n)
    wu = min(warmup, n - 1)
    mu[wu - 1] = np.mean(x[:wu])
    var[wu - 1] = np.var(x[:wu])
    for i in range(wu, n):
        mu[i] = lam * x[i] + (1 - lam) * mu[i - 1]
        var[i] = lam * (x[i] - mu[i - 1]) ** 2 + (1 - lam) * var[i - 1]
    mu[:wu] = mu[wu - 1]
    var[:wu] = var[wu - 1]
    return mu, var


def v7_run_one(ts: np.ndarray, attack_mask: np.ndarray,
               normal_end_idx: int, lam: float, warmup: int) -> dict:
    """Evaluate static vs EWMA for one configuration."""
    wu = min(warmup, normal_end_idx)

    static_mu = np.mean(ts[:normal_end_idx])
    static_std = np.std(ts[:normal_end_idx]) + 1e-10
    static_scores = np.abs((ts - static_mu) / static_std)

    ewma_mu, ewma_var = v7_ewma_baseline(ts, lam=lam, warmup=wu)
    ewma_std = np.sqrt(ewma_var) + 1e-10
    ewma_scores = np.abs((ts - ewma_mu) / ewma_std)

    try:
        auc_static = float(roc_auc_score(attack_mask, static_scores))
        auc_ewma = float(roc_auc_score(attack_mask, ewma_scores))
    except ValueError:
        auc_static = auc_ewma = None

    # Transition AUC
    trans_start = normal_end_idx
    trans_end = min(trans_start + TRANSITION_WINDOW, len(ts))
    auc_static_trans = auc_ewma_trans = None
    if trans_end > trans_start and attack_mask[trans_start:trans_end].sum() > 0:
        try:
            if attack_mask[trans_start:trans_end].sum() < trans_end - trans_start:
                auc_static_trans = float(roc_auc_score(
                    attack_mask[trans_start:trans_end], static_scores[trans_start:trans_end]))
                auc_ewma_trans = float(roc_auc_score(
                    attack_mask[trans_start:trans_end], ewma_scores[trans_start:trans_end]))
        except ValueError:
            pass

    threshold_99 = np.percentile(static_scores[:normal_end_idx], 99)
    fp_rate_static = float(np.mean(static_scores[:normal_end_idx] > threshold_99))
    fp_rate_ewma = float(np.mean(ewma_scores[:normal_end_idx] > threshold_99))

    return {
        'auc_static': auc_static,
        'auc_ewma': auc_ewma,
        'fp_rate_static': fp_rate_static,
        'fp_rate_ewma': fp_rate_ewma,
        'transition_auc': auc_ewma_trans,
        'transition_auc_static': auc_static_trans,
    }


def tune_v7():
    print("\n" + "=" * 60)
    print("V7 TUNING: EWMA Baseline")
    print("=" * 60)

    lambdas = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
    warmups = [30, 60, 120, 180]
    channels_cfg = ['aggregate', 'QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED']

    total = len(lambdas) * len(warmups) * len(channels_cfg)
    print(f"Total combinations: {total}")

    # Load data
    print("Loading data (bin_size=60s)...")
    t0 = time.time()
    df = common.load_labeled_train()
    BIN_SIZE = '60s'
    ts_all = common.build_channel_timeseries(df, bin_size=BIN_SIZE)
    all_channels = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
    for ch in all_channels:
        if ch not in ts_all.columns:
            ts_all[ch] = 0
    ts_agg = ts_all.sum(axis=1)
    attack_mask_s = common.get_attack_mask(df, BIN_SIZE)
    attack_mask_s = attack_mask_s.reindex(ts_all.index, fill_value=False)
    attack_mask = attack_mask_s.values.astype(bool)

    normal_indices = np.where(attack_mask)[0]
    if len(normal_indices) == 0:
        print("ERROR: no attack bins found")
        return []
    normal_end_idx = int(normal_indices[0])
    print(f"  Loaded: bins={len(ts_all)}, normal_end_idx={normal_end_idx}  [{elapsed(t0)}]")

    records = []
    combo_idx = 0

    for channel, lam, warmup in itertools.product(channels_cfg, lambdas, warmups):
        combo_idx += 1
        t0 = time.time()

        if channel == 'aggregate':
            ts_vals = ts_agg.values.astype(np.float64)
        else:
            ts_vals = ts_all[channel].values.astype(np.float64)

        if ts_vals.sum() == 0:
            print(f"  [{combo_idx}/{total}] lam={lam} warmup={warmup} ch={channel} -> SKIP (all zeros)")
            continue

        if normal_end_idx < 5:
            print(f"  [{combo_idx}/{total}] lam={lam} warmup={warmup} ch={channel} -> SKIP (too few normal bins)")
            continue

        metrics = v7_run_one(ts_vals, attack_mask, normal_end_idx, lam=lam, warmup=warmup)

        rec = {
            'lambda': lam,
            'warmup': warmup,
            'channel': channel,
            'auc_static': metrics['auc_static'],
            'auc_ewma': metrics['auc_ewma'],
            'fp_rate_static': metrics['fp_rate_static'],
            'fp_rate_ewma': metrics['fp_rate_ewma'],
            'transition_auc': metrics['transition_auc'],
        }
        records.append(rec)
        print(f"  [{combo_idx}/{total}] lam={lam:.2f} warmup={warmup:3d} ch={channel:15s} "
              f"AUC_static={rec['auc_static'] or 0:.4f} AUC_ewma={rec['auc_ewma'] or 0:.4f} "
              f"FP_static={rec['fp_rate_static']:.4f} FP_ewma={rec['fp_rate_ewma']:.4f} "
              f"trans_AUC={rec['transition_auc']}  [{elapsed(t0)}]")

    save_tuning_json(records, TUNING_DIR / 'v7_tuning.json')
    if records:
        valid = [r for r in records if r['auc_ewma'] is not None]
        if valid:
            best = max(valid, key=lambda r: r['auc_ewma'])
            print(f"\nV7 best combo (max AUC_ewma): lam={best['lambda']} warmup={best['warmup']} "
                  f"ch={best['channel']} AUC_ewma={best['auc_ewma']:.4f}")
    return records


# ============================================================
# V8 tuning: Graph Spectral
# ============================================================

def v8_build_cooccurrence_graph(df: pd.DataFrame, time_window: str,
                                 node_col: str):
    df = df.copy()
    df['window'] = df['timestamp'].dt.floor(time_window)
    nodes = sorted(df[node_col].dropna().unique())
    node_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = np.zeros((n, n))
    for _, group in df.groupby('window'):
        present = group[node_col].dropna().unique()
        indices = [node_idx[p] for p in present if p in node_idx]
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                adj[indices[i], indices[j]] += 1
                adj[indices[j], indices[i]] += 1
    return adj, nodes


def v8_spectral_gap(adj: np.ndarray) -> float:
    if adj.shape[0] < 2:
        return 0.0
    deg = adj.sum(axis=1)
    deg_safe = np.where(deg > 0, deg, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(deg_safe)
    adj_norm = adj * np.outer(d_inv_sqrt, d_inv_sqrt)
    L = np.eye(len(adj)) - adj_norm
    eigenvalues = np.sort(np.linalg.eigvalsh(L))
    return float(eigenvalues[1] - eigenvalues[0]) if len(eigenvalues) > 1 else 0.0


def v8_cohens_d(a, b):
    a, b = np.array(a), np.array(b)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled_std = np.sqrt(
        ((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2)
    )
    return float(abs(a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0


def v8_run_one(df: pd.DataFrame, df_etdb: pd.DataFrame,
               cooccurrence_window: str, snapshot_window: str,
               node_col: str, threshold: float) -> dict:
    """Build spectral gap timeline for one config and return stats."""
    target_df = df_etdb if node_col == 'event_type_db' else df

    snapshots = []
    for snapshot_start, group in target_df.groupby(
            pd.Grouper(key='timestamp', freq=snapshot_window)):
        if len(group) < 10:
            continue
        adj, nodes = v8_build_cooccurrence_graph(group, cooccurrence_window, node_col)
        gap = v8_spectral_gap(adj)
        snapshots.append({
            'gap': gap,
            'attack_fraction': float(group['is_attack'].mean()),
            'n_events': len(group),
        })

    if len(snapshots) < 4:
        return None

    gaps = np.array([s['gap'] for s in snapshots])
    fracs = np.array([s['attack_fraction'] for s in snapshots])

    normal_gaps = gaps[fracs <= threshold]
    attack_gaps = gaps[fracs > threshold]

    if len(normal_gaps) < 2 or len(attack_gaps) < 2:
        return {
            'n_normal': int(len(normal_gaps)),
            'n_attack': int(len(attack_gaps)),
            'spectral_gap_normal_mean': float(normal_gaps.mean()) if len(normal_gaps) > 0 else 0.0,
            'spectral_gap_attack_mean': float(attack_gaps.mean()) if len(attack_gaps) > 0 else 0.0,
            'mannwhitney_p': 1.0,
            'cohens_d': 0.0,
        }

    stat, p = mannwhitneyu(normal_gaps, attack_gaps, alternative='two-sided')
    d = v8_cohens_d(normal_gaps, attack_gaps)

    return {
        'n_normal': int(len(normal_gaps)),
        'n_attack': int(len(attack_gaps)),
        'spectral_gap_normal_mean': float(normal_gaps.mean()),
        'spectral_gap_attack_mean': float(attack_gaps.mean()),
        'mannwhitney_p': float(p),
        'cohens_d': float(d),
    }


def tune_v8():
    print("\n" + "=" * 60)
    print("V8 TUNING: Graph Spectral")
    print("=" * 60)

    cooccurrence_windows = ['1min', '2min', '5min', '10min', '15min']
    snapshot_windows = ['10min', '15min', '30min', '60min']
    node_cols = ['event_type', 'event_type_db']
    thresholds = [0.3, 0.5, 0.7]

    # Load data once
    print("Loading data...")
    t0 = time.time()
    df = common.load_labeled_train(columns=['timestamp', 'event_type', 'db', 'is_attack'])
    print(f"  Loaded {len(df):,} events  [{elapsed(t0)}]")

    # Build composite column once
    df_etdb = df.dropna(subset=['db']).copy()
    df_etdb['event_type_db'] = (df_etdb['event_type'].astype(str) + '__' +
                                 df_etdb['db'].astype(str))

    # For event_type_db node_col, limit cooccurrence combos to avoid extreme cost
    # (snapshot_window must be >= cooccurrence_window)
    total_combos = len(cooccurrence_windows) * len(snapshot_windows) * len(node_cols) * len(thresholds)
    print(f"Total combinations (before filtering): {total_combos}")

    records = []
    combo_idx = 0

    # Pre-group by snapshot_window to avoid re-grouping per threshold
    # We cache (cooccurrence_window, snapshot_window, node_col) -> snapshots_list
    snapshot_cache = {}

    for cooccurrence_window, snapshot_window, node_col in itertools.product(
            cooccurrence_windows, snapshot_windows, node_cols):

        cache_key = (cooccurrence_window, snapshot_window, node_col)
        target_df = df_etdb if node_col == 'event_type_db' else df

        t0 = time.time()
        if cache_key not in snapshot_cache:
            snapshots = []
            for snapshot_start, group in target_df.groupby(
                    pd.Grouper(key='timestamp', freq=snapshot_window)):
                if len(group) < 10:
                    continue
                adj, nodes = v8_build_cooccurrence_graph(group, cooccurrence_window, node_col)
                gap = v8_spectral_gap(adj)
                snapshots.append({
                    'gap': gap,
                    'attack_fraction': float(group['is_attack'].mean()),
                })
            snapshot_cache[cache_key] = snapshots
            print(f"  Cached ({cooccurrence_window}, {snapshot_window}, {node_col}): "
                  f"{len(snapshots)} snapshots  [{elapsed(t0)}]")

        snaps = snapshot_cache[cache_key]
        if len(snaps) < 4:
            continue

        gaps = np.array([s['gap'] for s in snaps])
        fracs = np.array([s['attack_fraction'] for s in snaps])

        for threshold in thresholds:
            combo_idx += 1

            normal_gaps = gaps[fracs <= threshold]
            attack_gaps = gaps[fracs > threshold]

            n_normal = int(len(normal_gaps))
            n_attack = int(len(attack_gaps))

            if n_normal < 2 or n_attack < 2:
                rec = {
                    'cooccurrence_window': cooccurrence_window,
                    'snapshot_window': snapshot_window,
                    'node_col': node_col,
                    'attack_fraction_threshold': threshold,
                    'n_normal': n_normal,
                    'n_attack': n_attack,
                    'spectral_gap_normal_mean': float(normal_gaps.mean()) if n_normal > 0 else 0.0,
                    'spectral_gap_attack_mean': float(attack_gaps.mean()) if n_attack > 0 else 0.0,
                    'mannwhitney_p': 1.0,
                    'cohens_d': 0.0,
                }
                records.append(rec)
                print(f"  [{combo_idx}] cooc={cooccurrence_window} snap={snapshot_window} "
                      f"node={node_col} thr={threshold} -> insufficient data "
                      f"(n_normal={n_normal}, n_attack={n_attack})")
                continue

            stat, p = mannwhitneyu(normal_gaps, attack_gaps, alternative='two-sided')
            d = v8_cohens_d(normal_gaps, attack_gaps)

            rec = {
                'cooccurrence_window': cooccurrence_window,
                'snapshot_window': snapshot_window,
                'node_col': node_col,
                'attack_fraction_threshold': threshold,
                'n_normal': n_normal,
                'n_attack': n_attack,
                'spectral_gap_normal_mean': float(normal_gaps.mean()),
                'spectral_gap_attack_mean': float(attack_gaps.mean()),
                'mannwhitney_p': float(p),
                'cohens_d': float(d),
            }
            records.append(rec)
            print(f"  [{combo_idx}] cooc={cooccurrence_window:5s} snap={snapshot_window:5s} "
                  f"node={node_col:15s} thr={threshold} "
                  f"n_norm={n_normal:2d} n_atk={n_attack:2d} "
                  f"gap_n={rec['spectral_gap_normal_mean']:.4f} "
                  f"gap_a={rec['spectral_gap_attack_mean']:.4f} "
                  f"p={rec['mannwhitney_p']:.4f} d={rec['cohens_d']:.4f}")

    save_tuning_json(records, TUNING_DIR / 'v8_tuning.json')
    if records:
        best = min(records, key=lambda r: r['mannwhitney_p'])
        print(f"\nV8 best (lowest p): cooc={best['cooccurrence_window']} "
              f"snap={best['snapshot_window']} node={best['node_col']} "
              f"thr={best['attack_fraction_threshold']} "
              f"p={best['mannwhitney_p']:.6f} d={best['cohens_d']:.4f}")
    return records


# ============================================================
# V9 tuning: Transfer Entropy
# ============================================================

def v9_transfer_entropy(source: np.ndarray, target: np.ndarray,
                        k: int = 1, l: int = 1, n_bins: int = 8) -> float:
    """TE(source -> target) using histogram-based estimation."""
    N = len(source)
    if N < max(k, l) + 1:
        return 0.0

    def discretize(x, nb):
        if x.std() == 0:
            return np.zeros_like(x, dtype=int)
        edges = np.linspace(x.min() - 1e-10, x.max() + 1e-10, nb + 1)
        return np.digitize(x, edges) - 1

    src_d = discretize(source, n_bins)
    tgt_d = discretize(target, n_bins)

    max_lag = max(k, l)
    tgt_future = tgt_d[max_lag:]
    tgt_past = tgt_d[max_lag - 1: N - 1]
    src_past = src_d[max_lag - 1: N - 1]

    def entropy_from_counts(counts):
        p = counts / counts.sum()
        p = p[p > 0]
        return -np.sum(p * np.log2(p))

    h_ft = entropy_from_counts(
        np.array(list(Counter(zip(tgt_future, tgt_past)).values()), dtype=float))
    h_t = entropy_from_counts(
        np.array(list(Counter(tgt_past).values()), dtype=float))
    h_fts = entropy_from_counts(
        np.array(list(Counter(zip(tgt_future, tgt_past, src_past)).values()), dtype=float))
    h_ts = entropy_from_counts(
        np.array(list(Counter(zip(tgt_past, src_past)).values()), dtype=float))

    return max(0.0, h_ft - h_t - h_fts + h_ts)


def v9_total_te_for_window(ts_window: np.ndarray, channels: list,
                            k: int, l: int, n_bins: int) -> float:
    """Sum of all off-diagonal TE values for a window."""
    n = len(channels)
    total = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                total += v9_transfer_entropy(
                    ts_window[:, j], ts_window[:, i], k=k, l=l, n_bins=n_bins)
    return total


def tune_v9():
    print("\n" + "=" * 60)
    print("V9 TUNING: Transfer Entropy")
    print("=" * 60)

    k_values = [1, 2, 3]
    l_values = [1, 2, 3]
    n_bins_values = [4, 6, 8, 12, 16]
    rolling_windows = [60, 90, 120, 180]
    bin_sizes = ['30s', '60s']

    total = len(k_values) * len(l_values) * len(n_bins_values) * len(rolling_windows) * len(bin_sizes)
    print(f"Total combinations: {total}")

    LABELED_CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED',
                        'SERVER_WARNING', 'QUIT']

    # Pre-load data for each bin_size
    data_cache = {}

    records = []
    combo_idx = 0

    for bin_size in bin_sizes:
        if bin_size not in data_cache:
            print(f"\nLoading labeled/train for bin_size={bin_size}...")
            t_load = time.time()
            df_labeled = common.load_labeled_train()
            ts_all = common.build_channel_timeseries(df_labeled, bin_size=bin_size)
            for ch in LABELED_CHANNELS:
                if ch not in ts_all.columns:
                    ts_all[ch] = 0
            existing = [c for c in LABELED_CHANNELS if c in ts_all.columns]
            ts_use = ts_all[existing].copy()

            attack_mask_s = common.get_attack_mask(df_labeled, bin_size)
            attack_mask_s = attack_mask_s.reindex(ts_use.index, fill_value=False)
            attack_mask = attack_mask_s.values.astype(bool)

            data_cache[bin_size] = {
                'ts': ts_use,
                'attack_mask': attack_mask,
                'channels': existing,
            }
            print(f"  bins={len(ts_use)}, channels={existing}  [{elapsed(t_load)}]")

        cache = data_cache[bin_size]
        ts_labeled = cache['ts']
        attack_mask = cache['attack_mask']
        channels = cache['channels']
        ts_matrix = ts_labeled.values.astype(np.float64)
        n_bins_total = len(ts_matrix)

        for k, l, n_bins, rolling_window in itertools.product(
                k_values, l_values, n_bins_values, rolling_windows):
            combo_idx += 1

            if rolling_window > n_bins_total // 2:
                print(f"  [{combo_idx}/{total}] k={k} l={l} nbins={n_bins} "
                      f"win={rolling_window} bin={bin_size} -> SKIP (window too large)")
                continue

            t0 = time.time()
            step = max(1, rolling_window // 4)
            window_starts = list(range(0, n_bins_total - rolling_window, step))

            window_total_tes = []
            window_is_attack = []

            for start in window_starts:
                end = start + rolling_window
                window_ts = ts_matrix[start:end]
                is_attack_window = attack_mask[start:end].mean() > 0.5
                tot_te = v9_total_te_for_window(window_ts, channels, k=k, l=l, n_bins=n_bins)
                window_total_tes.append(tot_te)
                window_is_attack.append(is_attack_window)

            window_total_tes = np.array(window_total_tes)
            window_is_attack = np.array(window_is_attack, dtype=bool)

            normal_te = window_total_tes[~window_is_attack]
            attack_te = window_total_tes[window_is_attack]

            total_te_normal = float(normal_te.mean()) if len(normal_te) > 0 else 0.0
            total_te_attack = float(attack_te.mean()) if len(attack_te) > 0 else 0.0

            if len(normal_te) > 1 and len(attack_te) > 1:
                _, p = mannwhitneyu(normal_te, attack_te, alternative='two-sided')
                mannwhitney_p = float(p)
            else:
                mannwhitney_p = 1.0

            # pairs_above_01 from normal windows (use normal-only baseline)
            # Count pairs with mean TE > 0.1 across normal windows
            # Approximate via total_te_normal / n_pairs
            n_channels = len(channels)
            n_pairs = n_channels * (n_channels - 1)
            avg_pair_te_normal = total_te_normal / max(n_pairs, 1)
            n_pairs_above_01 = int(sum(1 for w in range(len(window_starts))
                                       if not window_is_attack[w]
                                       and window_total_tes[w] / max(n_pairs, 1) > 0.1))

            max_relative_change = 0.0
            if total_te_normal > 1e-10:
                max_relative_change = float(abs(total_te_attack - total_te_normal) / total_te_normal)

            rec = {
                'k': k,
                'l': l,
                'n_bins': n_bins,
                'rolling_window': rolling_window,
                'bin_size': bin_size,
                'n_pairs_above_01': n_pairs_above_01,
                'total_te_normal': total_te_normal,
                'total_te_attack': total_te_attack,
                'mannwhitney_p': mannwhitney_p,
                'max_relative_change': max_relative_change,
                'n_windows': len(window_starts),
                'n_normal_windows': int((~window_is_attack).sum()),
                'n_attack_windows': int(window_is_attack.sum()),
            }
            records.append(rec)
            print(f"  [{combo_idx}/{total}] k={k} l={l} nbins={n_bins:2d} "
                  f"win={rolling_window:3d} bin={bin_size} "
                  f"TE_norm={total_te_normal:.4f} TE_atk={total_te_attack:.4f} "
                  f"p={mannwhitney_p:.4f} relchg={max_relative_change:.2%}  [{elapsed(t0)}]")

    save_tuning_json(records, TUNING_DIR / 'v9_tuning.json')
    if records:
        valid = [r for r in records if r['mannwhitney_p'] < 1.0]
        if valid:
            best = min(valid, key=lambda r: r['mannwhitney_p'])
            print(f"\nV9 best (lowest p): k={best['k']} l={best['l']} "
                  f"n_bins={best['n_bins']} win={best['rolling_window']} bin={best['bin_size']} "
                  f"p={best['mannwhitney_p']:.6f} relchg={best['max_relative_change']:.2%}")
    return records


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':
    t_start = time.time()
    print("DBSignal Hyperparameter Tuning: V6, V7, V8, V9")
    print(f"Output directory: {TUNING_DIR}")
    print(f"Start time: {pd.Timestamp.now()}")

    v6_records = tune_v6()
    v7_records = tune_v7()
    v8_records = tune_v8()
    v9_records = tune_v9()

    print("\n" + "=" * 60)
    print("TUNING COMPLETE")
    print(f"Total elapsed: {elapsed(t_start)}")
    print(f"V6 records: {len(v6_records)}")
    print(f"V7 records: {len(v7_records)}")
    print(f"V8 records: {len(v8_records)}")
    print(f"V9 records: {len(v9_records)}")
    print(f"Results saved to: {TUNING_DIR}")
    print("=" * 60)
