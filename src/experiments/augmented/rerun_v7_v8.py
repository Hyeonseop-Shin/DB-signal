"""Re-run V7 (EWMA baseline) and V8 (Graph Spectral) with augmented training data.

Loads labeled/train + tabddpm_v3 augmented data via common.load_labeled_train(include_augmented=True).
Outputs to results/augmented_rerun/v7_report.json and results/augmented_rerun/v8_report.json.
"""
import sys
import time
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score
from scipy.stats import mannwhitneyu

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

warnings.filterwarnings('ignore')

OUT_DIR = Path('/workspace/dbsignal/results/augmented_rerun')
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# V7: EWMA Adaptive Baseline
# ============================================================================

BIN_SIZE = '60s'
CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
LAMBDA_VALUES = [0.05, 0.1, 0.2, 0.3, 0.5]
WARMUP_BINS = 60
TRANSITION_WINDOW = 60

# Additional tuned run per task spec
LAMBDA_DEFAULT = 0.5
LAMBDA_TUNED = 0.01
WARMUP_TUNED = 180


def ewma_baseline(x: np.ndarray, lam: float = 0.2, warmup: int = 60):
    """EWMA adaptive mean and variance tracking."""
    n = len(x)
    mu = np.zeros(n)
    var = np.zeros(n)
    mu[warmup - 1] = np.mean(x[:warmup])
    var[warmup - 1] = np.var(x[:warmup])
    for i in range(warmup, n):
        mu[i] = lam * x[i] + (1 - lam) * mu[i - 1]
        var[i] = lam * (x[i] - mu[i - 1]) ** 2 + (1 - lam) * var[i - 1]
    mu[:warmup] = mu[warmup - 1]
    var[:warmup] = var[warmup - 1]
    return mu, var


def compare_static_vs_ewma(
    ts: np.ndarray,
    attack_mask: np.ndarray,
    normal_end_idx: int,
    lam: float = 0.2,
    warmup: int = 60,
) -> dict:
    """Compare static vs EWMA baseline for a single channel."""
    static_mu = np.mean(ts[:normal_end_idx])
    static_std = np.std(ts[:normal_end_idx]) + 1e-10
    static_scores = np.abs((ts - static_mu) / static_std)

    ewma_mu, ewma_var = ewma_baseline(ts, lam=lam, warmup=warmup)
    ewma_std = np.sqrt(ewma_var) + 1e-10
    ewma_scores = np.abs((ts - ewma_mu) / ewma_std)

    try:
        auc_static = roc_auc_score(attack_mask, static_scores)
        auc_ewma = roc_auc_score(attack_mask, ewma_scores)
    except ValueError:
        auc_static = auc_ewma = None

    trans_start = normal_end_idx
    trans_end = min(trans_start + TRANSITION_WINDOW, len(ts))
    auc_static_trans = auc_ewma_trans = None
    if trans_end > trans_start and attack_mask[trans_start:trans_end].sum() > 0:
        try:
            auc_static_trans = roc_auc_score(
                attack_mask[trans_start:trans_end],
                static_scores[trans_start:trans_end],
            )
            auc_ewma_trans = roc_auc_score(
                attack_mask[trans_start:trans_end],
                ewma_scores[trans_start:trans_end],
            )
        except ValueError:
            pass

    threshold_99 = np.percentile(static_scores[:normal_end_idx], 99)
    static_fp_normal = float(np.mean(static_scores[:normal_end_idx] > threshold_99))
    ewma_fp_normal = float(np.mean(ewma_scores[:normal_end_idx] > threshold_99))

    return {
        'auc_static': auc_static,
        'auc_ewma': auc_ewma,
        'auc_static_transition': auc_static_trans,
        'auc_ewma_transition': auc_ewma_trans,
        'fp_rate_normal_static': static_fp_normal,
        'fp_rate_normal_ewma': ewma_fp_normal,
        'lambda': lam,
        'static_scores': static_scores,
        'ewma_scores': ewma_scores,
        'ewma_mu': ewma_mu,
    }


def run_v7():
    print("\n" + "=" * 70)
    print("V7: EWMA Adaptive Baseline (augmented data)")
    print("=" * 70)

    # Load data with augmented
    print("Loading labeled/train + augmented data...")
    t0 = time.time()
    df_labeled = common.load_labeled_train(include_augmented=True)
    print(f"  labeled+augmented: {len(df_labeled):,} events in {time.time()-t0:.1f}s")

    # Build time series
    print("Building time series...")
    ts_all = common.build_channel_timeseries(df_labeled, bin_size=BIN_SIZE)
    for ch in CHANNELS:
        if ch not in ts_all.columns:
            ts_all[ch] = 0
    ts_labeled = ts_all[CHANNELS].copy()
    print(f"  bins: {len(ts_labeled)}, channels: {list(ts_labeled.columns)}")

    ts_aggregate = ts_labeled.sum(axis=1)
    print(f"  aggregate range: [{ts_aggregate.min():.0f}, {ts_aggregate.max():.0f}]")

    # Attack mask
    print("Building attack mask...")
    attack_mask_series = common.get_attack_mask(df_labeled, BIN_SIZE)
    attack_mask_series = attack_mask_series.reindex(ts_labeled.index, fill_value=False)
    attack_mask = attack_mask_series.values.astype(bool)

    normal_indices = np.where(attack_mask)[0]
    if len(normal_indices) == 0:
        raise ValueError("No attack bins found in data!")
    normal_end_idx = int(normal_indices[0])
    print(f"  total bins: {len(attack_mask)}")
    print(f"  normal bins: {normal_end_idx} ({normal_end_idx/60:.1f}h)")
    print(f"  attack bins: {attack_mask.sum()}")
    print(f"  first attack at bin {normal_end_idx} (t={ts_labeled.index[normal_end_idx]})")

    warmup = min(WARMUP_BINS, normal_end_idx)
    print(f"  using warmup={warmup} bins")

    agg_ts = ts_aggregate.values.astype(np.float64)

    # Lambda sweep
    print("\nRunning lambda sweep on aggregate channel...")
    lambda_results = []
    for lam in LAMBDA_VALUES:
        res = compare_static_vs_ewma(agg_ts, attack_mask, normal_end_idx, lam=lam, warmup=warmup)
        lambda_results.append(res)
        print(f"  lam={lam:.2f}  AUC_static={res['auc_static']:.4f}  AUC_ewma={res['auc_ewma']:.4f}"
              f"  FP_static={res['fp_rate_normal_static']:.4f}  FP_ewma={res['fp_rate_normal_ewma']:.4f}"
              f"  AUC_trans_ewma={res['auc_ewma_transition']}")

    # Additional tuned run: lambda=0.01 with warmup=180
    print(f"\nRunning tuned config: lambda={LAMBDA_TUNED}, warmup={WARMUP_TUNED}...")
    warmup_tuned = min(WARMUP_TUNED, normal_end_idx)
    res_default = compare_static_vs_ewma(agg_ts, attack_mask, normal_end_idx,
                                          lam=LAMBDA_DEFAULT, warmup=warmup)
    res_tuned = compare_static_vs_ewma(agg_ts, attack_mask, normal_end_idx,
                                        lam=LAMBDA_TUNED, warmup=warmup_tuned)
    print(f"  default (lambda={LAMBDA_DEFAULT}): AUC_ewma={res_default['auc_ewma']:.4f}"
          f"  trans_AUC={res_default['auc_ewma_transition']}")
    print(f"  tuned  (lambda={LAMBDA_TUNED}, warmup={warmup_tuned}): AUC_ewma={res_tuned['auc_ewma']:.4f}"
          f"  trans_AUC={res_tuned['auc_ewma_transition']}")

    # Verdict selection
    static_fp_ref = lambda_results[0]['fp_rate_normal_static']
    per_lambda_criteria = []
    for r in lambda_results:
        fp_ok = r['fp_rate_normal_ewma'] <= static_fp_ref
        trans_val = r['auc_ewma_transition']
        trans_ok = (trans_val is not None and trans_val >= 0.60)
        per_lambda_criteria.append({'lambda': r['lambda'], 'fp_ok': fp_ok, 'trans_ok': trans_ok})

    any_pass = any(c['fp_ok'] and c['trans_ok'] for c in per_lambda_criteria)
    any_partial = any(c['fp_ok'] or c['trans_ok'] for c in per_lambda_criteria)

    if any_pass:
        verdict = 'PASS'
        pass_results = [r for r, c in zip(lambda_results, per_lambda_criteria) if c['fp_ok'] and c['trans_ok']]
        best_res = max(pass_results, key=lambda r: (r['auc_ewma_transition'] or 0))
    elif any_partial:
        verdict = 'PARTIAL_PASS'
        partial_results = [r for r, c in zip(lambda_results, per_lambda_criteria) if c['fp_ok'] or c['trans_ok']]
        best_res = max(partial_results, key=lambda r: r['auc_ewma'])
    else:
        verdict = 'FAIL'
        best_idx = int(np.argmax([r['auc_ewma'] for r in lambda_results]))
        best_res = lambda_results[best_idx]

    best_lam = best_res['lambda']

    fp_criterion = best_res['fp_rate_normal_ewma'] <= static_fp_ref
    trans_auc_val = best_res['auc_ewma_transition']
    trans_criterion = (trans_auc_val is not None and trans_auc_val >= 0.60)

    print(f"\n=== VERDICT: {verdict} ===")
    print(f"  Best lambda (criteria-selected): {best_lam}")
    print(f"  FP criterion (EWMA FP <= static FP): {fp_criterion}"
          f" ({best_res['fp_rate_normal_ewma']:.4f} vs {static_fp_ref:.4f})")
    print(f"  Transition AUC criterion (>= 0.60): {trans_criterion}"
          f" (value={trans_auc_val})")

    # Per-channel results with best lambda
    print("\nRunning on individual channels with best lambda...")
    channel_results = {}
    for ch in CHANNELS:
        ch_ts = ts_labeled[ch].values.astype(np.float64)
        if ch_ts.sum() == 0:
            print(f"  {ch}: skipped (all zeros)")
            continue
        res = compare_static_vs_ewma(ch_ts, attack_mask, normal_end_idx, lam=best_lam, warmup=warmup)
        channel_results[ch] = res
        print(f"  {ch}: AUC_static={res['auc_static']:.4f}  AUC_ewma={res['auc_ewma']:.4f}"
              f"  FP_ewma={res['fp_rate_normal_ewma']:.4f}")

    # Plots
    print("\nGenerating V7 plots...")
    time_idx = ts_labeled.index
    n_bins = len(time_idx)

    plot_res = best_res
    static_scores_plot = plot_res['static_scores']
    ewma_scores_plot = plot_res['ewma_scores']

    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    ax = axes[0]
    ax.plot(time_idx, agg_ts, color='steelblue', linewidth=0.8, label='Aggregate events')
    ax.axvspan(time_idx[normal_end_idx], time_idx[-1], alpha=0.15, color='red', label='Attack period')
    ax.set_ylabel('Event Count')
    ax.set_title('V7 (Augmented): EWMA Adaptive Baseline — Aggregate Time Series')
    ax.legend(loc='upper left', fontsize=8)

    ax = axes[1]
    ax.plot(time_idx, static_scores_plot, color='darkorange', linewidth=0.7, label='Static z-score')
    ax.axvspan(time_idx[normal_end_idx], time_idx[-1], alpha=0.15, color='red')
    ax.axvline(time_idx[normal_end_idx], color='red', linestyle='--', linewidth=1.5, label='Attack onset')
    ax.set_ylabel('|z-score|')
    ax.set_title(f'Static Baseline Scores (AUC={best_res["auc_static"]:.4f})')
    ax.legend(loc='upper left', fontsize=8)

    ax = axes[2]
    ax.plot(time_idx, ewma_scores_plot, color='mediumseagreen', linewidth=0.7,
            label=f'EWMA z-score (λ={best_lam})')
    ax.axvspan(time_idx[normal_end_idx], time_idx[-1], alpha=0.15, color='red')
    ax.axvline(time_idx[normal_end_idx], color='red', linestyle='--', linewidth=1.5, label='Attack onset')
    ax.set_ylabel('|z-score|')
    ax.set_title(f'EWMA Baseline Scores (AUC={best_res["auc_ewma"]:.4f}, λ={best_lam})')
    ax.legend(loc='upper left', fontsize=8)
    ax.set_xlabel('Time')

    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v7_static_vs_ewma.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved v7_static_vs_ewma.png")

    # FP timeline plot
    ROLL_WIN = 30
    threshold_99 = np.percentile(static_scores_plot[:normal_end_idx], 99)
    static_fp_ts = pd.Series((static_scores_plot > threshold_99).astype(float), index=time_idx)
    ewma_fp_ts = pd.Series((ewma_scores_plot > threshold_99).astype(float), index=time_idx)
    static_roll = static_fp_ts.rolling(ROLL_WIN, min_periods=1).mean()
    ewma_roll = ewma_fp_ts.rolling(ROLL_WIN, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(time_idx, static_roll, color='darkorange', linewidth=1.0, label='Static FP rate (30-bin rolling)')
    ax.plot(time_idx, ewma_roll, color='mediumseagreen', linewidth=1.0, label=f'EWMA FP rate (λ={best_lam})')
    ax.axvspan(time_idx[normal_end_idx], time_idx[-1], alpha=0.12, color='red', label='Attack period')
    ax.axvline(time_idx[normal_end_idx], color='red', linestyle='--', linewidth=1.5)
    ax.axhline(0.01, color='gray', linestyle=':', linewidth=1, label='1% reference line')
    ax.set_ylabel('Rolling FP Rate')
    ax.set_xlabel('Time')
    ax.set_title('V7 (Augmented): False Positive Rate Timeline — Static vs EWMA')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v7_false_positive_timeline.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved v7_false_positive_timeline.png")

    # Lambda sensitivity plot
    lambdas = [r['lambda'] for r in lambda_results]
    aucs_static = [r['auc_static'] for r in lambda_results]
    aucs_ewma = [r['auc_ewma'] for r in lambda_results]
    aucs_trans_ewma = [r['auc_ewma_transition'] if r['auc_ewma_transition'] is not None else np.nan
                       for r in lambda_results]
    fps_ewma = [r['fp_rate_normal_ewma'] for r in lambda_results]
    fps_static = [r['fp_rate_normal_static'] for r in lambda_results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(lambdas, aucs_static, 'o--', color='darkorange', label='Static AUC (reference)')
    ax.plot(lambdas, aucs_ewma, 's-', color='mediumseagreen', label='EWMA AUC (overall)')
    ax.plot(lambdas, aucs_trans_ewma, '^-', color='steelblue', label='EWMA AUC (transition window)')
    ax.axhline(0.60, color='gray', linestyle=':', linewidth=1, label='Transition AUC threshold=0.60')
    ax.set_xlabel('Lambda (EWMA smoothing)')
    ax.set_ylabel('AUC')
    ax.set_title('AUC vs Lambda')
    ax.legend(fontsize=8)
    ax.set_xscale('log')

    ax = axes[1]
    ax.plot(lambdas, [fps_static[0]] * len(lambdas), 'o--', color='darkorange', label='Static FP rate')
    ax.plot(lambdas, fps_ewma, 's-', color='mediumseagreen', label='EWMA FP rate')
    ax.set_xlabel('Lambda (EWMA smoothing)')
    ax.set_ylabel('FP Rate (normal period)')
    ax.set_title('False Positive Rate in Normal Period vs Lambda')
    ax.legend(fontsize=8)
    ax.set_xscale('log')

    plt.suptitle('V7 (Augmented): Lambda Sensitivity Analysis', fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'v7_lambda_sensitivity.png', dpi=120, bbox_inches='tight')
    plt.close()
    print("  Saved v7_lambda_sensitivity.png")

    # Save V7 report
    report_v7 = {
        'experiment': 'V7_ewma_baseline_augmented',
        'verdict': verdict,
        'comparison': {
            'original_trans_AUC_default': 0.642,
            'original_trans_AUC_tuned': 0.966,
            'augmented_trans_AUC_default': res_default['auc_ewma_transition'],
            'augmented_trans_AUC_tuned': res_tuned['auc_ewma_transition'],
        },
        'parameters': {
            'bin_size': BIN_SIZE,
            'channels': CHANNELS,
            'lambda_values_tested': LAMBDA_VALUES,
            'warmup_bins': warmup,
            'transition_window': TRANSITION_WINDOW,
            'tuned_lambda': LAMBDA_TUNED,
            'tuned_warmup': warmup_tuned,
        },
        'data_stats': {
            'total_bins': int(n_bins),
            'normal_bins': int(normal_end_idx),
            'attack_bins': int(attack_mask.sum()),
            'normal_hours': round(normal_end_idx / 60, 2),
        },
        'best_lambda': best_lam,
        'aggregate_channel': {
            'auc_static': best_res['auc_static'],
            'auc_ewma': best_res['auc_ewma'],
            'auc_static_transition': best_res['auc_static_transition'],
            'auc_ewma_transition': best_res['auc_ewma_transition'],
            'fp_rate_normal_static': best_res['fp_rate_normal_static'],
            'fp_rate_normal_ewma': best_res['fp_rate_normal_ewma'],
        },
        'default_vs_tuned': {
            'default_lambda': LAMBDA_DEFAULT,
            'default_auc_ewma': res_default['auc_ewma'],
            'default_trans_auc': res_default['auc_ewma_transition'],
            'tuned_lambda': LAMBDA_TUNED,
            'tuned_warmup': warmup_tuned,
            'tuned_auc_ewma': res_tuned['auc_ewma'],
            'tuned_trans_auc': res_tuned['auc_ewma_transition'],
        },
        'lambda_sweep': [
            {
                'lambda': r['lambda'],
                'auc_static': r['auc_static'],
                'auc_ewma': r['auc_ewma'],
                'auc_static_transition': r['auc_static_transition'],
                'auc_ewma_transition': r['auc_ewma_transition'],
                'fp_rate_normal_static': r['fp_rate_normal_static'],
                'fp_rate_normal_ewma': r['fp_rate_normal_ewma'],
            }
            for r in lambda_results
        ],
        'per_channel_best_lambda': {
            ch: {
                'auc_static': v['auc_static'],
                'auc_ewma': v['auc_ewma'],
                'fp_rate_normal_ewma': v['fp_rate_normal_ewma'],
            }
            for ch, v in channel_results.items()
        },
        'verdict_criteria': {
            'fp_criterion_met': fp_criterion,
            'transition_auc_criterion_met': trans_criterion,
            'description': (
                'PASS if EWMA FP rate <= static FP rate in normal period AND '
                'EWMA transition AUC >= 0.60'
            ),
        },
    }

    common.save_report(report_v7, OUT_DIR / 'v7_report.json')
    print(f"\nV7 done. Verdict: {verdict}")
    return report_v7


# ============================================================================
# V8: Graph Spectral
# ============================================================================

V8_COOCCURRENCE_WINDOW = '5min'
V8_SNAPSHOT_WINDOW = '30min'
V8_SNAPSHOT_WINDOW_TUNED = '15min'
ATTACK_FRACTION_THRESHOLD = 0.5


def build_cooccurrence_graph(df: pd.DataFrame, time_window: str = '5min',
                              node_col: str = 'event_type'):
    """Build co-occurrence adjacency matrix from events within time windows."""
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


def compute_spectral_features(adj: np.ndarray) -> dict:
    """Compute Graph Laplacian spectral features."""
    deg = adj.sum(axis=1)
    deg_safe = np.where(deg > 0, deg, 1.0)
    d_inv_sqrt = 1.0 / np.sqrt(deg_safe)
    adj_norm = adj * np.outer(d_inv_sqrt, d_inv_sqrt)
    L = np.eye(len(adj)) - adj_norm
    eigenvalues = np.sort(np.linalg.eigvalsh(L))
    spectral_gap = float(eigenvalues[1] - eigenvalues[0]) if len(eigenvalues) > 1 else 0.0
    return {
        'eigenvalues': eigenvalues.tolist(),
        'spectral_gap': spectral_gap,
        'algebraic_connectivity': float(eigenvalues[1]) if len(eigenvalues) > 1 else 0.0,
        'largest_eigenvalue': float(eigenvalues[-1]),
        'num_zero_eigenvalues': int(np.sum(np.abs(eigenvalues) < 1e-10)),
    }


def spectral_gap_timeline(df: pd.DataFrame, snapshot_window: str = '30min',
                           cooccurrence_window: str = '5min',
                           node_col: str = 'event_type') -> pd.DataFrame:
    """Compute spectral features per time snapshot."""
    snapshots = []
    for snapshot_start, group in df.groupby(pd.Grouper(key='timestamp', freq=snapshot_window)):
        if len(group) < 10:
            continue
        adj, nodes = build_cooccurrence_graph(group, cooccurrence_window, node_col)
        features = compute_spectral_features(adj)
        features['timestamp'] = snapshot_start
        features['n_events'] = len(group)
        features['attack_fraction'] = float(group['is_attack'].mean())
        features['n_nodes'] = len(nodes)
        snapshots.append(features)
    return pd.DataFrame(snapshots)


def cohens_d(a, b):
    """Compute Cohen's d effect size."""
    a, b = np.array(a), np.array(b)
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 + (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    if pooled_std == 0:
        return 0.0
    return float(abs(a.mean() - b.mean()) / pooled_std)


def analyze_spectral(tl: pd.DataFrame, label: str) -> dict:
    """Statistical analysis of spectral gap between normal and attack snapshots."""
    normal = tl[tl['attack_fraction'] <= ATTACK_FRACTION_THRESHOLD]['spectral_gap'].values
    attack = tl[tl['attack_fraction'] > ATTACK_FRACTION_THRESHOLD]['spectral_gap'].values
    print(f"\n  [{label}]")
    print(f"    Normal snapshots: {len(normal)}, Attack snapshots: {len(attack)}")
    if len(normal) < 2 or len(attack) < 2:
        print("    Insufficient data for statistical test.")
        return {'label': label, 'n_normal': len(normal), 'n_attack': len(attack),
                'verdict': 'INSUFFICIENT_DATA'}
    stat, p = mannwhitneyu(normal, attack, alternative='two-sided')
    d = cohens_d(normal, attack)
    print(f"    Normal gap: mean={normal.mean():.4f} std={normal.std():.4f}")
    print(f"    Attack gap: mean={attack.mean():.4f} std={attack.std():.4f}")
    print(f"    Mann-Whitney U={stat:.1f}, p={p:.6f}")
    print(f"    Cohen's d={d:.4f}")
    if p < 0.05 and d > 0.5:
        verdict = 'PASS'
    elif p < 0.05 and 0.2 <= d <= 0.5:
        verdict = 'PARTIAL_PASS'
    else:
        verdict = 'FAIL'
    print(f"    Verdict: {verdict}")
    return {
        'label': label,
        'n_normal_snapshots': int(len(normal)),
        'n_attack_snapshots': int(len(attack)),
        'normal_spectral_gap_mean': float(normal.mean()),
        'normal_spectral_gap_std': float(normal.std()),
        'attack_spectral_gap_mean': float(attack.mean()),
        'attack_spectral_gap_std': float(attack.std()),
        'mannwhitney_statistic': float(stat),
        'mannwhitney_p': float(p),
        'cohens_d': float(d),
        'verdict': verdict,
    }


def save_spectral_plots(tl_et, tl_etdb, suffix=''):
    """Save spectral gap timeline and eigenvalue distribution plots."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=False)
    for ax, tl, title in [
        (axes[0], tl_et, 'event_type graph (10 nodes)'),
        (axes[1], tl_etdb, '(event_type, db) graph (~40 nodes)'),
    ]:
        if tl.empty:
            ax.set_title(f'{title} — no data')
            continue
        times = pd.to_datetime(tl['timestamp'])
        gaps = tl['spectral_gap'].values
        attack_frac = tl['attack_fraction'].values

        ax.fill_between(range(len(times)), 0, 1, where=(attack_frac > ATTACK_FRACTION_THRESHOLD),
                        transform=ax.get_xaxis_transform(), alpha=0.25, color='red', label='Attack period')
        ax.plot(range(len(times)), gaps, color='steelblue', linewidth=1.5, label='Spectral gap')
        ax.scatter(range(len(times)),
                   np.where(attack_frac > ATTACK_FRACTION_THRESHOLD, gaps, np.nan),
                   color='red', s=25, zorder=5, label='Attack snapshot')
        ax.scatter(range(len(times)),
                   np.where(attack_frac <= ATTACK_FRACTION_THRESHOLD, gaps, np.nan),
                   color='steelblue', s=15, zorder=5, label='Normal snapshot')
        ax.set_title(f'Spectral Gap Timeline — {title}', fontsize=11)
        ax.set_xlabel('Snapshot index')
        ax.set_ylabel('Spectral gap (λ₂ − λ₁)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = f'v8_spectral_gap_timeline{suffix}.png'
    plt.savefig(OUT_DIR / fname, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved {fname}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, tl, title in [
        (axes[0], tl_et, 'event_type graph'),
        (axes[1], tl_etdb, '(event_type, db) graph'),
    ]:
        if tl.empty:
            ax.set_title(f'{title} — no data')
            continue
        normal_mask = tl['attack_fraction'] <= ATTACK_FRACTION_THRESHOLD
        attack_mask_tl = tl['attack_fraction'] > ATTACK_FRACTION_THRESHOLD
        data_normal = tl.loc[normal_mask, 'spectral_gap'].values
        data_attack = tl.loc[attack_mask_tl, 'spectral_gap'].values

        box_data = []
        labels = []
        if len(data_normal) > 0:
            box_data.append(data_normal)
            labels.append(f'Normal\n(n={len(data_normal)})')
        if len(data_attack) > 0:
            box_data.append(data_attack)
            labels.append(f'Attack\n(n={len(data_attack)})')

        if box_data:
            bp = ax.boxplot(box_data, labels=labels, patch_artist=True,
                            medianprops=dict(color='black', linewidth=2))
            colors = ['steelblue', 'tomato']
            for patch, color in zip(bp['boxes'], colors[:len(box_data)]):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

        ax.set_title(f'Spectral Gap Distribution\n{title}', fontsize=11)
        ax.set_ylabel('Spectral gap (λ₂ − λ₁)')
        ax.grid(True, alpha=0.3, axis='y')

        if len(data_normal) >= 2 and len(data_attack) >= 2:
            stat, p = mannwhitneyu(data_normal, data_attack, alternative='two-sided')
            d = cohens_d(data_normal, data_attack)
            ax.text(0.98, 0.98, f"p={p:.4f}\nd={d:.3f}",
                    transform=ax.transAxes, ha='right', va='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fname = f'v8_eigenvalue_distributions{suffix}.png'
    plt.savefig(OUT_DIR / fname, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Saved {fname}")


def run_v8():
    print("\n" + "=" * 70)
    print("V8: Graph Spectral (augmented data)")
    print("=" * 70)

    # Load data with augmented
    print("Loading labeled train + augmented data (columns: timestamp, event_type, db, is_attack)...")
    t0 = time.time()
    df = common.load_labeled_train(
        columns=['timestamp', 'event_type', 'db', 'is_attack'],
        include_augmented=True,
    )
    print(f"  Loaded {len(df):,} events in {time.time()-t0:.1f}s")
    print(f"  Time range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"  event_type values: {sorted(df['event_type'].dropna().unique())}")
    print(f"  db values: {sorted(df['db'].dropna().unique())}")
    print(f"  Attack fraction: {df['is_attack'].mean():.4f}")

    # --- Default params: cooc=5min, snap=30min, event_type ---
    print("\n[Default] Building event_type spectral timeline (snap=30min)...")
    tl_et_default = spectral_gap_timeline(
        df,
        snapshot_window=V8_SNAPSHOT_WINDOW,
        cooccurrence_window=V8_COOCCURRENCE_WINDOW,
        node_col='event_type',
    )
    print(f"  Snapshots: {len(tl_et_default)}")

    print("[Default] Building (event_type, db) composite spectral timeline (snap=30min)...")
    df_db = df.dropna(subset=['db']).copy()
    df_db['event_type_db'] = df_db['event_type'].astype(str) + '__' + df_db['db'].astype(str)
    tl_etdb_default = spectral_gap_timeline(
        df_db,
        snapshot_window=V8_SNAPSHOT_WINDOW,
        cooccurrence_window=V8_COOCCURRENCE_WINDOW,
        node_col='event_type_db',
    )
    print(f"  Snapshots (event_type_db): {len(tl_etdb_default)}")

    print("\nStatistical analysis — default params:")
    stats_et_default = analyze_spectral(tl_et_default, 'event_type (snap=30min)')
    stats_etdb_default = analyze_spectral(tl_etdb_default, 'event_type_db (snap=30min)')

    # --- Tuned params: snap=15min, event_type_db ---
    print("\n[Tuned] Building event_type spectral timeline (snap=15min)...")
    tl_et_tuned = spectral_gap_timeline(
        df,
        snapshot_window=V8_SNAPSHOT_WINDOW_TUNED,
        cooccurrence_window=V8_COOCCURRENCE_WINDOW,
        node_col='event_type',
    )
    print(f"  Snapshots: {len(tl_et_tuned)}")

    print("[Tuned] Building (event_type, db) composite spectral timeline (snap=15min)...")
    df_db_tuned = df.dropna(subset=['db']).copy()
    df_db_tuned['event_type_db'] = df_db_tuned['event_type'].astype(str) + '__' + df_db_tuned['db'].astype(str)
    tl_etdb_tuned = spectral_gap_timeline(
        df_db_tuned,
        snapshot_window=V8_SNAPSHOT_WINDOW_TUNED,
        cooccurrence_window=V8_COOCCURRENCE_WINDOW,
        node_col='event_type_db',
    )
    print(f"  Snapshots (event_type_db): {len(tl_etdb_tuned)}")

    print("\nStatistical analysis — tuned params (snap=15min):")
    stats_et_tuned = analyze_spectral(tl_et_tuned, 'event_type (snap=15min)')
    stats_etdb_tuned = analyze_spectral(tl_etdb_tuned, 'event_type_db (snap=15min)')

    # Overall verdict (across all configs)
    all_verdicts = [
        stats_et_default.get('verdict', 'FAIL'),
        stats_etdb_default.get('verdict', 'FAIL'),
        stats_et_tuned.get('verdict', 'FAIL'),
        stats_etdb_tuned.get('verdict', 'FAIL'),
    ]
    if 'PASS' in all_verdicts:
        overall_verdict = 'PASS'
    elif 'PARTIAL_PASS' in all_verdicts:
        overall_verdict = 'PARTIAL_PASS'
    else:
        overall_verdict = 'FAIL'
    print(f"\n  Overall Verdict: {overall_verdict}")

    # Plots
    print("\nGenerating V8 plots...")
    save_spectral_plots(tl_et_default, tl_etdb_default, suffix='_default')
    save_spectral_plots(tl_et_tuned, tl_etdb_tuned, suffix='_tuned')

    # Save V8 report
    report_v8 = {
        'experiment': 'V8_graph_spectral_augmented',
        'verdict': overall_verdict,
        'comparison': {
            'original_default_p': 0.86,
            'original_tuned_p': 0.025,
            'original_tuned_cohens_d': 0.62,
        },
        'parameters': {
            'default': {
                'cooccurrence_window': V8_COOCCURRENCE_WINDOW,
                'snapshot_window': V8_SNAPSHOT_WINDOW,
            },
            'tuned': {
                'cooccurrence_window': V8_COOCCURRENCE_WINDOW,
                'snapshot_window': V8_SNAPSHOT_WINDOW_TUNED,
            },
            'attack_fraction_threshold': ATTACK_FRACTION_THRESHOLD,
        },
        'results': {
            'default': {
                'event_type_graph': stats_et_default,
                'event_type_db_graph': stats_etdb_default,
            },
            'tuned': {
                'event_type_graph': stats_et_tuned,
                'event_type_db_graph': stats_etdb_tuned,
            },
        },
        'verdict_reason': (
            "PASS if p<0.05 AND Cohen's d>0.5; "
            "PARTIAL_PASS if p<0.05 and 0.2<=d<=0.5; FAIL otherwise"
        ),
    }
    common.save_report(report_v8, OUT_DIR / 'v8_report.json')
    print(f"\nV8 done. Overall verdict: {overall_verdict}")
    return report_v8


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    print("DBSignal — Augmented Re-run: V7 + V8")
    print(f"Output directory: {OUT_DIR}")

    report_v7 = run_v7()
    report_v8 = run_v8()

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"V7 verdict: {report_v7['verdict']}")
    print(f"  trans_AUC default (lambda=0.5): {report_v7['default_vs_tuned']['default_trans_auc']}")
    print(f"  trans_AUC tuned   (lambda=0.01, warmup=180): {report_v7['default_vs_tuned']['tuned_trans_auc']}")
    print(f"  Original: default=0.642, tuned=0.966")
    print(f"V8 verdict: {report_v8['verdict']}")
    v8_def_et = report_v8['results']['default']['event_type_graph']
    v8_tun_etdb = report_v8['results']['tuned']['event_type_db_graph']
    print(f"  default p: {v8_def_et.get('mannwhitney_p', 'N/A')} (original: 0.86)")
    print(f"  tuned p: {v8_tun_etdb.get('mannwhitney_p', 'N/A')}, d={v8_tun_etdb.get('cohens_d', 'N/A')} (original: p=0.025, d=0.62)")
    print("\nReports saved to results/augmented_rerun/")
