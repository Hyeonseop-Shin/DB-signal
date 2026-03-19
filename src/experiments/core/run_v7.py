"""V7: EWMA Adaptive Baseline
Compare static vs EWMA-updated baseline for anomaly detection at regime change
boundaries (normal-to-attack transitions).
"""
import sys
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

warnings.filterwarnings('ignore')

OUT_DIR = Path('/workspace/dbsignal/results/V7_ewma_baseline')
OUT_DIR.mkdir(parents=True, exist_ok=True)

BIN_SIZE = '60s'
CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']
LAMBDA_VALUES = [0.05, 0.1, 0.2, 0.3, 0.5]
WARMUP_BINS = 60
TRANSITION_WINDOW = 60


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("Loading labeled/train data...")
t0 = time.time()
df_labeled = common.load_labeled_train()
print(f"  labeled/train: {len(df_labeled):,} events in {time.time()-t0:.1f}s")


# ---------------------------------------------------------------------------
# 2. Build time series
# ---------------------------------------------------------------------------
print("Building time series...")
ts_all = common.build_channel_timeseries(df_labeled, bin_size=BIN_SIZE)
# Keep only the 6 target channels (fill missing with 0)
for ch in CHANNELS:
    if ch not in ts_all.columns:
        ts_all[ch] = 0
ts_labeled = ts_all[CHANNELS].copy()
print(f"  bins: {len(ts_labeled)}, channels: {list(ts_labeled.columns)}")

# Aggregate channel: sum of all event types per bin
ts_aggregate = ts_labeled.sum(axis=1)
print(f"  aggregate range: [{ts_aggregate.min():.0f}, {ts_aggregate.max():.0f}]")


# ---------------------------------------------------------------------------
# 3. Attack mask & normal_end_idx
# ---------------------------------------------------------------------------
print("Building attack mask...")
attack_mask_series = common.get_attack_mask(df_labeled, BIN_SIZE)
# Align attack mask to ts_labeled index
attack_mask_series = attack_mask_series.reindex(ts_labeled.index, fill_value=False)
attack_mask = attack_mask_series.values.astype(bool)

# normal_end_idx: first bin where attack_mask becomes True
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


# ---------------------------------------------------------------------------
# 4. Core algorithms
# ---------------------------------------------------------------------------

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
    # Static baseline: fixed from normal period
    static_mu = np.mean(ts[:normal_end_idx])
    static_std = np.std(ts[:normal_end_idx]) + 1e-10
    static_scores = np.abs((ts - static_mu) / static_std)

    # EWMA baseline: adapts over time
    ewma_mu, ewma_var = ewma_baseline(ts, lam=lam, warmup=warmup)
    ewma_std = np.sqrt(ewma_var) + 1e-10
    ewma_scores = np.abs((ts - ewma_mu) / ewma_std)

    # Overall AUC (only meaningful if both classes present)
    try:
        auc_static = roc_auc_score(attack_mask, static_scores)
        auc_ewma = roc_auc_score(attack_mask, ewma_scores)
    except ValueError:
        auc_static = auc_ewma = None

    # Transition window metrics (first TRANSITION_WINDOW bins after attack starts)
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

    # False positive rate in normal period (using 99th percentile of static scores)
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


# ---------------------------------------------------------------------------
# 5. Run lambda sweep on aggregate channel
# ---------------------------------------------------------------------------
print("\nRunning lambda sweep on aggregate channel...")
agg_ts = ts_aggregate.values.astype(np.float64)
lambda_results = []
for lam in LAMBDA_VALUES:
    res = compare_static_vs_ewma(agg_ts, attack_mask, normal_end_idx, lam=lam, warmup=warmup)
    lambda_results.append(res)
    print(f"  lam={lam:.2f}  AUC_static={res['auc_static']:.4f}  AUC_ewma={res['auc_ewma']:.4f}"
          f"  FP_static={res['fp_rate_normal_static']:.4f}  FP_ewma={res['fp_rate_normal_ewma']:.4f}"
          f"  AUC_trans_ewma={res['auc_ewma_transition']}")

# Determine best lambda by pass criteria first, fall back to overall AUC
static_fp_ref = lambda_results[0]['fp_rate_normal_static']  # same for all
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
print(f"\n  Best lambda (criteria-selected): {best_lam}"
      f"  verdict={verdict}"
      f"  AUC_ewma={best_res['auc_ewma']:.4f}"
      f"  FP_ewma={best_res['fp_rate_normal_ewma']:.4f}"
      f"  trans_AUC={best_res['auc_ewma_transition']}")


# ---------------------------------------------------------------------------
# 6. Run on individual top channels
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 7. Plot 1: static_vs_ewma.png
# ---------------------------------------------------------------------------
print("\nGenerating plots...")
time_idx = ts_labeled.index
n_bins = len(time_idx)

# Use best lambda result for plotting
plot_res = best_res
static_scores_plot = plot_res['static_scores']
ewma_scores_plot = plot_res['ewma_scores']

fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

# Panel 1: Raw time series
ax = axes[0]
ax.plot(time_idx, agg_ts, color='steelblue', linewidth=0.8, label='Aggregate events')
ax.axvspan(time_idx[normal_end_idx], time_idx[-1], alpha=0.15, color='red', label='Attack period')
ax.set_ylabel('Event Count')
ax.set_title('V7: EWMA Adaptive Baseline — Aggregate Time Series')
ax.legend(loc='upper left', fontsize=8)

# Panel 2: Static anomaly scores
ax = axes[1]
ax.plot(time_idx, static_scores_plot, color='darkorange', linewidth=0.7, label='Static z-score')
ax.axvspan(time_idx[normal_end_idx], time_idx[-1], alpha=0.15, color='red')
ax.axvline(time_idx[normal_end_idx], color='red', linestyle='--', linewidth=1.5, label='Attack onset')
ax.set_ylabel('|z-score|')
ax.set_title(f'Static Baseline Scores (AUC={best_res["auc_static"]:.4f})')
ax.legend(loc='upper left', fontsize=8)

# Panel 3: EWMA anomaly scores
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
plt.savefig(OUT_DIR / 'static_vs_ewma.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved static_vs_ewma.png")


# ---------------------------------------------------------------------------
# 8. Plot 2: false_positive_timeline.png
# ---------------------------------------------------------------------------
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
ax.set_title('V7: False Positive Rate Timeline — Static vs EWMA')
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(OUT_DIR / 'false_positive_timeline.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved false_positive_timeline.png")


# ---------------------------------------------------------------------------
# 9. Plot 3: lambda_sensitivity.png
# ---------------------------------------------------------------------------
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

plt.suptitle('V7: Lambda Sensitivity Analysis', fontsize=13)
plt.tight_layout()
plt.savefig(OUT_DIR / 'lambda_sensitivity.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Saved lambda_sensitivity.png")


# ---------------------------------------------------------------------------
# 10. Verdict & report
# ---------------------------------------------------------------------------
# Criteria (evaluated across all lambda values):
# PASS: exists a lambda where EWMA FP <= static FP AND transition AUC >= 0.60
# PARTIAL_PASS: exists a lambda meeting one criterion
# FAIL: no lambda meets either criterion

# Evaluate criteria for each lambda
static_fp_ref = lambda_results[0]['fp_rate_normal_static']  # same for all lambdas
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
    # Pick the best lambda that satisfies both criteria (highest trans AUC among passing)
    pass_results = [r for r, c in zip(lambda_results, per_lambda_criteria) if c['fp_ok'] and c['trans_ok']]
    best_res = max(pass_results, key=lambda r: (r['auc_ewma_transition'] or 0))
    best_lam = best_res['lambda']
elif any_partial:
    verdict = 'PARTIAL_PASS'
    # Pick best lambda meeting at least one criterion
    partial_results = [r for r, c in zip(lambda_results, per_lambda_criteria) if c['fp_ok'] or c['trans_ok']]
    best_res = max(partial_results, key=lambda r: r['auc_ewma'])
    best_lam = best_res['lambda']
else:
    verdict = 'FAIL'
    # best_lam already set by overall AUC

# Criteria check for selected lambda
fp_criterion = best_res['fp_rate_normal_ewma'] <= static_fp_ref
trans_auc_val = best_res['auc_ewma_transition']
trans_criterion = (trans_auc_val is not None and trans_auc_val >= 0.60)

print(f"\n=== VERDICT: {verdict} ===")
print(f"  Best lambda selected: {best_lam}")
print(f"  FP criterion (EWMA FP <= static FP): {fp_criterion}"
      f" ({best_res['fp_rate_normal_ewma']:.4f} vs {static_fp_ref:.4f})")
print(f"  Transition AUC criterion (>= 0.60): {trans_criterion}"
      f" (value={trans_auc_val})")
print(f"  Per-lambda criteria summary:")
for c in per_lambda_criteria:
    r = next(x for x in lambda_results if x['lambda'] == c['lambda'])
    print(f"    lam={c['lambda']:.2f}: fp_ok={c['fp_ok']} trans_ok={c['trans_ok']}"
          f" (FP={r['fp_rate_normal_ewma']:.4f}, trans_AUC={r['auc_ewma_transition']})")

report = {
    'experiment': 'V7_ewma_baseline',
    'verdict': verdict,
    'parameters': {
        'bin_size': BIN_SIZE,
        'channels': CHANNELS,
        'lambda_values_tested': LAMBDA_VALUES,
        'warmup_bins': warmup,
        'transition_window': TRANSITION_WINDOW,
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

common.save_report(report, OUT_DIR / 'v7_report.json')
print("\nDone.")
