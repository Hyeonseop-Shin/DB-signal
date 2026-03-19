"""V6: STL Decomposition Effect
Test whether removing seasonality via STL decomposition improves anomaly
detection accuracy on DB transaction time series.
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
from statsmodels.tsa.seasonal import STL
from sklearn.metrics import roc_curve, auc, roc_auc_score

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

warnings.filterwarnings('ignore')

OUT_DIR = Path('/workspace/dbsignal/results/V6_stl_decomposition')
OUT_DIR.mkdir(parents=True, exist_ok=True)

BIN_SIZE = '60s'
TOP_CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE']
PERIODS = [60, 120]  # 1-hour and 2-hour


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
ts_labeled = common.build_channel_timeseries(df_labeled, bin_size=BIN_SIZE)
print(f"  bins: {len(ts_labeled)}, channels: {list(ts_labeled.columns)}")

# Aggregate (all event types summed per bin)
ts_aggregate = ts_labeled.sum(axis=1)
ts_aggregate.name = 'aggregate'
print(f"  aggregate range: [{ts_aggregate.min():.0f}, {ts_aggregate.max():.0f}]")

# Attack mask aligned to ts_labeled index
attack_mask = common.get_attack_mask(df_labeled, BIN_SIZE)
attack_mask = attack_mask.reindex(ts_labeled.index, fill_value=False)
print(f"  attack fraction: {attack_mask.mean():.2%} ({attack_mask.sum()} attack bins)")

# Ensure per-channel series exist (fill with 0 if missing)
for ch in TOP_CHANNELS:
    if ch not in ts_labeled.columns:
        ts_labeled[ch] = 0

# Guard: need at least 2 classes in attack_mask
if attack_mask.sum() == 0 or attack_mask.sum() == len(attack_mask):
    print("ERROR: attack mask has only one class - cannot compute AUC")
    sys.exit(1)


# ---------------------------------------------------------------------------
# 3. STL core functions
# ---------------------------------------------------------------------------

def zscore_anomaly_scores(x: np.ndarray, attack_mask: np.ndarray = None) -> np.ndarray:
    """Z-score anomaly scores using known-normal bins as baseline."""
    if attack_mask is not None:
        normal_vals = x[~attack_mask]
        if len(normal_vals) < 2:
            normal_vals = x[:max(1, len(x) // 4)]
    else:
        normal_vals = x[:max(1, len(x) // 4)]
    mu = normal_vals.mean()
    sigma = normal_vals.std() + 1e-10
    return np.abs((x - mu) / sigma)


def run_stl(ts: pd.Series, attack_mask_values: np.ndarray, period: int) -> dict:
    """Run STL on a single time series and return metrics."""
    stl = STL(ts, period=period, robust=True)
    result = stl.fit()

    raw = ts.values.astype(np.float64)
    remainder = result.resid.astype(np.float64)
    trend = result.trend.astype(np.float64)
    seasonal = result.seasonal.astype(np.float64)

    scores_raw = zscore_anomaly_scores(raw, attack_mask_values)
    scores_remainder = zscore_anomaly_scores(remainder, attack_mask_values)

    # Replace nan/inf
    scores_raw = np.nan_to_num(scores_raw, nan=0.0, posinf=0.0, neginf=0.0)
    scores_remainder = np.nan_to_num(scores_remainder, nan=0.0, posinf=0.0, neginf=0.0)

    auc_raw = roc_auc_score(attack_mask_values, scores_raw)
    auc_stl = roc_auc_score(attack_mask_values, scores_remainder)

    # Seasonal strength: 1 - Var(remainder) / Var(raw - trend)
    var_detrended = np.var(raw - trend)
    seasonal_strength = float(1 - np.var(remainder) / (var_detrended + 1e-10))
    seasonal_strength = max(0.0, seasonal_strength)

    # Trend strength: 1 - Var(remainder) / Var(raw - seasonal)
    var_deseasonalized = np.var(raw - seasonal)
    trend_strength = float(1 - np.var(remainder) / (var_deseasonalized + 1e-10))
    trend_strength = max(0.0, trend_strength)

    return {
        'auc_raw': float(auc_raw),
        'auc_stl_remainder': float(auc_stl),
        'improvement': float(auc_stl - auc_raw),
        'seasonal_strength': seasonal_strength,
        'trend_strength': trend_strength,
        'raw': raw,
        'trend': trend,
        'seasonal': seasonal,
        'remainder': remainder,
        'scores_raw': scores_raw,
        'scores_remainder': scores_remainder,
    }


# ---------------------------------------------------------------------------
# 4. Run STL on aggregate and per-channel for both periods
# ---------------------------------------------------------------------------
print("\nRunning STL decomposition...")
results = {}  # key: (series_name, period)

attack_mask_values = attack_mask.values

for period in PERIODS:
    period_label = f"period{period}"

    # Aggregate
    print(f"  aggregate, period={period}...")
    t0 = time.time()
    res = run_stl(ts_aggregate, attack_mask_values, period)
    print(f"    AUC raw={res['auc_raw']:.4f}, STL={res['auc_stl_remainder']:.4f}, "
          f"improvement={res['improvement']:+.4f}, seasonal_strength={res['seasonal_strength']:.4f}  [{time.time()-t0:.1f}s]")
    results[('aggregate', period)] = res

    # Per-channel (top 3)
    for ch in TOP_CHANNELS:
        print(f"  {ch}, period={period}...")
        t0 = time.time()
        ch_ts = ts_labeled[ch].copy()
        res_ch = run_stl(ch_ts, attack_mask_values, period)
        print(f"    AUC raw={res_ch['auc_raw']:.4f}, STL={res_ch['auc_stl_remainder']:.4f}, "
              f"improvement={res_ch['improvement']:+.4f}, seasonal_strength={res_ch['seasonal_strength']:.4f}  [{time.time()-t0:.1f}s]")
        results[(ch, period)] = res_ch


# ---------------------------------------------------------------------------
# 5. Plot 1: STL components for aggregate (primary period=60)
# ---------------------------------------------------------------------------
print("\nPlotting STL components...")
primary_res = results[('aggregate', 60)]
raw = primary_res['raw']
trend = primary_res['trend']
seasonal = primary_res['seasonal']
remainder = primary_res['remainder']
time_index = ts_aggregate.index

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
fig.suptitle('V6: STL Decomposition - Aggregate Time Series (period=60 bins)', fontsize=13)

axes[0].plot(time_index, raw, color='steelblue', linewidth=0.8, label='Original')
axes[0].set_ylabel('Count')
axes[0].set_title('Original')
# Shade attack regions
attack_times = time_index[attack_mask_values]
if len(attack_times) > 0:
    axes[0].axvspan(attack_times[0], attack_times[-1], alpha=0.15, color='red', label='Attack period')
axes[0].legend(fontsize=8, loc='upper left')

axes[1].plot(time_index, trend, color='darkorange', linewidth=1.0, label='Trend')
axes[1].set_ylabel('Count')
axes[1].set_title('Trend')

axes[2].plot(time_index, seasonal, color='green', linewidth=0.8, label='Seasonal')
axes[2].set_ylabel('Count')
axes[2].set_title(f'Seasonal (period=60 bins = 60 min)')

axes[3].plot(time_index, remainder, color='purple', linewidth=0.8, label='Remainder')
axes[3].axhline(0, color='k', linewidth=0.5, linestyle='--')
axes[3].set_ylabel('Count')
axes[3].set_title(f'Remainder  [seasonal_strength={primary_res["seasonal_strength"]:.4f}]')
axes[3].set_xlabel('Time')

plt.tight_layout()
comp_path = OUT_DIR / 'stl_components.png'
plt.savefig(comp_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {comp_path}")


# ---------------------------------------------------------------------------
# 6. Plot 2: ROC curves - raw vs STL remainder for each series
# ---------------------------------------------------------------------------
print("Plotting ROC curves...")
series_names = ['aggregate'] + TOP_CHANNELS
n_series = len(series_names)

fig, axes = plt.subplots(2, n_series, figsize=(5 * n_series, 10))
fig.suptitle('V6: Raw vs STL Remainder ROC Curves', fontsize=13)

colors_period = {60: ('steelblue', 'darkorange'), 120: ('cornflowerblue', 'tomato')}

for col_idx, sname in enumerate(series_names):
    for row_idx, period in enumerate(PERIODS):
        ax = axes[row_idx][col_idx]
        res = results[(sname, period)]

        fpr_raw, tpr_raw, _ = roc_curve(attack_mask_values, res['scores_raw'])
        fpr_stl, tpr_stl, _ = roc_curve(attack_mask_values, res['scores_remainder'])

        c_raw, c_stl = colors_period[period]
        ax.plot(fpr_raw, tpr_raw, color=c_raw, linewidth=1.5,
                label=f"Raw (AUC={res['auc_raw']:.3f})")
        ax.plot(fpr_stl, tpr_stl, color=c_stl, linewidth=1.5, linestyle='--',
                label=f"STL (AUC={res['auc_stl_remainder']:.3f})")
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=0.8)
        ax.set_title(f"{sname}\nperiod={period}  Δ={res['improvement']:+.4f}", fontsize=9)
        ax.set_xlabel('FPR')
        ax.set_ylabel('TPR')
        ax.legend(fontsize=7)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])

plt.tight_layout()
roc_path = OUT_DIR / 'raw_vs_stl_roc.png'
plt.savefig(roc_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {roc_path}")


# ---------------------------------------------------------------------------
# 7. Determine verdict (based on aggregate, primary period=60)
# ---------------------------------------------------------------------------
agg_p60 = results[('aggregate', 60)]
agg_p120 = results[('aggregate', 120)]

auc_raw_primary = agg_p60['auc_raw']
auc_stl_primary = agg_p60['auc_stl_remainder']
improvement_primary = agg_p60['improvement']
seasonal_strength_primary = agg_p60['seasonal_strength']

print(f"\nPrimary (aggregate, period=60):")
print(f"  AUC raw:         {auc_raw_primary:.4f}")
print(f"  AUC STL:         {auc_stl_primary:.4f}")
print(f"  Improvement:     {improvement_primary:+.4f}")
print(f"  Seasonal strength: {seasonal_strength_primary:.4f}")

if seasonal_strength_primary < 0.05:
    verdict = "FAIL"
    verdict_reason = f"Seasonal strength {seasonal_strength_primary:.4f} < 0.05 threshold"
elif improvement_primary >= 0.03:
    verdict = "PASS"
    verdict_reason = f"STL improvement {improvement_primary:+.4f} >= 0.03 on aggregate"
elif improvement_primary > 0.0:
    verdict = "PARTIAL_PASS"
    verdict_reason = f"STL improvement exists ({improvement_primary:+.4f}) but < 0.03"
else:
    verdict = "FAIL"
    verdict_reason = f"STL remainder AUC ({auc_stl_primary:.4f}) not better than raw ({auc_raw_primary:.4f})"

print(f"\nVerdict: {verdict}")
print(f"  Reason: {verdict_reason}")


# ---------------------------------------------------------------------------
# 8. Save report
# ---------------------------------------------------------------------------
def _strip_arrays(d: dict) -> dict:
    """Remove numpy array fields for JSON serialization."""
    return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}


per_series_metrics = {}
for (sname, period), res in results.items():
    key = f"{sname}_period{period}"
    per_series_metrics[key] = {
        'auc_raw': res['auc_raw'],
        'auc_stl_remainder': res['auc_stl_remainder'],
        'improvement': res['improvement'],
        'seasonal_strength': res['seasonal_strength'],
        'trend_strength': res['trend_strength'],
    }

report = {
    "experiment": "V6_stl_decomposition",
    "parameters": {
        "bin_size": BIN_SIZE,
        "periods_tested": PERIODS,
        "channels": TOP_CHANNELS,
        "stl_robust": True,
        "baseline_window": "first 25% of series",
        "n_bins": int(len(ts_labeled)),
        "attack_fraction": float(attack_mask.mean()),
    },
    "metrics": {
        "aggregate_period60": {
            "auc_raw": auc_raw_primary,
            "auc_stl_remainder": auc_stl_primary,
            "improvement": improvement_primary,
            "seasonal_strength": seasonal_strength_primary,
            "trend_strength": agg_p60['trend_strength'],
        },
        "aggregate_period120": {
            "auc_raw": agg_p120['auc_raw'],
            "auc_stl_remainder": agg_p120['auc_stl_remainder'],
            "improvement": agg_p120['improvement'],
            "seasonal_strength": agg_p120['seasonal_strength'],
            "trend_strength": agg_p120['trend_strength'],
        },
        "per_series": per_series_metrics,
    },
    "verdict": verdict,
    "verdict_reason": verdict_reason,
    "criteria": {
        "seasonal_strength_gt_0.05": bool(seasonal_strength_primary > 0.05),
        "seasonal_strength_gt_0.10": bool(seasonal_strength_primary > 0.10),
        "improvement_gt_0.0": bool(improvement_primary > 0.0),
        "improvement_gte_0.03": bool(improvement_primary >= 0.03),
    },
    "data_limitation_note": (
        "35-hour labeled span gives ~35 hourly repetitions (period=60). "
        "Daily seasonality is out of scope. STL robust=True mitigates attack outliers."
    ),
}

report_path = OUT_DIR / 'v6_report.json'
common.save_report(report, report_path)

print(f"\n{'='*60}")
print(f"V6 VERDICT: {verdict}")
print(f"Reason: {verdict_reason}")
print(f"AUC raw={auc_raw_primary:.4f}  STL={auc_stl_primary:.4f}  delta={improvement_primary:+.4f}")
print(f"Seasonal strength: {seasonal_strength_primary:.4f}")
print(f"{'='*60}")
