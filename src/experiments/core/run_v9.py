"""V9: Transfer Entropy Causality Experiment.

Measures directed information flow (Transfer Entropy) between event_type
channels in normal traffic and checks if it changes during attacks.
"""
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
from pathlib import Path
from scipy.stats import mannwhitneyu

sys.path.insert(0, '/workspace/dbsignal/src/shared')
import common

OUT_DIR = Path('/workspace/dbsignal/results/V9_transfer_entropy')
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Transfer Entropy (histogram-based)
# ---------------------------------------------------------------------------

def transfer_entropy(source: np.ndarray, target: np.ndarray,
                     k: int = 1, l: int = 1, n_bins: int = 8) -> float:
    """TE(source -> target) using histogram-based estimation.

    TE = H(future, past) - H(past) - H(future, past, source_past) + H(past, source_past)
    with k=l=1 (single-lag history).
    """
    N = len(source)
    if N < k + l + 1:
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
        np.array(list(Counter(zip(tgt_future, tgt_past)).values()), dtype=float)
    )
    h_t = entropy_from_counts(
        np.array(list(Counter(tgt_past).values()), dtype=float)
    )
    h_fts = entropy_from_counts(
        np.array(list(Counter(zip(tgt_future, tgt_past, src_past)).values()), dtype=float)
    )
    h_ts = entropy_from_counts(
        np.array(list(Counter(zip(tgt_past, src_past)).values()), dtype=float)
    )

    return max(0.0, h_ft - h_t - h_fts + h_ts)


def compute_te_matrix(ts_df: pd.DataFrame, k: int = 1, l: int = 1,
                      n_bins: int = 8) -> pd.DataFrame:
    """Compute pairwise TE matrix. [i,j] = TE(channel_j -> channel_i)."""
    channels = ts_df.columns.tolist()
    n = len(channels)
    te_mat = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                te_mat[i, j] = transfer_entropy(
                    ts_df[channels[j]].values,
                    ts_df[channels[i]].values,
                    k=k, l=l, n_bins=n_bins,
                )
    return pd.DataFrame(te_mat, index=channels, columns=channels)


def total_te(te_df: pd.DataFrame) -> float:
    """Sum of all off-diagonal TE values."""
    mat = te_df.values.copy()
    np.fill_diagonal(mat, 0.0)
    return float(mat.sum())


# ---------------------------------------------------------------------------
# Step 1: Normal-only baseline (4 channels, n_bins=8)
# ---------------------------------------------------------------------------
print("=== Step 1: Loading normal_only data ===")
df_normal = common.load_normal_only()
print(f"  normal_only shape: {df_normal.shape}")

ts_normal = common.build_channel_timeseries(
    df_normal,
    bin_size='60s',
    split_query_by_source=True,
    channels=['QUERY__slow', 'QUERY__general', 'CONNECT', 'CONNECT_FAILED'],
)
print(f"  Time series shape: {ts_normal.shape}")
print(f"  Columns: {ts_normal.columns.tolist()}")
print(f"  Column sums:\n{ts_normal.sum()}")

# Focus on channels with enough signal per spec
# Keep only channels with > 100 events total
valid_cols = [c for c in ts_normal.columns if ts_normal[c].sum() > 100]
print(f"  Valid channels (>100 events): {valid_cols}")
ts_normal = ts_normal[valid_cols]

print("Computing normal TE matrix (n_bins=8)...")
te_normal = compute_te_matrix(ts_normal, k=1, l=1, n_bins=8)
print(f"Normal TE matrix:\n{te_normal.round(4)}")
total_te_normal = total_te(te_normal)
print(f"Total TE (normal): {total_te_normal:.4f} bits")

# Count pairs with TE > 0.1 bits
pairs_above_01 = int((te_normal.values[~np.eye(len(te_normal), dtype=bool)] > 0.1).sum())
print(f"Pairs with TE > 0.1 bits: {pairs_above_01}")

# ---------------------------------------------------------------------------
# Step 2: Plot normal TE matrix heatmap
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    te_normal,
    annot=True, fmt='.3f', cmap='YlOrRd',
    ax=ax, vmin=0,
    linewidths=0.5,
    cbar_kws={'label': 'Transfer Entropy (bits)'},
)
ax.set_title('V9: TE Matrix — Normal Baseline\n(TE[i,j] = TE(j→i))')
ax.set_xlabel('Source channel')
ax.set_ylabel('Target channel')
plt.tight_layout()
fig.savefig(OUT_DIR / 'te_matrix_normal.png', dpi=150)
plt.close(fig)
print("Saved: te_matrix_normal.png")

# ---------------------------------------------------------------------------
# Step 3: Load labeled train data, build 6 channels at 60s bins
# ---------------------------------------------------------------------------
print("\n=== Step 3: Loading labeled train data ===")
df_labeled = common.load_labeled_train()
print(f"  labeled train shape: {df_labeled.shape}")

LABELED_CHANNELS = ['QUERY', 'CONNECT', 'AUTH_FAILURE', 'CONNECT_FAILED',
                    'SERVER_WARNING', 'QUIT']

ts_labeled = common.build_channel_timeseries(
    df_labeled,
    bin_size='60s',
    split_query_by_source=False,
    channels=LABELED_CHANNELS,
)
# Keep only channels that actually exist in data
existing_labeled = [c for c in LABELED_CHANNELS if c in ts_labeled.columns]
ts_labeled = ts_labeled[existing_labeled]
print(f"  Time series shape: {ts_labeled.shape}")
print(f"  Columns: {ts_labeled.columns.tolist()}")
print(f"  Column sums:\n{ts_labeled.sum()}")

# Build attack mask per bin
attack_mask = common.get_attack_mask(df_labeled, bin_size='60s')
attack_mask = attack_mask.reindex(ts_labeled.index, fill_value=False)
print(f"  Total bins: {len(ts_labeled)}")
print(f"  Attack bins: {attack_mask.sum()} ({100*attack_mask.mean():.1f}%)")

# ---------------------------------------------------------------------------
# Step 4: Rolling TE computation (window=120, step=30, n_bins=4)
# ---------------------------------------------------------------------------
print("\n=== Step 4: Rolling TE computation ===")
WINDOW = 120
STEP = 30
N_BINS_ROLLING = 4

n_bins_labeled = len(ts_labeled)
window_starts = list(range(0, n_bins_labeled - WINDOW, STEP))
print(f"  Total windows: {len(window_starts)}")

window_times = []
window_total_te = []
window_is_attack = []
te_matrices_all = []

for w_idx, start in enumerate(window_starts):
    end = start + WINDOW
    window_ts = ts_labeled.iloc[start:end]
    window_time = ts_labeled.index[start + WINDOW // 2]

    # Attack label: >50% bins are attack
    w_attack_mask = attack_mask.iloc[start:end]
    is_attack_window = w_attack_mask.mean() > 0.5

    # Compute TE matrix for this window
    te_mat = compute_te_matrix(window_ts, k=1, l=1, n_bins=N_BINS_ROLLING)
    tot_te = total_te(te_mat)

    window_times.append(window_time)
    window_total_te.append(tot_te)
    window_is_attack.append(is_attack_window)
    te_matrices_all.append(te_mat)

    if w_idx % 20 == 0:
        print(f"  Window {w_idx+1}/{len(window_starts)}: t={window_time}, "
              f"total_TE={tot_te:.3f}, attack={is_attack_window}")

window_times = pd.DatetimeIndex(window_times)
window_total_te = np.array(window_total_te)
window_is_attack = np.array(window_is_attack, dtype=bool)

n_normal_windows = (~window_is_attack).sum()
n_attack_windows = window_is_attack.sum()
print(f"\n  Normal windows: {n_normal_windows}")
print(f"  Attack windows: {n_attack_windows}")

# ---------------------------------------------------------------------------
# Step 5: Statistical significance (Mann-Whitney U)
# ---------------------------------------------------------------------------
print("\n=== Step 5: Significance test ===")
normal_te_vals = window_total_te[~window_is_attack]
attack_te_vals = window_total_te[window_is_attack]

if len(normal_te_vals) > 0 and len(attack_te_vals) > 0:
    stat, p_value = mannwhitneyu(normal_te_vals, attack_te_vals, alternative='two-sided')
    print(f"  Mann-Whitney U: stat={stat:.1f}, p={p_value:.4f}")
    print(f"  Normal TE: mean={normal_te_vals.mean():.3f}, std={normal_te_vals.std():.3f}")
    print(f"  Attack TE: mean={attack_te_vals.mean():.3f}, std={attack_te_vals.std():.3f}")
else:
    stat, p_value = 0.0, 1.0
    print("  Insufficient data for Mann-Whitney test.")

# ---------------------------------------------------------------------------
# Step 6: Find representative attack window for heatmap
# ---------------------------------------------------------------------------
print("\n=== Step 6: Attack window TE heatmap ===")
attack_indices = np.where(window_is_attack)[0]

if len(attack_indices) > 0:
    # Use window with highest total TE among attack windows
    attack_total_tes = window_total_te[attack_indices]
    best_attack_idx = attack_indices[np.argmax(attack_total_tes)]
    te_attack = te_matrices_all[best_attack_idx]
    print(f"  Representative attack window index: {best_attack_idx}")
    print(f"  Attack TE matrix:\n{te_attack.round(4)}")
else:
    # Fall back to window with max total TE overall
    best_attack_idx = int(np.argmax(window_total_te))
    te_attack = te_matrices_all[best_attack_idx]
    print(f"  No attack windows found. Using max-TE window: {best_attack_idx}")

fig, ax = plt.subplots(figsize=(8, 7))
# Use common vmax for visual comparison
vmax = max(te_normal.values.max(), te_attack.values.max(), 0.1)
sns.heatmap(
    te_attack,
    annot=True, fmt='.3f', cmap='YlOrRd',
    ax=ax, vmin=0, vmax=vmax,
    linewidths=0.5,
    cbar_kws={'label': 'Transfer Entropy (bits)'},
)
label = 'Attack' if len(attack_indices) > 0 else 'Max-TE'
ax.set_title(f'V9: TE Matrix — Representative {label} Window\n'
             f'(window {best_attack_idx}, '
             f't={window_times[best_attack_idx].strftime("%H:%M")})')
ax.set_xlabel('Source channel')
ax.set_ylabel('Target channel')
plt.tight_layout()
fig.savefig(OUT_DIR / 'te_matrix_attack.png', dpi=150)
plt.close(fig)
print("Saved: te_matrix_attack.png")

# ---------------------------------------------------------------------------
# Step 7: Timeline plot of total TE with attack shading
# ---------------------------------------------------------------------------
print("\n=== Step 7: Timeline plot ===")

# Find TE pairs that change most between normal and attack
channels_labeled = ts_labeled.columns.tolist()
n_ch = len(channels_labeled)
pair_te_normal = np.zeros((n_ch, n_ch))
pair_te_attack = np.zeros((n_ch, n_ch))
pair_count_n = 0
pair_count_a = 0

for idx, is_atk in enumerate(window_is_attack):
    mat = te_matrices_all[idx].values
    if is_atk:
        pair_te_attack += mat
        pair_count_a += 1
    else:
        pair_te_normal += mat
        pair_count_n += 1

if pair_count_n > 0:
    pair_te_normal /= pair_count_n
if pair_count_a > 0:
    pair_te_attack /= pair_count_a

# Relative change for each pair
with np.errstate(divide='ignore', invalid='ignore'):
    rel_change = np.abs(pair_te_attack - pair_te_normal) / (pair_te_normal + 1e-10)

# Top 3 pairs by relative change (off-diagonal only)
diag_mask = np.eye(n_ch, dtype=bool)
rel_change[diag_mask] = 0.0
top_pairs_flat = np.argsort(rel_change.ravel())[::-1][:3]
top_pairs = [(idx // n_ch, idx % n_ch) for idx in top_pairs_flat if idx // n_ch != idx % n_ch]

# Per-pair TE timelines for top pairs
pair_timelines = {}
for (i, j) in top_pairs:
    src = channels_labeled[j]
    tgt = channels_labeled[i]
    key = f'TE({src}→{tgt})'
    pair_timelines[key] = [te_matrices_all[w].values[i, j] for w in range(len(window_times))]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

# Top subplot: total TE
ax1.plot(window_times, window_total_te, color='steelblue', lw=1.5, label='Total TE')
ax1.axhline(normal_te_vals.mean() if len(normal_te_vals) > 0 else 0,
            color='green', ls='--', lw=1, label='Normal mean')
if len(attack_te_vals) > 0:
    ax1.axhline(attack_te_vals.mean(), color='red', ls='--', lw=1, label='Attack mean')

# Shade attack windows
prev_atk = False
atk_start = None
for t_idx, (t, is_atk) in enumerate(zip(window_times, window_is_attack)):
    if is_atk and not prev_atk:
        atk_start = t
    elif not is_atk and prev_atk and atk_start is not None:
        ax1.axvspan(atk_start, t, alpha=0.15, color='red')
        ax1.axvspan(atk_start, t, alpha=0.15, color='red')
    prev_atk = is_atk
if prev_atk and atk_start is not None:
    ax1.axvspan(atk_start, window_times[-1], alpha=0.15, color='red')

atk_patch = mpatches.Patch(color='red', alpha=0.3, label='Attack period')
ax1.legend(handles=ax1.get_legend_handles_labels()[0] + [atk_patch], fontsize=8)
ax1.set_ylabel('Total TE (bits)')
attack_mean_str = f'{attack_te_vals.mean():.3f}' if len(attack_te_vals) > 0 else '0.000'
ax1.set_title(f'V9: Transfer Entropy Timeline\n'
              f'Mann-Whitney p={p_value:.4f} | '
              f'Normal mean={normal_te_vals.mean():.3f} | '
              f'Attack mean={attack_mean_str}')
ax1.grid(True, alpha=0.3)

# Bottom subplot: top individual TE pairs
colors = ['darkorange', 'purple', 'teal']
for (key, vals), color in zip(pair_timelines.items(), colors):
    ax2.plot(window_times, vals, color=color, lw=1.2, label=key, alpha=0.85)

# Shade attack windows again
prev_atk = False
atk_start = None
for t_idx, (t, is_atk) in enumerate(zip(window_times, window_is_attack)):
    if is_atk and not prev_atk:
        atk_start = t
    elif not is_atk and prev_atk and atk_start is not None:
        ax2.axvspan(atk_start, t, alpha=0.15, color='red')
    prev_atk = is_atk
if prev_atk and atk_start is not None:
    ax2.axvspan(atk_start, window_times[-1], alpha=0.15, color='red')

ax2.set_ylabel('TE (bits)')
ax2.set_xlabel('Time')
ax2.set_title('Top TE Pairs (highest relative change: normal vs attack)')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

fig.autofmt_xdate()
plt.tight_layout()
fig.savefig(OUT_DIR / 'te_change_timeline.png', dpi=150)
plt.close(fig)
print("Saved: te_change_timeline.png")

# ---------------------------------------------------------------------------
# Step 8: Compute relative change for best pair
# ---------------------------------------------------------------------------
best_pair_rel_change = 0.0
best_pair_info = {}
if pair_count_n > 0 and pair_count_a > 0:
    off_diag = ~np.eye(n_ch, dtype=bool)
    rel_vals = rel_change[off_diag]
    if len(rel_vals) > 0:
        max_rc_idx = np.argmax(rel_vals)
        # Map back to (i, j)
        flat_indices = np.argwhere(off_diag).tolist()
        i_best, j_best = flat_indices[max_rc_idx]
        best_pair_rel_change = float(rel_change[i_best, j_best])
        best_pair_info = {
            'source': channels_labeled[j_best],
            'target': channels_labeled[i_best],
            'normal_mean_te': float(pair_te_normal[i_best, j_best]),
            'attack_mean_te': float(pair_te_attack[i_best, j_best]),
            'relative_change': best_pair_rel_change,
        }
        print(f"\n  Best TE pair: {best_pair_info['source']} -> {best_pair_info['target']}")
        print(f"    Normal mean TE: {best_pair_info['normal_mean_te']:.4f}")
        print(f"    Attack mean TE: {best_pair_info['attack_mean_te']:.4f}")
        print(f"    Relative change: {best_pair_rel_change:.2%}")

# ---------------------------------------------------------------------------
# Step 9: Verdict
# ---------------------------------------------------------------------------
print("\n=== Step 9: Verdict ===")

te_nontrivial = pairs_above_01 >= 2  # from normal_only matrix
te_significant = p_value < 0.05
pair_change_significant = best_pair_rel_change > 0.50

print(f"  Pairs with TE > 0.1 bits (normal): {pairs_above_01} (need >= 2): {'PASS' if te_nontrivial else 'FAIL'}")
print(f"  Mann-Whitney p={p_value:.4f} (need < 0.05): {'PASS' if te_significant else 'FAIL'}")
print(f"  Best pair relative change={best_pair_rel_change:.2%} (need > 50%): {'PASS' if pair_change_significant else 'FAIL'}")

if te_nontrivial and te_significant:
    verdict = 'PASS'
elif te_nontrivial or total_te_normal > 0.05:
    verdict = 'PARTIAL_PASS'
else:
    verdict = 'FAIL'

print(f"\n  VERDICT: {verdict}")

# ---------------------------------------------------------------------------
# Step 10: Save JSON report
# ---------------------------------------------------------------------------
report = {
    'experiment': 'V9_transfer_entropy',
    'parameters': {
        'normal_bins': int(len(ts_normal)),
        'normal_channels': valid_cols,
        'normal_n_bins': 8,
        'labeled_channels': existing_labeled,
        'labeled_bins_total': int(len(ts_labeled)),
        'rolling_window': WINDOW,
        'rolling_step': STEP,
        'rolling_n_bins': N_BINS_ROLLING,
    },
    'normal_te_matrix': {
        'channels': valid_cols,
        'values': te_normal.values.tolist(),
        'total_te': total_te_normal,
        'pairs_above_01': pairs_above_01,
    },
    'attack_te_matrix': {
        'channels': existing_labeled,
        'values': te_attack.values.tolist(),
        'window_index': int(best_attack_idx),
    },
    'rolling_analysis': {
        'n_windows': len(window_times),
        'n_normal_windows': int(n_normal_windows),
        'n_attack_windows': int(n_attack_windows),
        'normal_total_te_mean': float(normal_te_vals.mean()) if len(normal_te_vals) > 0 else 0.0,
        'normal_total_te_std': float(normal_te_vals.std()) if len(normal_te_vals) > 0 else 0.0,
        'attack_total_te_mean': float(attack_te_vals.mean()) if len(attack_te_vals) > 0 else 0.0,
        'attack_total_te_std': float(attack_te_vals.std()) if len(attack_te_vals) > 0 else 0.0,
        'mannwhitney_stat': float(stat),
        'mannwhitney_p': float(p_value),
    },
    'best_changing_pair': best_pair_info,
    'criteria': {
        'te_nontrivial': te_nontrivial,
        'te_significant_change': te_significant,
        'pair_change_gt_50pct': pair_change_significant,
    },
    'verdict': verdict,
}

common.save_report(report, OUT_DIR / 'v9_report.json')
print("\n=== V9 Complete ===")
print(f"Verdict: {verdict}")
print(f"Outputs in: {OUT_DIR}")
