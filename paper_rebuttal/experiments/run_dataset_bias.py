"""Dataset Bias Experiment — RAID 2026 rebuttal.

Tests that T1110 dominance (87.2% of attacks) does not skew PCA+SPE AUC results.
Three settings: Balanced (1A), No-T1110 (1B), Non-Dominant T1110=20% (1C).
All settings use the same PCA model trained once on normal training data.
"""
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path('/workspace/dbsignal/data/features_v3')
OUT = Path('/workspace/dbsignal/paper_rebuttal/results/dataset_bias')
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Label mapping
# 0=Normal,1=T1190,2=T1110,3=T1078,4=T1059.004,5=T1136,
# 6=T1098,7=T1546,8=T1213,9=T1005,10=T1029,11=T1041,12=T1486,13=T1485,14=T1070
# ---------------------------------------------------------------------------
LABEL_NAMES = {
    0: 'Normal', 1: 'T1190', 2: 'T1110', 3: 'T1078', 4: 'T1059.004',
    5: 'T1136', 6: 'T1098', 7: 'T1546', 8: 'T1213', 9: 'T1005',
    10: 'T1029', 11: 'T1041', 12: 'T1486', 13: 'T1485', 14: 'T1070',
}
T1110_LABEL = 2
NORMAL_LABEL = 0

start_ts = time.time()
print(f"[{time.strftime('%H:%M:%S')}] Loading data …")

# ---------------------------------------------------------------------------
# Load data (mmap to keep memory low)
# ---------------------------------------------------------------------------
train_feats = np.load(BASE / 'train_features.npy', mmap_mode='r')
train_anom  = np.load(BASE / 'train_anomaly_labels.npy')
test_feats  = np.load(BASE / 'test_features.npy', mmap_mode='r')
test_anom   = np.load(BASE / 'test_anomaly_labels.npy')
test_labels = np.load(BASE / 'test_labels.npy')

print(f"  train shape: {train_feats.shape}, test shape: {test_feats.shape}")
print(f"  test label counts: { {LABEL_NAMES[k]: int(v) for k,v in zip(*np.unique(test_labels, return_counts=True))} }")

# ---------------------------------------------------------------------------
# Train PCA+SPE model (once, on normal training data)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Training PCA+SPE model …")
rng = np.random.RandomState(42)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, min(100_000, len(normal_idx)), replace=False)
X_fit = np.array(train_feats[fit_idx])

scaler = StandardScaler()
scaler.fit(X_fit)

pca = PCA(n_components=30, random_state=42)
pca.fit(scaler.transform(X_fit))
print(f"  explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")

# ---------------------------------------------------------------------------
# SPE scoring helper (batched)
# ---------------------------------------------------------------------------
BATCH = 500_000

def score_spe(feats_mmap: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute SPE (Squared Prediction Error) for given row indices."""
    scores = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), BATCH):
        batch_idx = indices[start:start + BATCH]
        X_b = np.array(feats_mmap[batch_idx])
        X_s = scaler.transform(X_b)
        X_r = pca.inverse_transform(pca.transform(X_s))
        spe = np.sum((X_s - X_r) ** 2, axis=1)
        scores[start:start + len(batch_idx)] = spe.astype(np.float32)
    return scores

# ---------------------------------------------------------------------------
# Bootstrap CI helper
# ---------------------------------------------------------------------------
def bootstrap_auc_ci(y_true, scores, n_iter=1000, subsample=50_000, seed=0):
    """Stratified bootstrap 95% CI for AUC-ROC."""
    rng_b = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = min(len(pos_idx), subsample // 2)
    n_neg = min(len(neg_idx), subsample - n_pos)
    aucs = []
    for _ in range(n_iter):
        p = rng_b.choice(pos_idx, n_pos, replace=True)
        n = rng_b.choice(neg_idx, n_neg, replace=True)
        idx = np.concatenate([p, n])
        aucs.append(roc_auc_score(y_true[idx], scores[idx]))
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))

# ---------------------------------------------------------------------------
# Overlap coefficient helper
# ---------------------------------------------------------------------------
def overlap_coefficient(a: np.ndarray, b: np.ndarray, n_bins=200) -> float:
    """Compute overlap coefficient between two score distributions."""
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    bins = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(a, bins=bins, density=True)
    hb, _ = np.histogram(b, bins=bins, density=True)
    bin_w = bins[1] - bins[0]
    return float(np.sum(np.minimum(ha, hb)) * bin_w)

# ---------------------------------------------------------------------------
# Per-attack TPR helper
# ---------------------------------------------------------------------------
def per_attack_tpr(spe_scores, full_labels, full_spe, threshold):
    """TPR for each attack class at a given threshold."""
    result = {}
    for lbl, name in LABEL_NAMES.items():
        if lbl == NORMAL_LABEL:
            continue
        mask = (full_labels == lbl)
        if mask.sum() == 0:
            result[name] = None
        else:
            result[name] = float((spe_scores[mask] >= threshold).mean())
    return result

def find_threshold_at_fpr(y_true, scores, target_fpr=0.01):
    """Binary search for threshold giving FPR <= target_fpr."""
    neg_scores = scores[y_true == 0]
    return float(np.percentile(neg_scores, (1 - target_fpr) * 100))

def find_max_f1_threshold(y_true, scores):
    """Find threshold maximising F1 via quantile sweep."""
    thresholds = np.percentile(scores, np.linspace(50, 99.9, 200))
    best_f1, best_thr = -1.0, thresholds[0]
    for thr in thresholds:
        pred = (scores >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr), float(best_f1)

# ---------------------------------------------------------------------------
# Score FULL test set first (needed for threshold tuning)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Scoring full test set …")
all_idx = np.arange(len(test_labels))
full_spe = score_spe(test_feats, all_idx)

full_auc = roc_auc_score(test_anom, full_spe)
full_prauc = average_precision_score(test_anom, full_spe)
print(f"  Full test AUC={full_auc:.4f}  PR-AUC={full_prauc:.4f}")

# Tune thresholds on full test set
thr_fpr1 = find_threshold_at_fpr(test_anom, full_spe, target_fpr=0.01)
thr_maxf1, full_maxf1 = find_max_f1_threshold(test_anom, full_spe)
print(f"  Threshold@FPR1%={thr_fpr1:.4f}  Max-F1 threshold={thr_maxf1:.4f} (F1={full_maxf1:.4f})")

# Full bootstrap CI
print(f"  Computing bootstrap CI …")
ci_lo, ci_hi = bootstrap_auc_ci(test_anom, full_spe)
print(f"  AUC 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")

# Full overlap coefficient
norm_spe_full = full_spe[test_anom == 0]
attack_spe_full = full_spe[test_anom == 1]
overlap_full = overlap_coefficient(norm_spe_full, attack_spe_full)
print(f"  SPE distribution overlap: {overlap_full:.4f}")

# Full per-attack TPR
tpr_fpr1_full = per_attack_tpr(full_spe, test_labels, full_spe, thr_fpr1)
tpr_f1_full   = per_attack_tpr(full_spe, test_labels, full_spe, thr_maxf1)

full_result = {
    'setting': 'Original (full test set)',
    'n_normal': int((test_anom == 0).sum()),
    'n_attack': int((test_anom == 1).sum()),
    'n_t1110': int((test_labels == T1110_LABEL).sum()),
    'auc': float(full_auc),
    'prauc': float(full_prauc),
    'auc_ci_95': [ci_lo, ci_hi],
    'overlap_coeff': float(overlap_full),
    'tpr_at_fpr1pct': tpr_fpr1_full,
    'tpr_at_maxf1': tpr_f1_full,
    'max_f1': float(full_maxf1),
    'threshold_fpr1': float(thr_fpr1),
    'threshold_maxf1': float(thr_maxf1),
}

# ---------------------------------------------------------------------------
# Helper: run one setting given an index mask into test set
# ---------------------------------------------------------------------------
def run_setting(name: str, mask: np.ndarray) -> dict:
    """Evaluate PCA+SPE on a subset defined by boolean mask."""
    print(f"\n[{time.strftime('%H:%M:%S')}] Setting: {name}")
    idx = np.where(mask)[0]
    y_true = test_anom[idx]
    y_lbl  = test_labels[idx]
    spe    = score_spe(test_feats, idx)

    n_normal = int((y_true == 0).sum())
    n_attack = int((y_true == 1).sum())
    n_t1110  = int((y_lbl == T1110_LABEL).sum())
    print(f"  n_normal={n_normal:,}  n_attack={n_attack:,}  n_t1110={n_t1110:,}")

    if n_attack == 0 or n_normal == 0:
        print("  SKIP: no positive or negative samples")
        return {'setting': name, 'error': 'insufficient samples'}

    auc   = roc_auc_score(y_true, spe)
    prauc = average_precision_score(y_true, spe)
    print(f"  AUC={auc:.4f}  PR-AUC={prauc:.4f}")

    ci_lo, ci_hi = bootstrap_auc_ci(y_true, spe)
    print(f"  AUC 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")

    norm_spe   = spe[y_true == 0]
    attack_spe = spe[y_true == 1]
    overlap    = overlap_coefficient(norm_spe, attack_spe)
    print(f"  SPE overlap coeff: {overlap:.4f}")

    _, maxf1 = find_max_f1_threshold(y_true, spe)
    tpr_fpr1 = per_attack_tpr(spe, y_lbl, spe, thr_fpr1)
    tpr_f1   = per_attack_tpr(spe, y_lbl, spe, thr_maxf1)

    return {
        'setting': name,
        'n_normal': n_normal,
        'n_attack': n_attack,
        'n_t1110': n_t1110,
        'auc': float(auc),
        'prauc': float(prauc),
        'auc_ci_95': [float(ci_lo), float(ci_hi)],
        'overlap_coeff': float(overlap),
        'tpr_at_fpr1pct': tpr_fpr1,
        'tpr_at_maxf1': tpr_f1,
        'max_f1': float(maxf1),
        'spe_scores_ref': spe,        # kept in-memory for plots, not serialised
        'y_true_ref': y_true,
    }

# ---------------------------------------------------------------------------
# 1A: Balanced Attack Ratio
# T1110 subsampled to match the second-largest attack class
# ---------------------------------------------------------------------------
t1110_idx = np.where(test_labels == T1110_LABEL)[0]
# Largest non-T1110 attack counts
other_attack_counts = {k: int((test_labels == k).sum()) for k in LABEL_NAMES if k not in (NORMAL_LABEL, T1110_LABEL)}
target_t1110 = max(other_attack_counts.values())  # match the biggest minority
print(f"\n[INFO] 1A target T1110 count = {target_t1110:,}  (largest minority class)")

rng_sub = np.random.RandomState(42)
keep_t1110 = rng_sub.choice(t1110_idx, min(target_t1110, len(t1110_idx)), replace=False)
mask_1a = (test_labels != T1110_LABEL)  # all non-T1110
# Add back subsampled T1110
mask_1a_arr = mask_1a.copy()
mask_1a_arr[keep_t1110] = True
result_1a = run_setting('1A_balanced', mask_1a_arr)

# ---------------------------------------------------------------------------
# 1B: No T1110
# ---------------------------------------------------------------------------
mask_1b = (test_labels != T1110_LABEL)
result_1b = run_setting('1B_no_t1110', mask_1b)

# ---------------------------------------------------------------------------
# 1C: T1110 = 20% of total attacks
# ---------------------------------------------------------------------------
n_other_attacks = int(((test_anom == 1) & (test_labels != T1110_LABEL)).sum())
# If T1110 = 20% of total, total = n_other_attacks / 0.80  => n_t1110 = total * 0.20
n_t1110_20pct = max(1, int(n_other_attacks * 0.20 / 0.80))
keep_t1110_1c = rng_sub.choice(t1110_idx, min(n_t1110_20pct, len(t1110_idx)), replace=False)
mask_1c = (test_labels != T1110_LABEL)
mask_1c_arr = mask_1c.copy()
mask_1c_arr[keep_t1110_1c] = True
result_1c = run_setting('1C_t1110_20pct', mask_1c_arr)

# ---------------------------------------------------------------------------
# Build serialisable report (drop numpy arrays)
# ---------------------------------------------------------------------------
def clean_result(r: dict) -> dict:
    return {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}

elapsed = time.time() - start_ts
report = {
    'experiment': 'Dataset Bias Analysis',
    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    'elapsed_sec': round(elapsed, 1),
    'model': {'pca_components': 30, 'fit_samples': 100_000, 'seed': 42},
    'label_mapping': LABEL_NAMES,
    'thresholds': {
        'fpr1pct': float(thr_fpr1),
        'maxf1': float(thr_maxf1),
    },
    'results': {
        'original':    clean_result(full_result),
        'balanced_1a': clean_result(result_1a),
        'no_t1110_1b': clean_result(result_1b),
        't1110_20pct_1c': clean_result(result_1c),
    },
}

report_path = OUT / 'dataset_bias_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[{time.strftime('%H:%M:%S')}] Report saved → {report_path}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
SETTINGS = ['original', 'balanced_1a', 'no_t1110_1b', 't1110_20pct_1c']
SETTING_LABELS = ['Original', '1A Balanced', '1B No-T1110', '1C T1110=20%']
COLOR = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

results_list = [
    full_result,
    result_1a,
    result_1b,
    result_1c,
]

# -- Plot 1: AUC-ROC comparison with CI bars --
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
aucs  = [r['auc'] for r in results_list]
ci_lo_list = [r['auc_ci_95'][0] for r in results_list]
ci_hi_list = [r['auc_ci_95'][1] for r in results_list]
yerr_lo = [a - lo for a, lo in zip(aucs, ci_lo_list)]
yerr_hi = [hi - a  for a, hi in zip(aucs, ci_hi_list)]
bars = ax.bar(SETTING_LABELS, aucs, color=COLOR, alpha=0.85, width=0.55)
ax.errorbar(range(len(SETTING_LABELS)), aucs,
            yerr=[yerr_lo, yerr_hi], fmt='none', color='black', capsize=5, linewidth=1.5)
for bar, auc in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{auc:.4f}', ha='center', va='bottom', fontsize=9)
ax.set_ylim(0.85, 1.01)
ax.set_ylabel('AUC-ROC')
ax.set_title('AUC-ROC Across Dataset Bias Settings\n(95% Bootstrap CI)')
ax.axhline(0.90, color='red', linestyle='--', linewidth=1, label='0.90 baseline')
ax.legend(fontsize=8)
ax.tick_params(axis='x', rotation=15)

ax2 = axes[1]
praucs = [r['prauc'] for r in results_list]
bars2 = ax2.bar(SETTING_LABELS, praucs, color=COLOR, alpha=0.85, width=0.55)
for bar, p in zip(bars2, praucs):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f'{p:.4f}', ha='center', va='bottom', fontsize=9)
ax2.set_ylim(0, 1.05)
ax2.set_ylabel('PR-AUC')
ax2.set_title('PR-AUC Across Dataset Bias Settings')
ax2.tick_params(axis='x', rotation=15)

plt.tight_layout()
fig.savefig(OUT / 'auc_comparison.png', dpi=150)
plt.close(fig)
print(f"  Saved auc_comparison.png")

# -- Plot 2: Per-attack TPR heatmap (at FPR<=1%) --
attack_names = [n for k, n in LABEL_NAMES.items() if k != NORMAL_LABEL]
tpr_matrix = []
for r in results_list:
    row = [r.get('tpr_at_fpr1pct', {}).get(n) for n in attack_names]
    tpr_matrix.append(row)

tpr_arr = np.array([[v if v is not None else np.nan for v in row] for row in tpr_matrix])

fig, ax = plt.subplots(figsize=(14, 4))
mask_nan = np.isnan(tpr_arr)
im = ax.imshow(tpr_arr, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
ax.set_xticks(range(len(attack_names)))
ax.set_xticklabels(attack_names, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(len(SETTING_LABELS)))
ax.set_yticklabels(SETTING_LABELS)
ax.set_title('Per-Attack TPR at FPR≤1% Across Dataset Bias Settings')
plt.colorbar(im, ax=ax, label='TPR')
for i in range(len(SETTING_LABELS)):
    for j in range(len(attack_names)):
        val = tpr_arr[i, j]
        txt = f'{val:.2f}' if not np.isnan(val) else 'N/A'
        ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                color='black' if 0.3 < val < 0.7 else 'white' if val <= 0.3 else 'black')
plt.tight_layout()
fig.savefig(OUT / 'per_attack_tpr_heatmap.png', dpi=150)
plt.close(fig)
print(f"  Saved per_attack_tpr_heatmap.png")

# -- Plot 3: SPE distribution overlap bar chart --
overlaps = [r['overlap_coeff'] for r in results_list]
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(SETTING_LABELS, overlaps, color=COLOR, alpha=0.85, width=0.55)
for bar, o in zip(bars, overlaps):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{o:.3f}', ha='center', va='bottom', fontsize=10)
ax.axhline(0.667, color='red', linestyle='--', linewidth=1.5, label='0.667 reference')
ax.set_ylim(0, 1.0)
ax.set_ylabel('Overlap Coefficient')
ax.set_title('Normal vs Attack SPE Distribution Overlap\n(lower = better separation)')
ax.legend()
ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
fig.savefig(OUT / 'spe_overlap.png', dpi=150)
plt.close(fig)
print(f"  Saved spe_overlap.png")

# -- Plot 4: SPE score distributions (violin) for all settings --
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
settings_data = [
    ('Original', test_anom, full_spe),
    ('1A Balanced', test_anom[np.where(mask_1a_arr)[0]], result_1a.get('spe_scores_ref')),
    ('1B No-T1110', test_anom[np.where(mask_1b)[0]], result_1b.get('spe_scores_ref')),
    ('1C T1110=20%', test_anom[np.where(mask_1c_arr)[0]], result_1c.get('spe_scores_ref')),
]
for ax, (title, y_true_sub, spe_sub) in zip(axes.flat, settings_data):
    if spe_sub is None:
        ax.set_title(f'{title} — no data')
        continue
    norm_s   = np.log1p(spe_sub[y_true_sub == 0])
    attack_s = np.log1p(spe_sub[y_true_sub == 1])
    # Subsample for speed
    max_pts = 20_000
    rng_p = np.random.RandomState(0)
    if len(norm_s) > max_pts:
        norm_s = norm_s[rng_p.choice(len(norm_s), max_pts, replace=False)]
    if len(attack_s) > max_pts:
        attack_s = attack_s[rng_p.choice(len(attack_s), max_pts, replace=False)]
    ax.hist(norm_s,   bins=80, density=True, alpha=0.5, color='blue',   label='Normal')
    ax.hist(attack_s, bins=80, density=True, alpha=0.5, color='red',    label='Attack')
    ax.set_title(f'{title}')
    ax.set_xlabel('log(1+SPE)')
    ax.set_ylabel('Density')
    ax.legend(fontsize=8)

fig.suptitle('SPE Score Distributions: Normal vs Attack', fontsize=12, y=1.01)
plt.tight_layout()
fig.savefig(OUT / 'spe_distributions.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved spe_distributions.png")

# ---------------------------------------------------------------------------
# Summary print
# ---------------------------------------------------------------------------
print("\n" + "="*70)
print("DATASET BIAS EXPERIMENT SUMMARY")
print("="*70)
for setting, r in zip(SETTING_LABELS, results_list):
    ci = r.get('auc_ci_95', [None, None])
    print(f"{setting:20s}  AUC={r['auc']:.4f} [{ci[0]:.4f},{ci[1]:.4f}]"
          f"  PR-AUC={r['prauc']:.4f}  overlap={r['overlap_coeff']:.3f}"
          f"  n_T1110={r.get('n_t1110',0):>8,}")

elapsed_total = time.time() - start_ts
print(f"\nTotal elapsed: {elapsed_total/60:.1f} min")
print(f"Output dir: {OUT}")
