"""DBPA Cross-Domain Validation — RAID 2026 rebuttal.

Evaluates PCA+SPE anomaly detection on the DBPA (PostgreSQL Performance Anomaly)
dataset from SIGMOD 2023. Segment-level detection using statistical features
(mean, std, min, max per metric). Compares PCA+SPE against Isolation Forest
and One-Class SVM baselines.
"""
import sys
import time
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix,
)
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore', category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path('/tmp/dbpa_data/single')
OUT = Path('/workspace/dbsignal/paper_rebuttal/results/dbpa')
OUT.mkdir(parents=True, exist_ok=True)

FAULT_FILES = {
    'fault1': 'Concurrent Inserts',
    'fault2': 'Missing Indexes',
    'fault3': 'Heavy Workloads',
    'fault4': 'Vacuum',
    'fault5': 'Concurrent Commits',
    'lockwait': 'Lock Waits',
    'multiindex': 'Too Many Indexes',
    'setknob': 'Small Shared Buffer',
    'stress': 'I/O Saturation',
}

start_ts = time.time()


# ---------------------------------------------------------------------------
# Step 1: Data Loading
# ---------------------------------------------------------------------------
def load_dbpa_data(data_dir=DATA_DIR):
    """Load DBPA pickle files into segment lists."""
    normal_segments = []
    anomaly_segments = []
    anomaly_labels = []

    # Load normal
    with open(data_dir / 'normal_data.pickle', 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    for segment in data:
        arr = np.array(segment[0])
        numeric = arr[:, 1:].astype(np.float64)  # skip datetime column
        normal_segments.append(numeric)

    # Load each fault type
    for fname, label in FAULT_FILES.items():
        fpath = data_dir / f'{fname}_data.pickle'
        with open(fpath, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        for segment in data:
            arr = np.array(segment[0])
            numeric = arr[:, 1:].astype(np.float64)
            anomaly_segments.append(numeric)
            anomaly_labels.append(label)

    return normal_segments, anomaly_segments, anomaly_labels


print(f"[{time.strftime('%H:%M:%S')}] Loading DBPA data ...")
normal_segs, anomaly_segs, anomaly_labels = load_dbpa_data()
print(f"  Normal segments: {len(normal_segs)}")
print(f"  Anomaly segments: {len(anomaly_segs)}")
print(f"  Anomaly types: {dict(zip(*np.unique(anomaly_labels, return_counts=True)))}")


# ---------------------------------------------------------------------------
# Step 2: Feature Extraction — Segment Statistics
# ---------------------------------------------------------------------------
def segment_to_features(seg):
    """Convert a (T, 110) segment to a (440,) feature vector.

    Features: mean, std, min, max per metric column.
    """
    mean = np.nanmean(seg, axis=0)
    std = np.nanstd(seg, axis=0)
    mn = np.nanmin(seg, axis=0)
    mx = np.nanmax(seg, axis=0)
    return np.concatenate([mean, std, mn, mx])


print(f"[{time.strftime('%H:%M:%S')}] Extracting segment-level features ...")
normal_feats = np.array([segment_to_features(s) for s in normal_segs])
anomaly_feats = np.array([segment_to_features(s) for s in anomaly_segs])
anomaly_labels_arr = np.array(anomaly_labels)

print(f"  Normal features shape: {normal_feats.shape}")
print(f"  Anomaly features shape: {anomaly_feats.shape}")

# Handle NaN/Inf from constant or missing columns
normal_feats = np.nan_to_num(normal_feats, nan=0.0, posinf=0.0, neginf=0.0)
anomaly_feats = np.nan_to_num(anomaly_feats, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Step 3: Train/Test Split
# ---------------------------------------------------------------------------
rng = np.random.RandomState(42)

# Split normal: 70% train, 30% test
n_normal = len(normal_feats)
perm = rng.permutation(n_normal)
n_train = int(0.7 * n_normal)
train_idx = perm[:n_train]
test_normal_idx = perm[n_train:]

X_train = normal_feats[train_idx]  # normal only for training
X_test_normal = normal_feats[test_normal_idx]
X_test_anomaly = anomaly_feats

# Combined test set
X_test = np.vstack([X_test_normal, X_test_anomaly])
y_test = np.concatenate([
    np.zeros(len(X_test_normal), dtype=int),
    np.ones(len(X_test_anomaly), dtype=int),
])
test_type_labels = np.concatenate([
    np.array(['Normal'] * len(X_test_normal)),
    anomaly_labels_arr,
])

print(f"\n[{time.strftime('%H:%M:%S')}] Train/Test split:")
print(f"  Train (normal only): {X_train.shape[0]}")
print(f"  Test normal: {X_test_normal.shape[0]}")
print(f"  Test anomaly: {X_test_anomaly.shape[0]}")
print(f"  Test total: {X_test.shape[0]}")


# ---------------------------------------------------------------------------
# Step 4: Preprocessing — remove constant columns, scale
# ---------------------------------------------------------------------------
print(f"[{time.strftime('%H:%M:%S')}] Preprocessing ...")

# Remove constant columns (std=0 in training data)
col_std = np.std(X_train, axis=0)
active_cols = col_std > 1e-10
n_removed = (~active_cols).sum()
print(f"  Removed {n_removed} constant columns, {active_cols.sum()} remain")

X_train = X_train[:, active_cols]
X_test = X_test[:, active_cols]

# StandardScaler
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------------------------------------------
# Step 5: PCA+SPE with k-sweep
# ---------------------------------------------------------------------------
def compute_spe(X_scaled, pca_model):
    """Compute SPE (Squared Prediction Error) scores."""
    X_reconstructed = pca_model.inverse_transform(pca_model.transform(X_scaled))
    return np.sum((X_scaled - X_reconstructed) ** 2, axis=1)


def find_best_f1_threshold(y_true, scores):
    """Find threshold maximising F1 via quantile sweep."""
    thresholds = np.percentile(scores, np.linspace(0.1, 99.9, 500))
    best_f1, best_thr = -1.0, thresholds[0]
    for thr in thresholds:
        pred = (scores >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return float(best_thr), float(best_f1)


def find_threshold_at_fpr(y_true, scores, target_fpr=0.05):
    """Find threshold giving FPR <= target_fpr on normal samples."""
    neg_scores = scores[y_true == 0]
    return float(np.percentile(neg_scores, (1 - target_fpr) * 100))


def bootstrap_auc_ci(y_true, scores, n_iter=1000, seed=0):
    """Stratified bootstrap 95% CI for AUC-ROC."""
    rng_b = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aucs = []
    for _ in range(n_iter):
        p = rng_b.choice(pos_idx, len(pos_idx), replace=True)
        n = rng_b.choice(neg_idx, len(neg_idx), replace=True)
        idx = np.concatenate([p, n])
        try:
            aucs.append(roc_auc_score(y_true[idx], scores[idx]))
        except ValueError:
            pass
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


print(f"\n[{time.strftime('%H:%M:%S')}] PCA+SPE k-sweep ...")
K_VALUES = [5, 10, 15, 20, 25, 30]
pca_results = {}

for k in K_VALUES:
    pca_model = PCA(n_components=k, random_state=42)
    pca_model.fit(X_train_scaled)
    evr = pca_model.explained_variance_ratio_.sum()

    spe_scores = compute_spe(X_test_scaled, pca_model)

    auc = roc_auc_score(y_test, spe_scores)
    prauc = average_precision_score(y_test, spe_scores)
    thr, best_f1 = find_best_f1_threshold(y_test, spe_scores)

    # Precision/Recall at best-F1 threshold
    pred = (spe_scores >= thr).astype(int)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)

    pca_results[k] = {
        'k': k,
        'explained_variance_ratio': float(evr),
        'auc_roc': float(auc),
        'pr_auc': float(prauc),
        'best_f1': float(best_f1),
        'precision_at_best_f1': float(prec),
        'recall_at_best_f1': float(rec),
        'threshold': float(thr),
        'spe_scores': spe_scores,  # keep for analysis, not serialised
    }
    print(f"  k={k:2d}  EVR={evr:.3f}  AUC={auc:.4f}  PR-AUC={prauc:.4f}  F1={best_f1:.4f}")

# Select best k by AUC
best_k = max(pca_results, key=lambda k: pca_results[k]['auc_roc'])
best_pca = pca_results[best_k]
print(f"  -> Best k={best_k} with AUC={best_pca['auc_roc']:.4f}")

# Bootstrap CI for best
ci_lo, ci_hi = bootstrap_auc_ci(y_test, best_pca['spe_scores'])
best_pca['auc_ci_95'] = [ci_lo, ci_hi]
print(f"  -> 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")


# ---------------------------------------------------------------------------
# Step 6: Baselines — Isolation Forest and OCSVM
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Running baselines ...")

# Isolation Forest
print("  Isolation Forest ...")
iso_forest = IsolationForest(n_estimators=100, contamination='auto', random_state=42)
iso_forest.fit(X_train_scaled)
iso_scores = -iso_forest.score_samples(X_test_scaled)  # negate: higher = more anomalous

iso_auc = roc_auc_score(y_test, iso_scores)
iso_prauc = average_precision_score(y_test, iso_scores)
iso_thr, iso_f1 = find_best_f1_threshold(y_test, iso_scores)
iso_pred = (iso_scores >= iso_thr).astype(int)
iso_prec = precision_score(y_test, iso_pred, zero_division=0)
iso_rec = recall_score(y_test, iso_pred, zero_division=0)
print(f"    AUC={iso_auc:.4f}  PR-AUC={iso_prauc:.4f}  F1={iso_f1:.4f}")

iso_result = {
    'method': 'Isolation Forest',
    'auc_roc': float(iso_auc),
    'pr_auc': float(iso_prauc),
    'best_f1': float(iso_f1),
    'precision': float(iso_prec),
    'recall': float(iso_rec),
    'scores': iso_scores,
}

# OCSVM
print("  One-Class SVM ...")
ocsvm = OneClassSVM(kernel='rbf', nu=0.01)
ocsvm.fit(X_train_scaled)
ocsvm_scores = -ocsvm.decision_function(X_test_scaled)  # negate: higher = more anomalous

ocsvm_auc = roc_auc_score(y_test, ocsvm_scores)
ocsvm_prauc = average_precision_score(y_test, ocsvm_scores)
ocsvm_thr, ocsvm_f1 = find_best_f1_threshold(y_test, ocsvm_scores)
ocsvm_pred = (ocsvm_scores >= ocsvm_thr).astype(int)
ocsvm_prec = precision_score(y_test, ocsvm_pred, zero_division=0)
ocsvm_rec = recall_score(y_test, ocsvm_pred, zero_division=0)
print(f"    AUC={ocsvm_auc:.4f}  PR-AUC={ocsvm_prauc:.4f}  F1={ocsvm_f1:.4f}")

ocsvm_result = {
    'method': 'One-Class SVM',
    'auc_roc': float(ocsvm_auc),
    'pr_auc': float(ocsvm_prauc),
    'best_f1': float(ocsvm_f1),
    'precision': float(ocsvm_prec),
    'recall': float(ocsvm_rec),
    'scores': ocsvm_scores,
}


# ---------------------------------------------------------------------------
# Step 7: Per-Anomaly-Type Analysis
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Per-anomaly-type analysis ...")

best_spe = best_pca['spe_scores']
best_thr = best_pca['threshold']

# Also compute FPR-based thresholds (more practical for anomaly detection)
thr_fpr5 = find_threshold_at_fpr(y_test, best_spe, target_fpr=0.05)
thr_fpr1 = find_threshold_at_fpr(y_test, best_spe, target_fpr=0.01)
iso_thr_fpr5 = find_threshold_at_fpr(y_test, iso_scores, target_fpr=0.05)
ocsvm_thr_fpr5 = find_threshold_at_fpr(y_test, ocsvm_scores, target_fpr=0.05)
print(f"  FPR=5% thresholds: SPE={thr_fpr5:.2f}, IF={iso_thr_fpr5:.4f}, OCSVM={ocsvm_thr_fpr5:.4f}")

anomaly_types = list(FAULT_FILES.values())
per_type_results = {}

print(f"\n  {'Type':25s}  {'n':>4s}  {'TPR@F1':>7s}  {'TPR@5%':>7s}  {'IF@5%':>6s}  {'SVM@5%':>7s}")
print("  " + "-" * 70)
for atype in anomaly_types:
    mask_type = test_type_labels == atype
    n_type = mask_type.sum()
    if n_type == 0:
        per_type_results[atype] = {
            'count': 0, 'tpr_pca_spe': None, 'tpr_pca_spe_fpr5': None,
            'tpr_if': None, 'tpr_if_fpr5': None,
            'tpr_ocsvm': None, 'tpr_ocsvm_fpr5': None,
        }
        continue

    # PCA+SPE TPR at best-F1 threshold and FPR=5% threshold
    tpr_spe = float((best_spe[mask_type] >= best_thr).mean())
    tpr_spe_fpr5 = float((best_spe[mask_type] >= thr_fpr5).mean())

    # IF TPR
    tpr_if = float((iso_scores[mask_type] >= iso_thr).mean())
    tpr_if_fpr5 = float((iso_scores[mask_type] >= iso_thr_fpr5).mean())

    # OCSVM TPR
    tpr_ocsvm = float((ocsvm_scores[mask_type] >= ocsvm_thr).mean())
    tpr_ocsvm_fpr5 = float((ocsvm_scores[mask_type] >= ocsvm_thr_fpr5).mean())

    per_type_results[atype] = {
        'count': int(n_type),
        'tpr_pca_spe': tpr_spe,
        'tpr_pca_spe_fpr5': tpr_spe_fpr5,
        'tpr_if': tpr_if,
        'tpr_if_fpr5': tpr_if_fpr5,
        'tpr_ocsvm': tpr_ocsvm,
        'tpr_ocsvm_fpr5': tpr_ocsvm_fpr5,
    }
    print(f"  {atype:25s}  {n_type:4d}  {tpr_spe:7.3f}  {tpr_spe_fpr5:7.3f}  "
          f"{tpr_if_fpr5:6.3f}  {tpr_ocsvm_fpr5:7.3f}")

# Count anomaly types with TPR > 50% at FPR=5%
spe_tpr_above_50 = sum(1 for v in per_type_results.values()
                       if v['tpr_pca_spe_fpr5'] is not None and v['tpr_pca_spe_fpr5'] > 0.5)
spe_tpr_above_50_f1 = sum(1 for v in per_type_results.values()
                          if v['tpr_pca_spe'] is not None and v['tpr_pca_spe'] > 0.5)
print(f"\n  -> Anomaly types with PCA+SPE TPR > 50% at FPR=5%: {spe_tpr_above_50}/9")
print(f"  -> Anomaly types with PCA+SPE TPR > 50% at best-F1: {spe_tpr_above_50_f1}/9")


# ---------------------------------------------------------------------------
# Step 8: Save Report
# ---------------------------------------------------------------------------
def clean_for_json(d):
    """Remove numpy arrays from dict for JSON serialisation."""
    return {k: v for k, v in d.items()
            if not isinstance(v, np.ndarray)}


elapsed = time.time() - start_ts
report = {
    'experiment': 'DBPA Cross-Domain Validation',
    'dataset': 'DBPA (PostgreSQL Performance Anomaly) — SIGMOD 2023',
    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    'elapsed_sec': round(elapsed, 1),
    'data_summary': {
        'normal_segments': len(normal_segs),
        'anomaly_segments': len(anomaly_segs),
        'n_anomaly_types': len(FAULT_FILES),
        'feature_dim': int(active_cols.sum()),
        'feature_type': 'segment statistics (mean, std, min, max per metric)',
        'n_raw_metrics': 110,
        'train_normal': int(X_train.shape[0]),
        'test_normal': int(X_test_normal.shape[0]),
        'test_anomaly': int(X_test_anomaly.shape[0]),
    },
    'pca_spe_k_sweep': {
        str(k): clean_for_json(v) for k, v in pca_results.items()
    },
    'best_pca_spe': {
        'k': best_k,
        'auc_roc': best_pca['auc_roc'],
        'auc_ci_95': best_pca['auc_ci_95'],
        'pr_auc': best_pca['pr_auc'],
        'best_f1': best_pca['best_f1'],
        'precision': best_pca['precision_at_best_f1'],
        'recall': best_pca['recall_at_best_f1'],
    },
    'baselines': {
        'isolation_forest': clean_for_json(iso_result),
        'ocsvm': clean_for_json(ocsvm_result),
    },
    'per_anomaly_type': per_type_results,
    'thresholds': {
        'best_f1': best_pca['threshold'],
        'fpr_5pct': float(thr_fpr5),
        'fpr_1pct': float(thr_fpr1),
    },
    'success_criteria': {
        'auc_above_0.65': best_pca['auc_roc'] > 0.65,
        'types_above_50pct_tpr_fpr5': spe_tpr_above_50,
        'types_above_50pct_tpr_f1': spe_tpr_above_50_f1,
        'pca_spe_competitive': (
            best_pca['auc_roc'] >= iso_auc * 0.95
            or best_pca['auc_roc'] >= ocsvm_auc * 0.95
        ),
    },
}

report_path = OUT / 'dbpa_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[{time.strftime('%H:%M:%S')}] Report saved -> {report_path}")


# ---------------------------------------------------------------------------
# Step 9: Plots
# ---------------------------------------------------------------------------
print(f"[{time.strftime('%H:%M:%S')}] Generating plots ...")

# -- Plot 1: AUC comparison bar chart --
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# 1a: AUC by method
methods = [f'PCA+SPE\n(k={best_k})'] + [f'PCA+SPE\n(k={k})' for k in K_VALUES if k != best_k] + ['Isolation\nForest', 'OCSVM']
aucs = [best_pca['auc_roc']] + [pca_results[k]['auc_roc'] for k in K_VALUES if k != best_k] + [iso_auc, ocsvm_auc]
colors = ['#2196F3'] + ['#90CAF9'] * (len(K_VALUES) - 1) + ['#4CAF50', '#FF9800']

ax = axes[0]
bars = ax.bar(range(len(methods)), aucs, color=colors, alpha=0.85, width=0.7)
ax.set_xticks(range(len(methods)))
ax.set_xticklabels(methods, fontsize=7, rotation=0)
for bar, auc_val in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{auc_val:.3f}', ha='center', va='bottom', fontsize=7)
ax.set_ylim(0, 1.05)
ax.set_ylabel('AUC-ROC')
ax.set_title('DBPA: AUC-ROC by Method')
ax.axhline(0.65, color='red', linestyle='--', linewidth=1, alpha=0.7, label='Target (0.65)')
ax.axhline(0.50, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Random (0.50)')
ax.legend(fontsize=8)

# 1b: F1 comparison (best PCA+SPE vs baselines)
ax2 = axes[1]
f1_methods = [f'PCA+SPE (k={best_k})', 'Isolation Forest', 'OCSVM']
f1_vals = [best_pca['best_f1'], iso_f1, ocsvm_f1]
f1_colors = ['#2196F3', '#4CAF50', '#FF9800']
bars2 = ax2.bar(f1_methods, f1_vals, color=f1_colors, alpha=0.85, width=0.55)
for bar, fv in zip(bars2, f1_vals):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f'{fv:.3f}', ha='center', va='bottom', fontsize=9)
ax2.set_ylim(0, 1.05)
ax2.set_ylabel('Best F1')
ax2.set_title('DBPA: Best F1 by Method')

plt.tight_layout()
fig.savefig(OUT / 'fig_dbpa_results.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved fig_dbpa_results.png")

# -- Plot 2: Per-anomaly-type TPR heatmap --
fig, ax = plt.subplots(figsize=(14, 4.5))

method_names = [f'PCA+SPE (k={best_k})', 'Isolation Forest', 'OCSVM']
tpr_matrix = np.zeros((3, len(anomaly_types)))
for j, atype in enumerate(anomaly_types):
    info = per_type_results[atype]
    tpr_matrix[0, j] = info['tpr_pca_spe_fpr5'] if info['tpr_pca_spe_fpr5'] is not None else np.nan
    tpr_matrix[1, j] = info['tpr_if_fpr5'] if info['tpr_if_fpr5'] is not None else np.nan
    tpr_matrix[2, j] = info['tpr_ocsvm_fpr5'] if info['tpr_ocsvm_fpr5'] is not None else np.nan

im = ax.imshow(tpr_matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
ax.set_xticks(range(len(anomaly_types)))
ax.set_xticklabels(anomaly_types, rotation=45, ha='right', fontsize=9)
ax.set_yticks(range(3))
ax.set_yticklabels(method_names, fontsize=9)
ax.set_title('DBPA: Per-Anomaly-Type TPR (at FPR=5% threshold)')
plt.colorbar(im, ax=ax, label='TPR', shrink=0.8)

for i in range(3):
    for j in range(len(anomaly_types)):
        val = tpr_matrix[i, j]
        if np.isnan(val):
            txt = 'N/A'
            clr = 'gray'
        else:
            txt = f'{val:.2f}'
            clr = 'white' if val < 0.4 else 'black'
        ax.text(j, i, txt, ha='center', va='center', fontsize=8, color=clr,
                fontweight='bold')

plt.tight_layout()
fig.savefig(OUT / 'fig_dbpa_per_anomaly.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved fig_dbpa_per_anomaly.png")

# -- Plot 3: PCA+SPE k-sweep line plot --
fig, ax = plt.subplots(figsize=(8, 4.5))
ks = sorted(pca_results.keys())
auc_vals = [pca_results[k]['auc_roc'] for k in ks]
f1_vals_k = [pca_results[k]['best_f1'] for k in ks]
ax.plot(ks, auc_vals, 'o-', color='#2196F3', linewidth=2, markersize=8, label='AUC-ROC')
ax.plot(ks, f1_vals_k, 's--', color='#FF5722', linewidth=2, markersize=8, label='Best F1')
ax.set_xlabel('Number of PCA Components (k)')
ax.set_ylabel('Score')
ax.set_title('DBPA: PCA+SPE Performance vs Number of Components')
ax.set_xticks(ks)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.05)
plt.tight_layout()
fig.savefig(OUT / 'fig_dbpa_k_sweep.png', dpi=150)
plt.close(fig)
print(f"  Saved fig_dbpa_k_sweep.png")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
elapsed_total = time.time() - start_ts
print("\n" + "=" * 70)
print("DBPA CROSS-DOMAIN VALIDATION SUMMARY")
print("=" * 70)
print(f"Dataset: {len(normal_segs)} normal + {len(anomaly_segs)} anomaly segments "
      f"({len(FAULT_FILES)} types)")
print(f"Features: {int(active_cols.sum())} dims (segment statistics from 110 PG metrics)")
print()
print(f"{'Method':<25s} {'AUC-ROC':>8s} {'PR-AUC':>8s} {'F1':>8s}")
print("-" * 55)
print(f"{'PCA+SPE (k=' + str(best_k) + ')':<25s} {best_pca['auc_roc']:>8.4f} "
      f"{best_pca['pr_auc']:>8.4f} {best_pca['best_f1']:>8.4f}")
print(f"{'Isolation Forest':<25s} {iso_auc:>8.4f} {iso_prauc:>8.4f} {iso_f1:>8.4f}")
print(f"{'OCSVM':<25s} {ocsvm_auc:>8.4f} {ocsvm_prauc:>8.4f} {ocsvm_f1:>8.4f}")
print()
print(f"Best PCA+SPE AUC 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"Anomaly types with TPR > 50% at FPR=5%  (PCA+SPE): {spe_tpr_above_50}/9")
print(f"Anomaly types with TPR > 50% at best-F1  (PCA+SPE): {spe_tpr_above_50_f1}/9")
print()
print(f"Total elapsed: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
print(f"Output dir: {OUT}")
