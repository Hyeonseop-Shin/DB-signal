#!/usr/bin/env python3
"""Recompute per-attack TPR at Max-F1 threshold for Table 4.

Two models:
  1. Baseline: 46-dim PCA+SPE (k=30) from features_v3
  2. Breakthrough: Ch.A Full 23-dim PCA+SPE from separation pipeline

Saves verified results to per_attack_verified.json.
"""
import sys
import os
import json
import warnings
import time
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve

RANDOM_STATE = 42
rng = np.random.RandomState(RANDOM_STATE)

OUT_DIR = Path('/workspace/dbsignal/paper_rebuttal/results')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Label mapping (from features_v3)
LABEL_NAMES = [
    'Normal', 'T1190', 'T1110', 'T1078', 'T1059.004', 'T1136',
    'T1098', 'T1546', 'T1213', 'T1005', 'T1029', 'T1041',
    'T1486', 'T1485', 'T1070'
]

t0 = time.time()

# ============================================================================
# PART 1: Baseline 46-dim PCA+SPE (k=30)
# ============================================================================
print("=" * 60)
print("PART 1: Baseline 46-dim PCA+SPE (k=30)")
print("=" * 60)

base = Path('/workspace/dbsignal/data/features_v3')
train_feats = np.load(base / 'train_features.npy', mmap_mode='r')
train_anom = np.load(base / 'train_anomaly_labels.npy')
test_feats = np.load(base / 'test_features.npy', mmap_mode='r')
test_anom = np.load(base / 'test_anomaly_labels.npy')
test_labels = np.load(base / 'test_labels.npy')

print(f"  Train: {train_feats.shape}, Test: {test_feats.shape}")
print(f"  Test anomaly rate: {test_anom.mean():.4f}")

# Fit on normal training data (100K subsample)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, 100000, replace=False)
fit_data = np.array(train_feats[fit_idx])

scaler_base = StandardScaler().fit(fit_data)
pca_base = PCA(n_components=30).fit(scaler_base.transform(fit_data))
print(f"  PCA explained variance: {pca_base.explained_variance_ratio_.sum():.4f}")

# Score test set in chunks
CHUNK = 500_000
n_test = test_feats.shape[0]
spe_baseline = np.zeros(n_test, dtype=np.float64)

for start in range(0, n_test, CHUNK):
    end = min(start + CHUNK, n_test)
    X_chunk = np.array(test_feats[start:end])
    X_scaled = scaler_base.transform(X_chunk)
    X_recon = pca_base.inverse_transform(pca_base.transform(X_scaled))
    spe_baseline[start:end] = np.mean((X_scaled - X_recon) ** 2, axis=1)
    print(f"  Scored chunk {start}-{end}")

# Find Max-F1 threshold
precisions, recalls, thresholds = precision_recall_curve(test_anom, spe_baseline)
f1s = 2 * precisions * recalls / (precisions + recalls + 1e-12)
best_idx = np.argmax(f1s)
best_threshold_base = thresholds[best_idx]
best_f1_base = f1s[best_idx]
print(f"  Max-F1: {best_f1_base:.4f} at threshold={best_threshold_base:.6f}")

# Per-attack TPR
predictions_base = (spe_baseline >= best_threshold_base).astype(int)
baseline_per_attack = {}
print("\n  Baseline per-attack TPR:")
for label_id, name in enumerate(LABEL_NAMES):
    if label_id == 0:
        continue
    mask = test_labels == label_id
    n = int(mask.sum())
    if n == 0:
        continue
    tpr = float(predictions_base[mask].mean())
    baseline_per_attack[name] = {
        'n_events': n,
        'n_detected': int(predictions_base[mask].sum()),
        'tpr': round(tpr, 4),
    }
    print(f"    {name}: n={n}, TPR={tpr:.4f} ({tpr*100:.1f}%)")

from sklearn.metrics import roc_auc_score
auc_base = roc_auc_score(test_anom, spe_baseline)
print(f"\n  Baseline AUC: {auc_base:.6f}")

# ============================================================================
# PART 2: Breakthrough Ch.A Full 23-dim PCA+SPE
# ============================================================================
print("\n" + "=" * 60)
print("PART 2: Breakthrough Ch.A Full 23-dim (separation pipeline)")
print("=" * 60)

# Load the separation report which already has per-attack TPR
sep_report = json.load(open('/workspace/dbsignal/results/separation/separation_report.json'))
full_bt = sep_report['configs']['full_breakthrough']

print(f"  AUC: {full_bt['metrics']['auc_roc']:.6f}")
print(f"  Max-F1: {full_bt['metrics']['best_f1']:.4f}")
print(f"  Threshold: {full_bt['metrics']['best_threshold']:.6f}")

bt_per_attack = {}
print("\n  Breakthrough (23-dim) per-attack TPR:")
for name, data in full_bt['metrics']['per_attack'].items():
    bt_per_attack[name] = {
        'n_events': data['n_events'],
        'n_detected': data['n_detected'],
        'tpr': data['tpr'],
    }
    print(f"    {name}: n={data['n_events']}, TPR={data['tpr']:.4f} ({data['tpr']*100:.1f}%)")

# ============================================================================
# PART 3: Also get the Ensemble (0.9*Ext + 0.1*B) per-attack from breakthrough_report
# ============================================================================
print("\n" + "=" * 60)
print("PART 3: Ensemble (0.9*Ext + 0.1*B) per-attack from breakthrough_report")
print("=" * 60)

br_report = json.load(open('/workspace/dbsignal/results/breakthrough/breakthrough_report.json'))
ens_data = br_report['ensemble']['metrics']
print(f"  AUC: {ens_data['auc_roc']:.6f}")
print(f"  Max-F1: {ens_data['best_f1']:.4f}")

ens_per_attack = {}
print("\n  Ensemble per-attack TPR:")
for name, data in ens_data['per_attack'].items():
    ens_per_attack[name] = {
        'n_events': data['n_events'],
        'n_detected': data['n_detected'],
        'tpr': data['tpr'],
    }
    print(f"    {name}: n={data['n_events']}, TPR={data['tpr']:.4f} ({data['tpr']*100:.1f}%)")

# ============================================================================
# PART 4: Also get Ch.A Extended PCA (14-dim, k=3) per-attack
# ============================================================================
print("\n" + "=" * 60)
print("PART 4: Ch.A Extended PCA (14-dim, k=3) per-attack")
print("=" * 60)

ext_data = br_report['channels']['A_pca_ext']['metrics']
print(f"  AUC: {ext_data['auc_roc']:.6f}")
print(f"  Max-F1: {ext_data['best_f1']:.4f}")

ext_per_attack = {}
print("\n  Extended PCA per-attack TPR:")
for name, data in ext_data['per_attack'].items():
    ext_per_attack[name] = {
        'n_events': data['n_events'],
        'n_detected': data['n_detected'],
        'tpr': data['tpr'],
    }
    print(f"    {name}: n={data['n_events']}, TPR={data['tpr']:.4f} ({data['tpr']*100:.1f}%)")

# ============================================================================
# Save results
# ============================================================================
elapsed = time.time() - t0
result = {
    'description': 'Per-attack TPR at Max-F1 threshold, verified computation',
    'baseline_46dim_pca_spe_k30': {
        'auc': round(auc_base, 6),
        'max_f1': round(float(best_f1_base), 4),
        'threshold': round(float(best_threshold_base), 6),
        'per_attack': baseline_per_attack,
    },
    'breakthrough_23dim_full': {
        'auc': full_bt['metrics']['auc_roc'],
        'max_f1': full_bt['metrics']['best_f1'],
        'threshold': full_bt['metrics']['best_threshold'],
        'per_attack': bt_per_attack,
    },
    'ensemble_weighted_09E_01B': {
        'auc': ens_data['auc_roc'],
        'max_f1': ens_data['best_f1'],
        'per_attack': ens_per_attack,
    },
    'ext_pca_14dim_k3': {
        'auc': ext_data['auc_roc'],
        'max_f1': ext_data['best_f1'],
        'per_attack': ext_per_attack,
    },
    'elapsed_seconds': round(elapsed, 1),
}

out_path = OUT_DIR / 'per_attack_verified.json'
with open(out_path, 'w') as f:
    json.dump(result, f, indent=2)

print(f"\nSaved to {out_path}")
print(f"Elapsed: {elapsed:.1f}s")

# ============================================================================
# Summary comparison for Table 4
# ============================================================================
print("\n" + "=" * 60)
print("TABLE 4 COMPARISON SUMMARY")
print("=" * 60)

# Table 4 says "Baseline" vs "Breakthrough (Ch.A Full, 23-dim)"
# The Breakthrough column should use the 23-dim full_breakthrough data
# But those TPR values are very different from what's in the paper

# The paper's current "Breakthrough" values look like they match the ensemble
# Let's check: paper has T1110=100%, T1213=99.9%, T1190=99.9%
# Ensemble has: T1110=100%, T1213=99.87%, T1190=99.86%
# 23-dim has: T1110=99.51%, T1213=68.43%, T1190=80.52%

# The paper values match the ENSEMBLE, not the 23-dim model!
# But the caption says "Ch.A Full, 23-dim"

# Decision: The table caption is wrong, OR the data is wrong.
# Since the table is about the multi-modal breakthrough result,
# the ensemble (A+B) values are what should be there.
# But the caption says single-model "Ch.A Full, 23-dim".

# Let me print both so the user can decide:
print(f"\n{'Attack':<15} {'Events':>8} {'SPE Ratio':>10} {'Baseline':>10} {'23-dim':>10} {'Ensemble':>10}")
print("-" * 70)

attack_order = [
    'T1110', 'T1213', 'T1190', 'T1078', 'T1486', 'T1029',
    'T1059.004', 'T1485', 'T1098', 'T1005', 'T1070', 'T1136',
    'T1546', 'T1041'
]

for atk in attack_order:
    b = baseline_per_attack.get(atk, {})
    bt = bt_per_attack.get(atk, {})
    en = ens_per_attack.get(atk, {})
    n = b.get('n_events', bt.get('n_events', 0))
    b_tpr = b.get('tpr', 0)
    bt_tpr = bt.get('tpr', 0)
    en_tpr = en.get('tpr', 0)
    print(f"{atk:<15} {n:>8} {'':>10} {b_tpr*100:>9.1f}% {bt_tpr*100:>9.1f}% {en_tpr*100:>9.1f}%")
