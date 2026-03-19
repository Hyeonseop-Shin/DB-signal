"""Explainability Experiment — PCA+SPE Feature Attribution Analysis.

PCA+SPE has a trivially decomposable residual: for each event x, the
contribution of feature j to the SPE score is:
    contribution_j = (x_scaled_j - x_reconstructed_j)^2
    fraction_j = contribution_j / SPE(x)

This gives feature-level attribution without SHAP or any external tool.
"""
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path('/workspace/dbsignal/data/features_v3')
OUT = Path('/workspace/dbsignal/paper_rebuttal/results/explainability')
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------
LABEL_NAMES = {
    0: 'Normal', 1: 'T1190', 2: 'T1110', 3: 'T1078', 4: 'T1059.004',
    5: 'T1136', 6: 'T1098', 7: 'T1546', 8: 'T1213', 9: 'T1005',
    10: 'T1029', 11: 'T1041', 12: 'T1486', 13: 'T1485', 14: 'T1070',
}

# Feature names: the 46-dim features_v3 are pre-extracted from parquet columns.
# We attempt to load names from metadata; otherwise use indexed names.
# Based on the extraction pipeline, features correspond to numeric columns from
# the labeled parquet plus engineered features. We use generic indexed labels
# and annotate known semantics where available.
def _load_feature_names() -> list[str]:
    """Try to recover feature names; fall back to F0..F45."""
    meta_path = BASE / 'metadata.json'
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        if 'feature_names' in meta:
            return meta['feature_names']
    except Exception:
        pass
    # Try loading a parquet to get column names
    try:
        import pandas as pd
        parquet_path = Path('/workspace/dbsignal/data/labeled/test/events.parquet')
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path, columns=['event_type'], nrows=0)
            # Not useful for feature names
    except Exception:
        pass
    return [f'F{i}' for i in range(46)]


start_ts = time.time()
print(f"[{time.strftime('%H:%M:%S')}] Loading data ...")

# ---------------------------------------------------------------------------
# Load data (mmap to keep memory low)
# ---------------------------------------------------------------------------
train_feats = np.load(BASE / 'train_features.npy', mmap_mode='r')
train_anom = np.load(BASE / 'train_anomaly_labels.npy')
test_feats = np.load(BASE / 'test_features.npy', mmap_mode='r')
test_anom = np.load(BASE / 'test_anomaly_labels.npy')
test_labels = np.load(BASE / 'test_labels.npy')  # 14-class

feature_names = _load_feature_names()
n_features = train_feats.shape[1]
print(f"  train shape: {train_feats.shape}, test shape: {test_feats.shape}")
print(f"  n_features: {n_features}, feature_names loaded: {len(feature_names)}")

# ---------------------------------------------------------------------------
# Train PCA on normal data (same as baseline)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Training PCA+SPE model ...")
rng = np.random.RandomState(42)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, 100000, replace=False)
X_fit = np.array(train_feats[fit_idx])

scaler = StandardScaler().fit(X_fit)
pca = PCA(n_components=30, random_state=42).fit(scaler.transform(X_fit))
print(f"  explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")

# ---------------------------------------------------------------------------
# Per-feature residual contribution for each attack type
# Sample up to 10000 events per type to keep it fast
# ---------------------------------------------------------------------------
BATCH = 5000  # Process in batches for memory efficiency

label_names_list = [LABEL_NAMES[i] for i in range(15)]

print(f"\n[{time.strftime('%H:%M:%S')}] Computing per-feature contributions ...")
results = {}

for label_id in range(15):
    name = LABEL_NAMES[label_id]
    mask = test_labels == label_id
    n = int(mask.sum())
    if n == 0:
        print(f"  {name}: 0 events, skipping")
        continue

    idx = np.where(mask)[0]
    if n > 10000:
        idx = rng.choice(idx, 10000, replace=False)

    # Process in batches to limit memory
    all_residuals = []
    all_spe = []
    for start in range(0, len(idx), BATCH):
        batch_idx = idx[start:start + BATCH]
        X = scaler.transform(np.array(test_feats[batch_idx]))
        X_recon = pca.inverse_transform(pca.transform(X))
        residuals_batch = (X - X_recon) ** 2  # (batch, 46)
        spe_batch = residuals_batch.sum(axis=1)  # (batch,)
        all_residuals.append(residuals_batch)
        all_spe.append(spe_batch)

    residuals = np.concatenate(all_residuals, axis=0)  # (n_sampled, 46)
    spe = np.concatenate(all_spe, axis=0)  # (n_sampled,)

    # Fraction of SPE attributed to each feature
    fractions = residuals / (spe[:, np.newaxis] + 1e-12)  # (n_sampled, 46)
    mean_fractions = fractions.mean(axis=0)  # (46,)
    mean_residuals = residuals.mean(axis=0)  # (46,)

    # Top 5 contributing features
    top5_idx = np.argsort(mean_fractions)[::-1][:5]

    results[name] = {
        'n_events': n,
        'n_sampled': len(idx),
        'mean_spe': float(spe.mean()),
        'median_spe': float(np.median(spe)),
        'top5_features': [int(i) for i in top5_idx],
        'top5_feature_names': [feature_names[i] for i in top5_idx],
        'top5_fractions': [float(mean_fractions[i]) for i in top5_idx],
        'top5_residuals': [float(mean_residuals[i]) for i in top5_idx],
        'all_fractions': [float(f) for f in mean_fractions],
        'all_residuals': [float(r) for r in mean_residuals],
    }

    print(f"  {name:12s} n={n:>8,}  mean_SPE={spe.mean():>10.2f}  "
          f"top3: {feature_names[top5_idx[0]]}({mean_fractions[top5_idx[0]]:.3f}), "
          f"{feature_names[top5_idx[1]]}({mean_fractions[top5_idx[1]]:.3f}), "
          f"{feature_names[top5_idx[2]]}({mean_fractions[top5_idx[2]]:.3f})")

# ---------------------------------------------------------------------------
# Compute inter-attack discrimination: which features differentiate attacks?
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Computing attack discrimination patterns ...")

# Build fraction matrix: (n_attack_types, 46)
attack_names = [n for n in label_names_list if n != 'Normal' and n in results]
fraction_matrix = np.array([results[n]['all_fractions'] for n in attack_names])

# Find features that vary most across attack types (high std across rows)
feature_variance = fraction_matrix.std(axis=0)
top_discriminative = np.argsort(feature_variance)[::-1][:10]

print(f"  Most discriminative features (highest cross-attack variance):")
for rank, fi in enumerate(top_discriminative):
    print(f"    #{rank+1}: {feature_names[fi]} (std={feature_variance[fi]:.4f})")

# ---------------------------------------------------------------------------
# Save JSON report
# ---------------------------------------------------------------------------
elapsed = time.time() - start_ts
report = {
    'experiment': 'PCA+SPE Feature Attribution (Explainability)',
    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    'elapsed_sec': round(elapsed, 1),
    'model': {
        'pca_components': 30,
        'fit_samples': 100000,
        'seed': 42,
        'explained_variance_sum': float(pca.explained_variance_ratio_.sum()),
    },
    'feature_names': feature_names,
    'n_features': n_features,
    'label_mapping': {str(k): v for k, v in LABEL_NAMES.items()},
    'top_discriminative_features': [
        {'rank': i+1, 'feature_idx': int(fi), 'feature_name': feature_names[fi],
         'cross_attack_std': float(feature_variance[fi])}
        for i, fi in enumerate(top_discriminative)
    ],
    'per_attack_results': results,
}

report_path = OUT / 'explainability_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[{time.strftime('%H:%M:%S')}] Report saved -> {report_path}")

# ---------------------------------------------------------------------------
# Figure: Feature attribution heatmap (publication quality)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Generating heatmap figure ...")

# Select top attack types by event count for clarity
# Pick the 7 most populated attack types (excluding Normal)
attack_info = [(n, results[n]['n_events']) for n in attack_names]
attack_info.sort(key=lambda x: x[1], reverse=True)
top_attacks = [a[0] for a in attack_info[:7]]

# Find top 10 features across these attacks (union of features with highest mean fraction)
combined_fractions = np.array([results[a]['all_fractions'] for a in top_attacks])
max_fraction_per_feature = combined_fractions.max(axis=0)
top10_features = np.argsort(max_fraction_per_feature)[::-1][:10]

# Build heatmap data
heatmap_data = np.zeros((len(top_attacks), len(top10_features)))
for i, attack in enumerate(top_attacks):
    for j, fi in enumerate(top10_features):
        heatmap_data[i, j] = results[attack]['all_fractions'][fi]

# Column labels
col_labels = [feature_names[fi] for fi in top10_features]
row_labels = top_attacks

# Create publication-quality figure
fig, ax = plt.subplots(figsize=(8, 4.5))

# Use a perceptually uniform colormap
cmap = plt.cm.YlOrRd
im = ax.imshow(heatmap_data, aspect='auto', cmap=cmap, vmin=0,
               vmax=max(0.3, heatmap_data.max() * 1.05))

# Annotate cells with fraction values
for i in range(len(row_labels)):
    for j in range(len(col_labels)):
        val = heatmap_data[i, j]
        color = 'white' if val > 0.15 else 'black'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                fontsize=7, color=color, fontweight='normal')

ax.set_xticks(range(len(col_labels)))
ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(len(row_labels)))
ax.set_yticklabels(row_labels, fontsize=9)
ax.set_xlabel('Feature Index', fontsize=10)
ax.set_ylabel('Attack Type (MITRE)', fontsize=10)

cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('Mean SPE Fraction', fontsize=9)
cbar.ax.tick_params(labelsize=8)

ax.set_title('Per-Feature Contribution to SPE by Attack Type', fontsize=11, pad=10)

plt.tight_layout()
fig.savefig(OUT / 'fig_feature_attribution.pdf', dpi=300, bbox_inches='tight')
fig.savefig(OUT / 'fig_feature_attribution.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved fig_feature_attribution.pdf/.png")

# ---------------------------------------------------------------------------
# Supplementary figure: Top-3 features per attack type (bar chart)
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(10, 5))

bar_width = 0.2
attacks_for_bar = top_attacks[:6]  # Top 6 for readability
x = np.arange(len(attacks_for_bar))
colors = ['#2196F3', '#FF9800', '#4CAF50']

for rank in range(3):
    vals = []
    labels_bar = []
    for attack in attacks_for_bar:
        top_idx = results[attack]['top5_features'][rank]
        vals.append(results[attack]['top5_fractions'][rank])
        labels_bar.append(feature_names[top_idx])
    bars = ax2.bar(x + rank * bar_width, vals, bar_width,
                   label=f'Rank-{rank+1}', color=colors[rank], alpha=0.85)
    # Add feature index labels on bars
    for bi, (bar, label) in enumerate(zip(bars, labels_bar)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 label, ha='center', va='bottom', fontsize=6, rotation=45)

ax2.set_xticks(x + bar_width)
ax2.set_xticklabels(attacks_for_bar, fontsize=9)
ax2.set_ylabel('Mean SPE Fraction', fontsize=10)
ax2.set_title('Top-3 Contributing Features per Attack Type', fontsize=11)
ax2.legend(fontsize=8)
ax2.set_ylim(0, min(1.0, max(results[a]['top5_fractions'][0] for a in attacks_for_bar) * 1.3))
plt.tight_layout()
fig2.savefig(OUT / 'fig_top3_per_attack.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f"  Saved fig_top3_per_attack.png")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("EXPLAINABILITY EXPERIMENT SUMMARY")
print("=" * 70)
print(f"\n{'Attack':<14s} {'N':>8s}  {'Mean SPE':>10s}  {'Top-1 Feature':>14s}  {'Frac':>6s}  {'Top-2':>14s}  {'Frac':>6s}")
print("-" * 80)
for name in label_names_list:
    if name not in results:
        continue
    r = results[name]
    t1 = feature_names[r['top5_features'][0]]
    f1 = r['top5_fractions'][0]
    t2 = feature_names[r['top5_features'][1]]
    f2 = r['top5_fractions'][1]
    print(f"{name:<14s} {r['n_events']:>8,}  {r['mean_spe']:>10.2f}  {t1:>14s}  {f1:>6.3f}  {t2:>14s}  {f2:>6.3f}")

elapsed_total = time.time() - start_ts
print(f"\nTotal elapsed: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
print(f"Output dir: {OUT}")
