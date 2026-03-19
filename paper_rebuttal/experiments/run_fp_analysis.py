"""False Positive Analysis — Characterize normal traffic that triggers false alarms.

At the Max-F1 operating point, FPR~9.6% on ~807K normal events = ~77K false alarms.
This script characterizes WHAT those false alarms look like:
  1. FP count and rate at Max-F1 threshold
  2. Per-feature residual decomposition: which features drive FPs
  3. Feature profile: FPs vs true negatives (z-score deviation)
  4. FP clustering via KMeans to identify distinct FP sub-populations
  5. Temporal and event-type breakdown
"""
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.cluster import MiniBatchKMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path('/workspace/dbsignal/data/features_v3')
OUT = Path('/workspace/dbsignal/paper_rebuttal/results/fp_analysis')
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Feature name mapping from README.md (dims 0-45)
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    'qtype_SELECT',       # 0
    'qtype_INSERT',       # 1
    'qtype_UPDATE',       # 2
    'qtype_DELETE',       # 3
    'qtype_CREATE',       # 4
    'qtype_DROP',         # 5
    'qtype_GRANT',        # 6
    'qtype_OTHER',        # 7
    'query_length',       # 8
    'has_union',          # 9
    'has_subquery',       # 10
    'accessed_tables_cnt',# 11
    'has_system_table',   # 12
    'has_file_operation',  # 13
    'has_privilege_cmd',   # 14
    'has_user_mgmt',       # 15
    'time_since_last',     # 16
    'events_per_minute',   # 17
    'hour_sin',            # 18
    'hour_cos',            # 19
    'is_business_hours',   # 20
    'dow_sin',             # 21
    'dow_cos',             # 22
    'is_known_attacker_ip',# 23
    'has_udf_function',    # 24
    'has_encryption_func', # 25
    'has_trigger_ddl',     # 26
    'has_log_manipulation',# 27
    'has_destructive_ddl', # 28
    'has_hex_payload',     # 29
    'has_sleep_benchmark', # 30
    'has_outfile',         # 31
    'etype_QUERY',         # 32
    'etype_DDL',           # 33
    'etype_INSERT',        # 34
    'etype_UPDATE',        # 35
    'etype_DELETE',        # 36
    'etype_AUTH_FAILURE',  # 37
    'etype_CONNECT_FAILED',# 38
    'etype_CONNECT',       # 39
    'etype_QUIT',          # 40
    'etype_SERVER_WARNING',# 41
    'etype_SERVER_ERROR',  # 42
    'has_production_table',# 43
    'query_keyword_count', # 44
    'has_concat_hex',      # 45
]

LABEL_NAMES = {
    0: 'Normal', 1: 'T1190', 2: 'T1110', 3: 'T1078', 4: 'T1059.004',
    5: 'T1136', 6: 'T1098', 7: 'T1546', 8: 'T1213', 9: 'T1005',
    10: 'T1029', 11: 'T1041', 12: 'T1486', 13: 'T1485', 14: 'T1070',
}

BATCH = 200_000  # Batch size for SPE computation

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

print(f"  train shape: {train_feats.shape}, test shape: {test_feats.shape}")
n_test = len(test_anom)
n_normal_test = int((test_anom == 0).sum())
n_anomaly_test = int((test_anom == 1).sum())
print(f"  test: {n_normal_test:,} normal, {n_anomaly_test:,} anomaly, total={n_test:,}")

# ---------------------------------------------------------------------------
# Train PCA+SPE model (same as baseline: k=30, 100K normal fit samples)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Training PCA+SPE model ...")
rng = np.random.RandomState(42)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, 100_000, replace=False)
X_fit = np.array(train_feats[fit_idx])

scaler = StandardScaler().fit(X_fit)
pca = PCA(n_components=30, random_state=42).fit(scaler.transform(X_fit))
print(f"  explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")

# ---------------------------------------------------------------------------
# Score all test events (batched)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Computing SPE scores for all {n_test:,} test events ...")


def compute_spe_batched(feats_mmap, n_total):
    """Compute SPE scores in batches to limit memory."""
    scores = np.empty(n_total, dtype=np.float32)
    for start in range(0, n_total, BATCH):
        end = min(start + BATCH, n_total)
        X_b = np.array(feats_mmap[start:end])
        X_s = scaler.transform(X_b)
        X_r = pca.inverse_transform(pca.transform(X_s))
        spe = np.sum((X_s - X_r) ** 2, axis=1)
        scores[start:end] = spe.astype(np.float32)
        if (start // BATCH) % 5 == 0:
            print(f"    batch {start // BATCH}: {end:,}/{n_total:,}")
    return scores


spe_scores = compute_spe_batched(test_feats, n_test)
print(f"  SPE range: [{spe_scores.min():.4f}, {spe_scores.max():.4f}], "
      f"mean={spe_scores.mean():.4f}, median={np.median(spe_scores):.4f}")

# ---------------------------------------------------------------------------
# Find Max-F1 threshold via grid search on test set
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Finding Max-F1 threshold ...")

# Use percentile-based thresholds for efficiency
thresholds = np.percentile(spe_scores, np.arange(50, 99.5, 0.1))
# Also add some finer thresholds around the likely optimal region
normal_scores = spe_scores[test_anom == 0]
anom_scores = spe_scores[test_anom == 1]

best_f1 = 0.0
best_thresh = 0.0
best_fpr = 0.0
best_tpr = 0.0

for t in thresholds:
    pred = (spe_scores >= t).astype(int)
    f1 = f1_score(test_anom, pred)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = float(t)
        fp = ((pred == 1) & (test_anom == 0)).sum()
        tp = ((pred == 1) & (test_anom == 1)).sum()
        fn = ((pred == 0) & (test_anom == 1)).sum()
        tn = ((pred == 0) & (test_anom == 0)).sum()
        best_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        best_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

print(f"  Max-F1={best_f1:.4f} at threshold={best_thresh:.4f}")
print(f"  FPR={best_fpr:.4f}, TPR={best_tpr:.4f}")

# ---------------------------------------------------------------------------
# Identify FPs and TNs
# ---------------------------------------------------------------------------
pred_maxf1 = (spe_scores >= best_thresh).astype(int)
fp_mask = (pred_maxf1 == 1) & (test_anom == 0)  # false positives
tn_mask = (pred_maxf1 == 0) & (test_anom == 0)  # true negatives

fp_idx = np.where(fp_mask)[0]
tn_idx = np.where(tn_mask)[0]
n_fp = len(fp_idx)
n_tn = len(tn_idx)

print(f"\n[{time.strftime('%H:%M:%S')}] FP Analysis:")
print(f"  False Positives: {n_fp:,} ({n_fp/n_normal_test*100:.2f}% of normal)")
print(f"  True Negatives:  {n_tn:,} ({n_tn/n_normal_test*100:.2f}% of normal)")

# ---------------------------------------------------------------------------
# 1. Per-feature residual decomposition for FPs vs TNs
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Computing per-feature residual decomposition ...")


def compute_feature_contributions(indices, max_sample=50_000):
    """Compute per-feature residual contributions for given indices."""
    if len(indices) > max_sample:
        sample = rng.choice(indices, max_sample, replace=False)
    else:
        sample = indices

    all_residuals = []
    all_spe = []
    all_scaled = []
    for start in range(0, len(sample), BATCH):
        batch = sample[start:start + BATCH]
        X_b = np.array(test_feats[batch])
        X_s = scaler.transform(X_b)
        X_r = pca.inverse_transform(pca.transform(X_s))
        res = (X_s - X_r) ** 2
        spe = res.sum(axis=1)
        all_residuals.append(res)
        all_spe.append(spe)
        all_scaled.append(X_s)

    residuals = np.concatenate(all_residuals, axis=0)
    spe = np.concatenate(all_spe, axis=0)
    scaled = np.concatenate(all_scaled, axis=0)
    fractions = residuals / (spe[:, np.newaxis] + 1e-12)

    return {
        'mean_fractions': fractions.mean(axis=0),
        'mean_residuals': residuals.mean(axis=0),
        'mean_spe': float(spe.mean()),
        'median_spe': float(np.median(spe)),
        'std_spe': float(spe.std()),
        'mean_scaled': scaled.mean(axis=0),
        'std_scaled': scaled.std(axis=0),
        'n_sampled': len(sample),
    }


fp_stats = compute_feature_contributions(fp_idx)
tn_stats = compute_feature_contributions(tn_idx)

# Top contributing features for FPs
fp_top_idx = np.argsort(fp_stats['mean_fractions'])[::-1][:10]
print(f"\n  Top-10 FP-triggering features (by mean SPE fraction):")
for rank, fi in enumerate(fp_top_idx):
    fn = FEATURE_NAMES[fi]
    fp_frac = fp_stats['mean_fractions'][fi]
    tn_frac = tn_stats['mean_fractions'][fi]
    print(f"    #{rank+1}: {fn:25s} FP_frac={fp_frac:.4f}  TN_frac={tn_frac:.4f}  "
          f"ratio={fp_frac/(tn_frac+1e-12):.2f}x")

# ---------------------------------------------------------------------------
# 2. Z-score analysis: FP feature means vs TN population
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Z-score deviation analysis ...")

z_scores = np.zeros(46)
for j in range(46):
    tn_mean = tn_stats['mean_scaled'][j]
    tn_std = tn_stats['std_scaled'][j]
    fp_mean = fp_stats['mean_scaled'][j]
    if tn_std > 1e-12:
        z_scores[j] = (fp_mean - tn_mean) / tn_std
    else:
        z_scores[j] = 0.0

z_top_idx = np.argsort(np.abs(z_scores))[::-1][:10]
print(f"\n  Top-10 features by |z-score| (FP mean vs TN distribution):")
for rank, fi in enumerate(z_top_idx):
    fn = FEATURE_NAMES[fi]
    print(f"    #{rank+1}: {fn:25s} z={z_scores[fi]:+.4f}  "
          f"FP_mean={fp_stats['mean_scaled'][fi]:.4f}  "
          f"TN_mean={tn_stats['mean_scaled'][fi]:.4f}")

# ---------------------------------------------------------------------------
# 3. Raw feature profile: FP vs TN means in original (unscaled) space
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Raw feature profile (unscaled) ...")


def compute_raw_means(indices, max_sample=50_000):
    """Compute mean raw features for given indices."""
    if len(indices) > max_sample:
        sample = rng.choice(indices, max_sample, replace=False)
    else:
        sample = indices
    all_raw = []
    for start in range(0, len(sample), BATCH):
        batch = sample[start:start + BATCH]
        all_raw.append(np.array(test_feats[batch]))
    raw = np.concatenate(all_raw, axis=0)
    return raw.mean(axis=0), raw.std(axis=0)


fp_raw_mean, fp_raw_std = compute_raw_means(fp_idx)
tn_raw_mean, tn_raw_std = compute_raw_means(tn_idx)

# Identify features with biggest absolute difference
raw_diff = fp_raw_mean - tn_raw_mean
raw_diff_top = np.argsort(np.abs(raw_diff))[::-1][:10]
print(f"\n  Top-10 features by raw mean difference (FP - TN):")
for rank, fi in enumerate(raw_diff_top):
    fn = FEATURE_NAMES[fi]
    print(f"    #{rank+1}: {fn:25s} FP={fp_raw_mean[fi]:.4f}  TN={tn_raw_mean[fi]:.4f}  "
          f"diff={raw_diff[fi]:+.4f}")

# ---------------------------------------------------------------------------
# 4. Event-type breakdown of FPs
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Event-type breakdown ...")

# Event type is encoded as one-hot in dims 32-42
etype_names = ['QUERY', 'DDL', 'INSERT', 'UPDATE', 'DELETE',
               'AUTH_FAILURE', 'CONNECT_FAILED', 'CONNECT', 'QUIT',
               'SERVER_WARNING', 'SERVER_ERROR']
etype_dims = list(range(32, 43))

# Sample FPs and TNs for event-type analysis
fp_sample = fp_idx if len(fp_idx) <= 50_000 else rng.choice(fp_idx, 50_000, replace=False)
tn_sample = tn_idx if len(tn_idx) <= 50_000 else rng.choice(tn_idx, 50_000, replace=False)

fp_etype_raw = np.array(test_feats[fp_sample][:, 32:43])
tn_etype_raw = np.array(test_feats[tn_sample][:, 32:43])

# Determine dominant event type per event (argmax of one-hot)
fp_etype_class = np.argmax(fp_etype_raw, axis=1)
tn_etype_class = np.argmax(tn_etype_raw, axis=1)

fp_etype_dist = {}
tn_etype_dist = {}
for i, name in enumerate(etype_names):
    fp_count = int((fp_etype_class == i).sum())
    tn_count = int((tn_etype_class == i).sum())
    fp_etype_dist[name] = fp_count
    tn_etype_dist[name] = tn_count

print(f"\n  Event-type distribution (FPs vs TNs):")
print(f"  {'Type':20s} {'FP_count':>10s} {'FP_%':>8s} {'TN_count':>10s} {'TN_%':>8s} {'Over-rep':>10s}")
for name in etype_names:
    fp_c = fp_etype_dist[name]
    tn_c = tn_etype_dist[name]
    fp_pct = fp_c / len(fp_sample) * 100
    tn_pct = tn_c / len(tn_sample) * 100
    over_rep = fp_pct / (tn_pct + 1e-12)
    print(f"  {name:20s} {fp_c:>10,} {fp_pct:>7.2f}% {tn_c:>10,} {tn_pct:>7.2f}% {over_rep:>9.2f}x")

# ---------------------------------------------------------------------------
# 5. Query-type breakdown of FPs
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Query-type breakdown ...")

qtype_names = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'GRANT', 'OTHER']
qtype_dims = list(range(0, 8))

fp_qtype_raw = np.array(test_feats[fp_sample][:, 0:8])
tn_qtype_raw = np.array(test_feats[tn_sample][:, 0:8])

fp_qtype_class = np.argmax(fp_qtype_raw, axis=1)
tn_qtype_class = np.argmax(tn_qtype_raw, axis=1)

fp_qtype_dist = {}
tn_qtype_dist = {}
for i, name in enumerate(qtype_names):
    fp_qtype_dist[name] = int((fp_qtype_class == i).sum())
    tn_qtype_dist[name] = int((tn_qtype_class == i).sum())

print(f"\n  Query-type distribution (FPs vs TNs):")
print(f"  {'Type':20s} {'FP_count':>10s} {'FP_%':>8s} {'TN_count':>10s} {'TN_%':>8s} {'Over-rep':>10s}")
for name in qtype_names:
    fp_c = fp_qtype_dist[name]
    tn_c = tn_qtype_dist[name]
    fp_pct = fp_c / len(fp_sample) * 100
    tn_pct = tn_c / len(tn_sample) * 100
    over_rep = fp_pct / (tn_pct + 1e-12)
    print(f"  {name:20s} {fp_c:>10,} {fp_pct:>7.2f}% {tn_c:>10,} {tn_pct:>7.2f}% {over_rep:>9.2f}x")

# ---------------------------------------------------------------------------
# 6. Temporal analysis: business hours vs off-hours
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Temporal analysis ...")

fp_biz_hrs = np.array(test_feats[fp_sample][:, 20])
tn_biz_hrs = np.array(test_feats[tn_sample][:, 20])

fp_offhours_pct = float((fp_biz_hrs < 0.5).sum() / len(fp_sample) * 100)
tn_offhours_pct = float((tn_biz_hrs < 0.5).sum() / len(tn_sample) * 100)
fp_bizhours_pct = 100.0 - fp_offhours_pct
tn_bizhours_pct = 100.0 - tn_offhours_pct

print(f"  FPs during business hours: {fp_bizhours_pct:.1f}%  off-hours: {fp_offhours_pct:.1f}%")
print(f"  TNs during business hours: {tn_bizhours_pct:.1f}%  off-hours: {tn_offhours_pct:.1f}%")

# Events-per-minute analysis
fp_epm = np.array(test_feats[fp_sample][:, 17])  # events_per_minute (scaled /100)
tn_epm = np.array(test_feats[tn_sample][:, 17])
print(f"  Events-per-min (raw, /100 scale): FP_mean={fp_epm.mean():.4f} TN_mean={tn_epm.mean():.4f}")

# Time-since-last analysis
fp_tsl = np.array(test_feats[fp_sample][:, 16])  # time_since_last (log1p)
tn_tsl = np.array(test_feats[tn_sample][:, 16])
print(f"  Time-since-last (log1p):          FP_mean={fp_tsl.mean():.4f} TN_mean={tn_tsl.mean():.4f}")

# ---------------------------------------------------------------------------
# 7. FP Clustering with KMeans
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Clustering FPs ...")

# Use scaled features for clustering
fp_for_cluster = fp_idx if len(fp_idx) <= 50_000 else rng.choice(fp_idx, 50_000, replace=False)
X_fp_scaled = scaler.transform(np.array(test_feats[fp_for_cluster]))

# Try k=3,4,5 and pick by inertia elbow
inertias = {}
cluster_results = {}
for k in [3, 4, 5]:
    km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=10_000)
    labels_km = km.fit_predict(X_fp_scaled)
    inertias[k] = float(km.inertia_)

    clusters = {}
    for c in range(k):
        c_mask = labels_km == c
        c_feats = X_fp_scaled[c_mask]
        c_raw = np.array(test_feats[fp_for_cluster[c_mask]])
        c_spe = spe_scores[fp_for_cluster[c_mask]]

        # Dominant event type
        c_etype = np.argmax(c_raw[:, 32:43], axis=1)
        etype_counts = {etype_names[i]: int((c_etype == i).sum()) for i in range(11)}
        dominant_etype = max(etype_counts, key=etype_counts.get)

        # Dominant query type
        c_qtype = np.argmax(c_raw[:, 0:8], axis=1)
        qtype_counts = {qtype_names[i]: int((c_qtype == i).sum()) for i in range(8)}
        dominant_qtype = max(qtype_counts, key=qtype_counts.get)

        # Business hours fraction
        biz_frac = float((c_raw[:, 20] >= 0.5).mean())

        # Top contributing features (from centroid residual)
        centroid = km.cluster_centers_[c]
        recon = pca.inverse_transform(pca.transform(centroid.reshape(1, -1))).flatten()
        centroid_residual = (centroid - recon) ** 2
        centroid_spe = centroid_residual.sum()
        centroid_fractions = centroid_residual / (centroid_spe + 1e-12)
        top3_fi = np.argsort(centroid_fractions)[::-1][:3]

        clusters[c] = {
            'size': int(c_mask.sum()),
            'pct_of_fp': float(c_mask.sum() / len(labels_km) * 100),
            'mean_spe': float(c_spe.mean()),
            'dominant_event_type': dominant_etype,
            'event_type_dist': etype_counts,
            'dominant_query_type': dominant_qtype,
            'query_type_dist': qtype_counts,
            'business_hours_frac': biz_frac,
            'mean_query_length': float(c_raw[:, 8].mean()),
            'mean_events_per_min': float(c_raw[:, 17].mean()),
            'mean_time_since_last': float(c_raw[:, 16].mean()),
            'top3_features': [FEATURE_NAMES[fi] for fi in top3_fi],
            'top3_fractions': [float(centroid_fractions[fi]) for fi in top3_fi],
        }

    cluster_results[k] = clusters
    print(f"  k={k}: inertia={km.inertia_:.1f}")
    for c in range(k):
        ci = clusters[c]
        print(f"    C{c}: n={ci['size']:,} ({ci['pct_of_fp']:.1f}%)  "
              f"etype={ci['dominant_event_type']}  qtype={ci['dominant_query_type']}  "
              f"biz_hrs={ci['business_hours_frac']:.1%}  "
              f"top_feat={ci['top3_features'][0]}({ci['top3_fractions'][0]:.3f})")

# Use k=4 as primary (good balance)
primary_k = 4

# ---------------------------------------------------------------------------
# 8. SPE score distribution: FPs vs TNs vs True Positives
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] SPE distribution analysis ...")

tp_mask = (pred_maxf1 == 1) & (test_anom == 1)
tp_idx = np.where(tp_mask)[0]

fp_spe = spe_scores[fp_idx]
tn_spe = spe_scores[tn_idx]
tp_spe = spe_scores[tp_idx]

percentiles = [25, 50, 75, 90, 95, 99]
fp_pctls = {str(p): float(np.percentile(fp_spe, p)) for p in percentiles}
tn_pctls = {str(p): float(np.percentile(tn_spe, p)) for p in percentiles}
tp_pctls = {str(p): float(np.percentile(tp_spe, p)) for p in percentiles}

print(f"  FP SPE: mean={fp_spe.mean():.4f}, median={np.median(fp_spe):.4f}, "
      f"p95={np.percentile(fp_spe, 95):.4f}")
print(f"  TN SPE: mean={tn_spe.mean():.4f}, median={np.median(tn_spe):.4f}, "
      f"p95={np.percentile(tn_spe, 95):.4f}")
print(f"  TP SPE: mean={tp_spe.mean():.4f}, median={np.median(tp_spe):.4f}, "
      f"p95={np.percentile(tp_spe, 95):.4f}")

# How many FPs are just barely above threshold?
marginal_fp_mask = fp_spe < (best_thresh * 1.5)
marginal_pct = float(marginal_fp_mask.sum() / n_fp * 100)
print(f"  Marginal FPs (SPE < 1.5x threshold): {marginal_fp_mask.sum():,} ({marginal_pct:.1f}%)")

# ---------------------------------------------------------------------------
# Figure 1: SPE distribution of FPs, TNs, TPs
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Generating figures ...")

fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0, min(best_thresh * 5, np.percentile(tp_spe, 99)), 100)

ax.hist(tn_spe, bins=bins, density=True, alpha=0.5, label=f'TN (n={n_tn:,})', color='#4CAF50')
ax.hist(fp_spe, bins=bins, density=True, alpha=0.6, label=f'FP (n={n_fp:,})', color='#FF5722')
ax.hist(tp_spe, bins=bins, density=True, alpha=0.4, label=f'TP (n={len(tp_idx):,})', color='#2196F3')
ax.axvline(best_thresh, color='k', linestyle='--', linewidth=1.2, label=f'Max-F1 threshold ({best_thresh:.3f})')
ax.set_xlabel('SPE Score', fontsize=10)
ax.set_ylabel('Density', fontsize=10)
ax.set_title('SPE Distribution: False Positives vs True Negatives vs True Positives', fontsize=10)
ax.legend(fontsize=8)
ax.set_xlim(0, min(best_thresh * 5, np.percentile(tp_spe, 99)))
plt.tight_layout()
fig.savefig(OUT / 'fig_spe_fp_tn_tp.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  Saved fig_spe_fp_tn_tp.png")

# ---------------------------------------------------------------------------
# Figure 2: FP feature contribution vs TN feature contribution
# ---------------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(10, 5))

x = np.arange(46)
width = 0.35
ax2.bar(x - width/2, fp_stats['mean_fractions'], width, label='False Positives', color='#FF5722', alpha=0.8)
ax2.bar(x + width/2, tn_stats['mean_fractions'], width, label='True Negatives', color='#4CAF50', alpha=0.8)

# Highlight top-5 FP features
for fi in fp_top_idx[:5]:
    ax2.annotate(FEATURE_NAMES[fi], xy=(fi, fp_stats['mean_fractions'][fi]),
                 xytext=(fi, fp_stats['mean_fractions'][fi] + 0.02),
                 fontsize=6, ha='center', rotation=45)

ax2.set_xlabel('Feature Index', fontsize=10)
ax2.set_ylabel('Mean SPE Fraction', fontsize=10)
ax2.set_title('Per-Feature SPE Contribution: False Positives vs True Negatives', fontsize=10)
ax2.legend(fontsize=9)
ax2.set_xticks(range(0, 46, 5))
plt.tight_layout()
fig2.savefig(OUT / 'fig_fp_feature_profile.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print(f"  Saved fig_fp_feature_profile.png")

# ---------------------------------------------------------------------------
# Figure 3: FP cluster characterization (k=4)
# ---------------------------------------------------------------------------
fig3, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Panel A: cluster sizes and SPE
clusters_k4 = cluster_results[primary_k]
cluster_labels = [f"C{c}\n({clusters_k4[c]['dominant_event_type']})" for c in range(primary_k)]
cluster_sizes = [clusters_k4[c]['size'] for c in range(primary_k)]
cluster_spes = [clusters_k4[c]['mean_spe'] for c in range(primary_k)]

colors_bar = ['#FF7043', '#42A5F5', '#66BB6A', '#AB47BC']
bars = axes[0].bar(range(primary_k), cluster_sizes, color=colors_bar[:primary_k], alpha=0.85)
for i, (bar, spe_val) in enumerate(zip(bars, cluster_spes)):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(cluster_sizes)*0.02,
                 f'SPE={spe_val:.3f}', ha='center', fontsize=8)
axes[0].set_xticks(range(primary_k))
axes[0].set_xticklabels(cluster_labels, fontsize=8)
axes[0].set_ylabel('Number of FP Events', fontsize=10)
axes[0].set_title(f'FP Cluster Sizes (k={primary_k})', fontsize=10)

# Panel B: top-3 features per cluster
cluster_top_data = []
for c in range(primary_k):
    ci = clusters_k4[c]
    for rank, (fname, frac) in enumerate(zip(ci['top3_features'], ci['top3_fractions'])):
        cluster_top_data.append((c, rank, fname, frac))

bar_w = 0.2
for rank in range(3):
    vals = [clusters_k4[c]['top3_fractions'][rank] for c in range(primary_k)]
    labels_b = [clusters_k4[c]['top3_features'][rank] for c in range(primary_k)]
    x_pos = np.arange(primary_k)
    bars_r = axes[1].bar(x_pos + rank * bar_w, vals, bar_w,
                         label=f'Rank-{rank+1}',
                         color=['#2196F3', '#FF9800', '#4CAF50'][rank], alpha=0.85)
    for bi, (bar, label) in enumerate(zip(bars_r, labels_b)):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                     label, ha='center', va='bottom', fontsize=5, rotation=45)

axes[1].set_xticks(np.arange(primary_k) + bar_w)
axes[1].set_xticklabels([f'C{c}' for c in range(primary_k)], fontsize=9)
axes[1].set_ylabel('SPE Fraction', fontsize=10)
axes[1].set_title('Top-3 Contributing Features per FP Cluster', fontsize=10)
axes[1].legend(fontsize=8)

plt.tight_layout()
fig3.savefig(OUT / 'fig_fp_clusters.png', dpi=150, bbox_inches='tight')
plt.close(fig3)
print(f"  Saved fig_fp_clusters.png")

# ---------------------------------------------------------------------------
# Build JSON report
# ---------------------------------------------------------------------------
elapsed = time.time() - start_ts

# Summarize top-3 FP triggers
top3_fp_features = []
for rank, fi in enumerate(fp_top_idx[:3]):
    top3_fp_features.append({
        'rank': rank + 1,
        'feature_idx': int(fi),
        'feature_name': FEATURE_NAMES[fi],
        'fp_spe_fraction': float(fp_stats['mean_fractions'][fi]),
        'tn_spe_fraction': float(tn_stats['mean_fractions'][fi]),
        'ratio_fp_over_tn': float(fp_stats['mean_fractions'][fi] / (tn_stats['mean_fractions'][fi] + 1e-12)),
    })

report = {
    'experiment': 'False Positive Characterization at Max-F1',
    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    'elapsed_sec': round(elapsed, 1),
    'model': {
        'pca_components': 30,
        'fit_samples': 100_000,
        'seed': 42,
        'explained_variance_sum': float(pca.explained_variance_ratio_.sum()),
    },
    'threshold': {
        'max_f1': float(best_f1),
        'threshold_value': float(best_thresh),
        'fpr': float(best_fpr),
        'tpr': float(best_tpr),
    },
    'fp_summary': {
        'n_normal_test': n_normal_test,
        'n_false_positives': n_fp,
        'n_true_negatives': n_tn,
        'fp_rate_pct': float(n_fp / n_normal_test * 100),
        'fp_mean_spe': float(fp_spe.mean()),
        'fp_median_spe': float(np.median(fp_spe)),
        'tn_mean_spe': float(tn_spe.mean()),
        'tn_median_spe': float(np.median(tn_spe)),
        'marginal_fp_pct': marginal_pct,
        'fp_spe_percentiles': fp_pctls,
        'tn_spe_percentiles': tn_pctls,
    },
    'top3_fp_triggering_features': top3_fp_features,
    'all_feature_fractions': {
        'fp': [float(f) for f in fp_stats['mean_fractions']],
        'tn': [float(f) for f in tn_stats['mean_fractions']],
    },
    'z_score_analysis': {
        'top10': [
            {
                'feature_idx': int(fi),
                'feature_name': FEATURE_NAMES[fi],
                'z_score': float(z_scores[fi]),
                'fp_mean_scaled': float(fp_stats['mean_scaled'][fi]),
                'tn_mean_scaled': float(tn_stats['mean_scaled'][fi]),
            }
            for fi in z_top_idx
        ]
    },
    'event_type_breakdown': {
        'fp': fp_etype_dist,
        'tn': tn_etype_dist,
        'fp_sample_size': len(fp_sample),
        'tn_sample_size': len(tn_sample),
    },
    'query_type_breakdown': {
        'fp': fp_qtype_dist,
        'tn': tn_qtype_dist,
    },
    'temporal': {
        'fp_business_hours_pct': fp_bizhours_pct,
        'tn_business_hours_pct': tn_bizhours_pct,
        'fp_offhours_pct': fp_offhours_pct,
        'tn_offhours_pct': tn_offhours_pct,
        'fp_mean_events_per_min': float(fp_epm.mean()),
        'tn_mean_events_per_min': float(tn_epm.mean()),
        'fp_mean_time_since_last': float(fp_tsl.mean()),
        'tn_mean_time_since_last': float(tn_tsl.mean()),
    },
    'clustering': {
        'inertias': {str(k): v for k, v in inertias.items()},
        'primary_k': primary_k,
        'clusters': {str(k): v for k, v in cluster_results[primary_k].items()},
    },
    'feature_names': FEATURE_NAMES,
}

report_path = OUT / 'fp_analysis_report.json'
with open(report_path, 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[{time.strftime('%H:%M:%S')}] Report saved -> {report_path}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("FALSE POSITIVE ANALYSIS SUMMARY")
print("=" * 70)
print(f"\nMax-F1 threshold: {best_thresh:.4f}  (F1={best_f1:.4f}, FPR={best_fpr:.4f})")
print(f"False Positives:  {n_fp:,} / {n_normal_test:,} normal events ({n_fp/n_normal_test*100:.2f}%)")
print(f"\nTop-3 FP-triggering features:")
for item in top3_fp_features:
    print(f"  {item['rank']}. {item['feature_name']:25s} "
          f"FP_frac={item['fp_spe_fraction']:.4f}  "
          f"TN_frac={item['tn_spe_fraction']:.4f}  "
          f"({item['ratio_fp_over_tn']:.1f}x over-represented)")
print(f"\nFP cluster summary (k={primary_k}):")
for c in range(primary_k):
    ci = clusters_k4[c]
    print(f"  C{c}: {ci['size']:>6,} events ({ci['pct_of_fp']:.1f}%)  "
          f"etype={ci['dominant_event_type']:15s}  qtype={ci['dominant_query_type']:8s}  "
          f"biz_hrs={ci['business_hours_frac']:.0%}  top_feat={ci['top3_features'][0]}")
print(f"\nMarginal FPs (within 1.5x threshold): {marginal_pct:.1f}%")
print(f"FPs during off-hours: {fp_offhours_pct:.1f}% (vs TN off-hours: {tn_offhours_pct:.1f}%)")
print(f"\nTotal elapsed: {elapsed:.1f}s ({elapsed/60:.1f} min)")
print(f"Output dir: {OUT}")
