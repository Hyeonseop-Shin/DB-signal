#!/usr/bin/env python3
"""PSM (eBay Pooled Server Metrics) — Cross-domain validation for RAID 2026.

Dataset: 25-dim server metrics, KDD 2021.
  Train: 132,481 rows  Test: 87,841 rows  Labels: binary (27.8% anomalous)

Pipeline mirrors SMD evaluation (run_smd_all.py):
  1. PCA+SPE with k-sweep (k=3,5,7,10,15,20)
  2. Baselines: IsolationForest, OneClassSVM
  3. Plots: AUC/PA-F1 comparison + score timeline
"""

import sys, os, json, time, warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = Path('/tmp/RANSynCoders/data')
RESULTS_DIR = Path('/workspace/dbsignal/paper_rebuttal/results/psm')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


# ── Helpers ────────────────────────────────────────────────────────────────

def find_contiguous_segments(y_true):
    """Return list of (start, end) index pairs for contiguous anomaly runs."""
    segments = []
    in_seg = False
    start = 0
    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_seg:
            start = i
            in_seg = True
        elif y_true[i] == 0 and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(y_true)))
    return segments


def point_adjust_f1(y_true, y_pred):
    """PA-F1: if ANY point in a contiguous anomaly segment is detected,
    mark ALL points in that segment as detected.
    Mirrors OmniAnomaly eval protocol."""
    adjusted = y_pred.copy().astype(int)
    segments = find_contiguous_segments(y_true)
    for start, end in segments:
        if adjusted[start:end].any():
            adjusted[start:end] = 1
    tp = (adjusted & y_true).sum()
    precision = tp / adjusted.sum() if adjusted.sum() > 0 else 0.0
    recall = tp / y_true.sum() if y_true.sum() > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return f1, precision, recall


def best_pa_f1_threshold(y_true, scores, n_thresholds=200):
    """Sweep percentile thresholds to find best PA-F1."""
    thresholds = np.percentile(scores, np.linspace(90, 100, n_thresholds))
    best_f1, best_thr = 0.0, thresholds[0]
    for thr in thresholds:
        preds = (scores > thr).astype(int)
        f1, _, _ = point_adjust_f1(y_true, preds)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_f1, best_thr


def best_raw_f1_threshold(y_true, scores, n_thresholds=200):
    """Best F1 WITHOUT point-adjust (honest metric)."""
    thresholds = np.percentile(scores, np.linspace(90, 100, n_thresholds))
    best_f1 = 0.0
    for thr in thresholds:
        preds = (scores > thr).astype(int)
        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        fn = ((preds == 0) & (y_true == 1)).sum()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


def tpr_at_fpr(y_true, scores, target_fpr=0.01):
    """TPR at FPR=1%."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    # find smallest fpr >= target_fpr
    idx = np.searchsorted(fpr, target_fpr)
    if idx >= len(tpr):
        return float(tpr[-1])
    return float(tpr[idx])


def pca_spe_scores(train_scaled, test_scaled, k):
    """Fit PCA on train, return per-point SPE (mean squared reconstruction error) on test."""
    pca = PCA(n_components=k, random_state=42)
    pca.fit(train_scaled)
    recon = pca.inverse_transform(pca.transform(test_scaled))
    spe = np.mean((test_scaled - recon) ** 2, axis=1)
    return spe


# ── Data Loading ───────────────────────────────────────────────────────────

def load_data():
    print("Loading data...")
    t0 = time.time()

    train_df = pd.read_csv(DATA_DIR / 'train.csv')
    test_df = pd.read_csv(DATA_DIR / 'test.csv')
    label_df = pd.read_csv(DATA_DIR / 'test_label.csv')

    print(f"  train shape: {train_df.shape}  NaN: {train_df.isna().sum().sum()}")
    print(f"  test shape:  {test_df.shape}  NaN: {test_df.isna().sum().sum()}")
    print(f"  label cols:  {label_df.columns.tolist()}")

    # Drop timestamp column (first column)
    train_df = train_df.drop(columns=[train_df.columns[0]])
    test_df = test_df.drop(columns=[test_df.columns[0]])

    # Fill NaN: forward fill then fill remaining with 0
    train_df = train_df.ffill().fillna(0)
    test_df = test_df.ffill().fillna(0)

    # Labels: second column is 'label'
    y_true = label_df['label'].values.astype(int)

    train = train_df.values.astype(np.float64)
    test = test_df.values.astype(np.float64)

    anomaly_rate = y_true.mean()
    print(f"  anomaly_rate: {anomaly_rate:.4f}  ({y_true.sum()} / {len(y_true)} pts)")
    print(f"  n_features: {train.shape[1]}")
    print(f"  Loaded in {time.time() - t0:.1f}s")

    return train, test, y_true


# ── Step 1: PCA + SPE ──────────────────────────────────────────────────────

def step1_pca_spe(train, test, y_true):
    print("\n" + "=" * 70)
    print("STEP 1: PCA + SPE (k-sweep)")
    print("=" * 70)
    t0 = time.time()

    ks = [3, 5, 7, 10, 15, 20]
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train)
    test_s = scaler.transform(test)

    k_results = {}
    best_auc, best_k, best_spe = 0.0, ks[0], None

    for k in ks:
        k_use = min(k, train_s.shape[1] - 1)
        spe = pca_spe_scores(train_s, test_s, k_use)
        try:
            auc = roc_auc_score(y_true, spe)
        except ValueError:
            auc = 0.5
        pa_f1, _ = best_pa_f1_threshold(y_true, spe)
        raw_f1 = best_raw_f1_threshold(y_true, spe)
        tpr1 = tpr_at_fpr(y_true, spe, target_fpr=0.01)
        k_results[k] = {
            "auc": round(auc, 4),
            "pa_f1": round(pa_f1, 4),
            "raw_f1": round(raw_f1, 4),
            "tpr_at_fpr1pct": round(tpr1, 4),
        }
        print(f"  k={k_use:2d}  AUC={auc:.4f}  PA-F1={pa_f1:.4f}  raw-F1={raw_f1:.4f}  TPR@FPR1%={tpr1:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_k = k_use
            best_spe = spe

    pa_f1_best, best_thr = best_pa_f1_threshold(y_true, best_spe)
    pa_f1_prec, pa_f1_rec = 0.0, 0.0
    preds_best = (best_spe > best_thr).astype(int)
    _, pa_f1_prec, pa_f1_rec = point_adjust_f1(y_true, preds_best)
    raw_f1_best = best_raw_f1_threshold(y_true, best_spe)
    tpr1_best = tpr_at_fpr(y_true, best_spe, target_fpr=0.01)

    result = {
        "best_k": best_k,
        "auc": round(best_auc, 4),
        "pa_f1": round(pa_f1_best, 4),
        "pa_f1_precision": round(pa_f1_prec, 4),
        "pa_f1_recall": round(pa_f1_rec, 4),
        "raw_f1": round(raw_f1_best, 4),
        "tpr_at_fpr1pct": round(tpr1_best, 4),
        "k_sweep": k_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\n  >> PCA+SPE best: k={best_k}  AUC={best_auc:.4f}  PA-F1={pa_f1_best:.4f}  "
          f"raw-F1={raw_f1_best:.4f}  TPR@FPR1%={tpr1_best:.4f}  ({result['elapsed_sec']}s)")
    return result, best_spe, best_k, scaler


# ── Step 2: Baselines ──────────────────────────────────────────────────────

def step2_baselines(train, test, y_true):
    print("\n" + "=" * 70)
    print("STEP 2: Baselines (IsolationForest, OneClassSVM)")
    print("=" * 70)
    t0 = time.time()

    OCSVM_MAX_TRAIN = 50000
    scaler = StandardScaler()
    train_s = scaler.fit_transform(train)
    test_s = scaler.transform(test)

    # -- Isolation Forest --
    print("  IsolationForest ... ", end="", flush=True)
    t_if = time.time()
    iso = IsolationForest(n_estimators=100, contamination='auto', random_state=42, n_jobs=-1)
    iso.fit(train_s)
    if_scores = -iso.score_samples(test_s)
    try:
        if_auc = roc_auc_score(y_true, if_scores)
    except ValueError:
        if_auc = 0.5
    if_pa_f1, _ = best_pa_f1_threshold(y_true, if_scores)
    if_raw_f1 = best_raw_f1_threshold(y_true, if_scores)
    if_tpr1 = tpr_at_fpr(y_true, if_scores, target_fpr=0.01)
    print(f"AUC={if_auc:.4f}  PA-F1={if_pa_f1:.4f}  raw-F1={if_raw_f1:.4f}  ({time.time()-t_if:.1f}s)")

    # -- OneClassSVM (subsample if > 50K rows) --
    print("  OneClassSVM ... ", end="", flush=True)
    t_svm = time.time()
    train_svm = train_s
    if len(train_s) > OCSVM_MAX_TRAIN:
        rng = np.random.RandomState(42)
        idx_sample = rng.choice(len(train_s), OCSVM_MAX_TRAIN, replace=False)
        train_svm = train_s[idx_sample]
        print(f"(subsample {OCSVM_MAX_TRAIN}) ... ", end="", flush=True)
    ocsvm = OneClassSVM(kernel='rbf', nu=0.05)
    ocsvm.fit(train_svm)
    svm_scores = -ocsvm.score_samples(test_s)
    try:
        svm_auc = roc_auc_score(y_true, svm_scores)
    except ValueError:
        svm_auc = 0.5
    svm_pa_f1, _ = best_pa_f1_threshold(y_true, svm_scores)
    svm_raw_f1 = best_raw_f1_threshold(y_true, svm_scores)
    svm_tpr1 = tpr_at_fpr(y_true, svm_scores, target_fpr=0.01)
    print(f"AUC={svm_auc:.4f}  PA-F1={svm_pa_f1:.4f}  raw-F1={svm_raw_f1:.4f}  ({time.time()-t_svm:.1f}s)")

    result = {
        "isolation_forest": {
            "auc": round(if_auc, 4),
            "pa_f1": round(if_pa_f1, 4),
            "raw_f1": round(if_raw_f1, 4),
            "tpr_at_fpr1pct": round(if_tpr1, 4),
        },
        "one_class_svm": {
            "auc": round(svm_auc, 4),
            "pa_f1": round(svm_pa_f1, 4),
            "raw_f1": round(svm_raw_f1, 4),
            "tpr_at_fpr1pct": round(svm_tpr1, 4),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"\n  >> Baselines done ({result['elapsed_sec']}s)")
    return result, if_scores, svm_scores


# ── Step 3: Plots ──────────────────────────────────────────────────────────

def step3_plots(y_true, pca_spe_scores_arr, if_scores, svm_scores,
                pca_result, baseline_result):
    print("\n" + "=" * 70)
    print("STEP 3: Plots")
    print("=" * 70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # ── Plot 1: AUC and PA-F1 comparison bar chart ─────────────────────
    methods = {
        "PCA+SPE\n(ours)": {
            "auc": pca_result["auc"],
            "pa_f1": pca_result["pa_f1"],
            "raw_f1": pca_result["raw_f1"],
        },
        "Isolation\nForest": {
            "auc": baseline_result["isolation_forest"]["auc"],
            "pa_f1": baseline_result["isolation_forest"]["pa_f1"],
            "raw_f1": baseline_result["isolation_forest"]["raw_f1"],
        },
        "OneClass\nSVM": {
            "auc": baseline_result["one_class_svm"]["auc"],
            "pa_f1": baseline_result["one_class_svm"]["pa_f1"],
            "raw_f1": baseline_result["one_class_svm"]["raw_f1"],
        },
    }
    # Published baselines (literature)
    published = {
        "OmniAnomaly\n(KDD21)": {"pa_f1": 0.98},
        "USAD\n(KDD20)": {"pa_f1": 0.97},
        "Anomaly\nTransformer": {"pa_f1": 0.98},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: AUC-ROC
    ax = axes[0]
    names = list(methods.keys())
    aucs = [methods[n]["auc"] for n in names]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    bars = ax.bar(names, aucs, color=colors, edgecolor='white', linewidth=1.2)
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUC-ROC", fontsize=12)
    ax.set_title("PSM — AUC-ROC", fontsize=13)
    ax.axhline(0.5, color='grey', linestyle='--', alpha=0.4, linewidth=0.8)

    # Right: PA-F1 including published refs
    ax = axes[1]
    all_names = list(methods.keys()) + list(published.keys())
    pa_f1s = [methods[n]["pa_f1"] for n in methods] + [published[n]["pa_f1"] for n in published]
    bar_colors = ["#4C72B0", "#DD8452", "#55A868"] + ["#C44E52", "#8172B2", "#937860"]
    hatches = ["", "", "", "//", "//", "//"]
    bars = ax.bar(all_names, pa_f1s, color=bar_colors, hatch=hatches,
                  edgecolor='white', linewidth=1.2)
    for bar, val in zip(bars, pa_f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("PA-F1", fontsize=12)
    ax.set_title("PSM — PA-F1 (hatched = published baselines)", fontsize=13)
    ax.axhline(0.5, color='grey', linestyle='--', alpha=0.4, linewidth=0.8)

    plt.suptitle("PSM Cross-Domain Validation (eBay, KDD 2021)", fontsize=14, y=1.01)
    plt.tight_layout()
    out1 = RESULTS_DIR / "fig_psm_results.png"
    plt.savefig(out1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out1}")

    # ── Plot 2: Score timeline with anomaly regions ────────────────────
    # Use a representative 8000-point window for readability
    N_SHOW = 8000
    n_test = len(y_true)
    # Find a region that contains anomalies for the window
    anom_indices = np.where(y_true == 1)[0]
    if len(anom_indices) > 0:
        # Start window 500 pts before first anomaly cluster
        win_start = max(0, anom_indices[0] - 500)
        win_end = min(n_test, win_start + N_SHOW)
    else:
        win_start, win_end = 0, min(N_SHOW, n_test)

    sl = slice(win_start, win_end)
    t_axis = np.arange(win_start, win_end)

    # Normalize scores for display
    def norm01(s):
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo + 1e-12)

    pca_n = norm01(pca_spe_scores_arr[sl])
    if_n = norm01(if_scores[sl])
    svm_n = norm01(svm_scores[sl])
    labels_sl = y_true[sl]

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    score_data = [
        (pca_n, "#4C72B0", f"PCA+SPE (k={pca_result['best_k']})  AUC={pca_result['auc']:.3f}  PA-F1={pca_result['pa_f1']:.3f}"),
        (if_n,  "#DD8452", f"Isolation Forest  AUC={baseline_result['isolation_forest']['auc']:.3f}  PA-F1={baseline_result['isolation_forest']['pa_f1']:.3f}"),
        (svm_n, "#55A868", f"OneClass SVM  AUC={baseline_result['one_class_svm']['auc']:.3f}  PA-F1={baseline_result['one_class_svm']['pa_f1']:.3f}"),
    ]
    for ax, (sc, col, title) in zip(axes, score_data):
        ax.plot(t_axis, sc, color=col, linewidth=0.7, alpha=0.85)
        # Shade anomaly regions
        segs = find_contiguous_segments(labels_sl)
        for s, e in segs:
            ax.axvspan(t_axis[s], t_axis[min(e, len(t_axis)-1)], alpha=0.2, color='red')
        ax.set_ylabel("Norm. Score", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.05, 1.15)

    axes[-1].set_xlabel("Time (min)", fontsize=10)
    fig.suptitle(f"PSM Score Timeline (window {win_start}–{win_end}, red = anomaly)",
                 fontsize=12)
    plt.tight_layout()
    out2 = RESULTS_DIR / "fig_psm_scores.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out2}")


# ── Summary + JSON report ──────────────────────────────────────────────────

def save_report(pca_result, baseline_result, y_true, elapsed_total):
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Published baselines for context
    published_baselines = {
        "OmniAnomaly_KDD21": {"pa_f1": 0.98, "note": "point-adjust inflated on PSM"},
        "USAD_KDD20": {"pa_f1": 0.97, "note": "point-adjust inflated on PSM"},
        "AnomalyTransformer_ICLR22": {"pa_f1": 0.98, "note": "point-adjust inflated on PSM"},
    }

    report = {
        "dataset": "PSM (eBay Pooled Server Metrics, KDD 2021)",
        "n_train": 132481,
        "n_test": 87841,
        "n_features": 25,
        "anomaly_rate": round(float(y_true.mean()), 4),
        "n_anomalies": int(y_true.sum()),
        "methods": {
            "PCA_SPE": {
                "auc": pca_result["auc"],
                "pa_f1": pca_result["pa_f1"],
                "pa_f1_precision": pca_result["pa_f1_precision"],
                "pa_f1_recall": pca_result["pa_f1_recall"],
                "raw_f1": pca_result["raw_f1"],
                "tpr_at_fpr1pct": pca_result["tpr_at_fpr1pct"],
                "best_k": pca_result["best_k"],
                "k_sweep": pca_result["k_sweep"],
            },
            "IsolationForest": baseline_result["isolation_forest"],
            "OneClassSVM": baseline_result["one_class_svm"],
        },
        "published_baselines_for_comparison": published_baselines,
        "note_pa_f1_inflation": (
            "PSM has long contiguous anomaly segments (~avg segment length "
            + str(round(float(y_true.sum()) / max(1, len(find_contiguous_segments(y_true))), 1))
            + " pts). PA-F1 is significantly inflated vs raw F1."
        ),
        "total_elapsed_sec": round(elapsed_total, 1),
    }

    # Compute segment stats
    segs = find_contiguous_segments(y_true)
    seg_lengths = [e - s for s, e in segs]
    report["anomaly_segment_stats"] = {
        "n_segments": len(segs),
        "mean_length": round(float(np.mean(seg_lengths)), 1) if seg_lengths else 0,
        "median_length": round(float(np.median(seg_lengths)), 1) if seg_lengths else 0,
        "max_length": int(max(seg_lengths)) if seg_lengths else 0,
    }

    out = RESULTS_DIR / "psm_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved: {out}")

    # Print comparison table
    print(f"\n{'Method':<26} {'AUC':>8} {'PA-F1':>8} {'raw-F1':>8} {'TPR@FPR1%':>10}")
    print("-" * 64)
    for name, m in report["methods"].items():
        print(f"{name:<26} {m['auc']:>8.4f} {m['pa_f1']:>8.4f} {m['raw_f1']:>8.4f} {m['tpr_at_fpr1pct']:>10.4f}")
    print("-" * 64)
    for name, m in published_baselines.items():
        print(f"{name + ' (ref)':<26} {'   -':>8} {m['pa_f1']:>8.4f} {'   -':>8} {'   -':>10}")

    print(f"\n  Segment stats: {report['anomaly_segment_stats']}")
    print(f"  {report['note_pa_f1_inflation']}")

    return report


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    total_t0 = time.time()
    print("PSM Cross-Domain Validation — DBSignal / RAID 2026")
    print(f"Results dir: {RESULTS_DIR}")
    print("=" * 70)

    # Load data
    train, test, y_true = load_data()

    # Step 1: PCA+SPE
    pca_result, spe_scores, best_k, scaler = step1_pca_spe(train, test, y_true)

    # Step 2: Baselines
    baseline_result, if_scores, svm_scores = step2_baselines(train, test, y_true)

    # Step 3: Plots
    step3_plots(y_true, spe_scores, if_scores, svm_scores, pca_result, baseline_result)

    # Save report
    elapsed = time.time() - total_t0
    save_report(pca_result, baseline_result, y_true, elapsed)

    print(f"\n{'=' * 70}")
    print(f"ALL DONE in {elapsed / 60:.1f} minutes ({elapsed:.0f}s)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
