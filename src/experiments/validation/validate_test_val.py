"""Validation experiments: Test/Val evaluation and threshold optimization.

Task 1: Sweep PCA k values, evaluate on train/val/test splits (SPE, T², combined).
Task 2: Threshold optimization on val → apply to test.
Outputs: results/validation/
"""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

import common

OUT_DIR = common.RESULTS_DIR / 'validation'
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = common.DATA_DIR / 'features_v3'

# Label 0 = Normal; 1..14 = attack techniques (in order from metadata)
LABEL_NAMES = {
    0: 'Normal',
    1: 'T1190',
    2: 'T1110',
    3: 'T1078',
    4: 'T1059.004',
    5: 'T1136',
    6: 'T1098',
    7: 'T1546',
    8: 'T1213',
    9: 'T1005',
    10: 'T1029',
    11: 'T1041',
    12: 'T1486',
    13: 'T1485',
    14: 'T1070',
}

K_VALUES = [2, 3, 5, 8, 10, 15, 20, 25, 30, 35]
BATCH_SIZE = 500_000
TRAIN_NORMAL_SAMPLE = 100_000
SEED = 42


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_split(split: str):
    """Load features + anomaly labels for a split via mmap."""
    feats = np.load(DATA_DIR / f'{split}_features.npy', mmap_mode='r')
    anom = np.load(DATA_DIR / f'{split}_anomaly_labels.npy')
    return feats, anom


def sample_train_normal(feats, labels, n=TRAIN_NORMAL_SAMPLE, seed=SEED):
    """Return a dense array of n normal events from train."""
    normal_idx = np.where(labels == 0)[0]
    rng = np.random.RandomState(seed)
    idx = rng.choice(normal_idx, min(n, len(normal_idx)), replace=False)
    idx.sort()
    return np.array(feats[idx], dtype=np.float64)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def compute_scores_batched(feats, scaler, pca, batch_size=BATCH_SIZE):
    """Return (spe, t2) arrays for all events in feats (mmap-safe)."""
    n = len(feats)
    spe = np.zeros(n, dtype=np.float64)
    t2 = np.zeros(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = np.array(feats[start:end], dtype=np.float64)
        scaled = scaler.transform(batch)
        proj = pca.transform(scaled)          # (batch, k)
        recon = pca.inverse_transform(proj)   # (batch, d)
        spe[start:end] = np.mean((scaled - recon) ** 2, axis=1)
        # T² = sum of squared scores / eigenvalue (Mahalanobis in PC space)
        t2[start:end] = np.sum(proj ** 2 / (pca.explained_variance_ + 1e-12), axis=1)

    return spe, t2


def tpr_at_fpr(y_true, scores, fpr_target):
    """Compute TPR at given FPR using ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    # Find first fpr >= fpr_target
    idx = np.searchsorted(fpr, fpr_target)
    if idx >= len(tpr):
        return float(tpr[-1])
    return float(tpr[idx])


def evaluate_scores(y_true, spe, t2):
    """Return dict of metrics for a set of scores."""
    combined = spe + t2  # simple additive combination

    result = {}
    for name, scores in [('spe', spe), ('t2', t2), ('combined', combined)]:
        try:
            auc = float(roc_auc_score(y_true, scores))
        except Exception:
            auc = 0.5
        result[f'auc_{name}'] = auc

    # TPR at FPR targets using SPE (primary score)
    for fpr_target, label in [(0.001, '001'), (0.01, '01'), (0.05, '05')]:
        result[f'tpr_at_fpr_{label}'] = tpr_at_fpr(y_true, spe, fpr_target)

    return result


# ---------------------------------------------------------------------------
# Task 1: Sweep k, evaluate on all splits
# ---------------------------------------------------------------------------

def task1_sweep_k():
    print('=' * 70)
    print('Task 1: PCA k sweep on train / val / test')
    print('=' * 70)

    # Load all splits
    print('Loading features (mmap)...')
    train_feats, train_labels = load_split('train')
    val_feats, val_labels = load_split('val')
    test_feats, test_labels = load_split('test')

    # Fit scaler on train normal sample
    print(f'Fitting scaler on {TRAIN_NORMAL_SAMPLE} normal train events...')
    train_normal = sample_train_normal(train_feats, train_labels)
    scaler = StandardScaler()
    scaler.fit(train_normal)

    results = []  # list of dicts

    for k in K_VALUES:
        print(f'\n  k={k}')
        # Fit PCA on train normal (already scaled)
        normal_scaled = scaler.transform(train_normal)
        pca = PCA(n_components=k, random_state=SEED)
        pca.fit(normal_scaled)

        for split, feats, labels in [
            ('train', train_feats, train_labels),
            ('val', val_feats, val_labels),
            ('test', test_feats, test_labels),
        ]:
            t0 = time.time()
            spe, t2 = compute_scores_batched(feats, scaler, pca)
            metrics = evaluate_scores(labels, spe, t2)
            elapsed = time.time() - t0
            row = {'k': k, 'split': split, **metrics}
            results.append(row)
            print(
                f'    {split}: AUC_spe={metrics["auc_spe"]:.4f}  '
                f'AUC_t2={metrics["auc_t2"]:.4f}  '
                f'AUC_combined={metrics["auc_combined"]:.4f}  '
                f'({elapsed:.1f}s)'
            )

    return results, scaler


# ---------------------------------------------------------------------------
# Task 2: Threshold optimization
# ---------------------------------------------------------------------------

def task2_threshold_opt(scaler, best_k, val_labels, test_labels, test_multi_labels):
    print('\n' + '=' * 70)
    print(f'Task 2: Threshold optimization (k={best_k})')
    print('=' * 70)

    val_feats, _ = load_split('val')
    test_feats, _ = load_split('test')

    normal_train = sample_train_normal(
        np.load(DATA_DIR / 'train_features.npy', mmap_mode='r'),
        np.load(DATA_DIR / 'train_anomaly_labels.npy'),
    )
    normal_scaled = scaler.transform(normal_train)
    pca = PCA(n_components=best_k, random_state=SEED)
    pca.fit(normal_scaled)

    print('Scoring val set...')
    val_spe, val_t2 = compute_scores_batched(val_feats, scaler, pca)
    print('Scoring test set...')
    test_spe, test_t2 = compute_scores_batched(test_feats, scaler, pca)

    # --- PR curves ---
    val_pr_precision, val_pr_recall, val_pr_thresholds = precision_recall_curve(val_labels, val_spe)
    test_pr_precision, test_pr_recall, test_pr_thresholds = precision_recall_curve(test_labels, test_spe)

    val_pr_auc = float(average_precision_score(val_labels, val_spe))
    test_pr_auc = float(average_precision_score(test_labels, test_spe))
    print(f'  PR-AUC: val={val_pr_auc:.4f}, test={test_pr_auc:.4f}')

    # --- ROC curves ---
    val_fpr_arr, val_tpr_arr, val_thresholds = roc_curve(val_labels, val_spe)
    test_fpr_arr, test_tpr_arr, test_thresholds = roc_curve(test_labels, test_spe)

    # Threshold sweep on val: find optimal by F1, TPR@FPR<=1%, TPR@FPR<=5%
    # Use PR curve data for vectorized F1 (avoids slow per-threshold f1_score loop)

    # F1 maximization on val — vectorized from precision_recall_curve output
    # precision_recall_curve returns arrays aligned to val_pr_thresholds
    pr_p = val_pr_precision[:-1]  # exclude final point (recall=0, no threshold)
    pr_r = val_pr_recall[:-1]
    denom = pr_p + pr_r
    val_f1_scores = np.where(denom > 0, 2 * pr_p * pr_r / denom, 0.0)
    best_f1_idx = np.argmax(val_f1_scores)
    thr_max_f1 = float(val_pr_thresholds[best_f1_idx])

    # TPR @ FPR <= 1% on val
    fpr1_mask = val_fpr_arr <= 0.01
    thr_fpr1_idx = np.argmax(val_tpr_arr[fpr1_mask])
    thr_fpr1_val = float(val_thresholds[fpr1_mask][thr_fpr1_idx]) if fpr1_mask.any() else float(val_thresholds[-1])

    # TPR @ FPR <= 5% on val
    fpr5_mask = val_fpr_arr <= 0.05
    thr_fpr5_idx = np.argmax(val_tpr_arr[fpr5_mask])
    thr_fpr5_val = float(val_thresholds[fpr5_mask][thr_fpr5_idx]) if fpr5_mask.any() else float(val_thresholds[-1])

    optimal_thresholds = {
        'max_f1': thr_max_f1,
        'max_tpr_fpr1': thr_fpr1_val,
        'max_tpr_fpr5': thr_fpr5_val,
    }

    def apply_threshold(spe, labels, thr, name):
        preds = (spe >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (labels == 1)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        tn = int(np.sum((preds == 0) & (labels == 0)))
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        f1 = f1_score(labels, preds, zero_division=0)
        return {'threshold': thr, 'tpr': float(tpr), 'fpr': float(fpr), 'f1': float(f1),
                'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn}

    threshold_results = {}
    for opt_name, thr in optimal_thresholds.items():
        val_res = apply_threshold(val_spe, val_labels, thr, 'val')
        test_res = apply_threshold(test_spe, test_labels, thr, 'test')
        threshold_results[opt_name] = {'threshold': thr, 'val': val_res, 'test': test_res}
        print(
            f'  [{opt_name}] thr={thr:.4f} '
            f'val: TPR={val_res["tpr"]:.4f} FPR={val_res["fpr"]:.4f} F1={val_res["f1"]:.4f} | '
            f'test: TPR={test_res["tpr"]:.4f} FPR={test_res["fpr"]:.4f} F1={test_res["f1"]:.4f}'
        )

    # --- Per-attack-type detection on test ---
    best_thr = optimal_thresholds['max_f1']
    test_preds = (test_spe >= best_thr).astype(int)

    per_attack = {}
    for label_id, tech_name in LABEL_NAMES.items():
        mask = test_multi_labels == label_id
        if mask.sum() == 0:
            continue
        count = int(mask.sum())
        detected = int(test_preds[mask].sum())
        detection_rate = detected / count
        per_attack[tech_name] = {
            'label_id': label_id,
            'count': count,
            'detected': detected,
            'detection_rate': float(detection_rate),
        }
        print(f'  [{tech_name:12s}] n={count:7d}, detected={detected:7d} ({detection_rate:.1%})')

    return {
        'best_k': best_k,
        'val_pr_auc': val_pr_auc,
        'test_pr_auc': test_pr_auc,
        'optimal_thresholds': threshold_results,
        'per_attack_detection': per_attack,
        # arrays for plotting
        '_val_fpr': val_fpr_arr,
        '_val_tpr': val_tpr_arr,
        '_test_fpr': test_fpr_arr,
        '_test_tpr': test_tpr_arr,
        '_val_pr_precision': val_pr_precision,
        '_val_pr_recall': val_pr_recall,
        '_test_pr_precision': test_pr_precision,
        '_test_pr_recall': test_pr_recall,
        '_optimal_thresholds': optimal_thresholds,
        '_val_spe': val_spe,
        '_test_spe': test_spe,
        '_val_labels': val_labels,
        '_test_labels': test_labels,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_auc_by_k(sweep_results, out_path):
    """Line plot: AUC vs k for each split."""
    import pandas as pd
    df = pd.DataFrame(sweep_results)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = {'train': '#2196F3', 'val': '#FF9800', 'test': '#4CAF50'}
    markers = {'train': 'o', 'val': 's', 'test': '^'}

    for ax, score_type in zip(axes, ['auc_spe', 'auc_t2', 'auc_combined']):
        for split in ['train', 'val', 'test']:
            sub = df[df['split'] == split].sort_values('k')
            ax.plot(
                sub['k'], sub[score_type],
                label=split, color=colors[split], marker=markers[split],
                linewidth=2, markersize=6,
            )
        ax.axhline(y=0.937, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label='V3 baseline (0.937)')
        ax.set_xlabel('PCA k')
        ax.set_ylabel('AUC')
        ax.set_title(score_type.replace('auc_', 'AUC ').upper())
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.5, 1.0)

    plt.suptitle('AUC vs PCA k – Train / Val / Test Splits', fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')


def plot_threshold_optimization(task2, out_path):
    """ROC curves with optimal threshold points marked + PR curves."""
    val_fpr = task2['_val_fpr']
    val_tpr = task2['_val_tpr']
    test_fpr = task2['_test_fpr']
    test_tpr = task2['_test_tpr']
    val_pr_p = task2['_val_pr_precision']
    val_pr_r = task2['_val_pr_recall']
    test_pr_p = task2['_test_pr_precision']
    test_pr_r = task2['_test_pr_recall']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC plot
    ax = axes[0]
    ax.plot(val_fpr, val_tpr, label=f'Val ROC (AUC={roc_auc_score(task2["_val_labels"], task2["_val_spe"]):.4f})',
            color='#FF9800', linewidth=2)
    ax.plot(test_fpr, test_tpr, label=f'Test ROC (AUC={roc_auc_score(task2["_test_labels"], task2["_test_spe"]):.4f})',
            color='#4CAF50', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, linewidth=1)

    # Mark optimal points on test
    opt_colors = {'max_f1': 'red', 'max_tpr_fpr1': 'purple', 'max_tpr_fpr5': 'blue'}
    opt_labels = {'max_f1': 'Max F1', 'max_tpr_fpr1': 'Max TPR@FPR≤1%', 'max_tpr_fpr5': 'Max TPR@FPR≤5%'}
    for opt_name, color in opt_colors.items():
        r = task2['optimal_thresholds'][opt_name]['test']
        ax.scatter(r['fpr'], r['tpr'], c=color, s=80, zorder=5,
                   label=f'{opt_labels[opt_name]} (test): TPR={r["tpr"]:.3f}')

    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.set_title('ROC Curve – Val & Test')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # PR plot
    ax = axes[1]
    ax.plot(val_pr_r, val_pr_p, label=f'Val PR (AP={task2["val_pr_auc"]:.4f})',
            color='#FF9800', linewidth=2)
    ax.plot(test_pr_r, test_pr_p, label=f'Test PR (AP={task2["test_pr_auc"]:.4f})',
            color='#4CAF50', linewidth=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve – Val & Test')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Threshold Optimization', fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')


def plot_per_attack_detection(per_attack, out_path):
    """Bar chart of detection rate per attack type (test set)."""
    attack_only = {k: v for k, v in per_attack.items() if k != 'Normal'}
    if not attack_only:
        return

    names = list(attack_only.keys())
    rates = [v['detection_rate'] for v in attack_only.values()]
    counts = [v['count'] for v in attack_only.values()]

    # Sort by detection rate
    order = np.argsort(rates)[::-1]
    names = [names[i] for i in order]
    rates = [rates[i] for i in order]
    counts = [counts[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#4CAF50' if r >= 0.8 else ('#FF9800' if r >= 0.5 else '#F44336') for r in rates]
    bars = ax.barh(range(len(names)), rates, color=colors)

    # Annotate with count
    for i, (r, cnt) in enumerate(zip(rates, counts)):
        ax.text(min(r + 0.01, 1.0), i, f'{r:.1%} (n={cnt:,})', va='center', fontsize=9)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Detection Rate')
    ax.set_xlim(0, 1.2)
    ax.set_title('Per-Attack-Type Detection Rate (Test Set, Max-F1 Threshold)')
    ax.axvline(x=0.5, color='orange', linestyle='--', alpha=0.6, linewidth=1)
    ax.axvline(x=0.8, color='green', linestyle='--', alpha=0.6, linewidth=1)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()

    # ---- Task 1 ----
    sweep_results, scaler = task1_sweep_k()

    # Determine best k from val AUC_SPE
    import pandas as pd
    df = pd.DataFrame(sweep_results)
    val_df = df[df['split'] == 'val']
    best_k = int(val_df.loc[val_df['auc_spe'].idxmax(), 'k'])
    print(f'\nBest k by val AUC_SPE: {best_k}')

    # Save full sweep results
    sweep_path = OUT_DIR / 'val_test_evaluation.json'
    common.save_report({'k_sweep': sweep_results}, sweep_path)

    # ---- Task 2 ----
    val_feats, val_labels = load_split('val')
    test_feats, test_labels = load_split('test')
    test_multi_labels = np.load(DATA_DIR / 'test_labels.npy')

    task2 = task2_threshold_opt(scaler, best_k, val_labels, test_labels, test_multi_labels)

    # ---- Plots ----
    print('\nGenerating plots...')
    plot_auc_by_k(sweep_results, OUT_DIR / 'auc_by_k_split.png')
    plot_threshold_optimization(task2, OUT_DIR / 'threshold_optimization.png')
    plot_per_attack_detection(task2['per_attack_detection'], OUT_DIR / 'per_attack_detection.png')

    # ---- Validation report ----
    # Extract serializable data from task2
    val_auc_spe = float(val_df.loc[val_df['auc_spe'].idxmax(), 'auc_spe'])
    train_df = df[df['split'] == 'train']
    test_df = df[df['split'] == 'test']

    def best_row(split_df):
        row = split_df.loc[split_df['auc_spe'].idxmax()]
        return {k: (float(v) if not isinstance(v, str) else v) for k, v in row.items()}

    train_best = best_row(train_df)
    val_best = best_row(val_df)
    test_best = best_row(test_df)

    train_auc = train_best['auc_spe']
    val_auc = val_best['auc_spe']
    test_auc = test_best['auc_spe']

    # Overfitting verdict
    gap_val = train_auc - val_auc
    gap_test = train_auc - test_auc

    if gap_val < 0.02 and gap_test < 0.02:
        overfit_verdict = 'NO_OVERFITTING'
    elif gap_val < 0.05 and gap_test < 0.05:
        overfit_verdict = 'MILD_OVERFITTING'
    else:
        overfit_verdict = 'SIGNIFICANT_OVERFITTING'

    elapsed = time.time() - t_start
    report = {
        'experiment': 'validation',
        'elapsed_sec': round(elapsed, 1),
        'best_k': best_k,
        'train_auc_spe_best_k': train_auc,
        'val_auc_spe_best_k': val_auc,
        'test_auc_spe_best_k': test_auc,
        'v3_baseline_train_auc': 0.937,
        'overfitting_verdict': overfit_verdict,
        'gap_train_vs_val': round(gap_val, 4),
        'gap_train_vs_test': round(gap_test, 4),
        'pr_auc_val': task2['val_pr_auc'],
        'pr_auc_test': task2['test_pr_auc'],
        'threshold_results': task2['optimal_thresholds'],
        'per_attack_detection': task2['per_attack_detection'],
        'best_per_split': {
            'train': train_best,
            'val': val_best,
            'test': test_best,
        },
        'verdict': (
            'PASS: AUC generalizes well to val/test' if overfit_verdict == 'NO_OVERFITTING'
            else 'WARN: mild generalization gap' if overfit_verdict == 'MILD_OVERFITTING'
            else 'FAIL: significant overfitting detected'
        ),
    }

    common.save_report(report, OUT_DIR / 'validation_report.json')

    # Print summary
    print('\n' + '=' * 70)
    print('SUMMARY')
    print('=' * 70)
    print(f'  V3 baseline (train AUC): 0.937')
    print(f'  Train AUC (k={best_k}):  {train_auc:.4f}')
    print(f'  Val   AUC (k={best_k}):  {val_auc:.4f}   (gap={gap_val:+.4f})')
    print(f'  Test  AUC (k={best_k}):  {test_auc:.4f}   (gap={gap_test:+.4f})')
    print(f'  Overfitting verdict:     {overfit_verdict}')
    print(f'  PR-AUC val={task2["val_pr_auc"]:.4f}, test={task2["test_pr_auc"]:.4f}')
    print(f'  Elapsed: {elapsed:.0f}s')
    print(f'\n  Verdict: {report["verdict"]}')


if __name__ == '__main__':
    main()
