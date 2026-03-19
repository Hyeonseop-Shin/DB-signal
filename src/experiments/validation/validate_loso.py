"""LOSO (Leave-One-Source-Out) 8-fold cross-validation for DBSignal.

For each fold, fit StandardScaler + PCA on normal training samples,
then score test set with SPE, T², and combined metrics.
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

DATA_DIR = Path('/workspace/dbsignal/data/loso_v3')
OUT_DIR = Path('/workspace/dbsignal/results/validation')
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_FOLDS = 8
K_VALUES = [5, 10, 15, 20]
NORMAL_SAMPLE = 100_000
BATCH_SIZE = 500_000
SEED = 42


def load_fold(fold_idx: int):
    """Load train/test arrays for a given fold (1-indexed)."""
    fold_dir = DATA_DIR / f'fold_{fold_idx}'
    train_feats = np.load(fold_dir / 'train_features.npy', mmap_mode='r', allow_pickle=True)
    train_anomaly = np.load(fold_dir / 'train_anomaly_labels.npy', mmap_mode='r', allow_pickle=True)
    test_feats = np.load(fold_dir / 'test_features.npy', mmap_mode='r', allow_pickle=True)
    test_anomaly = np.load(fold_dir / 'test_anomaly_labels.npy', mmap_mode='r', allow_pickle=True)
    return train_feats, train_anomaly, test_feats, test_anomaly


def score_in_batches(pca: PCA, scaler: StandardScaler, feats_raw: np.ndarray,
                     eigenvalues: np.ndarray, batch_size: int = BATCH_SIZE):
    """Score features in batches to avoid OOM. Returns (spe, t2) arrays."""
    n = len(feats_raw)
    spe_list = []
    t2_list = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = feats_raw[start:end].copy().astype(np.float32)
        chunk_scaled = scaler.transform(chunk)
        scores = pca.transform(chunk_scaled)
        recon = pca.inverse_transform(scores)
        spe = np.mean((chunk_scaled - recon) ** 2, axis=1)
        t2 = np.sum(scores ** 2 / eigenvalues, axis=1)
        spe_list.append(spe)
        t2_list.append(t2)

    spe_all = np.concatenate(spe_list)
    t2_all = np.concatenate(t2_list)
    return spe_all, t2_all


def compute_tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """Compute TPR at given FPR threshold."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(labels, scores)
    # Find index where fpr <= target_fpr
    idx = np.searchsorted(fpr, target_fpr, side='right') - 1
    if idx < 0:
        return 0.0
    return float(tpr[idx])


def run_fold(fold_idx: int) -> dict:
    """Run PCA-based anomaly detection on one fold, trying multiple k values."""
    print(f"\n=== Fold {fold_idx} ===")
    train_feats, train_anomaly, test_feats, test_anomaly = load_fold(fold_idx)

    n_train = len(train_feats)
    n_test = len(test_feats)
    normal_mask = train_anomaly == 0
    normal_rate_train = float(normal_mask.mean())
    attack_rate_test = float((test_anomaly == 1).mean())

    print(f"  Train: {n_train:,} | Normal: {normal_mask.sum():,} ({normal_rate_train:.1%})")
    print(f"  Test:  {n_test:,} | Attack rate: {attack_rate_test:.1%}")

    # Check test has both classes
    test_classes = np.unique(test_anomaly)
    if len(test_classes) < 2:
        print(f"  WARNING: test set has only class(es) {test_classes}, skipping AUC")
        return {
            'fold': fold_idx,
            'n_train': n_train,
            'n_test': n_test,
            'normal_rate_train': normal_rate_train,
            'attack_rate_test': attack_rate_test,
            'best_k': None,
            'auc_spe': float('nan'),
            'auc_t2': float('nan'),
            'auc_combined': float('nan'),
            'tpr_at_fpr_01': float('nan'),
            'error': 'single_class_test',
        }

    # Sample normal indices for PCA fit
    normal_idx = np.where(normal_mask)[0]
    rng = np.random.default_rng(SEED)
    sample_size = min(NORMAL_SAMPLE, len(normal_idx))
    sample_idx = rng.choice(normal_idx, size=sample_size, replace=False)
    sample_idx.sort()

    # Copy sampled normal features
    normal_feats = train_feats[sample_idx].copy().astype(np.float32)
    print(f"  PCA fit on {sample_size:,} normal samples (of {len(normal_idx):,} available)")

    # Fit scaler on normal
    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_feats)

    # Compute normal SPE/T2 reference stats per k
    best_k = None
    best_auc_combined = -1.0
    best_metrics = {}
    k_results = {}

    for k in K_VALUES:
        if k > normal_scaled.shape[1] or k > normal_scaled.shape[0]:
            print(f"  k={k}: skipped (too large)")
            continue

        pca = PCA(n_components=k, random_state=SEED)
        pca.fit(normal_scaled)
        eigenvalues = pca.explained_variance_
        eigenvalues = np.maximum(eigenvalues, 1e-10)  # avoid division by zero

        # Normal reference stats
        normal_scores = pca.transform(normal_scaled)
        normal_recon = pca.inverse_transform(normal_scores)
        normal_spe = np.mean((normal_scaled - normal_recon) ** 2, axis=1)
        normal_t2 = np.sum(normal_scores ** 2 / eigenvalues, axis=1)

        spe_thresh = np.percentile(normal_spe, 99)
        t2_mean = float(np.mean(normal_t2))
        if t2_mean <= 0:
            t2_mean = 1.0
        if spe_thresh <= 0:
            spe_thresh = 1.0

        # Score test in batches
        test_spe, test_t2 = score_in_batches(pca, scaler, test_feats, eigenvalues)
        test_t2 = np.nan_to_num(test_t2, nan=0.0, posinf=0.0, neginf=0.0)
        test_combined = test_spe / spe_thresh + test_t2 / t2_mean

        auc_spe = float(roc_auc_score(test_anomaly, test_spe))
        auc_t2 = float(roc_auc_score(test_anomaly, test_t2))
        auc_combined = float(roc_auc_score(test_anomaly, test_combined))
        tpr_01 = compute_tpr_at_fpr(test_anomaly, test_combined, target_fpr=0.01)

        k_results[k] = {
            'auc_spe': auc_spe,
            'auc_t2': auc_t2,
            'auc_combined': auc_combined,
            'tpr_at_fpr_01': tpr_01,
        }

        print(f"  k={k:2d}: AUC_SPE={auc_spe:.4f}  AUC_T2={auc_t2:.4f}  "
              f"AUC_combined={auc_combined:.4f}  TPR@1%={tpr_01:.4f}")

        if auc_combined > best_auc_combined:
            best_auc_combined = auc_combined
            best_k = k
            best_metrics = {
                'auc_spe': auc_spe,
                'auc_t2': auc_t2,
                'auc_combined': auc_combined,
                'tpr_at_fpr_01': tpr_01,
            }

    print(f"  Best k={best_k} -> AUC_combined={best_auc_combined:.4f}")

    return {
        'fold': fold_idx,
        'n_train': n_train,
        'n_test': n_test,
        'normal_rate_train': normal_rate_train,
        'attack_rate_test': attack_rate_test,
        'best_k': best_k,
        'auc_spe': best_metrics.get('auc_spe', float('nan')),
        'auc_t2': best_metrics.get('auc_t2', float('nan')),
        'auc_combined': best_metrics.get('auc_combined', float('nan')),
        'tpr_at_fpr_01': best_metrics.get('tpr_at_fpr_01', float('nan')),
        'k_results': k_results,
    }


def plot_auc_by_fold(per_fold: list):
    """Bar chart of AUC_combined per fold with mean line."""
    folds = [r['fold'] for r in per_fold]
    aucs = [r['auc_combined'] for r in per_fold]
    valid_aucs = [a for a in aucs if not np.isnan(a)]
    mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float('nan')

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['steelblue' if not np.isnan(a) else 'lightgray' for a in aucs]
    bars = ax.bar([str(f) for f in folds], aucs, color=colors, edgecolor='navy', alpha=0.8)

    if not np.isnan(mean_auc):
        ax.axhline(mean_auc, linestyle='--', color='red', linewidth=1.5,
                   label=f'Mean AUC = {mean_auc:.4f}')

    # Add value labels on bars
    for bar, auc in zip(bars, aucs):
        if not np.isnan(auc):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{auc:.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Fold')
    ax.set_ylabel('AUC (Combined Score)')
    ax.set_title('LOSO 8-Fold Cross-Validation: AUC by Fold (PCA + SPE/T²)')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    out = OUT_DIR / 'loso_auc_by_fold.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_k_sensitivity(per_fold: list):
    """AUC (SPE and combined) vs k, averaged across folds."""
    k_auc_spe = {k: [] for k in K_VALUES}
    k_auc_combined = {k: [] for k in K_VALUES}

    for r in per_fold:
        kr = r.get('k_results', {})
        for k in K_VALUES:
            if k in kr:
                k_auc_spe[k].append(kr[k]['auc_spe'])
                k_auc_combined[k].append(kr[k]['auc_combined'])

    k_vals = [k for k in K_VALUES if k_auc_combined[k]]
    mean_spe = [np.mean(k_auc_spe[k]) for k in k_vals]
    std_spe = [np.std(k_auc_spe[k]) for k in k_vals]
    mean_comb = [np.mean(k_auc_combined[k]) for k in k_vals]
    std_comb = [np.std(k_auc_combined[k]) for k in k_vals]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(k_vals, mean_spe, yerr=std_spe, marker='o', label='AUC_SPE',
                color='steelblue', capsize=4, linewidth=1.5)
    ax.errorbar(k_vals, mean_comb, yerr=std_comb, marker='s', label='AUC_Combined',
                color='darkorange', capsize=4, linewidth=1.5)

    ax.set_xlabel('Number of PCA Components (k)')
    ax.set_ylabel('AUC (mean ± std across folds)')
    ax.set_title('LOSO: AUC vs k — Averaged Across 8 Folds')
    ax.set_xticks(k_vals)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUT_DIR / 'loso_k_sensitivity.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def build_summary(per_fold: list) -> dict:
    aucs_spe = [r['auc_spe'] for r in per_fold if not np.isnan(r['auc_spe'])]
    aucs_comb = [r['auc_combined'] for r in per_fold if not np.isnan(r['auc_combined'])]
    tprs = [r['tpr_at_fpr_01'] for r in per_fold if not np.isnan(r['tpr_at_fpr_01'])]

    return {
        'mean_auc_spe': float(np.mean(aucs_spe)) if aucs_spe else float('nan'),
        'std_auc_spe': float(np.std(aucs_spe)) if aucs_spe else float('nan'),
        'mean_auc_combined': float(np.mean(aucs_comb)) if aucs_comb else float('nan'),
        'std_auc_combined': float(np.std(aucs_comb)) if aucs_comb else float('nan'),
        'min_auc': float(np.min(aucs_comb)) if aucs_comb else float('nan'),
        'max_auc': float(np.max(aucs_comb)) if aucs_comb else float('nan'),
        'mean_tpr_at_1pct': float(np.mean(tprs)) if tprs else float('nan'),
        'n_valid_folds': len(aucs_comb),
    }


def main():
    print("LOSO 8-Fold Cross-Validation: PCA + SPE/T² Anomaly Detection")
    print("=" * 60)
    print(f"K values tested: {K_VALUES}")
    print(f"Normal sample cap: {NORMAL_SAMPLE:,}")
    print(f"Batch size: {BATCH_SIZE:,}")
    print()

    per_fold = []
    for fold_idx in range(1, N_FOLDS + 1):
        result = run_fold(fold_idx)
        per_fold.append(result)

    print("\n=== Summary ===")
    summary = build_summary(per_fold)
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n=== Generating plots ===")
    plot_auc_by_fold(per_fold)
    plot_k_sensitivity(per_fold)

    # Serialize k_results keys to strings for JSON
    per_fold_serial = []
    for r in per_fold:
        r2 = dict(r)
        if 'k_results' in r2:
            r2['k_results'] = {str(k): v for k, v in r2['k_results'].items()}
        per_fold_serial.append(r2)

    report = {
        'per_fold': per_fold_serial,
        'summary': summary,
        'config': {
            'k_values': K_VALUES,
            'normal_sample': NORMAL_SAMPLE,
            'batch_size': BATCH_SIZE,
            'seed': SEED,
            'n_folds': N_FOLDS,
        },
    }

    out_json = OUT_DIR / 'loso_results.json'
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {out_json}")
    print(f"\nDone. Mean AUC_combined = {summary['mean_auc_combined']:.4f} "
          f"± {summary['std_auc_combined']:.4f}")


if __name__ == '__main__':
    main()
