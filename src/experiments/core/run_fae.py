"""Feedforward Autoencoder (FAE) — Architecture A.

PCA+SPE의 비선형 대체. 동일 데이터, 동일 평가 프로토콜.

Architecture:
    Input(46) -> Linear(46,32) -> ReLU -> Dropout(0.1)
              -> Linear(32,24) -> ReLU -> Dropout(0.1)
              -> Linear(24,16) [Bottleneck]
              -> Linear(16,24) -> ReLU -> Dropout(0.1)
              -> Linear(24,32) -> ReLU
              -> Linear(32,46) [Output]
"""
import sys
import json
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, f1_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 28-thread default causes massive contention on this CPU; 1 thread is ~15x faster
torch.set_num_threads(1)

# ─── Paths ────────────────────────────────────────────────────────────────────

FEAT_DIR = Path('/workspace/dbsignal/data/features_v3')
OUT_DIR = Path('/workspace/dbsignal/results/autoencoder/fae')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Hyperparameters ──────────────────────────────────────────────────────────

SEED = 42
BATCH_SIZE = 4096
EPOCHS = 50
LR = 1e-3
PATIENCE = 5
TRAIN_NORMAL_N = 200_000
VAL_NORMAL_N = 25_000
VAL_ATTACK_N = 25_000
SCORE_BATCH = 500_000

# Attack-type label names (index → name from metadata)
ATTACK_NAMES = {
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

# PCA+SPE baseline reference (from V3/V4 results)
PCA_BASELINE = {'auc': 0.926, 'f1': 0.917}


# ─── Model ────────────────────────────────────────────────────────────────────

class FeedforwardAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 46):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 24),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(24, 16),  # bottleneck — no activation
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 24),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(24, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),  # output — no activation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


# ─── Data preparation ─────────────────────────────────────────────────────────

def prepare_data():
    print("Loading data...")
    t0 = time.time()

    # Train
    train_feats = np.load(FEAT_DIR / 'train_features.npy', mmap_mode='r')
    train_anom = np.load(FEAT_DIR / 'train_anomaly_labels.npy', mmap_mode='r')
    normal_idx = np.where(train_anom == 0)[0]
    print(f"  Train normal events: {len(normal_idx):,}")

    rng = np.random.RandomState(SEED)
    sample_idx = rng.choice(normal_idx, TRAIN_NORMAL_N, replace=False)
    sample_idx.sort()
    X_train = train_feats[sample_idx].copy().astype(np.float32)
    print(f"  Train sample: {X_train.shape}")

    # Val
    val_feats = np.load(FEAT_DIR / 'val_features.npy', mmap_mode='r')
    val_anom = np.load(FEAT_DIR / 'val_anomaly_labels.npy', mmap_mode='r')
    val_normal_idx = np.where(val_anom == 0)[0]
    val_attack_idx = np.where(val_anom == 1)[0]
    print(f"  Val normal: {len(val_normal_idx):,}, attack: {len(val_attack_idx):,}")

    val_normal_sample = rng.choice(val_normal_idx, VAL_NORMAL_N, replace=False)
    val_attack_sample = rng.choice(val_attack_idx, VAL_ATTACK_N, replace=False)
    val_normal_sample.sort()
    val_attack_sample.sort()

    X_val = np.vstack([
        val_feats[val_normal_sample].copy(),
        val_feats[val_attack_sample].copy(),
    ]).astype(np.float32)
    y_val = np.array([0] * VAL_NORMAL_N + [1] * VAL_ATTACK_N, dtype=np.int32)
    print(f"  Val sample: {X_val.shape}")

    # Scaler fit on train normal only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)

    print(f"  Data prep: {time.time()-t0:.1f}s")
    return X_train_scaled, X_val_scaled, y_val, scaler


def load_test_data(scaler: StandardScaler):
    print("Loading test data...")
    test_feats = np.load(FEAT_DIR / 'test_features.npy', mmap_mode='r')
    test_anom = np.load(FEAT_DIR / 'test_anomaly_labels.npy', mmap_mode='r')
    test_labels = np.load(FEAT_DIR / 'test_labels.npy', mmap_mode='r')
    print(f"  Test shape: {test_feats.shape}")
    return test_feats, test_anom, test_labels, scaler


# ─── Scoring ──────────────────────────────────────────────────────────────────

def compute_scores_batched(
    model: nn.Module,
    X: np.ndarray,
    scaler: StandardScaler,
    batch_size: int = SCORE_BATCH,
    already_scaled: bool = False,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction error in batches."""
    model.eval()
    scores = []
    n = len(X)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = X[start:end].copy().astype(np.float32)
            if not already_scaled:
                batch = scaler.transform(batch).astype(np.float32)
            t = torch.from_numpy(batch)
            recon = model(t)
            mse = ((t - recon) ** 2).mean(dim=1).numpy()
            scores.append(mse)
            if (start // batch_size) % 2 == 0:
                print(f"  Scored {end:,}/{n:,}")
    return np.concatenate(scores)


# ─── Training ─────────────────────────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = FeedforwardAutoencoder(input_dim=46)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    train_tensor = torch.from_numpy(X_train)
    val_tensor = torch.from_numpy(X_val)
    val_normal_mask = y_val == 0

    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    print(f"\nTraining FAE: {EPOCHS} epochs, batch={BATCH_SIZE}, lr={LR}")
    t_start = time.time()

    # Micro-benchmark: estimate time from epoch 1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for (xb,) in loader:
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches

        # Val loss on normal-only subset (reconstruction quality)
        model.eval()
        with torch.no_grad():
            val_normal_tensor = val_tensor[val_normal_mask]
            recon_val = model(val_normal_tensor)
            val_loss = criterion(recon_val, val_normal_tensor).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        elapsed = time.time() - t_start
        eta = elapsed / epoch * (EPOCHS - epoch)
        print(f"  Epoch {epoch:3d}/{EPOCHS}: train_loss={train_loss:.6f}  "
              f"val_loss={val_loss:.6f}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

        if epoch == 1:
            print(f"  [Micro-bench] 1 epoch = {elapsed:.1f}s → full run ~{elapsed*EPOCHS:.0f}s")

        # Early stopping
        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"  Restored best model (val_loss={best_val_loss:.6f})")

    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': float(best_val_loss),
        'epochs_trained': len(train_losses),
    }
    return model, history


# ─── Threshold optimization ───────────────────────────────────────────────────

def optimize_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Find thresholds on val: Max F1, FPR<=1%, FPR<=5%."""
    fpr_arr, tpr_arr, thresh_arr = roc_curve(labels, scores)

    # Max F1
    prec, rec, prt = precision_recall_curve(labels, scores)
    with np.errstate(invalid='ignore', divide='ignore'):
        f1_arr = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    best_f1_idx = np.argmax(f1_arr)
    thresh_maxf1 = float(prt[best_f1_idx]) if best_f1_idx < len(prt) else float(prt[-1])

    # FPR <= 1%
    fpr1_candidates = thresh_arr[fpr_arr <= 0.01]
    thresh_fpr1 = float(fpr1_candidates.min()) if len(fpr1_candidates) > 0 else float(thresh_arr[-1])

    # FPR <= 5%
    fpr5_candidates = thresh_arr[fpr_arr <= 0.05]
    thresh_fpr5 = float(fpr5_candidates.min()) if len(fpr5_candidates) > 0 else float(thresh_arr[-1])

    return {
        'max_f1': thresh_maxf1,
        'fpr1pct': thresh_fpr1,
        'fpr5pct': thresh_fpr5,
        'best_val_f1': float(f1_arr[best_f1_idx]),
    }


def apply_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    preds = (scores >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {'TPR': float(tpr), 'FPR': float(fpr), 'F1': float(f1),
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn}


# ─── Per-attack detection ─────────────────────────────────────────────────────

def per_attack_detection(
    test_scores: np.ndarray,
    test_labels_multi: np.ndarray,
    thresholds: dict,
) -> dict:
    """Detection rate per attack type at each operating point."""
    results = {}
    for op_name, thresh in [
        ('max_f1', thresholds['max_f1']),
        ('fpr1pct', thresholds['fpr1pct']),
        ('fpr5pct', thresholds['fpr5pct']),
    ]:
        op_result = {}
        for label_id, label_name in ATTACK_NAMES.items():
            mask = test_labels_multi == label_id
            if mask.sum() == 0:
                continue
            detected = (test_scores[mask] >= thresh).sum()
            rate = float(detected / mask.sum())
            op_result[label_name] = {
                'n': int(mask.sum()),
                'detected': int(detected),
                'rate': rate,
            }
        results[op_name] = op_result
    return results


# ─── Plots ────────────────────────────────────────────────────────────────────

def plot_training_loss(history: dict):
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(history['train_losses']) + 1)
    ax.plot(epochs, history['train_losses'], label='Train Loss', color='steelblue')
    ax.plot(epochs, history['val_losses'], label='Val Loss (normal)', color='darkorange')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('FAE Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUT_DIR / 'training_loss.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_roc(
    test_scores: np.ndarray,
    test_anom: np.ndarray,
    fae_auc: float,
):
    fpr_arr, tpr_arr, _ = roc_curve(test_anom, test_scores)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr_arr, tpr_arr, color='steelblue', lw=2,
            label=f'FAE (AUC={fae_auc:.3f})')
    # PCA+SPE baseline reference point (rough curve hint from doc)
    ax.plot([0, 0.096, 0.05, 0.01, 1], [0, 0.906, 0.333, 0.023, 1],
            color='darkorange', lw=2, linestyle='--',
            label=f'PCA+SPE baseline (AUC={PCA_BASELINE["auc"]:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('FAE vs PCA+SPE: ROC Curve (Test Set)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = OUT_DIR / 'fae_roc.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_per_attack(per_attack: dict):
    """Bar chart of per-attack detection rate at each operating point."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    op_labels = {'max_f1': 'Max F1', 'fpr1pct': 'FPR<=1%', 'fpr5pct': 'FPR<=5%'}

    for ax, (op_name, op_label) in zip(axes, op_labels.items()):
        op_data = per_attack.get(op_name, {})
        attack_items = [(k, v) for k, v in op_data.items() if k != 'Normal']
        if not attack_items:
            ax.set_title(f'{op_label}\n(no data)')
            continue

        names = [item[0] for item in attack_items]
        rates = [item[1]['rate'] for item in attack_items]
        counts = [item[1]['n'] for item in attack_items]
        colors = ['steelblue' if r >= 0.5 else 'salmon' for r in rates]

        bars = ax.barh(names, rates, color=colors)
        ax.set_xlim(0, 1.1)
        ax.set_xlabel('Detection Rate')
        ax.set_title(f'{op_label}')
        ax.axvline(0.5, color='gray', linestyle='--', alpha=0.5)

        for bar, rate, n in zip(bars, rates, counts):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f'{rate:.1%} (n={n:,})', va='center', fontsize=8)

    fig.suptitle('FAE: Per-Attack Detection Rate', fontsize=13)
    plt.tight_layout()
    out = OUT_DIR / 'fae_per_attack.png'
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("FAE: Feedforward Autoencoder (Architecture A)")
    print("=" * 60)
    t_global = time.time()

    # ── 1. Data
    X_train, X_val, y_val, scaler = prepare_data()

    # ── 2. Train
    model, history = train_model(X_train, X_val, y_val)

    # ── 3. Save model
    model_path = OUT_DIR / 'model.pt'
    torch.save(model.state_dict(), model_path)
    print(f"Saved model: {model_path}")

    # ── 4. Plot training loss
    plot_training_loss(history)

    # ── 5. Val scores for threshold optimization
    print("\nComputing val scores...")
    val_scores = compute_scores_batched(model, X_val, scaler, already_scaled=True)
    thresholds = optimize_thresholds(val_scores, y_val)
    print(f"  Thresholds: max_f1={thresholds['max_f1']:.6f}  "
          f"fpr1%={thresholds['fpr1pct']:.6f}  fpr5%={thresholds['fpr5pct']:.6f}")

    val_auc = roc_auc_score(y_val, val_scores)
    val_pr_auc = average_precision_score(y_val, val_scores)
    print(f"  Val AUC={val_auc:.4f}  PR-AUC={val_pr_auc:.4f}")

    # ── 6. Test scores
    print("\nComputing test scores (full 1.92M)...")
    test_feats_raw, test_anom, test_labels_multi, _ = load_test_data(scaler)
    test_scores = compute_scores_batched(
        model, test_feats_raw, scaler, already_scaled=False
    )

    # ── 7. Test evaluation
    print("\nEvaluating on test set...")
    test_auc = roc_auc_score(test_anom, test_scores)
    test_pr_auc = average_precision_score(test_anom, test_scores)
    print(f"  Test AUC={test_auc:.4f}  PR-AUC={test_pr_auc:.4f}")
    print(f"  PCA baseline AUC={PCA_BASELINE['auc']:.4f}  "
          f"{'PASS' if test_auc >= PCA_BASELINE['auc'] else 'BELOW baseline'}")

    # Apply thresholds
    test_results_by_threshold = {}
    for op_name, thresh in [
        ('max_f1', thresholds['max_f1']),
        ('fpr1pct', thresholds['fpr1pct']),
        ('fpr5pct', thresholds['fpr5pct']),
    ]:
        r = apply_threshold(test_scores, test_anom, thresh)
        test_results_by_threshold[op_name] = r
        print(f"  [{op_name}] thresh={thresh:.6f}  TPR={r['TPR']:.3f}  "
              f"FPR={r['FPR']:.3f}  F1={r['F1']:.3f}")

    # TPR at specific FPR points
    fpr_arr, tpr_arr, _ = roc_curve(test_anom, test_scores)
    tpr_at_fpr = {}
    for target_fpr in [0.001, 0.01, 0.05]:
        idx = np.searchsorted(fpr_arr, target_fpr)
        tpr_at_fpr[f'fpr_{target_fpr}'] = float(tpr_arr[min(idx, len(tpr_arr)-1)])
    print(f"  TPR@FPR=0.1%={tpr_at_fpr['fpr_0.001']:.3f}  "
          f"TPR@FPR=1%={tpr_at_fpr['fpr_0.01']:.3f}  "
          f"TPR@FPR=5%={tpr_at_fpr['fpr_0.05']:.3f}")

    # ── 8. Per-attack detection
    print("\nComputing per-attack detection rates...")
    per_attack = per_attack_detection(test_scores, test_labels_multi, thresholds)
    t1110_fpr5 = per_attack.get('fpr5pct', {}).get('T1110', {}).get('rate', float('nan'))
    print(f"  T1110 detection @ FPR<=5%: {t1110_fpr5:.1%}")

    # ── 9. Plots
    print("\nGenerating plots...")
    plot_roc(test_scores, test_anom, test_auc)
    plot_per_attack(per_attack)

    # ── 10. Save report
    total_time = time.time() - t_global
    verdict = 'PASS' if test_auc >= PCA_BASELINE['auc'] else 'BELOW_BASELINE'

    report = {
        'experiment': 'FAE_feedforward_autoencoder',
        'verdict': verdict,
        'parameters': {
            'architecture': '46->32->24->16->24->32->46',
            'bottleneck_dim': 16,
            'activation': 'ReLU (hidden), None (output)',
            'dropout': 0.1,
            'batch_size': BATCH_SIZE,
            'epochs_max': EPOCHS,
            'epochs_trained': history['epochs_trained'],
            'lr': LR,
            'optimizer': 'Adam',
            'loss': 'MSE',
            'seed': SEED,
            'train_normal_n': TRAIN_NORMAL_N,
            'val_normal_n': VAL_NORMAL_N,
            'val_attack_n': VAL_ATTACK_N,
        },
        'training': {
            'train_losses': history['train_losses'],
            'val_losses': history['val_losses'],
            'best_val_loss': history['best_val_loss'],
        },
        'val_metrics': {
            'auc': float(val_auc),
            'pr_auc': float(val_pr_auc),
        },
        'test_metrics': {
            'auc': float(test_auc),
            'pr_auc': float(test_pr_auc),
            'tpr_at_fpr': tpr_at_fpr,
        },
        'thresholds': thresholds,
        'test_results_by_threshold': test_results_by_threshold,
        'per_attack_detection': per_attack,
        'baseline_comparison': {
            'pca_spe_auc': PCA_BASELINE['auc'],
            'fae_auc': float(test_auc),
            'delta_auc': float(test_auc - PCA_BASELINE['auc']),
            'fae_better': test_auc >= PCA_BASELINE['auc'],
        },
        'total_time_sec': float(total_time),
    }

    report_path = OUT_DIR / 'fae_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report: {report_path}")

    print("\n" + "=" * 60)
    print("FAE SUMMARY")
    print("=" * 60)
    print(f"  Test AUC:   {test_auc:.4f}  (PCA baseline: {PCA_BASELINE['auc']:.4f})")
    print(f"  Delta AUC:  {test_auc - PCA_BASELINE['auc']:+.4f}")
    print(f"  Test F1:    {test_results_by_threshold['max_f1']['F1']:.4f}  "
          f"(PCA baseline: {PCA_BASELINE['f1']:.4f})")
    print(f"  TPR@FPR5%:  {tpr_at_fpr['fpr_0.05']:.4f}")
    print(f"  T1110@FPR5%:{t1110_fpr5:.4f}")
    print(f"  Verdict:    {verdict}")
    print(f"  Total time: {total_time:.0f}s")
    print("=" * 60)


if __name__ == '__main__':
    main()
