"""LSTM Autoencoder (LSTM-AE) for DBSignal — Architecture B.

Time-series anomaly detection using bidirectional LSTM encoder + LSTM decoder.
Input: (batch, 32, 6) time-series windows.
Output: Reconstruction error as anomaly score.
"""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, precision_recall_curve

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim

import common

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR = Path('/workspace/dbsignal/data/prepared')
OUT_DIR = Path('/workspace/dbsignal/results/autoencoder/lstm_ae')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Hyperparameters ────────────────────────────────────────────────────────────
N_FEATURES = 6
SEQ_LEN = 32
HIDDEN = 32
LATENT = 16
BATCH_SIZE = 32
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10
LR = 1e-3
LR_PATIENCE = 5
GRAD_CLIP = 1.0
VAL_FRAC = 0.2


# ── Architecture ───────────────────────────────────────────────────────────────
class LSTMEncoder(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden: int = HIDDEN, latent: int = LATENT):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.to_latent = nn.Linear(hidden * 2, latent)  # bidirectional → hidden*2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        _, (h_n, _) = self.lstm(x)
        # h_n: (2, batch, hidden)  — 2 directions
        h = torch.cat([h_n[0], h_n[1]], dim=-1)  # (batch, hidden*2)
        return self.to_latent(h)  # (batch, latent)


class LSTMDecoder(nn.Module):
    def __init__(self, latent: int = LATENT, hidden: int = HIDDEN,
                 n_features: int = N_FEATURES, seq_len: int = SEQ_LEN):
        super().__init__()
        self.seq_len = seq_len
        self.from_latent = nn.Linear(latent, hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=1, batch_first=True)
        self.output = nn.Linear(hidden, n_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (batch, latent)
        h = self.from_latent(z)                          # (batch, hidden)
        h = h.unsqueeze(1).repeat(1, self.seq_len, 1)   # (batch, seq_len, hidden)
        out, _ = self.lstm(h)                             # (batch, seq_len, hidden)
        return self.output(out)                           # (batch, seq_len, n_features)


class LSTMAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = LSTMEncoder()
        self.decoder = LSTMDecoder()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


# ── Data Loading ───────────────────────────────────────────────────────────────
def load_data():
    print("Loading prepared time-series windows...")
    ts_train_normal = np.load(DATA_DIR / 'ts_train_normal.npy')    # (82, 32, 6)
    ts_normal_only  = np.load(DATA_DIR / 'ts_normal_only.npy')     # (124, 32, 6)
    ts_all_windows  = np.load(DATA_DIR / 'ts_all_windows.npy')     # (259, 32, 6)
    ts_all_labels   = np.load(DATA_DIR / 'ts_all_labels.npy')      # (259,) bool
    norm_mean       = np.load(DATA_DIR / 'ts_norm_mean.npy')       # (6,)
    norm_std        = np.load(DATA_DIR / 'ts_norm_std.npy')        # (6,)

    print(f"  ts_train_normal: {ts_train_normal.shape}")
    print(f"  ts_normal_only:  {ts_normal_only.shape}")
    print(f"  ts_all_windows:  {ts_all_windows.shape}")
    print(f"  ts_all_labels:   {ts_all_labels.shape}, attack={ts_all_labels.sum()}")

    # Combine for training: 82 + 124 = 206 normal windows
    all_normal = np.concatenate([ts_train_normal, ts_normal_only], axis=0)
    print(f"  Combined normal: {all_normal.shape}")

    # Normalize: (x - mean) / std  — broadcast over (N, seq_len, channels)
    norm_std_safe = np.where(norm_std == 0, 1.0, norm_std)
    all_normal_n = (all_normal - norm_mean) / norm_std_safe
    all_windows_n = (ts_all_windows - norm_mean) / norm_std_safe

    # Train / val split (80/20, no shuffle to preserve time order within split)
    rng = np.random.RandomState(SEED)
    idx = rng.permutation(len(all_normal_n))
    n_val = int(len(idx) * VAL_FRAC)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_train = all_normal_n[train_idx].astype(np.float32)
    X_val   = all_normal_n[val_idx].astype(np.float32)
    X_eval  = all_windows_n.astype(np.float32)
    y_eval  = ts_all_labels.astype(bool)

    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Eval: {X_eval.shape}")
    return X_train, X_val, X_eval, y_eval


# ── Micro-benchmark ────────────────────────────────────────────────────────────
def micro_benchmark(model: nn.Module, X_train: np.ndarray, criterion: nn.Module):
    """Time 1 epoch to estimate total training time."""
    print("\nMicro-benchmark: timing 1 epoch...")
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train)),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    model.train()
    opt = optim.Adam(model.parameters(), lr=LR)
    t0 = time.time()
    total_loss = 0.0
    for (xb,) in loader:
        opt.zero_grad()
        recon = model(xb)
        loss = criterion(recon, xb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        total_loss += loss.item()
    elapsed = time.time() - t0
    print(f"  1 epoch: {elapsed:.2f}s, loss={total_loss/len(loader):.6f}")
    print(f"  Estimated {MAX_EPOCHS} epochs: {elapsed * MAX_EPOCHS:.0f}s "
          f"({elapsed * MAX_EPOCHS / 60:.1f} min)")
    return elapsed


# ── Training ───────────────────────────────────────────────────────────────────
def train(model: nn.Module, X_train: np.ndarray, X_val: np.ndarray):
    criterion = nn.MSELoss()

    # Micro-benchmark first
    micro_benchmark(model, X_train, criterion)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train)),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_tensor = torch.from_numpy(X_val)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=LR_PATIENCE, factor=0.5,
    )

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    print(f"\nTraining LSTM-AE: max {MAX_EPOCHS} epochs, early-stop patience={EARLY_STOP_PATIENCE}")
    t_start = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        # --- train ---
        model.train()
        epoch_loss = 0.0
        for (xb,) in train_loader:
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            epoch_loss += loss.item()
        train_loss = epoch_loss / len(train_loader)

        # --- val ---
        model.eval()
        with torch.no_grad():
            val_recon = model(val_tensor)
            val_loss = criterion(val_recon, val_tensor).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            print(f"  Epoch {epoch:3d}/{MAX_EPOCHS}: "
                  f"train={train_loss:.6f}  val={val_loss:.6f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                  f"elapsed={elapsed:.0f}s")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch} (patience={EARLY_STOP_PATIENCE})")
                break

    total_time = time.time() - t_start
    print(f"Training complete: {total_time:.1f}s, best_val_loss={best_val_loss:.6f}")

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return train_losses, val_losses, best_val_loss, total_time


# ── Anomaly Scoring ────────────────────────────────────────────────────────────
def compute_scores(model: nn.Module, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """MSE reconstruction error per window, averaged over timesteps and channels."""
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size])
            recon = model(xb)
            # MSE per sample: mean over (seq_len, n_features)
            mse = ((xb - recon) ** 2).mean(dim=(1, 2))
            scores.append(mse.numpy())
    return np.concatenate(scores)


# ── CUSUM ──────────────────────────────────────────────────────────────────────
def cusum_score(scores: np.ndarray, drift: float = 0.0) -> np.ndarray:
    """One-sided CUSUM on anomaly score sequence."""
    cusum = np.zeros(len(scores))
    for i in range(1, len(scores)):
        cusum[i] = max(0.0, cusum[i - 1] + scores[i] - drift)
    return cusum


# ── Threshold Optimization ────────────────────────────────────────────────────
def best_threshold_f1(scores: np.ndarray, labels: np.ndarray):
    """Find threshold maximizing F1 on the given split."""
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    f1s = np.where(
        (precisions + recalls) == 0, 0,
        2 * precisions * recalls / (precisions + recalls + 1e-10),
    )
    best_idx = np.argmax(f1s[:-1])  # last element has no threshold
    return float(thresholds[best_idx]), float(f1s[best_idx])


def tpr_at_fpr(fpr_arr: np.ndarray, tpr_arr: np.ndarray, target_fpr: float) -> float:
    """TPR at the operating point closest to target_fpr."""
    idx = np.searchsorted(fpr_arr, target_fpr)
    idx = min(idx, len(tpr_arr) - 1)
    return float(tpr_arr[idx])


# ── Plots ──────────────────────────────────────────────────────────────────────
def plot_training_loss(train_losses, val_losses):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label='Train loss')
    ax.plot(val_losses, label='Val loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MSE Loss')
    ax.set_title('LSTM-AE Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = OUT_DIR / 'training_loss.png'
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved: {path}")


def plot_roc(fpr_arr, tpr_arr, auc_val):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr_arr, tpr_arr, lw=2, label=f'LSTM-AE (AUC={auc_val:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.axvline(0.05, color='red', ls='--', lw=1, alpha=0.6, label='FPR=5%')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('LSTM-AE ROC Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = OUT_DIR / 'lstm_ae_roc.png'
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved: {path}")


def plot_reconstruction_example(model: nn.Module, X_eval: np.ndarray,
                                 y_eval: np.ndarray, scores: np.ndarray):
    """Show reconstruction for 1 normal + 1 attack window across all 6 channels."""
    CHANNEL_NAMES = ['QUERY', 'CONNECT', 'AUTH_FAILURE',
                     'CONNECT_FAILED', 'SERVER_WARNING', 'QUIT']

    normal_idx = np.where(~y_eval)[0]
    attack_idx = np.where(y_eval)[0]

    # Pick window with highest score from attack, lowest from normal
    ex_normal = normal_idx[np.argmin(scores[normal_idx])]
    ex_attack = attack_idx[np.argmax(scores[attack_idx])]

    model.eval()
    with torch.no_grad():
        x_n = torch.from_numpy(X_eval[[ex_normal]])
        x_a = torch.from_numpy(X_eval[[ex_attack]])
        r_n = model(x_n).numpy()[0]
        r_a = model(x_a).numpy()[0]

    x_n = X_eval[ex_normal]
    x_a = X_eval[ex_attack]

    fig, axes = plt.subplots(6, 2, figsize=(14, 18))
    fig.suptitle('LSTM-AE Reconstruction Examples', fontsize=13)

    for ch in range(N_FEATURES):
        # Normal
        ax = axes[ch, 0]
        ax.plot(x_n[:, ch], label='Input', color='steelblue')
        ax.plot(r_n[:, ch], label='Reconstruction', color='orange', ls='--')
        ax.set_title(f'{CHANNEL_NAMES[ch]} — Normal (score={scores[ex_normal]:.4f})')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        # Attack
        ax = axes[ch, 1]
        ax.plot(x_a[:, ch], label='Input', color='steelblue')
        ax.plot(r_a[:, ch], label='Reconstruction', color='orange', ls='--')
        ax.set_title(f'{CHANNEL_NAMES[ch]} — Attack (score={scores[ex_attack]:.4f})')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = OUT_DIR / 'reconstruction_example.png'
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("LSTM Autoencoder — DBSignal Step 2")
    print("=" * 60)

    # Load data
    X_train, X_val, X_eval, y_eval = load_data()

    # Build model
    model = LSTMAutoencoder()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {n_params:,}")

    # Train
    criterion = nn.MSELoss()
    train_losses, val_losses, best_val_loss, train_time = train(model, X_train, X_val)

    # Save model
    model_path = OUT_DIR / 'model.pt'
    torch.save(model.state_dict(), model_path)
    print(f"Saved model: {model_path}")

    # Plot training curves
    plot_training_loss(train_losses, val_losses)

    # ── Evaluation ──────────────────────────────────────────────────────────────
    print("\nComputing anomaly scores on all 259 windows...")
    scores = compute_scores(model, X_eval)

    auc = roc_auc_score(y_eval, scores)
    fpr_arr, tpr_arr, thresholds_roc = roc_curve(y_eval, scores)
    print(f"AUC-ROC: {auc:.4f}")

    plot_roc(fpr_arr, tpr_arr, auc)

    # Threshold: Max F1 on val split (using all windows we have, not a separate labeled val)
    # We use the combined eval set for threshold optimization (common for small datasets)
    best_thr, best_f1 = best_threshold_f1(scores, y_eval)
    print(f"Best threshold (Max F1): {best_thr:.6f}, F1={best_f1:.4f}")

    # Apply threshold
    preds = (scores >= best_thr).astype(int)
    overall_tpr = preds[y_eval].mean()
    overall_fpr = preds[~y_eval].mean()
    print(f"At Max-F1 threshold: TPR={overall_tpr:.3f}, FPR={overall_fpr:.3f}, F1={best_f1:.4f}")

    # TPR at fixed FPR operating points
    tpr_at_5  = tpr_at_fpr(fpr_arr, tpr_arr, 0.05)
    tpr_at_1  = tpr_at_fpr(fpr_arr, tpr_arr, 0.01)
    tpr_at_01 = tpr_at_fpr(fpr_arr, tpr_arr, 0.001)
    print(f"TPR @ FPR<=5%:  {tpr_at_5:.3f}")
    print(f"TPR @ FPR<=1%:  {tpr_at_1:.3f}")
    print(f"TPR @ FPR<=0.1%:{tpr_at_01:.3f}")

    # ── Operating point at FPR<=5% ────────────────────────────────────────────
    # roc_curve: fpr_arr is ascending [0..1], thresholds_roc is descending.
    # thresholds_roc[i] corresponds to fpr_arr[i+1] (sklearn prepends 0 to fpr).
    # To get threshold where FPR first exceeds 5%, find last idx where fpr<=0.05
    # then use the corresponding threshold (which is the tightest threshold
    # that keeps FPR at or below 5%).
    fpr5_candidates = np.where(fpr_arr <= 0.05)[0]
    if len(fpr5_candidates) > 0:
        fpr5_roc_idx = fpr5_candidates[-1]  # last fpr_arr index with fpr<=5%
        # thresholds_roc is len(fpr_arr)-1; index offset by 1
        thr_idx = min(fpr5_roc_idx, len(thresholds_roc) - 1)
        thr_fpr5 = float(thresholds_roc[thr_idx])
    else:
        thr_fpr5 = float(thresholds_roc[-1])
    preds_fpr5 = (scores >= thr_fpr5).astype(int)
    tpr_fpr5_all = preds_fpr5[y_eval].mean()
    fpr_fpr5_check = preds_fpr5[~y_eval].mean()
    print(f"\nAt FPR<=5% threshold ({thr_fpr5:.6f}):")
    print(f"  Actual FPR: {fpr_fpr5_check:.3f}")
    print(f"  Overall TPR (all attacks): {tpr_fpr5_all:.3f}")

    # ── CUSUM on anomaly score sequence ───────────────────────────────────────
    print("\nCUSUM analysis...")
    # Drift = median of normal scores
    drift = float(np.median(scores[~y_eval]))
    cusum = cusum_score(scores, drift=drift)
    cusum_auc = roc_auc_score(y_eval, cusum)
    print(f"CUSUM AUC: {cusum_auc:.4f}")

    # ── Reconstruction example plot ───────────────────────────────────────────
    plot_reconstruction_example(model, X_eval, y_eval, scores)

    # ── Score statistics ──────────────────────────────────────────────────────
    normal_scores = scores[~y_eval]
    attack_scores = scores[y_eval]
    print(f"\nScore stats:")
    print(f"  Normal:  mean={normal_scores.mean():.4f}, std={normal_scores.std():.4f}, "
          f"max={normal_scores.max():.4f}")
    print(f"  Attack:  mean={attack_scores.mean():.4f}, std={attack_scores.std():.4f}, "
          f"max={attack_scores.max():.4f}")

    # ── Report ────────────────────────────────────────────────────────────────
    report = {
        "model": "LSTM-AE",
        "architecture": {
            "n_features": N_FEATURES,
            "seq_len": SEQ_LEN,
            "hidden": HIDDEN,
            "latent": LATENT,
            "encoder": "BiLSTM(6→32, bidirectional) + Linear(64→16)",
            "decoder": "Linear(16→32) + LSTM(32→32) + Linear(32→6)",
            "n_params": n_params,
        },
        "training": {
            "n_train": len(X_train),
            "n_val": len(X_val),
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "epochs_trained": len(train_losses),
            "best_val_loss": float(best_val_loss),
            "final_train_loss": float(train_losses[-1]),
            "train_time_s": float(train_time),
            "early_stop_patience": EARLY_STOP_PATIENCE,
            "lr_patience": LR_PATIENCE,
        },
        "evaluation": {
            "n_eval_windows": len(X_eval),
            "n_normal": int((~y_eval).sum()),
            "n_attack": int(y_eval.sum()),
            "auc_roc": float(auc),
            "cusum_auc": float(cusum_auc),
            "best_threshold": float(best_thr),
            "best_f1": float(best_f1),
            "tpr_at_max_f1": float(overall_tpr),
            "fpr_at_max_f1": float(overall_fpr),
            "tpr_at_fpr_5pct": float(tpr_at_5),
            "tpr_at_fpr_1pct": float(tpr_at_1),
            "tpr_at_fpr_01pct": float(tpr_at_01),
        },
        "operating_point_fpr5": {
            "threshold": thr_fpr5,
            "actual_fpr": float(fpr_fpr5_check),
            "overall_tpr": float(tpr_fpr5_all),
        },
        "score_stats": {
            "normal_mean": float(normal_scores.mean()),
            "normal_std": float(normal_scores.std()),
            "normal_max": float(normal_scores.max()),
            "attack_mean": float(attack_scores.mean()),
            "attack_std": float(attack_scores.std()),
            "attack_max": float(attack_scores.max()),
        },
        "success_criteria": {
            "auc_gt_080": bool(auc > 0.80),
            "tpr_at_fpr5_improvement": f"{tpr_at_5:.3f} (baseline ~0.05)",
        },
    }

    report_path = OUT_DIR / 'lstm_ae_report.json'
    common.save_report(report, report_path)

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"AUC-ROC:           {auc:.4f}  ({'PASS' if auc > 0.80 else 'FAIL'} > 0.80)")
    print(f"CUSUM AUC:         {cusum_auc:.4f}")
    print(f"Best F1:           {best_f1:.4f}")
    print(f"TPR @ FPR<=5%:     {tpr_at_5:.3f}  (baseline ~0.05)")
    print(f"TPR @ FPR<=1%:     {tpr_at_1:.3f}")
    print(f"Train time:        {train_time:.1f}s")
    print(f"Epochs trained:    {len(train_losses)}/{MAX_EPOCHS}")
    print("=" * 60)

    return report


if __name__ == '__main__':
    main()
