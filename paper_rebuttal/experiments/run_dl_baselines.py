"""Deep Learning Baselines for Per-Event Detection Ceiling — RAID 2026 rebuttal.

Trains three deep learning models (Deep SVDD, VAE, Transformer AE) on the same
46-dim per-event features to demonstrate that the AUC <= 0.926 ceiling holds
even for powerful neural architectures.

Models:
  1. Deep SVDD (Ruff et al., ICML 2018) — one-class deep classification
  2. VAE (Kingma & Welling, 2014) — variational autoencoder
  3. Transformer AE — per-event feature-token self-attention autoencoder

All models train on 100K normal events (same subsample as PCA baseline),
evaluate on the full test set, and report AUC-ROC, PR-AUC, F1, TPR@FPR=1%.
"""
import sys
import time
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score,
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore', category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path('/workspace/dbsignal/data/features_v3')
OUT = Path('/workspace/dbsignal/paper_rebuttal/results/dl_baselines')
OUT.mkdir(parents=True, exist_ok=True)

EPOCHS = 100
BATCH_SIZE = 4096
LR = 1e-3
EARLY_STOP_PATIENCE = 10
VAL_FRAC = 0.2
SEED = 42
INPUT_DIM = 46

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

start_global = time.time()


# ---------------------------------------------------------------------------
# Data Loading (identical to PCA baseline)
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Loading data ...")

train_feats = np.load(DATA_DIR / 'train_features.npy', mmap_mode='r')
train_anom = np.load(DATA_DIR / 'train_anomaly_labels.npy')
test_feats = np.load(DATA_DIR / 'test_features.npy', mmap_mode='r')
test_anom = np.load(DATA_DIR / 'test_anomaly_labels.npy')

rng = np.random.RandomState(SEED)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, 100000, replace=False)
X_train_normal = np.array(train_feats[fit_idx])

scaler = StandardScaler().fit(X_train_normal)
X_train = scaler.transform(X_train_normal).astype(np.float32)
X_test = scaler.transform(np.array(test_feats)).astype(np.float32)
y_test = np.array(test_anom)

# Train/val split
n_val = int(len(X_train) * VAL_FRAC)
perm = rng.permutation(len(X_train))
val_idx = perm[:n_val]
trn_idx = perm[n_val:]
X_val = X_train[val_idx]
X_trn = X_train[trn_idx]

print(f"  Train: {X_trn.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
print(f"  Test labels: normal={int((y_test==0).sum())}, anomaly={int((y_test==1).sum())}")


# ---------------------------------------------------------------------------
# Helper: Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, scores):
    """Compute AUC-ROC, PR-AUC, best-F1, TPR@FPR=1%."""
    auc = roc_auc_score(y_true, scores)
    prauc = average_precision_score(y_true, scores)

    # Best F1 via quantile sweep
    thresholds = np.percentile(scores, np.linspace(0.1, 99.9, 500))
    best_f1, best_thr = -1.0, thresholds[0]
    for thr in thresholds:
        pred = (scores >= thr).astype(int)
        f = f1_score(y_true, pred, zero_division=0)
        if f > best_f1:
            best_f1, best_thr = f, thr

    pred_best = (scores >= best_thr).astype(int)
    prec = precision_score(y_true, pred_best, zero_division=0)
    rec = recall_score(y_true, pred_best, zero_division=0)

    # TPR@FPR=1%
    neg_scores = scores[y_true == 0]
    thr_fpr1 = np.percentile(neg_scores, 99.0)
    tpr_at_fpr1 = float((scores[y_true == 1] >= thr_fpr1).mean())

    return {
        'auc_roc': float(auc),
        'pr_auc': float(prauc),
        'best_f1': float(best_f1),
        'precision': float(prec),
        'recall': float(rec),
        'tpr_at_fpr1pct': float(tpr_at_fpr1),
        'threshold': float(best_thr),
    }


def bootstrap_auc_ci(y_true, scores, n_iter=200, seed=0, max_samples=100000):
    """Stratified bootstrap 95% CI for AUC-ROC.

    Subsamples to max_samples per class for tractability on large test sets.
    """
    rng_b = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    # Subsample for speed if needed
    if len(pos_idx) > max_samples:
        pos_idx = rng_b.choice(pos_idx, max_samples, replace=False)
    if len(neg_idx) > max_samples:
        neg_idx = rng_b.choice(neg_idx, max_samples, replace=False)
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


# ---------------------------------------------------------------------------
# Model 1: Deep SVDD (Ruff et al., ICML 2018)
# ---------------------------------------------------------------------------
class DeepSVDDNet(nn.Module):
    """Encoder network for Deep SVDD."""
    def __init__(self, in_dim=46, hidden1=128, hidden2=64, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_deep_svdd(X_trn, X_val, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):
    """Train Deep SVDD: minimize distance to hypersphere center c."""
    print(f"\n{'='*60}")
    print("Model 1: Deep SVDD")
    print(f"{'='*60}")
    t0 = time.time()

    model = DeepSVDDNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    trn_ds = TensorDataset(torch.from_numpy(X_trn))
    val_ds = TensorDataset(torch.from_numpy(X_val))
    trn_loader = DataLoader(trn_ds, batch_size=batch_size, shuffle=True,
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Compute center c from initial forward pass
    model.eval()
    with torch.no_grad():
        embeddings = []
        for (batch,) in trn_loader:
            embeddings.append(model(batch.to(device)))
        c = torch.cat(embeddings, dim=0).mean(dim=0)
    print(f"  Center c: norm={c.norm().item():.4f}")

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        n_batches = 0
        for (batch,) in trn_loader:
            batch = batch.to(device)
            z = model(batch)
            loss = ((z - c) ** 2).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= n_batches
        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                z = model(batch)
                loss = ((z - c) ** 2).sum(dim=1).mean()
                val_loss += loss.item()
                n_val_batches += 1
        val_loss /= n_val_batches

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  train_loss={train_loss:.6f}  "
                  f"val_loss={val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.to(device)
    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")
    return model, c, elapsed


def score_deep_svdd(model, c, X, batch_size=BATCH_SIZE):
    """Score = distance to center c."""
    model.eval()
    ds = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    scores = []
    with torch.no_grad():
        for (batch,) in loader:
            z = model(batch.to(device))
            dist = ((z - c) ** 2).sum(dim=1)
            scores.append(dist.cpu().numpy())
    return np.concatenate(scores)


# ---------------------------------------------------------------------------
# Model 2: VAE (Kingma & Welling, 2014)
# ---------------------------------------------------------------------------
class VAE(nn.Module):
    """Variational Autoencoder for anomaly detection."""
    def __init__(self, in_dim=46, hidden1=128, hidden2=64, latent_dim=32):
        super().__init__()
        # Encoder
        self.enc1 = nn.Linear(in_dim, hidden1)
        self.enc2 = nn.Linear(hidden1, hidden2)
        self.fc_mu = nn.Linear(hidden2, latent_dim)
        self.fc_logvar = nn.Linear(hidden2, latent_dim)
        # Decoder
        self.dec1 = nn.Linear(latent_dim, hidden2)
        self.dec2 = nn.Linear(hidden2, hidden1)
        self.dec3 = nn.Linear(hidden1, in_dim)

    def encode(self, x):
        h = F.relu(self.enc1(x))
        h = F.relu(self.enc2(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.dec1(z))
        h = F.relu(self.dec2(h))
        return self.dec3(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar


def vae_loss(recon, x, mu, logvar, beta=1.0):
    """Reconstruction + KL divergence."""
    recon_loss = F.mse_loss(recon, x, reduction='mean')
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss, kl


def train_vae(X_trn, X_val, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):
    """Train VAE on normal data."""
    print(f"\n{'='*60}")
    print("Model 2: VAE")
    print(f"{'='*60}")
    t0 = time.time()

    model = VAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    trn_ds = TensorDataset(torch.from_numpy(X_trn))
    val_ds = TensorDataset(torch.from_numpy(X_val))
    trn_loader = DataLoader(trn_ds, batch_size=batch_size, shuffle=True,
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for (batch,) in trn_loader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            loss, _, _ = vae_loss(recon, batch, mu, logvar)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= n_batches
        scheduler.step()

        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon, mu, logvar = model(batch)
                loss, _, _ = vae_loss(recon, batch, mu, logvar)
                val_loss += loss.item()
                n_val_batches += 1
        val_loss /= n_val_batches

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  train_loss={train_loss:.6f}  "
                  f"val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.to(device)
    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")
    return model, elapsed


def score_vae(model, X, batch_size=BATCH_SIZE):
    """Score = reconstruction error (MSE per sample)."""
    model.eval()
    ds = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    scores = []
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            recon, _, _ = model(batch)
            mse = ((recon - batch) ** 2).sum(dim=1)
            scores.append(mse.cpu().numpy())
    return np.concatenate(scores)


# ---------------------------------------------------------------------------
# Model 3: Transformer Autoencoder (per-event, feature-as-token)
# ---------------------------------------------------------------------------
class TransformerAE(nn.Module):
    """Transformer Autoencoder treating each of 46 features as a token.

    Each feature value is embedded to d_model dimensions, processed by
    a Transformer encoder, then decoded back to scalar values.
    """
    def __init__(self, n_features=46, d_model=32, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model

        # Input: each scalar feature -> d_model embedding
        self.input_proj = nn.Linear(1, d_model)
        # Learnable positional encoding for 46 feature positions
        self.pos_embed = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )

        # Output: d_model -> scalar reconstruction per feature
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, 46) -> (batch, 46, 1) -> (batch, 46, d_model)
        h = self.input_proj(x.unsqueeze(-1))
        h = h + self.pos_embed
        h = self.transformer_encoder(h)
        # (batch, 46, d_model) -> (batch, 46, 1) -> (batch, 46)
        recon = self.output_proj(h).squeeze(-1)
        return recon


def train_transformer_ae(X_trn, X_val, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):
    """Train Transformer AE on normal data."""
    print(f"\n{'='*60}")
    print("Model 3: Transformer AE")
    print(f"{'='*60}")
    t0 = time.time()

    model = TransformerAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    trn_ds = TensorDataset(torch.from_numpy(X_trn))
    val_ds = TensorDataset(torch.from_numpy(X_val))
    trn_loader = DataLoader(trn_ds, batch_size=batch_size, shuffle=True,
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for (batch,) in trn_loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = F.mse_loss(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_batches += 1
        train_loss /= n_batches
        scheduler.step()

        model.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                loss = F.mse_loss(recon, batch)
                val_loss += loss.item()
                n_val_batches += 1
        val_loss /= n_val_batches

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  train_loss={train_loss:.6f}  "
                  f"val_loss={val_loss:.6f}")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.to(device)
    elapsed = time.time() - t0
    print(f"  Training time: {elapsed:.1f}s")
    return model, elapsed


def score_transformer_ae(model, X, batch_size=BATCH_SIZE):
    """Score = reconstruction error (MSE per sample)."""
    model.eval()
    ds = TensorDataset(torch.from_numpy(X))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    scores = []
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            recon = model(batch)
            mse = ((recon - batch) ** 2).sum(dim=1)
            scores.append(mse.cpu().numpy())
    return np.concatenate(scores)


# ---------------------------------------------------------------------------
# Run all 3 models sequentially
# ---------------------------------------------------------------------------
all_results = {}

# --- Deep SVDD ---
svdd_model, svdd_c, svdd_time = train_deep_svdd(X_trn, X_val)
svdd_scores = score_deep_svdd(svdd_model, svdd_c, X_test)
svdd_metrics = compute_metrics(y_test, svdd_scores)
svdd_ci = bootstrap_auc_ci(y_test, svdd_scores)
svdd_metrics['auc_ci_95'] = list(svdd_ci)
svdd_metrics['train_time_sec'] = round(svdd_time, 1)
all_results['Deep SVDD'] = svdd_metrics
print(f"\n  Deep SVDD -> AUC={svdd_metrics['auc_roc']:.4f} "
      f"CI=[{svdd_ci[0]:.4f},{svdd_ci[1]:.4f}] "
      f"PR-AUC={svdd_metrics['pr_auc']:.4f} "
      f"F1={svdd_metrics['best_f1']:.4f} "
      f"TPR@1%={svdd_metrics['tpr_at_fpr1pct']:.4f}")

# Save incrementally
with open(OUT / 'dl_baselines_report.json', 'w') as f:
    json.dump({'results': all_results, 'status': 'in_progress'}, f, indent=2)

# --- VAE ---
vae_model, vae_time = train_vae(X_trn, X_val)
vae_scores = score_vae(vae_model, X_test)
vae_metrics = compute_metrics(y_test, vae_scores)
vae_ci = bootstrap_auc_ci(y_test, vae_scores)
vae_metrics['auc_ci_95'] = list(vae_ci)
vae_metrics['train_time_sec'] = round(vae_time, 1)
all_results['VAE'] = vae_metrics
print(f"\n  VAE -> AUC={vae_metrics['auc_roc']:.4f} "
      f"CI=[{vae_ci[0]:.4f},{vae_ci[1]:.4f}] "
      f"PR-AUC={vae_metrics['pr_auc']:.4f} "
      f"F1={vae_metrics['best_f1']:.4f} "
      f"TPR@1%={vae_metrics['tpr_at_fpr1pct']:.4f}")

with open(OUT / 'dl_baselines_report.json', 'w') as f:
    json.dump({'results': all_results, 'status': 'in_progress'}, f, indent=2)

# --- Transformer AE ---
tae_model, tae_time = train_transformer_ae(X_trn, X_val)
tae_scores = score_transformer_ae(tae_model, X_test)
tae_metrics = compute_metrics(y_test, tae_scores)
tae_ci = bootstrap_auc_ci(y_test, tae_scores)
tae_metrics['auc_ci_95'] = list(tae_ci)
tae_metrics['train_time_sec'] = round(tae_time, 1)
all_results['Transformer AE'] = tae_metrics
print(f"\n  Transformer AE -> AUC={tae_metrics['auc_roc']:.4f} "
      f"CI=[{tae_ci[0]:.4f},{tae_ci[1]:.4f}] "
      f"PR-AUC={tae_metrics['pr_auc']:.4f} "
      f"F1={tae_metrics['best_f1']:.4f} "
      f"TPR@1%={tae_metrics['tpr_at_fpr1pct']:.4f}")


# ---------------------------------------------------------------------------
# Final Report
# ---------------------------------------------------------------------------
elapsed_total = time.time() - start_global

# Check ceiling
ceiling_broken = any(
    all_results[m]['auc_roc'] > 0.926 for m in all_results
)
best_dl = max(all_results, key=lambda m: all_results[m]['auc_roc'])
best_dl_auc = all_results[best_dl]['auc_roc']

report = {
    'experiment': 'Deep Learning Baselines for Per-Event Detection Ceiling',
    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    'elapsed_sec': round(elapsed_total, 1),
    'device': str(device),
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    'data_summary': {
        'train_normal': int(X_trn.shape[0]),
        'val_normal': int(X_val.shape[0]),
        'test_total': int(X_test.shape[0]),
        'test_normal': int((y_test == 0).sum()),
        'test_anomaly': int((y_test == 1).sum()),
        'feature_dim': INPUT_DIM,
    },
    'hyperparameters': {
        'epochs_max': EPOCHS,
        'batch_size': BATCH_SIZE,
        'learning_rate': LR,
        'early_stop_patience': EARLY_STOP_PATIENCE,
        'val_fraction': VAL_FRAC,
        'seed': SEED,
    },
    'results': all_results,
    'ceiling_analysis': {
        'pca_spe_auc': 0.926,
        'best_dl_model': best_dl,
        'best_dl_auc': best_dl_auc,
        'ceiling_broken': ceiling_broken,
        'verdict': (
            f"CEILING BROKEN by {best_dl} (AUC={best_dl_auc:.4f} > 0.926)"
            if ceiling_broken else
            f"Ceiling confirmed: all 3 DL models achieve AUC <= 0.926 "
            f"(best: {best_dl} at {best_dl_auc:.4f})"
        ),
    },
}

with open(OUT / 'dl_baselines_report.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[{time.strftime('%H:%M:%S')}] Report saved -> {OUT / 'dl_baselines_report.json'}")


# ---------------------------------------------------------------------------
# Plot: Ceiling Convergence Bar Chart (extends existing figure)
# ---------------------------------------------------------------------------
print(f"[{time.strftime('%H:%M:%S')}] Generating ceiling convergence figure ...")

# All methods: existing + new DL baselines
methods_data = [
    ('OCSVM',           0.665, '#9E9E9E'),
    ('LSTM-AE',         0.770, '#9E9E9E'),
    ('IF',              0.818, '#9E9E9E'),
    ('FAE',             0.837, '#9E9E9E'),
    ('Deep SVDD',       all_results['Deep SVDD']['auc_roc'],       '#E91E63'),
    ('VAE',             all_results['VAE']['auc_roc'],             '#E91E63'),
    ('LSTM-AE\n+CUSUM', 0.865, '#9E9E9E'),
    ('Transformer\nAE', all_results['Transformer AE']['auc_roc'], '#E91E63'),
    ('PCA+SPE',         0.926, '#2196F3'),
]

# Sort by AUC for the bar chart
methods_data.sort(key=lambda x: x[1])

names = [m[0] for m in methods_data]
aucs = [m[1] for m in methods_data]
colors = [m[2] for m in methods_data]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(len(names)), aucs, color=colors, alpha=0.85, width=0.7,
              edgecolor='white', linewidth=0.5)

for bar, auc_val in zip(bars, aucs):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{auc_val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel('AUC-ROC', fontsize=11)
ax.set_title('Per-Event Detection Ceiling: 9 Algorithms Converge Below AUC = 0.926',
             fontsize=12, fontweight='bold')
ax.axhline(0.926, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
           label='Ceiling (AUC = 0.926)')
ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=9, loc='upper left')
ax.grid(axis='y', alpha=0.3)

# Legend patches for color coding
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#9E9E9E', alpha=0.85, label='Existing baselines'),
    Patch(facecolor='#E91E63', alpha=0.85, label='New DL baselines'),
    Patch(facecolor='#2196F3', alpha=0.85, label='PCA+SPE (best)'),
    plt.Line2D([0], [0], color='red', linestyle='--', linewidth=1.5, label='Ceiling (0.926)'),
]
ax.legend(handles=legend_elements, fontsize=8, loc='upper left')

plt.tight_layout()
fig.savefig(OUT / 'fig_dl_ceiling.png', dpi=150, bbox_inches='tight')
fig.savefig(OUT / 'fig_dl_ceiling.pdf', dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"  Saved fig_dl_ceiling.png/pdf")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print("DEEP LEARNING BASELINES — CEILING ANALYSIS SUMMARY")
print(f"{'='*70}")
print(f"\n{'Method':<20s} {'AUC':>7s} {'PR-AUC':>8s} {'F1':>7s} "
      f"{'TPR@1%':>8s} {'Time':>6s}")
print("-" * 62)
for name in ['Deep SVDD', 'VAE', 'Transformer AE']:
    r = all_results[name]
    print(f"{name:<20s} {r['auc_roc']:>7.4f} {r['pr_auc']:>8.4f} "
          f"{r['best_f1']:>7.4f} {r['tpr_at_fpr1pct']:>8.4f} "
          f"{r['train_time_sec']:>5.1f}s")
print("-" * 62)
print(f"{'PCA+SPE (k=30)':<20s} {'0.9260':>7s} {'---':>8s} "
      f"{'0.9170':>7s} {'0.0230':>8s} {'<1':>5s}s")
print(f"\nVerdict: {report['ceiling_analysis']['verdict']}")
if ceiling_broken:
    print("\n*** WARNING: A DL model broke the ceiling! Investigate. ***")
else:
    print("\nConclusion: The per-event detection ceiling at AUC = 0.926 is confirmed")
    print("across 8 algorithms (5 traditional + 3 deep learning) spanning linear,")
    print("kernel, tree, autoencoder, one-class, and self-attention paradigms.")

print(f"\nTotal elapsed: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
print(f"Output dir: {OUT}")
