"""Fair Deep Learning Baseline Comparison with Optuna HP Tuning — RAID 2026 rebuttal.

Addresses reviewer concern: original DL baselines (Deep SVDD=0.763, VAE=0.810,
Transformer AE=0.818) used only 80-200K events with fixed hyperparameters, while
PCA+SPE used 4.58M events. This experiment gives DL models a FAIR shot:

  - 200K normal training events (2x the original)
  - 30 Optuna trials per model with early stopping
  - 3 models: FAE (Feedforward AE), Deep SVDD, Transformer AE
  - Sequential execution on GPU 0

Success criterion: if ALL tuned models still score AUC <= 0.926, the ceiling is
confirmed even under fair conditions.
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
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore', category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path('/workspace/dbsignal/data/features_v3')
OUT = Path('/workspace/dbsignal/paper_rebuttal/results/dl_fair')
OUT.mkdir(parents=True, exist_ok=True)

N_TRAIN = 200_000
N_TRIALS = 30
MAX_EPOCHS = 200
PATIENCE = 20
VAL_FRAC = 0.2
SEED = 42
INPUT_DIM = 46

device = torch.device('cuda:0')
print(f"Device: {device} ({torch.cuda.get_device_name(0)})")

start_global = time.time()

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
print(f"\n[{time.strftime('%H:%M:%S')}] Loading data ...")

train_feats = np.load(DATA_DIR / 'train_features.npy', mmap_mode='r')
train_anom = np.load(DATA_DIR / 'train_anomaly_labels.npy')
test_feats = np.load(DATA_DIR / 'test_features.npy', mmap_mode='r')
test_anom = np.load(DATA_DIR / 'test_anomaly_labels.npy')

rng = np.random.RandomState(SEED)
normal_idx = np.where(train_anom == 0)[0]
fit_idx = rng.choice(normal_idx, N_TRAIN, replace=False)
X_train_all = np.array(train_feats[fit_idx])

scaler = StandardScaler().fit(X_train_all)
X_train_scaled = scaler.transform(X_train_all).astype(np.float32)
X_test_scaled = scaler.transform(np.array(test_feats)).astype(np.float32)
y_test = np.array(test_anom)

# Train/val split for Optuna objective
n_val = int(N_TRAIN * VAL_FRAC)
perm = rng.permutation(N_TRAIN)
val_idx = perm[:n_val]
trn_idx = perm[n_val:]
X_trn = X_train_scaled[trn_idx]
X_val = X_train_scaled[val_idx]

print(f"  Train: {X_trn.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test_scaled.shape[0]}")
print(f"  Test labels: normal={int((y_test == 0).sum())}, anomaly={int((y_test == 1).sum())}")


# ---------------------------------------------------------------------------
# Helper: Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, scores):
    """Compute AUC-ROC, PR-AUC, best-F1, TPR@FPR=1%."""
    auc = roc_auc_score(y_true, scores)
    prauc = average_precision_score(y_true, scores)

    thresholds = np.percentile(scores, np.linspace(0.1, 99.9, 500))
    best_f1, best_thr = -1.0, thresholds[0]
    for thr in thresholds:
        pred = (scores >= thr).astype(int)
        f = f1_score(y_true, pred, zero_division=0)
        if f > best_f1:
            best_f1, best_thr = f, thr

    neg_scores = scores[y_true == 0]
    thr_fpr1 = np.percentile(neg_scores, 99.0)
    tpr_at_fpr1 = float((scores[y_true == 1] >= thr_fpr1).mean())

    return {
        'auc_roc': float(auc),
        'pr_auc': float(prauc),
        'best_f1': float(best_f1),
        'tpr_at_fpr1pct': float(tpr_at_fpr1),
    }


def bootstrap_auc_ci(y_true, scores, n_iter=200, seed=0, max_samples=100000):
    """Stratified bootstrap 95% CI for AUC-ROC."""
    rng_b = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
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
# Training helpers
# ---------------------------------------------------------------------------
def make_loaders(X_t, X_v, batch_size):
    trn_ds = TensorDataset(torch.from_numpy(X_t))
    val_ds = TensorDataset(torch.from_numpy(X_v))
    trn_loader = DataLoader(trn_ds, batch_size=batch_size, shuffle=True,
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)
    return trn_loader, val_loader


def train_loop(model, optimizer, scheduler, trn_loader, val_loader,
               loss_fn, max_epochs, patience):
    """Generic early-stopping training loop. Returns best val loss."""
    best_val_loss = float('inf')
    patience_counter = 0
    best_state = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        n_b = 0
        for (batch,) in trn_loader:
            batch = batch.to(device)
            loss = loss_fn(model, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            n_b += 1
        train_loss /= n_b
        scheduler.step()

        model.eval()
        val_loss = 0.0
        n_vb = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                loss = loss_fn(model, batch)
                val_loss += loss.item()
                n_vb += 1
        val_loss /= n_vb

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return best_val_loss


def score_reconstruction(model, X, batch_size=4096):
    """Score = reconstruction MSE per sample."""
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


# ===========================================================================
# MODEL 1: FAE (Feedforward Autoencoder)
# ===========================================================================
class FAE(nn.Module):
    def __init__(self, in_dim=46, hidden_dims=(128, 64, 32), dropout=0.0):
        super().__init__()
        # Encoder
        enc_layers = []
        prev = in_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.ReLU()])
            if dropout > 0:
                enc_layers.append(nn.Dropout(dropout))
            prev = h
        self.encoder = nn.Sequential(*enc_layers)
        # Decoder (mirror)
        dec_layers = []
        for h in reversed(hidden_dims[:-1]):
            dec_layers.extend([nn.Linear(prev, h), nn.ReLU()])
            if dropout > 0:
                dec_layers.append(nn.Dropout(dropout))
            prev = h
        dec_layers.append(nn.Linear(prev, in_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def fae_loss(model, batch):
    recon = model(batch)
    return F.mse_loss(recon, batch)


def objective_fae(trial):
    hd_choices = [(128, 64, 32), (256, 128, 64), (128, 64), (256, 128, 64, 32)]
    hd_idx = trial.suggest_categorical('hidden_dims_idx', list(range(len(hd_choices))))
    hidden_dims = hd_choices[hd_idx]
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float('dropout', 0.0, 0.3)
    batch_size = trial.suggest_categorical('batch_size', [1024, 2048, 4096])

    model = FAE(in_dim=INPUT_DIM, hidden_dims=hidden_dims, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    trn_loader, val_loader = make_loaders(X_trn, X_val, batch_size)

    val_loss = train_loop(model, optimizer, scheduler, trn_loader, val_loader,
                          fae_loss, MAX_EPOCHS, PATIENCE)
    return val_loss


# ===========================================================================
# MODEL 2: Deep SVDD
# ===========================================================================
class DeepSVDDNet(nn.Module):
    def __init__(self, in_dim=46, hidden_dims=(128, 64, 32)):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def objective_svdd(trial):
    hd_choices = [(128, 64, 32), (256, 128, 64), (128, 64)]
    hd_idx = trial.suggest_categorical('hidden_dims_idx', list(range(len(hd_choices))))
    hidden_dims = hd_choices[hd_idx]
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    wd = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical('batch_size', [1024, 2048, 4096])

    model = DeepSVDDNet(in_dim=INPUT_DIM, hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    trn_loader, val_loader = make_loaders(X_trn, X_val, batch_size)

    # Compute center c from initial forward pass
    model.eval()
    with torch.no_grad():
        embeddings = []
        for (batch,) in trn_loader:
            embeddings.append(model(batch.to(device)))
        c = torch.cat(embeddings, dim=0).mean(dim=0)

    def svdd_loss(mdl, batch):
        z = mdl(batch)
        return ((z - c) ** 2).sum(dim=1).mean()

    val_loss = train_loop(model, optimizer, scheduler, trn_loader, val_loader,
                          svdd_loss, MAX_EPOCHS, PATIENCE)
    return val_loss


def score_svdd(model, c, X, batch_size=4096):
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


# ===========================================================================
# MODEL 3: Transformer AE
# ===========================================================================
class TransformerAE(nn.Module):
    def __init__(self, n_features=46, d_model=32, nhead=4, num_layers=2,
                 dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.n_features = n_features
        self.d_model = d_model
        self.input_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.input_proj(x.unsqueeze(-1))
        h = h + self.pos_embed
        h = self.transformer_encoder(h)
        return self.output_proj(h).squeeze(-1)


def tae_loss(model, batch):
    recon = model(batch)
    return F.mse_loss(recon, batch)


def objective_tae(trial):
    d_model = trial.suggest_categorical('d_model', [32, 64, 128])
    n_heads = trial.suggest_categorical('n_heads', [2, 4, 8])
    # Ensure d_model is divisible by n_heads
    if d_model % n_heads != 0:
        raise optuna.TrialPruned()
    n_layers = trial.suggest_categorical('n_layers', [1, 2, 3])
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float('dropout', 0.0, 0.3)
    batch_size = trial.suggest_categorical('batch_size', [1024, 2048, 4096])

    model = TransformerAE(
        n_features=INPUT_DIM, d_model=d_model, nhead=n_heads,
        num_layers=n_layers, dim_feedforward=d_model * 4,
        dropout=dropout
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    trn_loader, val_loader = make_loaders(X_trn, X_val, batch_size)

    val_loss = train_loop(model, optimizer, scheduler, trn_loader, val_loader,
                          tae_loss, MAX_EPOCHS, PATIENCE)
    return val_loss


# ===========================================================================
# Retrain best config on FULL training data (trn + val) and evaluate on test
# ===========================================================================
def retrain_fae(params):
    """Retrain FAE with best params on full X_train_scaled, score on test."""
    hd_choices = [(128, 64, 32), (256, 128, 64), (128, 64), (256, 128, 64, 32)]
    hidden_dims = hd_choices[params['hidden_dims_idx']]
    model = FAE(in_dim=INPUT_DIM, hidden_dims=hidden_dims,
                dropout=params['dropout']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    # Use 80/20 split of full data for early stopping
    n_v = int(len(X_train_scaled) * 0.1)
    perm2 = rng.permutation(len(X_train_scaled))
    Xf_trn = X_train_scaled[perm2[n_v:]]
    Xf_val = X_train_scaled[perm2[:n_v]]
    trn_loader, val_loader = make_loaders(Xf_trn, Xf_val, params['batch_size'])
    train_loop(model, optimizer, scheduler, trn_loader, val_loader,
               fae_loss, MAX_EPOCHS, PATIENCE)
    return model


def retrain_svdd(params):
    """Retrain Deep SVDD with best params on full X_train_scaled."""
    hd_choices = [(128, 64, 32), (256, 128, 64), (128, 64)]
    hidden_dims = hd_choices[params['hidden_dims_idx']]
    model = DeepSVDDNet(in_dim=INPUT_DIM, hidden_dims=hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'],
                                 weight_decay=params['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    n_v = int(len(X_train_scaled) * 0.1)
    perm2 = rng.permutation(len(X_train_scaled))
    Xf_trn = X_train_scaled[perm2[n_v:]]
    Xf_val = X_train_scaled[perm2[:n_v]]
    trn_loader, val_loader = make_loaders(Xf_trn, Xf_val, params['batch_size'])

    # Compute center c
    model.eval()
    with torch.no_grad():
        embeddings = []
        for (batch,) in trn_loader:
            embeddings.append(model(batch.to(device)))
        c = torch.cat(embeddings, dim=0).mean(dim=0)

    def svdd_loss_fn(mdl, batch):
        z = mdl(batch)
        return ((z - c) ** 2).sum(dim=1).mean()

    train_loop(model, optimizer, scheduler, trn_loader, val_loader,
               svdd_loss_fn, MAX_EPOCHS, PATIENCE)
    return model, c


def retrain_tae(params):
    """Retrain Transformer AE with best params on full X_train_scaled."""
    model = TransformerAE(
        n_features=INPUT_DIM, d_model=params['d_model'],
        nhead=params['n_heads'], num_layers=params['n_layers'],
        dim_feedforward=params['d_model'] * 4, dropout=params['dropout']
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)

    n_v = int(len(X_train_scaled) * 0.1)
    perm2 = rng.permutation(len(X_train_scaled))
    Xf_trn = X_train_scaled[perm2[n_v:]]
    Xf_val = X_train_scaled[perm2[:n_v]]
    trn_loader, val_loader = make_loaders(Xf_trn, Xf_val, params['batch_size'])
    train_loop(model, optimizer, scheduler, trn_loader, val_loader,
               tae_loss, MAX_EPOCHS, PATIENCE)
    return model


# ===========================================================================
# MAIN: Run Optuna tuning + final evaluation
# ===========================================================================
all_results = {}
original_aucs = {'FAE': 0.837, 'Deep SVDD': 0.763, 'Transformer AE': 0.818}

# --- Model 1: FAE ---
print(f"\n{'='*70}")
print(f"[{time.strftime('%H:%M:%S')}] Model 1/3: FAE — Optuna {N_TRIALS} trials")
print(f"{'='*70}")
t0 = time.time()

study_fae = optuna.create_study(direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_fae.optimize(objective_fae, n_trials=N_TRIALS, show_progress_bar=True)

best_fae_params = study_fae.best_trial.params
fae_tune_time = time.time() - t0
print(f"  Best trial val_loss: {study_fae.best_value:.6f}")
print(f"  Best params: {best_fae_params}")
print(f"  Tuning time: {fae_tune_time:.1f}s")

# Retrain on full data
print(f"  Retraining on full {N_TRAIN} events ...")
t1 = time.time()
fae_model = retrain_fae(best_fae_params)
fae_retrain_time = time.time() - t1

fae_scores = score_reconstruction(fae_model, X_test_scaled)
fae_metrics = compute_metrics(y_test, fae_scores)
fae_ci = bootstrap_auc_ci(y_test, fae_scores)
fae_metrics['auc_ci_95'] = list(fae_ci)
fae_metrics['tune_time_sec'] = round(fae_tune_time, 1)
fae_metrics['retrain_time_sec'] = round(fae_retrain_time, 1)
fae_metrics['best_params'] = {k: (int(v) if isinstance(v, (np.integer,)) else v)
                               for k, v in best_fae_params.items()}
fae_metrics['original_auc'] = original_aucs['FAE']
fae_metrics['n_trials'] = N_TRIALS
all_results['FAE'] = fae_metrics

print(f"\n  FAE -> AUC={fae_metrics['auc_roc']:.4f} "
      f"CI=[{fae_ci[0]:.4f},{fae_ci[1]:.4f}] "
      f"(original: {original_aucs['FAE']:.3f})")

# Save incrementally
with open(OUT / 'dl_fair_report.json', 'w') as f:
    json.dump({'results': all_results, 'status': 'in_progress'}, f, indent=2)

# --- Model 2: Deep SVDD ---
print(f"\n{'='*70}")
print(f"[{time.strftime('%H:%M:%S')}] Model 2/3: Deep SVDD — Optuna {N_TRIALS} trials")
print(f"{'='*70}")
t0 = time.time()

study_svdd = optuna.create_study(direction='minimize',
                                  sampler=optuna.samplers.TPESampler(seed=SEED))
study_svdd.optimize(objective_svdd, n_trials=N_TRIALS, show_progress_bar=True)

best_svdd_params = study_svdd.best_trial.params
svdd_tune_time = time.time() - t0
print(f"  Best trial val_loss: {study_svdd.best_value:.6f}")
print(f"  Best params: {best_svdd_params}")
print(f"  Tuning time: {svdd_tune_time:.1f}s")

# Retrain on full data
print(f"  Retraining on full {N_TRAIN} events ...")
t1 = time.time()
svdd_model, svdd_c = retrain_svdd(best_svdd_params)
svdd_retrain_time = time.time() - t1

svdd_scores = score_svdd(svdd_model, svdd_c, X_test_scaled)
svdd_metrics = compute_metrics(y_test, svdd_scores)
svdd_ci = bootstrap_auc_ci(y_test, svdd_scores)
svdd_metrics['auc_ci_95'] = list(svdd_ci)
svdd_metrics['tune_time_sec'] = round(svdd_tune_time, 1)
svdd_metrics['retrain_time_sec'] = round(svdd_retrain_time, 1)
svdd_metrics['best_params'] = {k: (int(v) if isinstance(v, (np.integer,)) else v)
                                for k, v in best_svdd_params.items()}
svdd_metrics['original_auc'] = original_aucs['Deep SVDD']
svdd_metrics['n_trials'] = N_TRIALS
all_results['Deep SVDD'] = svdd_metrics

print(f"\n  Deep SVDD -> AUC={svdd_metrics['auc_roc']:.4f} "
      f"CI=[{svdd_ci[0]:.4f},{svdd_ci[1]:.4f}] "
      f"(original: {original_aucs['Deep SVDD']:.3f})")

with open(OUT / 'dl_fair_report.json', 'w') as f:
    json.dump({'results': all_results, 'status': 'in_progress'}, f, indent=2)

# --- Model 3: Transformer AE ---
print(f"\n{'='*70}")
print(f"[{time.strftime('%H:%M:%S')}] Model 3/3: Transformer AE — Optuna {N_TRIALS} trials")
print(f"{'='*70}")
t0 = time.time()

study_tae = optuna.create_study(direction='minimize',
                                 sampler=optuna.samplers.TPESampler(seed=SEED))
study_tae.optimize(objective_tae, n_trials=N_TRIALS, show_progress_bar=True)

best_tae_params = study_tae.best_trial.params
tae_tune_time = time.time() - t0
print(f"  Best trial val_loss: {study_tae.best_value:.6f}")
print(f"  Best params: {best_tae_params}")
print(f"  Tuning time: {tae_tune_time:.1f}s")

# Retrain on full data
print(f"  Retraining on full {N_TRAIN} events ...")
t1 = time.time()
tae_model = retrain_tae(best_tae_params)
tae_retrain_time = time.time() - t1

tae_scores = score_reconstruction(tae_model, X_test_scaled)
tae_metrics = compute_metrics(y_test, tae_scores)
tae_ci = bootstrap_auc_ci(y_test, tae_scores)
tae_metrics['auc_ci_95'] = list(tae_ci)
tae_metrics['tune_time_sec'] = round(tae_tune_time, 1)
tae_metrics['retrain_time_sec'] = round(tae_retrain_time, 1)
tae_metrics['best_params'] = {k: (int(v) if isinstance(v, (np.integer,)) else v)
                               for k, v in best_tae_params.items()}
tae_metrics['original_auc'] = original_aucs['Transformer AE']
tae_metrics['n_trials'] = N_TRIALS
all_results['Transformer AE'] = tae_metrics

print(f"\n  Transformer AE -> AUC={tae_metrics['auc_roc']:.4f} "
      f"CI=[{tae_ci[0]:.4f},{tae_ci[1]:.4f}] "
      f"(original: {original_aucs['Transformer AE']:.3f})")


# ===========================================================================
# Final Report
# ===========================================================================
elapsed_total = time.time() - start_global

ceiling_broken = any(all_results[m]['auc_roc'] > 0.926 for m in all_results)
best_dl = max(all_results, key=lambda m: all_results[m]['auc_roc'])
best_dl_auc = all_results[best_dl]['auc_roc']

report = {
    'experiment': 'Fair DL Baseline Comparison with Optuna HP Tuning',
    'purpose': ('Address reviewer concern: give DL models 200K training events '
                'and 30 Optuna trials each to show ceiling holds'),
    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    'elapsed_sec': round(elapsed_total, 1),
    'device': str(device),
    'gpu': torch.cuda.get_device_name(0),
    'config': {
        'n_train': N_TRAIN,
        'n_trials_per_model': N_TRIALS,
        'max_epochs': MAX_EPOCHS,
        'early_stop_patience': PATIENCE,
        'val_fraction': VAL_FRAC,
        'seed': SEED,
        'feature_dim': INPUT_DIM,
    },
    'data_summary': {
        'train_normal_fit': N_TRAIN,
        'train_split': int(X_trn.shape[0]),
        'val_split': int(X_val.shape[0]),
        'test_total': int(X_test_scaled.shape[0]),
        'test_normal': int((y_test == 0).sum()),
        'test_anomaly': int((y_test == 1).sum()),
    },
    'results': all_results,
    'comparison': {
        model_name: {
            'original_auc': original_aucs[model_name],
            'tuned_auc': all_results[model_name]['auc_roc'],
            'improvement': round(all_results[model_name]['auc_roc'] - original_aucs[model_name], 4),
        }
        for model_name in all_results
    },
    'ceiling_analysis': {
        'pca_spe_auc': 0.926,
        'best_tuned_model': best_dl,
        'best_tuned_auc': best_dl_auc,
        'ceiling_broken': ceiling_broken,
        'verdict': (
            f"CEILING BROKEN by {best_dl} (AUC={best_dl_auc:.4f} > 0.926)"
            if ceiling_broken else
            f"Ceiling CONFIRMED: even with 200K events and 30 Optuna trials, "
            f"best DL model ({best_dl}) achieves AUC={best_dl_auc:.4f} <= 0.926"
        ),
    },
}

with open(OUT / 'dl_fair_report.json', 'w') as f:
    json.dump(report, f, indent=2)
print(f"\n[{time.strftime('%H:%M:%S')}] Report saved -> {OUT / 'dl_fair_report.json'}")


# ---------------------------------------------------------------------------
# Summary Table
# ---------------------------------------------------------------------------
print(f"\n{'='*78}")
print("FAIR DL BASELINE COMPARISON — SUMMARY")
print(f"{'='*78}")
print(f"\n{'Model':<18s} {'Orig AUC':>10s} {'Tuned AUC':>11s} {'Delta':>8s} "
      f"{'PR-AUC':>8s} {'F1':>7s} {'TPR@1%':>8s} {'Tune(s)':>8s}")
print("-" * 85)
for name in ['FAE', 'Deep SVDD', 'Transformer AE']:
    r = all_results[name]
    delta = r['auc_roc'] - original_aucs[name]
    print(f"{name:<18s} {original_aucs[name]:>10.3f} {r['auc_roc']:>11.4f} "
          f"{delta:>+8.4f} {r['pr_auc']:>8.4f} {r['best_f1']:>7.4f} "
          f"{r['tpr_at_fpr1pct']:>8.4f} {r['tune_time_sec']:>7.1f}")
print("-" * 85)
print(f"{'PCA+SPE (k=30)':<18s} {'---':>10s} {'0.9260':>11s} {'---':>8s} "
      f"{'---':>8s} {'0.9170':>7s} {'0.0230':>8s} {'<1':>7s}")
print(f"\nVerdict: {report['ceiling_analysis']['verdict']}")

if ceiling_broken:
    print("\n*** WARNING: A DL model broke the AUC=0.926 ceiling! Review results. ***")
else:
    print("\nConclusion: The per-event detection ceiling at AUC=0.926 is confirmed.")
    print("Even with 2x training data (200K vs 80-100K) and 30 Optuna HP trials,")
    print("no DL architecture breaks the ceiling set by PCA+SPE.")

print(f"\nTotal elapsed: {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")
print(f"Output: {OUT}")
