#!/usr/bin/env python3
"""Fair DL baseline comparison with Optuna tuning — parallel across 3 GPUs."""
import sys, os, time, json, warnings
sys.path.insert(0, '/workspace/dbsignal/src/shared')
os.environ['OPENBLAS_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import multiprocessing as mp

OUT_DIR = Path('/workspace/dbsignal/paper_rebuttal/results/dl_fair')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Data loading (shared, done once in main process) ──
def load_data():
    base = Path('/workspace/dbsignal/data/features_v3')
    train_feats = np.load(base / 'train_features.npy', mmap_mode='r')
    train_anom = np.load(base / 'train_anomaly_labels.npy')
    test_feats = np.load(base / 'test_features.npy', mmap_mode='r')
    test_anom = np.load(base / 'test_anomaly_labels.npy')

    rng = np.random.RandomState(42)
    normal_idx = np.where(train_anom == 0)[0]
    fit_idx = rng.choice(normal_idx, 200000, replace=False)
    X_all = np.array(train_feats[fit_idx])
    scaler = StandardScaler().fit(X_all)

    # 80/20 train/val split
    n_val = 40000
    X_train = scaler.transform(X_all[:-n_val])
    X_val = scaler.transform(X_all[-n_val:])
    X_test = scaler.transform(np.array(test_feats))
    y_test = np.array(test_anom)
    return X_train, X_val, X_test, y_test

# ── Model definitions ──
class FAE(nn.Module):
    def __init__(self, input_dim, hidden_dims, dropout):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        enc, dec = [], []
        for i in range(len(dims)-1):
            enc.append(nn.Linear(dims[i], dims[i+1]))
            enc.append(nn.ReLU())
            enc.append(nn.Dropout(dropout))
        rev_dims = list(reversed(dims))
        for i in range(len(rev_dims)-1):
            dec.append(nn.Linear(rev_dims[i], rev_dims[i+1]))
            if i < len(rev_dims)-2:
                dec.append(nn.ReLU())
                dec.append(nn.Dropout(dropout))
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)
    def forward(self, x):
        return self.decoder(self.encoder(x))

class DeepSVDD(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        layers = []
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class TransformerAE(nn.Module):
    def __init__(self, input_dim, d_model, n_heads, n_layers, dropout):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model*4, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.decoder = nn.Linear(d_model, input_dim)
    def forward(self, x):
        h = self.input_proj(x).unsqueeze(1)
        h = self.encoder(h).squeeze(1)
        return self.decoder(h)

# ── Training utilities ──
def train_ae(model, X_train, X_val, device, lr, batch_size, epochs=200, patience=20):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_ds = DataLoader(TensorDataset(torch.FloatTensor(X_train)), batch_size=batch_size, shuffle=True)
    val_t = torch.FloatTensor(X_val).to(device)
    best_loss, wait = float('inf'), 0
    for ep in range(epochs):
        model.train()
        for (batch,) in train_ds:
            batch = batch.to(device)
            loss = ((model(batch) - batch)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = ((model(val_t) - val_t)**2).mean().item()
        if val_loss < best_loss:
            best_loss = val_loss; wait = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state)
    return model

def train_svdd(model, X_train, X_val, device, lr, wd, batch_size, epochs=200, patience=20):
    model.to(device)
    # Compute center
    model.eval()
    with torch.no_grad():
        c = model(torch.FloatTensor(X_train[:10000]).to(device)).mean(0).detach()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    train_ds = DataLoader(TensorDataset(torch.FloatTensor(X_train)), batch_size=batch_size, shuffle=True)
    val_t = torch.FloatTensor(X_val).to(device)
    best_loss, wait = float('inf'), 0
    for ep in range(epochs):
        model.train()
        for (batch,) in train_ds:
            batch = batch.to(device)
            loss = ((model(batch) - c)**2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = ((model(val_t) - c)**2).sum(1).mean().item()
        if val_loss < best_loss:
            best_loss = val_loss; wait = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience: break
    model.load_state_dict(best_state)
    return model, c

def score_ae(model, X, device, batch_size=100000):
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            b = torch.FloatTensor(X[i:i+batch_size]).to(device)
            scores.append(((model(b) - b)**2).mean(1).cpu().numpy())
    return np.concatenate(scores)

def score_svdd(model, c, X, device, batch_size=100000):
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            b = torch.FloatTensor(X[i:i+batch_size]).to(device)
            scores.append(((model(b) - c)**2).sum(1).cpu().numpy())
    return np.concatenate(scores)

# ── Per-model Optuna runner (runs in subprocess) ──
def run_fae(gpu_id, X_train, X_val, X_test, y_test, n_trials=30):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = torch.device(f'cuda:{gpu_id}')
    print(f"[GPU {gpu_id}] FAE: starting {n_trials} trials", flush=True)
    best_auc, best_cfg = 0, {}

    def objective(trial):
        hd_choice = trial.suggest_categorical('hidden', ['128_64_32', '256_128_64', '128_64', '256_128_64_32'])
        hd_map = {'128_64_32': (128,64,32), '256_128_64': (256,128,64), '128_64': (128,64), '256_128_64_32': (256,128,64,32)}
        hd = hd_map[hd_choice]
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        dropout = trial.suggest_float('dropout', 0.0, 0.3)
        bs = trial.suggest_categorical('batch_size', [1024, 2048, 4096])
        model = FAE(46, hd, dropout)
        model = train_ae(model, X_train, X_val, device, lr, bs)
        val_scores = score_ae(model, X_val, device)
        # Use negative val loss as proxy (lower = better reconstruction of normal)
        return -val_scores.mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    # Retrain best and evaluate on test
    bp = study.best_params
    hd_map = {'128_64_32': (128,64,32), '256_128_64': (256,128,64), '128_64': (128,64), '256_128_64_32': (256,128,64,32)}
    model = FAE(46, hd_map[bp['hidden']], bp['dropout'])
    model = train_ae(model, X_train, X_val, device, bp['lr'], bp['batch_size'])
    test_scores = score_ae(model, X_test, device)
    auc = roc_auc_score(y_test, test_scores)
    print(f"[GPU {gpu_id}] FAE: best AUC={auc:.6f}, params={bp}", flush=True)
    return {'model': 'FAE', 'auc': round(auc, 6), 'best_params': bp, 'n_trials': n_trials}

def run_svdd(gpu_id, X_train, X_val, X_test, y_test, n_trials=30):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = torch.device(f'cuda:{gpu_id}')
    print(f"[GPU {gpu_id}] Deep SVDD: starting {n_trials} trials", flush=True)

    def objective(trial):
        hd_choice = trial.suggest_categorical('hidden', ['128_64_32', '256_128_64', '128_64'])
        hd_map = {'128_64_32': (128,64,32), '256_128_64': (256,128,64), '128_64': (128,64)}
        hd = hd_map[hd_choice]
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        wd = trial.suggest_float('wd', 1e-6, 1e-3, log=True)
        bs = trial.suggest_categorical('batch_size', [1024, 2048, 4096])
        model = DeepSVDD(46, hd)
        model, c = train_svdd(model, X_train, X_val, device, lr, wd, bs)
        val_scores = score_svdd(model, c, X_val, device)
        return -val_scores.mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    bp = study.best_params
    hd_map = {'128_64_32': (128,64,32), '256_128_64': (256,128,64), '128_64': (128,64)}
    model = DeepSVDD(46, hd_map[bp['hidden']])
    model, c = train_svdd(model, X_train, X_val, device, bp['lr'], bp['wd'], bp['batch_size'])
    test_scores = score_svdd(model, c, X_test, device)
    auc = roc_auc_score(y_test, test_scores)
    print(f"[GPU {gpu_id}] Deep SVDD: best AUC={auc:.6f}, params={bp}", flush=True)
    return {'model': 'Deep SVDD', 'auc': round(auc, 6), 'best_params': bp, 'n_trials': n_trials}

def run_tae(gpu_id, X_train, X_val, X_test, y_test, n_trials=30):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = torch.device(f'cuda:{gpu_id}')
    print(f"[GPU {gpu_id}] Transformer AE: starting {n_trials} trials", flush=True)

    def objective(trial):
        d_model = trial.suggest_categorical('d_model', [32, 64, 128])
        n_heads = trial.suggest_categorical('n_heads', [2, 4, 8])
        if d_model % n_heads != 0:
            n_heads = min(h for h in [2,4,8] if d_model % h == 0)
        n_layers = trial.suggest_int('n_layers', 1, 3)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        dropout = trial.suggest_float('dropout', 0.0, 0.3)
        bs = trial.suggest_categorical('batch_size', [1024, 2048, 4096])
        model = TransformerAE(46, d_model, n_heads, n_layers, dropout)
        model = train_ae(model, X_train, X_val, device, lr, bs)
        val_scores = score_ae(model, X_val, device)
        return -val_scores.mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    bp = study.best_params
    d_model = bp['d_model']
    n_heads = bp['n_heads']
    if d_model % n_heads != 0:
        n_heads = min(h for h in [2,4,8] if d_model % h == 0)
    model = TransformerAE(46, d_model, n_heads, bp['n_layers'], bp['dropout'])
    model = train_ae(model, X_train, X_val, device, bp['lr'], bp['batch_size'])
    test_scores = score_ae(model, X_test, device)
    auc = roc_auc_score(y_test, test_scores)
    print(f"[GPU {gpu_id}] Transformer AE: best AUC={auc:.6f}, params={bp}", flush=True)
    return {'model': 'Transformer AE', 'auc': round(auc, 6), 'best_params': bp, 'n_trials': n_trials}

def run_model_worker(args):
    func, gpu_id, X_train, X_val, X_test, y_test = args
    return func(gpu_id, X_train, X_val, X_test, y_test)

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    t0 = time.time()
    print("Loading data...", flush=True)
    X_train, X_val, X_test, y_test = load_data()
    print(f"Data loaded: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}", flush=True)

    print("\nRunning 3 models on 3 GPUs in parallel...", flush=True)

    # Run in parallel using separate processes
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(run_fae, 0, X_train, X_val, X_test, y_test, 30),
            executor.submit(run_svdd, 1, X_train, X_val, X_test, y_test, 30),
            executor.submit(run_tae, 2, X_train, X_val, X_test, y_test, 30),
        ]
        results = [f.result() for f in futures]

    elapsed = time.time() - t0

    # Compare with original (fixed HP) results
    original = {
        'FAE': 0.837, 'Deep SVDD': 0.763, 'Transformer AE': 0.818
    }

    report = {
        'experiment': 'DL Fair Comparison (200K data + Optuna 30 trials)',
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'elapsed_sec': round(elapsed, 1),
        'data': {'train': X_train.shape[0], 'val': X_val.shape[0], 'test': X_test.shape[0]},
        'pca_spe_baseline_auc': 0.926,
        'results': {},
        'ceiling_broken': False,
    }

    print(f"\n{'='*60}")
    print(f"FAIR DL BASELINE COMPARISON — RESULTS")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Original':>10} {'Tuned':>10} {'Delta':>10} {'< 0.926?':>10}")
    print(f"{'-'*60}")

    for r in results:
        name = r['model']
        orig = original.get(name, 0)
        tuned = r['auc']
        delta = tuned - orig
        below = tuned <= 0.926
        print(f"{name:<20} {orig:>10.3f} {tuned:>10.6f} {delta:>+10.3f} {'YES' if below else 'NO !!!':>10}")
        report['results'][name] = {
            'original_auc': orig,
            'tuned_auc': tuned,
            'delta': round(delta, 6),
            'below_ceiling': below,
            'best_params': r['best_params'],
            'n_trials': r['n_trials'],
        }
        if not below:
            report['ceiling_broken'] = True

    print(f"\nTotal elapsed: {elapsed:.0f}s ({elapsed/60:.1f}m)")
    print(f"Ceiling (0.926) broken: {report['ceiling_broken']}")

    with open(OUT_DIR / 'dl_fair_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved: {OUT_DIR / 'dl_fair_report.json'}")
