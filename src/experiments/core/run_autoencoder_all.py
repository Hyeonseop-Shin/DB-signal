"""Combined FAE + LSTM-AE + DPAE experiment. Optimized for CPU."""
import sys
sys.path.insert(0, '/workspace/dbsignal/src/shared')

import numpy as np
import json, time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common

torch.manual_seed(42)
np.random.seed(42)

OUT_FAE = common.RESULTS_DIR / 'autoencoder' / 'fae'
OUT_LSTM = common.RESULTS_DIR / 'autoencoder' / 'lstm_ae'
OUT_DPAE = common.RESULTS_DIR / 'autoencoder' / 'dpae'
for d in [OUT_FAE, OUT_LSTM, OUT_DPAE]:
    d.mkdir(parents=True, exist_ok=True)

BASE = common.DATA_DIR / 'features_v3'


# =====================================================
# FAE: Feedforward Autoencoder
# =====================================================
class FAE(nn.Module):
    def __init__(self, input_dim=46, bottleneck=16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(32, 24), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(24, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 24), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(24, 32), nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# =====================================================
# LSTM-AE: LSTM Autoencoder
# =====================================================
class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features=6, hidden=32, latent=16, seq_len=32):
        super().__init__()
        self.seq_len = seq_len
        # Encoder
        self.enc_lstm = nn.LSTM(n_features, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.to_latent = nn.Linear(hidden * 2, latent)
        # Decoder
        self.from_latent = nn.Linear(latent, hidden)
        self.dec_lstm = nn.LSTM(hidden, hidden, num_layers=1, batch_first=True)
        self.output = nn.Linear(hidden, n_features)

    def forward(self, x):
        _, (h_n, _) = self.enc_lstm(x)
        h = torch.cat([h_n[0], h_n[1]], dim=-1)
        z = self.to_latent(h)
        h_dec = self.from_latent(z).unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.dec_lstm(h_dec)
        return self.output(out)


# =====================================================
# Training utility
# =====================================================
def train_model(model, X_train, X_val, epochs=50, batch_size=256, lr=1e-3, patience=5, clip=1.0):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.MSELoss()

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)

    best_val, best_state, no_improve = float('inf'), None, 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for (batch,) in train_dl:
            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        train_loss = epoch_loss / len(X_train)

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = criterion(val_out, X_val_t).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:>3}/{epochs}: train={train_loss:.6f} val={val_loss:.6f}")

        if no_improve >= patience:
            print(f"    Early stop at epoch {epoch+1}")
            break

    if best_state:
        model.load_state_dict(best_state)
    return train_losses, val_losses


def score_mse(model, X, batch_size=4096):
    """Compute per-sample MSE reconstruction error."""
    model.eval()
    scores = []
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i+batch_size]
            recon = model(batch)
            mse = torch.mean((batch - recon) ** 2, dim=tuple(range(1, batch.dim())))
            scores.append(mse.numpy())
    return np.concatenate(scores)


def evaluate(scores, labels, name=""):
    """Compute AUC, PR-AUC, threshold optimization."""
    auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)
    fpr, tpr, thr = roc_curve(labels, scores)
    # Max F1
    prec, rec, thr_pr = precision_recall_curve(labels, scores)
    f1 = 2 * prec * rec / (prec + rec + 1e-10)
    best_idx = np.argmax(f1)
    best_f1 = f1[best_idx]
    best_thr = thr_pr[min(best_idx, len(thr_pr)-1)]
    # TPR at fixed FPR
    tpr_at_1 = float(np.interp(0.01, fpr, tpr))
    tpr_at_5 = float(np.interp(0.05, fpr, tpr))
    print(f"  {name}: AUC={auc:.4f}, PR-AUC={pr_auc:.4f}, F1={best_f1:.4f}, TPR@1%={tpr_at_1:.4f}, TPR@5%={tpr_at_5:.4f}")
    return {
        'auc': float(auc), 'pr_auc': float(pr_auc), 'best_f1': float(best_f1),
        'best_threshold': float(best_thr),
        'tpr_at_fpr_1pct': tpr_at_1, 'tpr_at_fpr_5pct': tpr_at_5,
        'fpr': fpr.tolist(), 'tpr': tpr.tolist(),
    }


# =====================================================
# Main
# =====================================================
def main():
    t0 = time.time()
    print("=" * 60)
    print("Autoencoder Experiments: FAE + LSTM-AE + DPAE")
    print("=" * 60)

    # ── Load per-event data (FAE) ──
    print("\n--- Loading per-event features ---")
    train_feats = np.load(BASE / 'train_features.npy', mmap_mode='r')
    train_anom = np.load(BASE / 'train_anomaly_labels.npy')
    test_feats = np.load(BASE / 'test_features.npy', mmap_mode='r')
    test_anom = np.load(BASE / 'test_anomaly_labels.npy')
    test_labels = np.load(BASE / 'test_labels.npy')
    val_feats = np.load(BASE / 'val_features.npy', mmap_mode='r')
    val_anom = np.load(BASE / 'val_anomaly_labels.npy')

    rng = np.random.RandomState(42)
    normal_idx = np.where(train_anom == 0)[0]
    fit_idx = rng.choice(normal_idx, 200000, replace=False)
    X_train_fae = np.array(train_feats[fit_idx])

    # Small val set for early stopping (5K normal only)
    val_normal = np.where(val_anom == 0)[0]
    val_sample = rng.choice(val_normal, min(5000, len(val_normal)), replace=False)
    X_val_fae = np.array(val_feats[val_sample])

    scaler = StandardScaler()
    X_train_fae_s = scaler.fit_transform(X_train_fae).astype(np.float32)
    X_val_fae_s = scaler.transform(X_val_fae).astype(np.float32)

    # ── FAE Training ──
    print("\n--- FAE Training ---")
    fae = FAE(46, 16)
    print(f"  Parameters: {sum(p.numel() for p in fae.parameters()):,}")
    t1 = time.time()
    fae_train_loss, fae_val_loss = train_model(
        fae, X_train_fae_s, X_val_fae_s,
        epochs=50, batch_size=4096, lr=1e-3, patience=5,
    )
    print(f"  Training time: {time.time()-t1:.1f}s")
    torch.save(fae.state_dict(), OUT_FAE / 'model.pt')

    # Score test (batched)
    print("  Scoring test set...")
    test_sample_n = rng.choice(np.where(test_anom == 0)[0], min(50000, (test_anom == 0).sum()), replace=False)
    test_sample_a = rng.choice(np.where(test_anom == 1)[0], min(50000, (test_anom == 1).sum()), replace=False)
    test_idx = np.sort(np.concatenate([test_sample_n, test_sample_a]))
    X_test_fae = scaler.transform(np.array(test_feats[test_idx])).astype(np.float32)
    test_labels_fae = test_anom[test_idx]

    fae_scores = score_mse(fae, X_test_fae)
    fae_results = evaluate(fae_scores, test_labels_fae, "FAE")

    # Per-attack detection
    test_ml = test_labels[test_idx]
    meta = json.load(open(BASE / 'metadata.json'))
    label_names = list(meta['train']['label_distribution'].keys())
    preds = (fae_scores > fae_results['best_threshold']).astype(int)
    per_attack = {}
    for lid in np.unique(test_ml):
        mask = test_ml == lid
        name = label_names[lid] if lid < len(label_names) else f'label_{lid}'
        n_det = preds[mask].sum()
        per_attack[name] = {'total': int(mask.sum()), 'detected': int(n_det),
                            'rate': float(n_det / mask.sum()) if mask.sum() > 0 else 0}
    fae_results['per_attack'] = per_attack
    print("  Per-attack (Max F1):")
    for name, v in sorted(per_attack.items(), key=lambda x: x[1]['rate'], reverse=True):
        if name != 'Normal':
            print(f"    {name:<15}: {v['detected']}/{v['total']} ({v['rate']:.1%})")

    # Save FAE report
    fae_report = {'model': 'FAE', 'architecture': '46→32→24→16→24→32→46',
                  'epochs_trained': len(fae_train_loss), **fae_results}
    common.save_report(fae_report, OUT_FAE / 'fae_report.json')

    # Plot training loss
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(fae_train_loss, label='train'); ax.plot(fae_val_loss, label='val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('FAE Training')
    ax.legend(); plt.tight_layout()
    plt.savefig(OUT_FAE / 'training_loss.png', dpi=100); plt.close()

    # ── Load time-series data (LSTM-AE) ──
    print("\n--- Loading time-series data ---")
    prep = common.DATA_DIR / 'prepared'
    X_ts_train = np.load(prep / 'ts_train_normal.npy')
    X_ts_normal_only = np.load(prep / 'ts_normal_only.npy')
    X_ts_all = np.load(prep / 'ts_all_windows.npy')
    y_ts_all = np.load(prep / 'ts_all_labels.npy')
    ts_mean = np.load(prep / 'ts_norm_mean.npy')
    ts_std = np.load(prep / 'ts_norm_std.npy')

    # Combine + normalize
    X_ts_combined = np.concatenate([X_ts_train, X_ts_normal_only], axis=0)
    X_ts_combined = ((X_ts_combined - ts_mean) / ts_std).astype(np.float32)
    X_ts_eval = ((X_ts_all - ts_mean) / ts_std).astype(np.float32)

    # Split 80/20
    n_train_ts = int(0.8 * len(X_ts_combined))
    X_train_lstm = X_ts_combined[:n_train_ts]
    X_val_lstm = X_ts_combined[n_train_ts:]
    print(f"  Train: {X_train_lstm.shape}, Val: {X_val_lstm.shape}, Eval: {X_ts_eval.shape}")

    # ── LSTM-AE Training ──
    print("\n--- LSTM-AE Training ---")
    lstm_ae = LSTMAutoencoder(n_features=6, hidden=32, latent=16, seq_len=32)
    print(f"  Parameters: {sum(p.numel() for p in lstm_ae.parameters()):,}")
    t2 = time.time()
    lstm_train_loss, lstm_val_loss = train_model(
        lstm_ae, X_train_lstm, X_val_lstm,
        epochs=100, batch_size=32, lr=1e-3, patience=10, clip=1.0,
    )
    print(f"  Training time: {time.time()-t2:.1f}s")
    torch.save(lstm_ae.state_dict(), OUT_LSTM / 'model.pt')

    # Score eval
    lstm_scores = score_mse(lstm_ae, X_ts_eval)
    lstm_results = evaluate(lstm_scores, y_ts_all, "LSTM-AE")

    # CUSUM on LSTM scores
    normal_std = lstm_scores[~y_ts_all].std()
    cusum = np.zeros(len(lstm_scores))
    drift = 0.3 * normal_std
    for i in range(1, len(cusum)):
        cusum[i] = max(0, cusum[i-1] + lstm_scores[i] - drift)
    auc_cusum = roc_auc_score(y_ts_all, cusum)
    print(f"  LSTM-AE + CUSUM: AUC={auc_cusum:.4f}")
    lstm_results['auc_cusum'] = float(auc_cusum)

    # Save LSTM report
    lstm_report = {'model': 'LSTM-AE', 'architecture': 'BiLSTM(6→32)→16→LSTM(32)→6',
                   'epochs_trained': len(lstm_train_loss), **lstm_results}
    common.save_report(lstm_report, OUT_LSTM / 'lstm_ae_report.json')

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lstm_train_loss, label='train'); ax.plot(lstm_val_loss, label='val')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('LSTM-AE Training')
    ax.legend(); plt.tight_layout()
    plt.savefig(OUT_LSTM / 'training_loss.png', dpi=100); plt.close()

    # ── DPAE: Dual-Path Combination ──
    print("\n--- DPAE: Dual-Path Combination ---")
    # FAE scores on the time-windowed evaluation (need to map)
    # Since FAE operates per-event and LSTM operates per-window, we can't directly combine
    # Instead, report them independently and recommend OR combination

    # Summary comparison
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")

    baselines = {'PCA+SPE (k=30)': 0.926, 'PCA+SPE PR-AUC': 0.878}
    print(f"\n  {'Model':<30} {'AUC':>8} {'PR-AUC':>8} {'F1':>8} {'TPR@5%':>8}")
    print("  " + "-" * 65)
    print(f"  {'[baseline] PCA+SPE':<30} {'0.926':>8} {'0.878':>8} {'0.917':>8} {'0.333':>8}")
    print(f"  {'FAE (per-event)':<30} {fae_results['auc']:>8.4f} {fae_results['pr_auc']:>8.4f} {fae_results['best_f1']:>8.4f} {fae_results['tpr_at_fpr_5pct']:>8.4f}")
    print(f"  {'LSTM-AE (time-series)':<30} {lstm_results['auc']:>8.4f} {lstm_results['pr_auc']:>8.4f} {lstm_results['best_f1']:>8.4f} {lstm_results['tpr_at_fpr_5pct']:>8.4f}")
    print(f"  {'LSTM-AE + CUSUM':<30} {auc_cusum:>8.4f}")

    # Plot: ROC comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(fae_results['fpr'], fae_results['tpr'], label=f"FAE (AUC={fae_results['auc']:.4f})")
    ax.plot(lstm_results['fpr'], lstm_results['tpr'], label=f"LSTM-AE (AUC={lstm_results['auc']:.4f})")
    ax.plot([0,1],[0,1],'k--',alpha=0.3)
    ax.axvline(0.05, color='gray', alpha=0.3, linestyle=':')
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title('ROC: FAE vs LSTM-AE')
    ax.legend()

    # Right: per-attack for FAE
    ax2 = axes[1]
    attacks = {k: v for k, v in per_attack.items() if k != 'Normal' and v['total'] > 10}
    names = sorted(attacks, key=lambda k: attacks[k]['rate'], reverse=True)
    rates = [attacks[n]['rate'] for n in names]
    colors = ['#4CAF50' if r > 0.5 else '#FF9800' if r > 0.1 else '#F44336' for r in rates]
    ax2.barh(range(len(names)), rates, color=colors)
    ax2.set_yticks(range(len(names))); ax2.set_yticklabels(names, fontsize=8)
    ax2.set_xlabel('Detection Rate'); ax2.set_title('FAE Per-Attack @ Max F1')
    for i, v in enumerate(rates):
        ax2.text(v+0.02, i, f'{v:.1%}', va='center', fontsize=7)
    ax2.set_xlim(0, 1.1)

    plt.tight_layout()
    plt.savefig(OUT_DPAE / 'autoencoder_comparison.png', dpi=150)
    plt.close()

    # Final report
    final_report = {
        'experiment': 'autoencoder_all',
        'elapsed_seconds': time.time() - t0,
        'fae': {k: v for k, v in fae_results.items() if k not in ('fpr', 'tpr')},
        'lstm_ae': {k: v for k, v in lstm_results.items() if k not in ('fpr', 'tpr')},
        'baselines': baselines,
    }
    common.save_report(final_report, OUT_DPAE / 'autoencoder_summary.json')
    print(f"\nTotal elapsed: {time.time()-t0:.0f}s")
    print(f"Saved to: {OUT_FAE}, {OUT_LSTM}, {OUT_DPAE}")


if __name__ == '__main__':
    main()
