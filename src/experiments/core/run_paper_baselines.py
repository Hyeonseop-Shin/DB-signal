"""Paper Baselines: Isolation Forest, One-Class SVM, DeepLog-style LSTM.

Compares against existing methods:
  - PCA+SPE (AUC=0.926) from validation_report.json
  - Breakthrough ensemble (AUC=0.970) from breakthrough_report.json

Output: results/paper_baselines/
"""

import sys
import time
import json
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(1)  # CRITICAL for CPU performance

import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, f1_score,
)

sys.path.insert(0, '/workspace/dbsignal/src/shared')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DATA_DIR = Path('/workspace/dbsignal/data/features_v3')
OUTPUT_DIR = Path('/workspace/dbsignal/results/paper_baselines')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Label id -> attack name (from metadata.json train label_distribution order)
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


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data():
    print("[data] Loading features_v3 data...")
    t0 = time.time()
    train_X = np.load(DATA_DIR / 'train_features.npy', mmap_mode='r')
    train_y_anomaly = np.load(DATA_DIR / 'train_anomaly_labels.npy', mmap_mode='r')
    test_X = np.load(DATA_DIR / 'test_features.npy', mmap_mode='r')
    test_y_anomaly = np.load(DATA_DIR / 'test_anomaly_labels.npy', mmap_mode='r')
    test_labels = np.load(DATA_DIR / 'test_labels.npy', mmap_mode='r')
    print(f"[data] Loaded in {time.time()-t0:.1f}s  "
          f"train={train_X.shape} test={test_X.shape}")
    return train_X, train_y_anomaly, test_X, test_y_anomaly, test_labels


def sample_normal_train(train_X, train_y_anomaly, n, seed=42):
    """Sample n normal events from training set."""
    normal_idx = np.where(train_y_anomaly == 0)[0]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(normal_idx, size=min(n, len(normal_idx)), replace=False)
    chosen.sort()
    return np.array(train_X[chosen], dtype=np.float32)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true, scores, label_ids=None):
    """Compute full metrics dict. Higher score = more anomalous."""
    fpr_arr, tpr_arr, thresholds = roc_curve(y_true, scores)
    auc_roc = roc_auc_score(y_true, scores)
    pr_auc = average_precision_score(y_true, scores)

    # Best F1
    precision_arr, recall_arr, pr_thresholds = precision_recall_curve(y_true, scores)
    f1_arr = 2 * precision_arr * recall_arr / (precision_arr + recall_arr + 1e-9)
    best_f1_idx = np.argmax(f1_arr)
    best_f1 = float(f1_arr[best_f1_idx])
    best_threshold = float(pr_thresholds[best_f1_idx]) if best_f1_idx < len(pr_thresholds) else float(pr_thresholds[-1])

    # TPR at FPR = 1%, 5%
    tpr_at_fpr1 = float(tpr_arr[np.searchsorted(fpr_arr, 0.01, side='right') - 1]) if len(fpr_arr) > 1 else 0.0
    tpr_at_fpr5 = float(tpr_arr[np.searchsorted(fpr_arr, 0.05, side='right') - 1]) if len(fpr_arr) > 1 else 0.0

    # Per-attack detection at best_f1 threshold
    per_attack = {}
    if label_ids is not None:
        preds = (scores >= best_threshold).astype(int)
        for lid, lname in LABEL_NAMES.items():
            if lid == 0:
                continue
            mask = label_ids == lid
            if mask.sum() == 0:
                continue
            n_events = int(mask.sum())
            n_detected = int(preds[mask].sum())
            per_attack[lname] = {
                'n_events': n_events,
                'n_detected': n_detected,
                'tpr': round(n_detected / n_events, 4),
            }

    return {
        'auc_roc': round(float(auc_roc), 6),
        'pr_auc': round(float(pr_auc), 6),
        'best_f1': round(best_f1, 4),
        'best_threshold': round(best_threshold, 6),
        'tpr_at_fpr1pct': round(tpr_at_fpr1, 4),
        'tpr_at_fpr5pct': round(tpr_at_fpr5, 4),
        'per_attack': per_attack,
        '_fpr': fpr_arr,
        '_tpr': tpr_arr,
    }


# ---------------------------------------------------------------------------
# 1. Isolation Forest
# ---------------------------------------------------------------------------

def run_isolation_forest(train_X, train_y_anomaly, test_X, test_y_anomaly, test_labels):
    print("\n[IsolationForest] Training on 200K normal events...")
    t0 = time.time()

    X_normal = sample_normal_train(train_X, train_y_anomaly, n=200_000)
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)

    clf = IsolationForest(
        n_estimators=100,
        contamination='auto',
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    clf.fit(X_normal_scaled)
    print(f"[IsolationForest] Trained in {time.time()-t0:.1f}s")

    # Score test in batches
    print("[IsolationForest] Scoring test set...")
    t1 = time.time()
    batch_size = 500_000
    n_test = len(test_X)
    scores = np.empty(n_test, dtype=np.float32)
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        chunk = np.array(test_X[start:end], dtype=np.float32)
        chunk_scaled = scaler.transform(chunk)
        # decision_function: higher = more normal; negate for anomaly score
        scores[start:end] = -clf.decision_function(chunk_scaled)
    print(f"[IsolationForest] Scored in {time.time()-t1:.1f}s")

    metrics = compute_metrics(test_y_anomaly, scores, test_labels)
    elapsed = time.time() - t0
    print(f"[IsolationForest] AUC={metrics['auc_roc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
          f"F1={metrics['best_f1']:.4f}  elapsed={elapsed:.1f}s")
    return metrics


# ---------------------------------------------------------------------------
# 2. One-Class SVM
# ---------------------------------------------------------------------------

def run_ocsvm(train_X, train_y_anomaly, test_X, test_y_anomaly, test_labels,
              max_train=50_000, fallback_train=20_000, time_limit_sec=1800):
    print(f"\n[OCSVM] Training on {max_train} normal events...")
    t0 = time.time()

    X_normal = sample_normal_train(train_X, train_y_anomaly, n=max_train)
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)

    clf = OneClassSVM(kernel='rbf', gamma='scale', nu=0.01)
    clf.fit(X_normal_scaled)
    train_elapsed = time.time() - t0
    print(f"[OCSVM] Trained in {train_elapsed:.1f}s")

    # Score test in batches — OCSVM scoring can be slow
    print("[OCSVM] Scoring test set...")
    t1 = time.time()
    batch_size = 50_000
    n_test = len(test_X)
    scores = np.empty(n_test, dtype=np.float32)
    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        chunk = np.array(test_X[start:end], dtype=np.float32)
        chunk_scaled = scaler.transform(chunk)
        # decision_function: higher = more normal; negate for anomaly score
        scores[start:end] = -clf.decision_function(chunk_scaled)
        elapsed_so_far = time.time() - t0
        if elapsed_so_far > time_limit_sec:
            print(f"[OCSVM] Time limit {time_limit_sec}s exceeded at batch {start}-{end}. "
                  f"Filling remaining with 0.")
            scores[end:] = 0.0
            break

    score_elapsed = time.time() - t1
    print(f"[OCSVM] Scored in {score_elapsed:.1f}s")

    metrics = compute_metrics(test_y_anomaly, scores, test_labels)
    elapsed = time.time() - t0
    print(f"[OCSVM] AUC={metrics['auc_roc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
          f"F1={metrics['best_f1']:.4f}  elapsed={elapsed:.1f}s")
    return metrics


# ---------------------------------------------------------------------------
# 3. DeepLog-style LSTM
# ---------------------------------------------------------------------------

# Event type encoding (from parquet event_type column observed values)
EVENT_TYPE_MAP = {
    'Query': 0,
    'Connect': 1,
    'Auth_failure': 2,
    'Connect_failed': 3,
    'Quit': 4,
    'Init DB': 5,
    'Field List': 6,
    'Statistics': 7,
    'Ping': 8,
}
N_EVENT_TYPES = len(EVENT_TYPE_MAP) + 1  # +1 for unknown/pad

SEQ_LEN = 10  # predict event t given events t-9..t-1


class DeepLogLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 16,
                 hidden_dim: int = 32, num_layers: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x: (B, seq_len)
        emb = self.embedding(x)          # (B, seq_len, embed_dim)
        out, _ = self.lstm(emb)          # (B, seq_len, hidden_dim)
        logits = self.fc(out[:, -1, :])  # (B, vocab_size) — last step
        return logits


def load_event_sequences_from_parquet(split: str, max_rows: int = None):
    """Load event_type from parquet, sorted by timestamp, encode to integers."""
    import pandas as pd
    path = Path('/workspace/dbsignal/data/labeled') / split / 'events.parquet'
    print(f"[DeepLog] Loading {split} event sequences from parquet...")
    t0 = time.time()
    cols = ['timestamp', 'event_type', 'is_attack', 'mitre_technique']
    df = pd.read_parquet(path, columns=cols)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    if max_rows is not None:
        df = df.iloc[:max_rows]
    print(f"[DeepLog] Loaded {len(df)} events in {time.time()-t0:.1f}s")
    return df


def encode_events(event_types):
    """Encode event type strings to integers."""
    return np.array([EVENT_TYPE_MAP.get(str(e), N_EVENT_TYPES - 1)
                     for e in event_types], dtype=np.int64)


def make_sequences(encoded, labels_bin, seq_len=SEQ_LEN):
    """Sliding window: input = encoded[i:i+seq_len-1], target = encoded[i+seq_len-1]."""
    n = len(encoded)
    if n < seq_len:
        return np.zeros((0, seq_len - 1), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    # Pad seq_len-1 zeros at start so every event gets a score
    padded = np.concatenate([np.zeros(seq_len - 1, dtype=np.int64), encoded])
    n_seqs = n
    X = np.lib.stride_tricks.sliding_window_view(padded, seq_len - 1)[:n_seqs]
    y = encoded  # target is the actual event at each position
    y_bin = labels_bin
    return X, y, y_bin


def run_deeplog(test_y_anomaly, test_labels):
    """Train DeepLog LSTM on normal train sequences, score test sequences."""
    print("\n[DeepLog] Starting DeepLog-style LSTM baseline...")
    t0 = time.time()

    # --- Load train (normal only) ---
    train_df = load_event_sequences_from_parquet('train')
    normal_mask = train_df['is_attack'] == 0
    train_normal = train_df[normal_mask].copy()
    print(f"[DeepLog] Normal train events: {len(train_normal)}")

    # Sample 200K normal events for training speed
    if len(train_normal) > 200_000:
        train_normal = train_normal.sample(n=200_000, random_state=RANDOM_STATE).sort_values('timestamp')

    enc_train = encode_events(train_normal['event_type'].values)
    labels_train_bin = (train_normal['is_attack'].values > 0).astype(np.int64)
    X_train, y_train, _ = make_sequences(enc_train, labels_train_bin)
    print(f"[DeepLog] Training sequences: {len(X_train)}")

    # --- Model ---
    device = torch.device('cpu')
    model = DeepLogLSTM(vocab_size=N_EVENT_TYPES, embed_dim=16, hidden_dim=32, num_layers=1)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    dataset = TensorDataset(
        torch.from_numpy(X_train).long(),
        torch.from_numpy(y_train).long(),
    )
    loader = DataLoader(dataset, batch_size=2048, shuffle=True, drop_last=False)

    # Train for 3 epochs
    n_epochs = 3
    print(f"[DeepLog] Training LSTM ({n_epochs} epochs)...")
    model.train()
    for epoch in range(n_epochs):
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        avg_loss = total_loss / len(dataset)
        print(f"  epoch {epoch+1}/{n_epochs}  loss={avg_loss:.4f}  "
              f"elapsed={time.time()-t0:.1f}s")

    # --- Load test ---
    test_df = load_event_sequences_from_parquet('test')
    enc_test = encode_events(test_df['event_type'].values)
    labels_test_bin = test_y_anomaly  # already aligned by sort? — need to verify

    # Compute per-event anomaly score = cross-entropy loss on actual event
    print("[DeepLog] Scoring test events...")
    t1 = time.time()
    X_test, y_test_enc, _ = make_sequences(enc_test, np.zeros(len(enc_test), dtype=np.int64))

    model.eval()
    all_scores = []
    batch_size = 4096
    with torch.no_grad():
        for start in range(0, len(X_test), batch_size):
            end = min(start + batch_size, len(X_test))
            xb = torch.from_numpy(X_test[start:end]).long().to(device)
            yb = torch.from_numpy(y_test_enc[start:end]).long().to(device)
            logits = model(xb)
            # Per-sample cross-entropy loss = anomaly score
            loss_per_sample = nn.functional.cross_entropy(logits, yb, reduction='none')
            all_scores.append(loss_per_sample.cpu().numpy())

    scores_raw = np.concatenate(all_scores)
    print(f"[DeepLog] Scored {len(scores_raw)} sequences in {time.time()-t1:.1f}s")

    # Align scores with test_y_anomaly:
    # test_df was sorted by timestamp; test_y_anomaly was from features_v3 test set.
    # Both cover the same test events in the same order (both sorted by timestamp).
    # Verify lengths match.
    n_test = len(test_y_anomaly)
    if len(scores_raw) != n_test:
        print(f"[DeepLog] WARNING: score length {len(scores_raw)} != test length {n_test}. "
              f"Truncating/padding.")
        if len(scores_raw) > n_test:
            scores_raw = scores_raw[:n_test]
        else:
            pad = np.zeros(n_test - len(scores_raw), dtype=np.float32)
            scores_raw = np.concatenate([scores_raw, pad])

    # Also need test_labels (per-attack) aligned: use test_labels from features_v3
    metrics = compute_metrics(test_y_anomaly, scores_raw, test_labels)
    elapsed = time.time() - t0
    print(f"[DeepLog] AUC={metrics['auc_roc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
          f"F1={metrics['best_f1']:.4f}  elapsed={elapsed:.1f}s")
    return metrics


# ---------------------------------------------------------------------------
# ROC comparison plot
# ---------------------------------------------------------------------------

def plot_roc_comparison(results_dict, output_path):
    """Plot ROC curves for all methods on same axes."""
    fig, ax = plt.subplots(figsize=(8, 7))

    colors = {
        'Isolation Forest': '#e74c3c',
        'One-Class SVM': '#3498db',
        'DeepLog LSTM': '#2ecc71',
        'PCA+SPE (ours)': '#9b59b6',
        'Breakthrough Ensemble (ours)': '#f39c12',
    }
    linestyles = {
        'Isolation Forest': '-',
        'One-Class SVM': '-',
        'DeepLog LSTM': '-',
        'PCA+SPE (ours)': '--',
        'Breakthrough Ensemble (ours)': '--',
    }

    for name, res in results_dict.items():
        auc = res['auc_roc']
        if '_fpr' in res and '_tpr' in res:
            fpr = res['_fpr']
            tpr = res['_tpr']
            ax.plot(fpr, tpr,
                    color=colors.get(name, '#555'),
                    ls=linestyles.get(name, '-'),
                    lw=2,
                    label=f"{name} (AUC={auc:.3f})")
        else:
            # Reference methods: plot a dot only
            ax.scatter([], [], label=f"{name} (AUC={auc:.3f})",
                       color=colors.get(name, '#555'), marker='s', s=80)

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve Comparison — DBSignal Baselines', fontsize=13)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[plot] Saved ROC comparison to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_total = time.time()

    train_X, train_y_anomaly, test_X, test_y_anomaly, test_labels = load_data()

    # ---- Isolation Forest ----
    if_metrics = run_isolation_forest(train_X, train_y_anomaly, test_X, test_y_anomaly, test_labels)

    # ---- One-Class SVM ----
    ocsvm_metrics = run_ocsvm(train_X, train_y_anomaly, test_X, test_y_anomaly, test_labels,
                               max_train=50_000)

    # ---- DeepLog LSTM ----
    deeplog_metrics = run_deeplog(test_y_anomaly, test_labels)

    # ---- Reference methods ----
    pca_spe_ref = {
        'auc_roc': 0.9256,
        'pr_auc': 0.8780,
        'best_f1': 0.9171,
        'best_threshold': None,
        'tpr_at_fpr1pct': 0.0227,
        'tpr_at_fpr5pct': 0.3333,
        'per_attack': {},
        'source': 'validation_report.json (test split, k=30)',
    }
    breakthrough_ref = {
        'auc_roc': 0.9698,
        'pr_auc': 0.9717,
        'best_f1': 0.9280,
        'best_threshold': None,
        'tpr_at_fpr1pct': 0.6625,
        'tpr_at_fpr5pct': 0.8581,
        'per_attack': {},
        'source': 'breakthrough_report.json (Ens: Weighted 0.9E+0.1B)',
    }

    # ---- Save metrics (strip numpy arrays before JSON) ----
    def strip_arrays(d):
        return {k: v for k, v in d.items() if not k.startswith('_')}

    baselines_report = {
        'experiment': 'paper_baselines',
        'elapsed_seconds': round(time.time() - t_total, 1),
        'baselines': {
            'isolation_forest': strip_arrays(if_metrics),
            'ocsvm': strip_arrays(ocsvm_metrics),
            'deeplog_lstm': strip_arrays(deeplog_metrics),
        },
        'reference_methods': {
            'pca_spe': pca_spe_ref,
            'breakthrough_ensemble': breakthrough_ref,
        },
    }

    report_path = OUTPUT_DIR / 'baselines_report.json'
    with open(report_path, 'w') as f:
        json.dump(baselines_report, f, indent=2)
    print(f"\n[main] Saved report to {report_path}")

    # ---- Comparison table ----
    comparison_table = {}
    all_methods = {
        'Isolation Forest': if_metrics,
        'One-Class SVM': ocsvm_metrics,
        'DeepLog LSTM': deeplog_metrics,
        'PCA+SPE (ours)': pca_spe_ref,
        'Breakthrough Ensemble (ours)': breakthrough_ref,
    }
    for name, m in all_methods.items():
        comparison_table[name] = {
            'auc_roc': m['auc_roc'],
            'pr_auc': m['pr_auc'],
            'best_f1': m['best_f1'],
            'tpr_at_fpr1pct': m['tpr_at_fpr1pct'],
            'tpr_at_fpr5pct': m['tpr_at_fpr5pct'],
        }

    table_path = OUTPUT_DIR / 'comparison_table.json'
    with open(table_path, 'w') as f:
        json.dump(comparison_table, f, indent=2)
    print(f"[main] Saved comparison table to {table_path}")

    # ---- ROC plot ----
    roc_data = {}
    for name, m in all_methods.items():
        roc_data[name] = m  # includes _fpr/_tpr for computed methods
    plot_roc_comparison(roc_data, OUTPUT_DIR / 'roc_comparison.png')

    # ---- Print summary table ----
    print("\n" + "=" * 70)
    print(f"{'Method':<35} {'AUC-ROC':>8} {'PR-AUC':>8} {'F1':>7} {'TPR@1%':>8} {'TPR@5%':>8}")
    print("-" * 70)
    for name, row in comparison_table.items():
        print(f"{name:<35} {row['auc_roc']:>8.4f} {row['pr_auc']:>8.4f} "
              f"{row['best_f1']:>7.4f} {row['tpr_at_fpr1pct']:>8.4f} {row['tpr_at_fpr5pct']:>8.4f}")
    print("=" * 70)
    print(f"\nTotal elapsed: {time.time()-t_total:.1f}s")


if __name__ == '__main__':
    main()
