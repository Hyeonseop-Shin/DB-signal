"""SMD dataset utilities."""
import numpy as np
import os
from pathlib import Path
from sklearn.preprocessing import StandardScaler

SMD_DIR = Path('/workspace/dbsignal/data/smd')
SMD_RESULTS = Path('/workspace/dbsignal/results/smd')

def list_servers():
    return sorted([f.replace('.txt','') for f in os.listdir(SMD_DIR / 'train')])

def load_server(server_id):
    train = np.loadtxt(SMD_DIR / 'train' / f'{server_id}.txt', delimiter=',')
    test = np.loadtxt(SMD_DIR / 'test' / f'{server_id}.txt', delimiter=',')
    label = np.loadtxt(SMD_DIR / 'test_label' / f'{server_id}.txt', delimiter=',')
    return train, test, label

def point_adjust_scores(y_true, y_pred):
    """Point-adjust protocol: if any point in an anomaly segment is detected,
    mark the entire segment as detected.
    Reference: OmniAnomaly eval_methods.py"""
    y_pred_pa = y_pred.copy()
    in_segment = False
    seg_start = 0
    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_segment:
            seg_start = i
            in_segment = True
        elif y_true[i] == 0 and in_segment:
            if y_pred[seg_start:i].any():
                y_pred_pa[seg_start:i] = 1
            in_segment = False
    if in_segment:
        if y_pred[seg_start:].any():
            y_pred_pa[seg_start:] = 1
    return y_pred_pa

def best_f1_threshold(y_true, scores, n_thresholds=200):
    """Find threshold that maximizes F1 (with point-adjust)."""
    thresholds = np.percentile(scores, np.linspace(90, 100, n_thresholds))
    best_f1, best_thr = 0, 0
    for thr in thresholds:
        preds = (scores > thr).astype(int)
        preds_pa = point_adjust_scores(y_true, preds)
        tp = ((preds_pa == 1) & (y_true == 1)).sum()
        fp = ((preds_pa == 1) & (y_true == 0)).sum()
        fn = ((preds_pa == 0) & (y_true == 1)).sum()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2*p*r/(p+r) if (p+r) > 0 else 0
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_f1, best_thr
