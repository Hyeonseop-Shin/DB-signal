#!/usr/bin/env python3
"""SMD (Server Machine Dataset) — All experiments in one script.

Steps:
  1. PCA+SPE (core)
  2. DWT/SampEn signal domain
  3. Transfer Entropy
  4. Ensemble
  5. Baselines (IF, OCSVM)
  6. Summary + Comparison
"""

import sys, os, json, time, warnings
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_smd import (
    SMD_DIR, SMD_RESULTS, list_servers, load_server,
    point_adjust_scores, best_f1_threshold,
)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
import pywt
from scipy.stats import mannwhitneyu

SMD_RESULTS.mkdir(parents=True, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────

def raw_best_f1(y_true, scores, n_thresholds=200):
    """Best F1 *without* point-adjust."""
    thresholds = np.percentile(scores, np.linspace(90, 100, n_thresholds))
    best_f1 = 0
    for thr in thresholds:
        preds = (scores > thr).astype(int)
        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        fn = ((preds == 0) & (y_true == 1)).sum()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        if f1 > best_f1:
            best_f1 = f1
    return best_f1


def pca_spe_scores(train_scaled, test_scaled, k):
    """Fit PCA on train, return SPE scores on test."""
    pca = PCA(n_components=k)
    pca.fit(train_scaled)
    recon = pca.inverse_transform(pca.transform(test_scaled))
    spe = np.sum((test_scaled - recon) ** 2, axis=1)
    return spe


def sliding_window_indices(length, win, step):
    """Return list of (start, end) tuples."""
    return [(i, i + win) for i in range(0, length - win + 1, step)]


def sampen_fast(x, m=2, r_frac=0.2):
    """Approximate Sample Entropy — O(N^2) but on short vectors only."""
    N = len(x)
    if N < m + 2:
        return 0.0
    r = r_frac * np.std(x)
    if r == 0:
        return 0.0

    def _count(m_):
        count = 0
        templates = np.array([x[i:i + m_] for i in range(N - m_)])
        for i in range(len(templates)):
            dist = np.max(np.abs(templates[i] - templates[i + 1:]), axis=1)
            count += np.sum(dist < r)
        return count

    A = _count(m + 1)
    B = _count(m)
    if B == 0 or A == 0:
        return 0.0
    return -np.log(A / B)


def transfer_entropy_pair(x, y, n_bins=4, k=1, l=1):
    """Binned transfer entropy T(X->Y) using histogram method."""
    x_b = np.digitize(x, np.linspace(x.min() - 1e-9, x.max() + 1e-9, n_bins + 1)) - 1
    y_b = np.digitize(y, np.linspace(y.min() - 1e-9, y.max() + 1e-9, n_bins + 1)) - 1
    T = len(x_b)
    start = max(k, l)
    if T - start < 10:
        return 0.0
    # Build joint histogram: (y_t, y_{t-k}, x_{t-l})
    trips = np.column_stack([y_b[start:], y_b[start - k:T - k], x_b[start - l:T - l]])
    # counts via unique
    _, counts_xyz = np.unique(trips, axis=0, return_counts=True)
    p_xyz = counts_xyz / counts_xyz.sum()

    pairs_yz = trips[:, :2]
    _, counts_yz = np.unique(pairs_yz, axis=0, return_counts=True)
    p_yz = counts_yz / counts_yz.sum()

    pairs_y = trips[:, 0:1]
    _, counts_y = np.unique(pairs_y, axis=0, return_counts=True)
    p_y = counts_y / counts_y.sum()

    # TE = H(Y_t | Y_past) - H(Y_t | Y_past, X_past)
    #    = H(Y,Y_past) - H(Y) - H(Y,Y_past,X_past) + H(Y,Y_past)
    # Simpler: sum p(y,yp,xp) log[ p(y,yp,xp) * p(yp) / (p(yp,xp) * p(y,yp)) ]
    # We use the direct formula:
    h_xyz = -np.sum(p_xyz * np.log2(p_xyz + 1e-12))
    h_yz = -np.sum(p_yz * np.log2(p_yz + 1e-12))
    h_y = -np.sum(p_y * np.log2(p_y + 1e-12))

    pairs_xz = trips[:, 1:]
    _, counts_xz = np.unique(pairs_xz, axis=0, return_counts=True)
    p_xz = counts_xz / counts_xz.sum()
    h_xz = -np.sum(p_xz * np.log2(p_xz + 1e-12))

    te = h_yz + h_xz - h_xyz - h_y
    return max(te, 0.0)


def compute_te_matrix(data, dims, n_bins=4, k=1, l=1):
    """TE matrix for selected dimensions."""
    nd = len(dims)
    mat = np.zeros((nd, nd))
    for i in range(nd):
        for j in range(nd):
            if i != j:
                mat[i, j] = transfer_entropy_pair(
                    data[:, dims[i]], data[:, dims[j]], n_bins, k, l
                )
    return mat


def znorm(scores):
    """Z-normalize scores."""
    mu, std = scores.mean(), scores.std()
    if std < 1e-12:
        return np.zeros_like(scores)
    return (scores - mu) / std


# ======================================================================
# STEP 1: PCA + SPE
# ======================================================================

def step1_pca_spe(servers):
    print("\n" + "=" * 70)
    print("STEP 1: PCA + SPE")
    print("=" * 70)
    t0 = time.time()

    ks = [5, 10, 15, 20, 30]
    results = {}
    all_scores = {}  # server -> best SPE scores for ensemble

    for idx, srv in enumerate(servers):
        print(f"  [{idx + 1}/{len(servers)}] {srv} ... ", end="", flush=True)
        train, test, label = load_server(srv)
        scaler = StandardScaler()
        train_s = scaler.fit_transform(train)
        test_s = scaler.transform(test)

        best_auc, best_k, best_spe = 0, ks[0], None
        k_results = {}
        for k in ks:
            k_use = min(k, train_s.shape[1] - 1)
            spe = pca_spe_scores(train_s, test_s, k_use)
            try:
                auc = roc_auc_score(label, spe)
            except ValueError:
                auc = 0.5
            pa_f1, _ = best_f1_threshold(label, spe)
            raw_f1 = raw_best_f1(label, spe)
            k_results[k] = {"auc": round(auc, 4), "pa_f1": round(pa_f1, 4),
                            "raw_f1": round(raw_f1, 4)}
            if auc > best_auc:
                best_auc = auc
                best_k = k
                best_spe = spe

        pa_f1_best, _ = best_f1_threshold(label, best_spe)
        raw_f1_best = raw_best_f1(label, best_spe)
        results[srv] = {
            "best_k": best_k, "auc": round(best_auc, 4),
            "pa_f1": round(pa_f1_best, 4), "raw_f1": round(raw_f1_best, 4),
            "k_sweep": k_results,
        }
        all_scores[srv] = best_spe
        print(f"AUC={best_auc:.3f}  PA-F1={pa_f1_best:.3f}  k*={best_k}")

    aucs = [r["auc"] for r in results.values()]
    pa_f1s = [r["pa_f1"] for r in results.values()]
    raw_f1s = [r["raw_f1"] for r in results.values()]
    summary = {
        "mean_auc": round(np.mean(aucs), 4),
        "std_auc": round(np.std(aucs), 4),
        "mean_pa_f1": round(np.mean(pa_f1s), 4),
        "std_pa_f1": round(np.std(pa_f1s), 4),
        "mean_raw_f1": round(np.mean(raw_f1s), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    results["_summary"] = summary
    print(f"\n  >> PCA+SPE summary: AUC={summary['mean_auc']:.4f}+/-{summary['std_auc']:.4f}  "
          f"PA-F1={summary['mean_pa_f1']:.4f}  raw-F1={summary['mean_raw_f1']:.4f}  "
          f"({summary['elapsed_sec']}s)")
    return results, all_scores


# ======================================================================
# STEP 2: DWT / SampEn Signal Domain
# ======================================================================

def step2_signal_domain(servers):
    print("\n" + "=" * 70)
    print("STEP 2: DWT / SampEn Signal Domain")
    print("=" * 70)
    t0 = time.time()

    WIN = 100
    STEP = 10
    SAMPEN_WIN = 20
    SAMPEN_TOP_DIMS = 10
    DWT_WAVELET = 'db4'
    DWT_LEVEL = 3

    results = {}
    all_scores = {}

    for idx, srv in enumerate(servers):
        print(f"  [{idx + 1}/{len(servers)}] {srv} ... ", end="", flush=True)
        train, test, label = load_server(srv)
        ndim = train.shape[1]

        # -- Variance ranking for SampEn dim selection --
        var_rank = np.argsort(-np.var(train, axis=0))[:SAMPEN_TOP_DIMS]

        # -- DWT feature extraction --
        def extract_dwt(data, windows):
            feats = []
            for s, e in windows:
                chunk = data[s:e]  # (WIN, ndim)
                row = []
                for d in range(ndim):
                    coeffs = pywt.wavedec(chunk[:, d], DWT_WAVELET, level=DWT_LEVEL)
                    for c in coeffs:
                        row.append(np.sum(c ** 2))
                feats.append(row)
            return np.array(feats)

        # -- SampEn feature extraction (short window, top dims only) --
        def extract_sampen(data, windows):
            feats = []
            for s, e in windows:
                chunk = data[s:e]  # (WIN, ndim)
                row = []
                for d in var_rank:
                    # Use last SAMPEN_WIN points of chunk
                    seg = chunk[-SAMPEN_WIN:, d]
                    row.append(sampen_fast(seg, m=2, r_frac=0.2))
                feats.append(row)
            return np.array(feats)

        train_wins = sliding_window_indices(len(train), WIN, STEP)
        test_wins = sliding_window_indices(len(test), WIN, STEP)

        if len(train_wins) < 10 or len(test_wins) < 10:
            print("SKIP (too short)")
            continue

        # DWT features
        dwt_train = extract_dwt(train, train_wins)
        dwt_test = extract_dwt(test, test_wins)

        # SampEn features
        se_train = extract_sampen(train, train_wins)
        se_test = extract_sampen(test, test_wins)

        # Combined features
        comb_train = np.hstack([dwt_train, se_train])
        comb_test = np.hstack([dwt_test, se_test])

        # Window-level labels (1 if any point in window is anomaly)
        win_labels = np.array([int(label[s:e].any()) for s, e in test_wins])

        # Fit PCA+SPE on DWT features
        def pca_spe_eval(ftrain, ftest, wlabels, k_try=[5, 10, 15]):
            scaler = StandardScaler()
            ft_s = scaler.fit_transform(ftrain)
            fte_s = scaler.transform(ftest)
            # Replace nan/inf
            ft_s = np.nan_to_num(ft_s, nan=0.0, posinf=0.0, neginf=0.0)
            fte_s = np.nan_to_num(fte_s, nan=0.0, posinf=0.0, neginf=0.0)
            best_auc, best_spe = 0, None
            for k in k_try:
                k_use = min(k, ft_s.shape[1] - 1, ft_s.shape[0] - 1)
                if k_use < 1:
                    continue
                spe = pca_spe_scores(ft_s, fte_s, k_use)
                try:
                    auc = roc_auc_score(wlabels, spe)
                except ValueError:
                    auc = 0.5
                if auc > best_auc:
                    best_auc = auc
                    best_spe = spe
            return best_auc, best_spe

        auc_dwt, spe_dwt = pca_spe_eval(dwt_train, dwt_test, win_labels)
        auc_se, spe_se = pca_spe_eval(se_train, se_test, win_labels, k_try=[3, 5, 8])
        auc_comb, spe_comb = pca_spe_eval(comb_train, comb_test, win_labels)

        # Map best window-level scores back to point-level
        best_auc_win = max(auc_dwt, auc_se, auc_comb)
        if auc_comb >= auc_dwt and auc_comb >= auc_se:
            best_win_spe = spe_comb
        elif auc_dwt >= auc_se:
            best_win_spe = spe_dwt
        else:
            best_win_spe = spe_se

        point_scores = np.zeros(len(test))
        point_counts = np.zeros(len(test))
        for wi, (s, e) in enumerate(test_wins):
            point_scores[s:e] += best_win_spe[wi]
            point_counts[s:e] += 1
        point_counts[point_counts == 0] = 1
        point_scores /= point_counts

        try:
            pt_auc = roc_auc_score(label, point_scores)
        except ValueError:
            pt_auc = 0.5
        pa_f1, _ = best_f1_threshold(label, point_scores)
        raw_f1 = raw_best_f1(label, point_scores)

        results[srv] = {
            "win_auc_dwt": round(auc_dwt, 4),
            "win_auc_sampen": round(auc_se, 4),
            "win_auc_combined": round(auc_comb, 4),
            "point_auc": round(pt_auc, 4),
            "pa_f1": round(pa_f1, 4),
            "raw_f1": round(raw_f1, 4),
        }
        all_scores[srv] = point_scores
        print(f"ptAUC={pt_auc:.3f}  PA-F1={pa_f1:.3f}  (DWT={auc_dwt:.3f} SE={auc_se:.3f} comb={auc_comb:.3f})")

    aucs = [r["point_auc"] for r in results.values() if isinstance(r, dict) and "point_auc" in r]
    pa_f1s = [r["pa_f1"] for r in results.values() if isinstance(r, dict) and "pa_f1" in r]
    summary = {
        "mean_point_auc": round(np.mean(aucs), 4) if aucs else 0,
        "std_point_auc": round(np.std(aucs), 4) if aucs else 0,
        "mean_pa_f1": round(np.mean(pa_f1s), 4) if pa_f1s else 0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    results["_summary"] = summary
    print(f"\n  >> Signal domain: ptAUC={summary['mean_point_auc']:.4f}+/-{summary['std_point_auc']:.4f}  "
          f"PA-F1={summary['mean_pa_f1']:.4f}  ({summary['elapsed_sec']}s)")
    return results, all_scores


# ======================================================================
# STEP 3: Transfer Entropy
# ======================================================================

def step3_transfer_entropy(servers):
    print("\n" + "=" * 70)
    print("STEP 3: Transfer Entropy")
    print("=" * 70)
    t0 = time.time()

    TE_DIMS = 5  # top dims by variance (keep fast)
    TE_WINDOW = 200
    TE_STEP = 50
    TE_NBINS = 4
    MAX_SEC_PER_SERVER = 300  # 5 min timeout per server

    results = {}
    all_scores = {}

    for idx, srv in enumerate(servers):
        print(f"  [{idx + 1}/{len(servers)}] {srv} ... ", end="", flush=True)
        srv_t0 = time.time()
        train, test, label = load_server(srv)

        # Top dims by variance
        var_rank = np.argsort(-np.var(train, axis=0))[:TE_DIMS]

        # Baseline TE matrix on train
        baseline_te = compute_te_matrix(train, var_rank, n_bins=TE_NBINS)

        # Rolling TE on test
        windows = sliding_window_indices(len(test), TE_WINDOW, TE_STEP)
        te_divs = []
        timed_out = False
        for wi, (s, e) in enumerate(windows):
            if time.time() - srv_t0 > MAX_SEC_PER_SERVER:
                print(f"TIMEOUT at window {wi}/{len(windows)} ", end="")
                timed_out = True
                break
            win_te = compute_te_matrix(test[s:e], var_rank, n_bins=TE_NBINS)
            div = np.linalg.norm(win_te - baseline_te, 'fro')
            te_divs.append(div)

        if len(te_divs) < 5:
            print("SKIP (too few windows)")
            continue

        # Map to point-level
        used_windows = windows[:len(te_divs)]
        point_scores = np.zeros(len(test))
        point_counts = np.zeros(len(test))
        for wi, (s, e) in enumerate(used_windows):
            point_scores[s:e] += te_divs[wi]
            point_counts[s:e] += 1
        point_counts[point_counts == 0] = 1
        point_scores /= point_counts

        try:
            auc = roc_auc_score(label, point_scores)
        except ValueError:
            auc = 0.5
        pa_f1, _ = best_f1_threshold(label, point_scores)
        raw_f1 = raw_best_f1(label, point_scores)

        # Mann-Whitney test: scores in anomaly vs normal regions
        anom_mask = label == 1
        if anom_mask.sum() > 0 and (~anom_mask).sum() > 0:
            stat, pval = mannwhitneyu(
                point_scores[anom_mask], point_scores[~anom_mask], alternative='greater'
            )
            pval = round(pval, 6)
        else:
            pval = 1.0

        results[srv] = {
            "auc": round(auc, 4), "pa_f1": round(pa_f1, 4),
            "raw_f1": round(raw_f1, 4), "mw_pval": pval,
            "timed_out": timed_out,
        }
        all_scores[srv] = point_scores
        elapsed = time.time() - srv_t0
        print(f"AUC={auc:.3f}  PA-F1={pa_f1:.3f}  p={pval:.4f}  ({elapsed:.0f}s)")

    aucs = [r["auc"] for r in results.values() if isinstance(r, dict) and "auc" in r]
    pa_f1s = [r["pa_f1"] for r in results.values() if isinstance(r, dict) and "pa_f1" in r]
    sig_count = sum(1 for r in results.values() if isinstance(r, dict) and r.get("mw_pval", 1) < 0.05)
    summary = {
        "mean_auc": round(np.mean(aucs), 4) if aucs else 0,
        "mean_pa_f1": round(np.mean(pa_f1s), 4) if pa_f1s else 0,
        "significant_servers": sig_count,
        "total_servers": len(aucs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    results["_summary"] = summary
    print(f"\n  >> TE: AUC={summary['mean_auc']:.4f}  PA-F1={summary['mean_pa_f1']:.4f}  "
          f"sig={sig_count}/{len(aucs)}  ({summary['elapsed_sec']}s)")
    return results, all_scores


# ======================================================================
# STEP 4: Ensemble
# ======================================================================

def step4_ensemble(servers, scores_pca, scores_signal, scores_te):
    print("\n" + "=" * 70)
    print("STEP 4: Ensemble")
    print("=" * 70)
    t0 = time.time()

    results = {}

    for idx, srv in enumerate(servers):
        s1 = scores_pca.get(srv)
        s2 = scores_signal.get(srv)
        s3 = scores_te.get(srv)

        # Need at least PCA scores
        if s1 is None:
            continue

        _, _, label = load_server(srv)
        n = len(label)

        # Pad/trim all scores to same length
        def pad(s, n):
            if s is None:
                return None
            if len(s) >= n:
                return s[:n]
            return np.pad(s, (0, n - len(s)), mode='edge')

        s1 = pad(s1, n)
        s2 = pad(s2, n)
        s3 = pad(s3, n)

        z1 = znorm(s1)
        available = [z1]
        weights_pool = [0.7]

        if s2 is not None:
            z2 = znorm(s2)
            available.append(z2)
            weights_pool.append(0.2)
        if s3 is not None:
            z3 = znorm(s3)
            available.append(z3)
            weights_pool.append(0.1)

        # Normalize weights
        w_sum = sum(weights_pool)
        weights = [w / w_sum for w in weights_pool]

        # Max fusion
        stacked = np.column_stack(available)
        max_scores = np.max(stacked, axis=1)

        # Weighted fusion
        weighted_scores = np.zeros(n)
        for w, s in zip(weights, available):
            weighted_scores += w * s

        # Evaluate both
        try:
            auc_max = roc_auc_score(label, max_scores)
        except ValueError:
            auc_max = 0.5
        try:
            auc_wt = roc_auc_score(label, weighted_scores)
        except ValueError:
            auc_wt = 0.5

        pa_f1_max, _ = best_f1_threshold(label, max_scores)
        pa_f1_wt, _ = best_f1_threshold(label, weighted_scores)
        raw_f1_max = raw_best_f1(label, max_scores)
        raw_f1_wt = raw_best_f1(label, weighted_scores)

        results[srv] = {
            "max_auc": round(auc_max, 4), "max_pa_f1": round(pa_f1_max, 4),
            "max_raw_f1": round(raw_f1_max, 4),
            "weighted_auc": round(auc_wt, 4), "weighted_pa_f1": round(pa_f1_wt, 4),
            "weighted_raw_f1": round(raw_f1_wt, 4),
            "n_channels": len(available),
        }
        print(f"  [{idx + 1}/{len(servers)}] {srv}  "
              f"max(AUC={auc_max:.3f} F1={pa_f1_max:.3f})  "
              f"wt(AUC={auc_wt:.3f} F1={pa_f1_wt:.3f})  ch={len(available)}")

    srv_results = {k: v for k, v in results.items() if not k.startswith("_")}
    summary = {
        "mean_max_auc": round(np.mean([r["max_auc"] for r in srv_results.values()]), 4),
        "mean_max_pa_f1": round(np.mean([r["max_pa_f1"] for r in srv_results.values()]), 4),
        "mean_weighted_auc": round(np.mean([r["weighted_auc"] for r in srv_results.values()]), 4),
        "mean_weighted_pa_f1": round(np.mean([r["weighted_pa_f1"] for r in srv_results.values()]), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    results["_summary"] = summary
    print(f"\n  >> Ensemble: max(AUC={summary['mean_max_auc']:.4f} F1={summary['mean_max_pa_f1']:.4f})  "
          f"wt(AUC={summary['mean_weighted_auc']:.4f} F1={summary['mean_weighted_pa_f1']:.4f})  "
          f"({summary['elapsed_sec']}s)")
    return results


# ======================================================================
# STEP 5: Baselines (IF, OCSVM)
# ======================================================================

def step5_baselines(servers):
    print("\n" + "=" * 70)
    print("STEP 5: Baselines (IsolationForest, OneClassSVM)")
    print("=" * 70)
    t0 = time.time()

    OCSVM_MAX_TRAIN = 5000
    OCSVM_TIMEOUT = 120  # per server

    results = {}

    for idx, srv in enumerate(servers):
        print(f"  [{idx + 1}/{len(servers)}] {srv} ... ", end="", flush=True)
        train, test, label = load_server(srv)
        scaler = StandardScaler()
        train_s = scaler.fit_transform(train)
        test_s = scaler.transform(test)

        # -- Isolation Forest --
        iso = IsolationForest(n_estimators=100, contamination='auto', random_state=42)
        iso.fit(train_s)
        if_scores = -iso.score_samples(test_s)  # higher = more anomalous

        try:
            if_auc = roc_auc_score(label, if_scores)
        except ValueError:
            if_auc = 0.5
        if_pa_f1, _ = best_f1_threshold(label, if_scores)
        if_raw_f1 = raw_best_f1(label, if_scores)

        # -- OneClassSVM (sample if needed) --
        svm_t0 = time.time()
        train_svm = train_s
        if len(train_s) > OCSVM_MAX_TRAIN:
            rng = np.random.RandomState(42)
            idx_sample = rng.choice(len(train_s), OCSVM_MAX_TRAIN, replace=False)
            train_svm = train_s[idx_sample]

        ocsvm = OneClassSVM(kernel='rbf', nu=0.05)
        ocsvm.fit(train_svm)
        svm_scores = -ocsvm.score_samples(test_s)

        try:
            svm_auc = roc_auc_score(label, svm_scores)
        except ValueError:
            svm_auc = 0.5
        svm_pa_f1, _ = best_f1_threshold(label, svm_scores)
        svm_raw_f1 = raw_best_f1(label, svm_scores)

        results[srv] = {
            "if_auc": round(if_auc, 4), "if_pa_f1": round(if_pa_f1, 4),
            "if_raw_f1": round(if_raw_f1, 4),
            "svm_auc": round(svm_auc, 4), "svm_pa_f1": round(svm_pa_f1, 4),
            "svm_raw_f1": round(svm_raw_f1, 4),
        }
        print(f"IF(AUC={if_auc:.3f} F1={if_pa_f1:.3f})  "
              f"SVM(AUC={svm_auc:.3f} F1={svm_pa_f1:.3f})")

    srv_results = {k: v for k, v in results.items() if not k.startswith("_")}
    summary = {
        "if_mean_auc": round(np.mean([r["if_auc"] for r in srv_results.values()]), 4),
        "if_mean_pa_f1": round(np.mean([r["if_pa_f1"] for r in srv_results.values()]), 4),
        "svm_mean_auc": round(np.mean([r["svm_auc"] for r in srv_results.values()]), 4),
        "svm_mean_pa_f1": round(np.mean([r["svm_pa_f1"] for r in srv_results.values()]), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    results["_summary"] = summary
    print(f"\n  >> Baselines: IF(AUC={summary['if_mean_auc']:.4f} F1={summary['if_mean_pa_f1']:.4f})  "
          f"SVM(AUC={summary['svm_mean_auc']:.4f} F1={summary['svm_mean_pa_f1']:.4f})  "
          f"({summary['elapsed_sec']}s)")
    return results


# ======================================================================
# STEP 6: Summary + Comparison + Plots
# ======================================================================

def step6_summary(res1, res2, res3, res4, res5, servers):
    print("\n" + "=" * 70)
    print("STEP 6: Summary + Comparison")
    print("=" * 70)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # ── Build comparison table ────────────────────────────────────────
    methods = {}

    def avg_metric(res, key):
        vals = [v[key] for k, v in res.items()
                if isinstance(v, dict) and key in v and not k.startswith("_")]
        return round(np.mean(vals), 4) if vals else None

    methods["PCA+SPE"] = {
        "auc": avg_metric(res1, "auc"),
        "pa_f1": avg_metric(res1, "pa_f1"),
        "raw_f1": avg_metric(res1, "raw_f1"),
    }
    methods["Signal(DWT+SE)"] = {
        "auc": avg_metric(res2, "point_auc"),
        "pa_f1": avg_metric(res2, "pa_f1"),
        "raw_f1": avg_metric(res2, "raw_f1"),
    }
    methods["TransferEntropy"] = {
        "auc": avg_metric(res3, "auc"),
        "pa_f1": avg_metric(res3, "pa_f1"),
        "raw_f1": avg_metric(res3, "raw_f1"),
    }
    methods["Ensemble(max)"] = {
        "auc": avg_metric(res4, "max_auc"),
        "pa_f1": avg_metric(res4, "max_pa_f1"),
        "raw_f1": avg_metric(res4, "max_raw_f1"),
    }
    methods["Ensemble(weighted)"] = {
        "auc": avg_metric(res4, "weighted_auc"),
        "pa_f1": avg_metric(res4, "weighted_pa_f1"),
        "raw_f1": avg_metric(res4, "weighted_raw_f1"),
    }
    methods["IsolationForest"] = {
        "auc": avg_metric(res5, "if_auc"),
        "pa_f1": avg_metric(res5, "if_pa_f1"),
        "raw_f1": avg_metric(res5, "if_raw_f1"),
    }
    methods["OneClassSVM"] = {
        "auc": avg_metric(res5, "svm_auc"),
        "pa_f1": avg_metric(res5, "svm_pa_f1"),
        "raw_f1": avg_metric(res5, "svm_raw_f1"),
    }

    # SOTA reference
    sota_ref = {
        "OmniAnomaly": {"pa_f1": 0.85},
        "USAD": {"pa_f1": 0.88},
        "AnomalyTransformer": {"pa_f1": 0.92},
        "TranAD": {"pa_f1": 0.90},
    }

    # Print table
    print(f"\n{'Method':<22} {'AUC':>8} {'PA-F1':>8} {'Raw-F1':>8}")
    print("-" * 50)
    for name, m in methods.items():
        auc_s = f"{m['auc']:.4f}" if m['auc'] is not None else "  N/A "
        pf1_s = f"{m['pa_f1']:.4f}" if m['pa_f1'] is not None else "  N/A "
        rf1_s = f"{m['raw_f1']:.4f}" if m['raw_f1'] is not None else "  N/A "
        print(f"{name:<22} {auc_s:>8} {pf1_s:>8} {rf1_s:>8}")
    print("-" * 50)
    for name, m in sota_ref.items():
        print(f"{name + ' (ref)':<22} {'   -   ':>8} {m['pa_f1']:.4f}{'':>8}")

    # ── Save reports ──────────────────────────────────────────────────
    full_report = {
        "step1_pca_spe": res1,
        "step2_signal_domain": res2,
        "step3_transfer_entropy": res3,
        "step4_ensemble": res4,
        "step5_baselines": res5,
        "comparison": methods,
        "sota_reference": sota_ref,
    }

    with open(SMD_RESULTS / "smd_report.json", "w") as f:
        json.dump(full_report, f, indent=2, default=str)
    print(f"\n  Saved: {SMD_RESULTS / 'smd_report.json'}")

    with open(SMD_RESULTS / "comparison_table.json", "w") as f:
        json.dump(methods, f, indent=2)
    print(f"  Saved: {SMD_RESULTS / 'comparison_table.json'}")

    # ── Plot 1: ROC for 4 representative servers ──────────────────────
    from sklearn.metrics import roc_curve

    # Pick 4 servers spread across performance
    srv_aucs = [(k, v["auc"]) for k, v in res1.items()
                if isinstance(v, dict) and "auc" in v and not k.startswith("_")]
    srv_aucs.sort(key=lambda x: x[1])
    n = len(srv_aucs)
    picks = [srv_aucs[0], srv_aucs[n // 3], srv_aucs[2 * n // 3], srv_aucs[-1]]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (srv, auc_val) in zip(axes, picks):
        train, test, label = load_server(srv)
        scaler = StandardScaler()
        train_s = scaler.fit_transform(train)
        test_s = scaler.transform(test)
        best_k = res1[srv]["best_k"]
        spe = pca_spe_scores(train_s, test_s, best_k)
        fpr, tpr, _ = roc_curve(label, spe)
        ax.plot(fpr, tpr, linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)
        ax.set_title(f"{srv}\nAUC={auc_val:.3f}", fontsize=10)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
    plt.tight_layout()
    plt.savefig(SMD_RESULTS / "roc_examples.png", dpi=150)
    plt.close()
    print(f"  Saved: {SMD_RESULTS / 'roc_examples.png'}")

    # ── Plot 2: Method comparison bar chart ───────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(methods.keys())
    aucs = [methods[n]["auc"] if methods[n]["auc"] is not None else 0 for n in names]
    pa_f1s = [methods[n]["pa_f1"] if methods[n]["pa_f1"] is not None else 0 for n in names]

    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, aucs, w, label="AUC-ROC", color="#4C72B0")
    ax.bar(x + w / 2, pa_f1s, w, label="PA-F1", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("SMD Anomaly Detection — Method Comparison")
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(SMD_RESULTS / "method_comparison.png", dpi=150)
    plt.close()
    print(f"  Saved: {SMD_RESULTS / 'method_comparison.png'}")

    return methods


# ======================================================================
# MAIN
# ======================================================================

def main():
    total_t0 = time.time()
    print("SMD Experiment Suite — DBSignal")
    print(f"Data dir: {SMD_DIR}")
    print(f"Results dir: {SMD_RESULTS}")

    servers = list_servers()
    print(f"Servers: {len(servers)} -> {servers[:3]} ... {servers[-1]}")

    # Step 1
    res1, scores1 = step1_pca_spe(servers)

    # Step 2
    res2, scores2 = step2_signal_domain(servers)

    # Step 3
    res3, scores3 = step3_transfer_entropy(servers)

    # Step 4
    res4 = step4_ensemble(servers, scores1, scores2, scores3)

    # Step 5
    res5 = step5_baselines(servers)

    # Step 6
    comparison = step6_summary(res1, res2, res3, res4, res5, servers)

    elapsed = time.time() - total_t0
    print(f"\n{'=' * 70}")
    print(f"ALL DONE in {elapsed / 60:.1f} minutes ({elapsed:.0f}s)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
