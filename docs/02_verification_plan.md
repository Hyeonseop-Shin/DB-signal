# DBSignal Experimental Verification Plan

## Context

This plan defines 9 phased experiments (V1-V9) to verify the ideas in `docs/dbsignal_idea_reinforced.md` against the DB-Forensic-Hybrid dataset. Each experiment is specified at a level where a developer can directly implement it as a Python script.

### Dataset Facts (Verified)

| Dataset | Events | Time Range | Span |
|---|---|---|---|
| `normal_only/events.parquet` | 515,986 | 2026-03-06 10:01 - 2026-03-07 02:59 UTC | 16.97 hours |
| `labeled/train/events.parquet` | 14,497,692 | 2026-03-08 04:06 - 2026-03-09 15:01 UTC | 34.93 hours |
| `features_v3/train_features.npy` | 6,326,705 x 46 | (same as labeled, T1110 capped at 50K) | -- |

**normal_only event_type distribution** (critical constraint):
- QUERY: 514,410 (99.69%) -- subdivides by log_source: slow=340,769, general=173,347, error=294
- CONNECT: 757, CONNECT_FAILED: 619, QUIT: 139, SERVER_WARNING: 61

**labeled/train event_type distribution** (10 types, 6 have >1000 events):
- QUERY: 4,173,611 | CONNECT: 3,210,491 | AUTH_FAILURE: 2,852,191
- CONNECT_FAILED: 2,852,156 | SERVER_WARNING: 1,025,795 | QUIT: 359,931
- INSERT: 16,932 | UPDATE: 5,553 | DDL: 1,027 | DELETE: 5

**Binning calibration** (normal_only, 16.97h span):
- 10s bins: ~6,110 bins, 84.4 events/bin avg
- 30s bins: ~2,036 bins, 253.4 events/bin avg
- 60s bins: ~1,018 bins, 506.9 events/bin avg (CHOSEN PRIMARY)
- 300s bins: ~203 bins -- too few for FFT

**normal_only temporal stats** (1-min bins):
- events/min: mean=3,739, std=3,629, min=31, max=10,725
- slow log/min: mean=2,506, std=2,405
- general log/min: mean=1,276, std=1,225

**Available packages**: numpy, scipy 1.17.1, pandas, matplotlib 3.10.8, PyWavelets 1.8.0, scikit-learn 1.8.0, statsmodels 0.14.6, stumpy 1.14.1, seaborn 0.13.2
**NOT available**: networkx (use scipy.sparse.csgraph), nolds/antropy/EntropyHub (implement SampEn manually)

**DB/Table columns** (for V8 graph experiment):
- 4 databases: dvwa, ecommerce, banking, healthcare
- 17 tables: user_sessions(3740), order_items(3354), products(3137), audit_trail(2305), transactions(2213), etc.
- Table column is non-null for only 22,490 / 14.5M events -- very sparse

**venv**: `/workspace/dbsignal/.venv` (activate: `source /workspace/dbsignal/.venv/bin/activate`)

---

## Experiment Dependency Graph

```
V1 (Periodicity)
 |
 v
V2 (Transform Comparison) ----> V5 (Attack Spectral Signatures)
 |                                        |
 v                                        v
V3 (Composite Signal + PCA)         V6 (STL Decomposition)
 |                                        |
 v                                        v
V4 (Anomaly Metrics)               V7 (EWMA Adaptive Baseline)
 |
 v
V8 (Graph Spectral) ---- independent, can run after V1
 |
V9 (Transfer Entropy) -- independent, can run after V1
```

**Critical path**: V1 -> V2 -> V3 -> V4
**Independent branches**: V5, V6, V7 (after V2); V8, V9 (after V1)

---

## Phase Grouping

| Phase | Experiments | Parallelism | Gate Condition |
|---|---|---|---|
| Phase 1 | V1 | Sequential | Must confirm periodicity exists before proceeding |
| Phase 2 | V2, V8, V9 | All 3 in parallel | V1 complete; V2 produces shared utilities |
| Phase 3 | V3, V5, V6 | All 3 in parallel | V2 complete (need transform functions) |
| Phase 4 | V4, V7 | Both in parallel | V3 complete (need composite features) |

---

## Output Artifacts

All experiment outputs go to `results/V{N}/`:

```
results/
  shared/                    # Shared utilities and cached data
    time_series_cache.pkl    # Pre-binned time series (V1 output, reused by all)
    labeled_ts_cache.pkl     # Labeled data time series
    common.py                # Shared loading/binning functions
  V1_periodicity/
    fft_power_spectra.png
    periodogram_by_event_type.png
    dominant_frequencies.json
    v1_report.json
  V2_transform_comparison/
    roc_curves.png
    tpr_at_fpr.json
    transform_scores.parquet
    v2_report.json
  V3_composite_pca/
    pca_variance_explained.png
    normal_vs_anomaly_projection.png
    reconstruction_error_dist.png
    v3_report.json
  V4_anomaly_metrics/
    metric_comparison_roc.png
    tpr_at_fixed_fpr.json
    metric_scores.parquet
    v4_report.json
  V5_attack_signatures/
    spectral_signatures_heatmap.png
    signature_confusion_matrix.png
    classifier_report.json
    v5_report.json
  V6_stl_decomposition/
    stl_components.png
    raw_vs_stl_roc.png
    v6_report.json
  V7_ewma_baseline/
    static_vs_ewma.png
    false_positive_timeline.png
    v7_report.json
  V8_graph_spectral/
    spectral_gap_timeline.png
    eigenvalue_distributions.png
    v8_report.json
  V9_transfer_entropy/
    te_matrix_normal.png
    te_matrix_attack.png
    te_change_timeline.png
    v9_report.json
  summary/
    experiment_summary.json   # All V1-V9 pass/fail + key metrics
    final_report.md
```

---

## Shared Utilities: `results/shared/common.py`

This module is built as part of V1 and reused by every subsequent experiment.

```python
# === Function Signatures ===

def load_normal_only() -> pd.DataFrame:
    """Load normal_only/events.parquet with timestamp, event_type, log_source columns."""

def load_labeled_train() -> pd.DataFrame:
    """Load labeled/train/events.parquet with timestamp, event_type, log_source,
    is_attack, mitre_technique, scenario_id, db, table columns."""

def build_event_type_timeseries(
    df: pd.DataFrame,
    bin_size: str = '60s',       # pandas freq string
    event_types: list[str] | None = None,  # None = all types
    include_log_source: bool = False,       # if True, cross event_type x log_source
) -> pd.DataFrame:
    """Bin events into time series. Returns DataFrame with DatetimeIndex
    and one column per event_type (or event_type__log_source pair).
    Missing bins filled with 0."""

def build_composite_matrix(ts_df: pd.DataFrame) -> np.ndarray:
    """Stack all event_type time series into (n_bins, n_types) matrix."""

def get_attack_mask(
    df_labeled: pd.DataFrame,
    bin_size: str = '60s',
) -> pd.Series:
    """Returns boolean Series (same index as binned time series) where True
    means >=1 attack event fell in that bin."""

def get_technique_labels(
    df_labeled: pd.DataFrame,
    bin_size: str = '60s',
) -> pd.Series:
    """Returns the dominant mitre_technique per bin (mode), or 'Normal'."""

def save_report(experiment: str, results: dict, path: str):
    """Save JSON report with experiment metadata, parameters, and results."""
```

**Key library calls**: `pd.read_parquet()`, `pd.Grouper(freq=...)`, `df.resample()`, `df.pivot_table()`

---

## V1: Transaction Time Series Periodicity

### Objective
Verify that DB transaction time series v_i[n] exhibit discoverable periodic patterns in normal_only data.

### Input Data
- `data/normal_only/events.parquet` (515,986 events, 16.97 hours)

### Preprocessing
1. Load only columns: `timestamp`, `event_type`, `log_source`
2. Build time series at **two bin sizes**: 60s (1,018 bins) and 30s (2,036 bins)
3. Since normal_only is 99.7% QUERY, construct **6 channels**:
   - `QUERY_slow` (slow log queries, ~341K events)
   - `QUERY_general` (general log queries, ~173K events)
   - `CONNECT` (757 events -- very sparse, expect no periodicity)
   - `CONNECT_FAILED` (619 events -- very sparse)
   - `QUIT` (139 events -- may be too sparse)
   - `SERVER_WARNING` (61 events -- too sparse, include for completeness)
4. Fill missing bins with 0, no further normalization for FFT

### Algorithm

```python
import numpy as np
from scipy.signal import welch
from scipy.fft import rfft, rfftfreq

def run_v1(ts_df: pd.DataFrame, bin_sec: int = 60) -> dict:
    results = {}
    for col in ts_df.columns:
        x = ts_df[col].values.astype(float)
        N = len(x)

        # 1. Raw FFT
        X = rfft(x - x.mean())  # remove DC component
        freqs = rfftfreq(N, d=bin_sec)  # Hz
        power = np.abs(X) ** 2
        # Convert to periods (minutes) for interpretability
        periods_min = np.where(freqs > 0, 1.0 / (freqs * 60), np.inf)

        # 2. Welch PSD (more robust)
        f_welch, psd_welch = welch(x, fs=1.0/bin_sec, nperseg=min(256, N//4),
                                     noverlap=None, detrend='linear')

        # 3. Find dominant frequencies
        # Exclude DC (index 0), find top-5 peaks
        peak_indices = np.argsort(power[1:])[-5:] + 1
        dominant_periods = periods_min[peak_indices]
        dominant_powers = power[peak_indices]

        # 4. Significance test: Fisher's g-test for periodicity
        # g = max(periodogram) / sum(periodogram)
        periodogram = power[1:]  # exclude DC
        g = periodogram.max() / periodogram.sum()
        # Critical value approximation for N frequencies
        n_freq = len(periodogram)
        # p-value from exponential approximation
        p_value = 1 - (1 - np.exp(-g * n_freq)) ** n_freq

        results[col] = {
            'dominant_periods_min': dominant_periods.tolist(),
            'dominant_powers': dominant_powers.tolist(),
            'fisher_g': float(g),
            'fisher_p_value': float(p_value),
            'total_power': float(periodogram.sum()),
            'has_periodicity': p_value < 0.01,  # threshold
        }
    return results
```

### Expected Outputs
1. **`fft_power_spectra.png`**: Power spectrum plot for each channel, x-axis in period (minutes), y-axis log power. 2x3 subplot grid.
2. **`periodogram_by_event_type.png`**: Welch PSD for QUERY_slow and QUERY_general (the two channels with enough data).
3. **`dominant_frequencies.json`**: For each channel: top-5 dominant periods, Fisher's g-test p-value, boolean `has_periodicity`.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| Fisher g-test p-value for QUERY_slow | < 0.01 | Statistically significant periodicity |
| Fisher g-test p-value for QUERY_general | < 0.01 | Statistically significant periodicity |
| At least 1 dominant period in [5min, 60min] range | Must exist | Meaningful operational period |
| Power spectrum NOT flat (white noise) | Top-5 peaks hold > 15% of total power | Concentrated energy = structure |

**PASS condition**: At least one of QUERY_slow or QUERY_general shows statistically significant periodicity (p < 0.01) with at least one dominant period in the 5-60 minute range.

**PARTIAL PASS**: No significance at 60s bins, but significant at 30s bins (finer resolution needed).

**FAIL condition**: No channel shows significant periodicity at either bin size. This would mean the 17-hour window is too short or the workload is genuinely aperiodic. **Fallback**: Proceed to V2 anyway using wavelet/entropy approaches that do not require strict periodicity.

### Estimated Compute Time
- Data loading: ~5s
- FFT + Welch for 6 channels x 2 bin sizes: < 1s
- Plotting: ~3s
- **Total: < 15 seconds**

### Risk Assessment
- **Risk**: normal_only has only 5 event_types and QUERY dominates 99.7%. The sparse types (CONNECT=757 events in 17h = 0.7/min) will produce very noisy time series at 60s bins with mostly zeros.
- **Mitigation**: Focus analysis on QUERY_slow and QUERY_general as primary channels. Treat sparse types as secondary. In V2+, use labeled data which has 10 event_types with much higher rates.
- **Risk**: 17-hour span may not contain strong periodicity (no day/night cycle completion).
- **Mitigation**: Look for sub-hourly operational patterns (batch jobs, heartbeats). The high std/mean ratio (3629/3739) in events/min suggests the signal IS structured, not flat.

---

## V2: Transform Domain Comparison

### Objective
Compare DWT, FFT, SampEn, and Matrix Profile for anomaly detection on DB transaction time series. Determine which transform best separates normal from anomalous traffic.

### Input Data
- `data/normal_only/events.parquet` (baseline construction)
- `data/labeled/train/events.parquet` (evaluation with ground truth)

### Preprocessing
1. Build time series from **labeled/train** at 60s bins for **6 major event types**: QUERY, CONNECT, AUTH_FAILURE, CONNECT_FAILED, SERVER_WARNING, QUIT (all >1000 events/type)
2. Build same 6-channel time series from **normal_only** for baseline
3. Create ground-truth attack mask per bin: `get_attack_mask(df_labeled, '60s')`
4. Labeled data produces ~2,095 bins at 60s; normal_only produces ~1,018 bins

### Algorithm

```python
import pywt
import stumpy
from scipy.fft import rfft
from scipy.signal import welch
from sklearn.metrics import roc_curve, auc

def compute_dwt_features(x: np.ndarray, wavelet='db4', level=4) -> np.ndarray:
    """DWT decomposition, return energy per level as feature vector.
    Returns: array of shape (level+1,) -- [cA_energy, cD4_energy, ..., cD1_energy]
    """
    coeffs = pywt.wavedec(x, wavelet, level=level)
    energies = np.array([np.sum(c**2) for c in coeffs])
    return energies

def compute_fft_features(x: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """FFT power spectrum binned into n_bins frequency bands.
    Returns: array of shape (n_bins,)
    """
    X = rfft(x - x.mean())
    power = np.abs(X)**2
    # Bin power into n_bins equal-width frequency bands
    band_edges = np.linspace(0, len(power), n_bins + 1, dtype=int)
    binned = np.array([power[band_edges[i]:band_edges[i+1]].sum()
                       for i in range(n_bins)])
    return binned

def compute_sampen(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Sample Entropy. m=embedding dim, r=tolerance (r_factor * std(x)).
    Manual implementation using numpy (no external entropy lib available).
    """
    r = r_factor * np.std(x)
    N = len(x)
    if N < m + 2 or np.std(x) == 0:
        return 0.0

    def count_matches(template_len):
        templates = np.array([x[i:i+template_len] for i in range(N - template_len)])
        count = 0
        for i in range(len(templates)):
            dists = np.max(np.abs(templates[i] - templates[i+1:]), axis=1)
            count += np.sum(dists < r)
        return count

    A = count_matches(m + 1)
    B = count_matches(m)
    if B == 0:
        return 0.0
    return -np.log(A / B) if A > 0 else float('inf')

def compute_matrix_profile_anomaly(x: np.ndarray, m: int = 50) -> np.ndarray:
    """Matrix profile discord score per window position.
    Returns: array of shape (len(x) - m + 1,)
    """
    mp = stumpy.stump(x.astype(np.float64), m=m)
    return mp[:, 0]  # nearest-neighbor distances = anomaly scores

def sliding_window_features(
    x: np.ndarray,
    window_size: int = 64,
    step: int = 16,
    method: str = 'dwt',  # 'dwt', 'fft', 'sampen', 'mp'
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features from sliding windows.
    Returns: (features array, center indices)
    """
    features = []
    centers = []
    for start in range(0, len(x) - window_size + 1, step):
        window = x[start:start + window_size]
        center = start + window_size // 2
        if method == 'dwt':
            feat = compute_dwt_features(window, wavelet='db4', level=4)
        elif method == 'fft':
            feat = compute_fft_features(window, n_bins=20)
        elif method == 'sampen':
            feat = np.array([compute_sampen(window, m=2)])
        features.append(feat)
        centers.append(center)

    return np.array(features), np.array(centers)
```

**Anomaly scoring approach** (per-method):
1. Compute features on normal_only windows -> establish baseline (mean, std per dimension)
2. Compute features on labeled windows -> Z-score against baseline
3. Anomaly score = max Z-score across feature dimensions (for DWT/FFT) or the scalar value (SampEn/MP)
4. Compare against ground-truth attack mask using ROC

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| Bin size | 60s | 1,018 bins (normal), 2,095 bins (labeled) |
| Window size | 64 bins (64 min) | ~1 hour, captures sub-hourly patterns; power of 2 for FFT |
| Step size | 16 bins (16 min) | 75% overlap, ~130 windows in labeled |
| DWT wavelet | db4 | Standard choice per idea doc Sec 3.1 |
| DWT levels | 4 | Captures scales from 2 min to 32 min |
| FFT bands | 20 | 20 equal-width frequency bins |
| SampEn m | 2 | Standard embedding dimension |
| SampEn r | 0.2 * std | Standard tolerance |
| Matrix Profile m | 50 bins (50 min) | ~1 hour subsequence |

### Expected Outputs
1. **`roc_curves.png`**: ROC curve per method (DWT, FFT, SampEn, MP) on the same axes. One plot per event_type channel (6 subplots), plus one for a combined-channel score.
2. **`tpr_at_fpr.json`**: Table of TPR at FPR=1% and FPR=0.1% for each method x channel.
3. **`transform_scores.parquet`**: Per-window anomaly scores for all methods, with ground truth labels.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| Best method achieves AUC > 0.70 on at least 2 channels | AUC > 0.70 | Meaningful separation above random |
| Best method achieves TPR > 30% at FPR = 1% on at least 1 channel | TPR > 0.30 | Practical utility |
| At least 2 methods produce AUC > 0.60 | AUC > 0.60 | Multiple viable transforms |
| DWT outperforms or matches FFT on combined score | DWT AUC >= FFT AUC - 0.05 | Validates idea doc's DWT recommendation |

**PASS**: Best method AUC > 0.70 on combined-channel score.
**PARTIAL PASS**: AUC 0.60-0.70 -- signal exists but is weak at this granularity.
**FAIL**: All methods AUC < 0.60. **Fallback**: Try 30s bins, try per-scenario evaluation (S02 brute-force should be easiest to detect), or try features_v3 pre-extracted features instead of raw time series.

### Estimated Compute Time
- Data loading: ~30s (labeled is 10GB parquet, load only needed columns)
- Time series construction: ~10s
- DWT sliding windows: ~2s
- FFT sliding windows: ~2s
- SampEn sliding windows: ~60-120s (O(N^2) per window, N=64)
- Matrix Profile: ~30s (stumpy is optimized)
- ROC computation: < 1s
- Plotting: ~5s
- **Total: ~3-5 minutes**

### Risk Assessment
- **Risk**: SampEn is O(N^2) per window. With window_size=64, this is manageable (64^2=4096 comparisons per window). But if we increase window size, it gets slow.
- **Mitigation**: Cap SampEn window at 64. For larger windows, use approximate SampEn or skip.
- **Risk**: The attack/normal ratio in labeled data is 68%/32% -- most bins will contain attacks, making binary separation tricky.
- **Mitigation**: Use per-bin attack fraction (not binary) as soft label. Also try evaluating on specific scenario transitions (normal->attack boundary periods).
- **Risk**: Matrix Profile m=50 requires the time series to have length >> 50. With 2,095 bins in labeled, this is fine.

---

## V3: Composite Signal and PCA

### Objective
Combine all event_type signals into a composite feature matrix. Test whether normal traffic lives in a low-dimensional PCA subspace (Lakhina's finding) and whether anomalies project outside it.

### Input Data
- `data/normal_only/events.parquet` (baseline PCA fitting)
- `data/labeled/train/events.parquet` (evaluation)
- Alternatively: `data/features_v3/train_features.npy` (46-dim, 6.3M events) -- for a second comparison track

### Preprocessing

**Track A: Constructed time series features**
1. Build 6-channel time series from normal_only at 60s bins -> matrix (1018, 6)
2. Apply sliding window (size=64, step=16), extract DWT features per channel -> feature vector per window
3. With 6 channels x 5 DWT energy levels = 30-dim feature vector per window
4. Fit PCA on normal_only windows

**Track B: Pre-extracted features (features_v3)**
1. Load `train_features.npy` (6.3M, 46) and `train_labels.npy`
2. Separate normal (label=0, 4.58M events) from attack events
3. Sample 100K normal events for PCA fitting (full set is too large for covariance)
4. Fit PCA on normal events

### Algorithm

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def run_v3_track_a(
    normal_features: np.ndarray,  # (n_normal_windows, 30)
    labeled_features: np.ndarray,  # (n_labeled_windows, 30)
    labeled_attack_mask: np.ndarray,  # (n_labeled_windows,) boolean
    n_components_test: list[int] = [2, 3, 5, 10, 15],
) -> dict:
    scaler = StandardScaler()
    normal_scaled = scaler.fit_transform(normal_features)
    labeled_scaled = scaler.transform(labeled_features)

    pca_full = PCA()
    pca_full.fit(normal_scaled)
    explained_variance_ratio = pca_full.explained_variance_ratio_

    results = {
        'explained_variance_ratio': explained_variance_ratio.tolist(),
        'n_components_95pct': int(np.searchsorted(
            np.cumsum(explained_variance_ratio), 0.95) + 1),
        'subspace_tests': {},
    }

    for k in n_components_test:
        pca_k = PCA(n_components=k)
        pca_k.fit(normal_scaled)

        # Reconstruction error = anomaly score
        normal_reconstructed = pca_k.inverse_transform(pca_k.transform(normal_scaled))
        labeled_reconstructed = pca_k.inverse_transform(pca_k.transform(labeled_scaled))

        normal_recon_error = np.mean((normal_scaled - normal_reconstructed)**2, axis=1)
        labeled_recon_error = np.mean((labeled_scaled - labeled_reconstructed)**2, axis=1)

        # SPE (Squared Prediction Error) = residual subspace distance
        # Q-statistic in process monitoring literature
        normal_spe = normal_recon_error
        labeled_spe = labeled_recon_error

        # Hotelling T^2 in principal subspace
        normal_scores = pca_k.transform(normal_scaled)
        labeled_scores = pca_k.transform(labeled_scaled)
        # T^2 = sum( (score_j / sqrt(eigenvalue_j))^2 )
        eigenvalues = pca_k.explained_variance_
        normal_t2 = np.sum(normal_scores**2 / eigenvalues, axis=1)
        labeled_t2 = np.sum(labeled_scores**2 / eigenvalues, axis=1)

        # Combined score: T^2 + normalized SPE
        spe_threshold = np.percentile(normal_spe, 99)
        combined = labeled_t2 / np.mean(normal_t2) + labeled_spe / spe_threshold

        # ROC against attack mask
        from sklearn.metrics import roc_auc_score
        auc_spe = roc_auc_score(labeled_attack_mask, labeled_spe)
        auc_t2 = roc_auc_score(labeled_attack_mask, labeled_t2)
        auc_combined = roc_auc_score(labeled_attack_mask, combined)

        results['subspace_tests'][k] = {
            'auc_spe': auc_spe,
            'auc_t2': auc_t2,
            'auc_combined': auc_combined,
            'normal_spe_mean': float(normal_spe.mean()),
            'attack_spe_mean': float(labeled_spe[labeled_attack_mask].mean()),
        }

    return results
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| Track A feature dim | 30 (6 channels x 5 DWT levels) | From V2 DWT extraction |
| Track B feature dim | 46 | Pre-extracted features_v3 |
| PCA components to test | [2, 3, 5, 10, 15] | Explore low-dim hypothesis |
| Normal sample for PCA fit (Track B) | 100,000 events | Covariance estimation tractable |
| Scaler | StandardScaler | Required before PCA |

### Expected Outputs
1. **`pca_variance_explained.png`**: Scree plot showing cumulative explained variance. Separate lines for Track A and Track B.
2. **`normal_vs_anomaly_projection.png`**: 2D PCA scatter plot (PC1 vs PC2) colored by normal/attack. Plus 3D plot (PC1/PC2/PC3).
3. **`reconstruction_error_dist.png`**: Histogram of SPE for normal vs attack events (overlaid, separate for Track A and B).
4. **`v3_report.json`**: n_components for 95% variance, AUC for each k, best k.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| 95% variance explained in <= 10 components (Track A, 30-dim) | n_components_95 <= 10 | Low-dimensionality confirmed |
| 95% variance explained in <= 20 components (Track B, 46-dim) | n_components_95 <= 20 | Low-dimensionality confirmed |
| SPE-based AUC at best k > 0.65 | AUC > 0.65 | Anomalies project outside normal subspace |
| Attack SPE mean > 2x normal SPE mean | ratio > 2.0 | Clear separation |

**PASS**: n_components_95 <= 10 (Track A) AND best AUC > 0.65.
**PARTIAL PASS**: Low-dim holds but AUC is 0.55-0.65.
**FAIL**: 95% variance requires nearly all components (no low-dim structure). **Fallback**: Try PCA on wavelet coefficient matrices instead of energy features. Or try non-linear dimensionality reduction (kernel PCA).

### Estimated Compute Time
- Track A: < 30s (small feature matrices from V2)
- Track B: ~60s (loading 1.2GB npy, sampling, PCA fitting on 100K x 46)
- Plotting: ~5s
- **Total: ~2 minutes**

### Risk Assessment
- **Risk**: Track A has very few windows (normal: ~60 windows of size 64 with step 16 from 1018 bins). PCA on 60 samples x 30 dims is underdetermined.
- **Mitigation**: Use smaller window (32 bins) and step (8 bins) to get ~120 windows. Also run Track B which has millions of samples.
- **Risk**: features_v3 has one-hot encoded categoricals (dims 0-7, 32-42) which may not be well-suited for PCA.
- **Mitigation**: Try PCA on continuous features only (dims 8-16, 17, etc.) as a sub-experiment.

---

## V4: Anomaly Metrics Comparison

### Objective
Compare Z-score, Mahalanobis, Hotelling T-squared, Itakura-Saito, Log Spectral Distance, and CUSUM for anomaly detection. Measure TPR at fixed FPR levels.

### Input Data
- Composite features from V3 (both Track A and Track B)
- Normal baseline statistics from V3 PCA fitting

### Preprocessing
1. Use the best PCA dimensionality k from V3
2. Compute baseline statistics on normal data: mean vector mu, covariance matrix Sigma
3. For spectral metrics (IS, LSD): use FFT power spectra from V2 per-window features

### Algorithm

```python
from scipy.spatial.distance import mahalanobis
from scipy.linalg import inv

def zscore_anomaly(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Max absolute Z-score across dimensions."""
    z = np.abs((x - mu) / (sigma + 1e-10))
    return np.max(z)

def mahalanobis_anomaly(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray) -> float:
    """Mahalanobis distance."""
    diff = x - mu
    return float(np.sqrt(diff @ cov_inv @ diff))

def hotelling_t2(x: np.ndarray, mu: np.ndarray, cov_inv: np.ndarray, n_train: int) -> float:
    """Hotelling T^2 statistic with F-distribution p-value."""
    diff = x - mu
    t2 = float(diff @ cov_inv @ diff)
    # Can convert to F-statistic: F = t2 * (n-p) / (p*(n-1))
    return t2

def itakura_saito(p_current: np.ndarray, p_baseline: np.ndarray) -> float:
    """Itakura-Saito divergence between two power spectra.
    d_IS(p|q) = sum( p/q - log(p/q) - 1 )
    """
    ratio = (p_current + 1e-10) / (p_baseline + 1e-10)
    return float(np.mean(ratio - np.log(ratio) - 1))

def log_spectral_distance(p_current: np.ndarray, p_baseline: np.ndarray) -> float:
    """Log spectral distance between two power spectra."""
    log_diff = np.log10(p_current + 1e-10) - np.log10(p_baseline + 1e-10)
    return float(np.sqrt(np.mean(log_diff**2)))

def cusum_detector(
    scores: np.ndarray,
    threshold: float,
    drift: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided CUSUM on a sequence of anomaly scores.
    Returns: (cusum_pos, cusum_neg) cumulative sums.
    """
    cusum_pos = np.zeros(len(scores))
    cusum_neg = np.zeros(len(scores))
    for i in range(1, len(scores)):
        cusum_pos[i] = max(0, cusum_pos[i-1] + scores[i] - drift)
        cusum_neg[i] = max(0, cusum_neg[i-1] - scores[i] - drift)
    return cusum_pos, cusum_neg
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| Baseline fit | normal_only features (from V3) | Clean baseline |
| FPR levels for TPR measurement | [0.001, 0.01, 0.05] | 0.1%, 1%, 5% |
| CUSUM drift | 0.5 * std of normal scores | Standard CUSUM parametrization |
| CUSUM threshold | 5 * std of normal scores | Standard industrial choice |
| Covariance regularization | cov + 1e-6 * I | Numerical stability |

### Expected Outputs
1. **`metric_comparison_roc.png`**: ROC curves for all 6 metrics overlaid.
2. **`tpr_at_fixed_fpr.json`**: Table: metric x FPR_level -> TPR. Plus AUC for each.
3. **`cusum_timeline.png`**: CUSUM statistic over time with attack periods shaded.
4. **`metric_scores.parquet`**: Per-window scores for all metrics.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| Best metric AUC > V2 best single-transform AUC | Improvement | Multivariate metrics should help |
| Mahalanobis/T2 AUC > Z-score AUC | Improvement | Cross-correlation should matter |
| At least one metric achieves TPR > 50% at FPR=1% | TPR > 0.50 | Practical detection |
| CUSUM detects attack onset within 5 bins (5 min) of true start | delay <= 5 | Timely detection |

**PASS**: Best metric AUC > 0.75 and TPR > 50% at FPR=1%.
**PARTIAL PASS**: AUC 0.65-0.75 or TPR 30-50% at FPR=1%.
**FAIL**: No metric achieves AUC > 0.65. **Fallback**: The composite features are not discriminative at the chosen bin size. Try per-event features_v3 with a different aggregation.

### Estimated Compute Time
- Feature loading from V3: < 5s
- Metric computation for all windows: < 10s
- CUSUM: < 1s
- ROC/plotting: ~5s
- **Total: < 30 seconds**

---

## V5: Attack-Type Spectral Signatures

### Objective
Determine whether different MITRE ATT&CK techniques produce distinguishable spectral/wavelet signatures.

### Input Data
- `data/labeled/train/events.parquet` with `mitre_technique` labels

### Preprocessing
1. For each technique with sufficient events (T1110, T1213, T1190 -- the big 3), extract time segments where that technique is active
2. Build per-technique time series: bin events at 60s where only that technique's events are counted
3. Also build "normal background" time series from Normal-labeled bins
4. Need at least 64 consecutive bins of technique activity for windowed analysis

### Algorithm

```python
def extract_technique_signature(
    technique_ts: np.ndarray,   # time series during technique activity
    wavelet: str = 'db4',
    level: int = 4,
    n_fft_bins: int = 20,
) -> dict:
    """Extract spectral signature for one attack technique segment."""
    # DWT energy distribution across levels
    dwt_energies = compute_dwt_features(technique_ts, wavelet, level)
    dwt_profile = dwt_energies / (dwt_energies.sum() + 1e-10)  # normalize to distribution

    # FFT power distribution
    fft_features = compute_fft_features(technique_ts, n_fft_bins)
    fft_profile = fft_features / (fft_features.sum() + 1e-10)

    return {
        'dwt_energy_profile': dwt_profile,  # shape (level+1,) - relative energy per scale
        'fft_power_profile': fft_profile,    # shape (n_fft_bins,)
        'total_energy': float(np.sum(technique_ts**2)),
        'mean_rate': float(np.mean(technique_ts)),
        'burstiness': float(np.std(technique_ts) / (np.mean(technique_ts) + 1e-10)),
    }

def classify_by_signature(
    train_signatures: dict[str, list[np.ndarray]],  # technique -> list of feature vectors
    test_signatures: dict[str, list[np.ndarray]],
) -> dict:
    """Simple KNN or centroid-based classifier on spectral signatures."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import classification_report

    # Build training set
    X_train, y_train = [], []
    for tech, sigs in train_signatures.items():
        for sig in sigs:
            X_train.append(sig)
            y_train.append(tech)

    X_test, y_test = [], []
    for tech, sigs in test_signatures.items():
        for sig in sigs:
            X_test.append(sig)
            y_test.append(tech)

    clf = KNeighborsClassifier(n_neighbors=5)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return classification_report(y_test, y_pred, output_dict=True)
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| Minimum segment length | 64 bins (64 min) | Need enough samples for spectral analysis |
| Techniques to analyze | T1110, T1213, T1190, Normal | Only 3 techniques have enough events for 64-min contiguous segments |
| DWT signature | Normalized energy per level (5-dim) | Scale-invariant profile |
| FFT signature | Normalized power per band (20-dim) | Frequency profile |
| Combined signature | Concatenation (25-dim) | For classification |
| Train/test split | 70/30 of available segments | Standard split |

### Expected Outputs
1. **`spectral_signatures_heatmap.png`**: Heatmap showing normalized DWT energy profile per technique. Rows = techniques, columns = DWT levels.
2. **`fft_profiles_by_technique.png`**: FFT power profiles overlaid per technique.
3. **`signature_confusion_matrix.png`**: Confusion matrix from KNN classifier.
4. **`classifier_report.json`**: Precision/recall/F1 per technique.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| Visual separation of DWT profiles | At least 2 techniques have clearly different energy distributions | Qualitative check |
| KNN macro-F1 > 0.50 (4-class: Normal + 3 attacks) | F1 > 0.50 | Above random (0.25) |
| T1110 (brute force) signature distinct from T1190 (SQL injection) | Cosine similarity < 0.8 between their centroids | Different attack mechanics should produce different spectra |

**PASS**: Macro-F1 > 0.50 and at least 2 technique pairs have distinguishable profiles.
**PARTIAL PASS**: F1 0.35-0.50 or only 1 pair is distinguishable.
**FAIL**: F1 < 0.35 -- spectral signatures do not differentiate attack types. **Fallback**: Try finer bin sizes (10s, 30s) or different wavelet (haar for step-like brute force). Brute force should produce very different temporal patterns from SQL injection.

### Estimated Compute Time
- Segment extraction: ~30s
- Signature computation: ~5s per technique
- Classification: < 5s
- **Total: ~1-2 minutes**

### Risk Assessment
- **Risk**: T1110 (brute force) produces AUTH_FAILURE and CONNECT_FAILED events, while T1190 (SQL injection) produces QUERY events. The event_type distribution itself may be the dominant discriminator, not the spectral signature.
- **Mitigation**: Also test signatures computed only from QUERY-type events (removing the trivial event_type discriminator). If spectral signatures only work because of event_type distribution, that's still useful but less novel.
- **Risk**: Contiguous attack segments of 64 minutes may not exist for all techniques.
- **Mitigation**: Check segment lengths first. Use shorter windows (32 bins) if needed. T1110 in S02 has 8.2M events over ~24h, so long contiguous segments definitely exist.

---

## V6: STL Decomposition Effect

### Objective
Test whether removing seasonality via STL decomposition improves anomaly detection accuracy.

### Input Data
- `data/labeled/train/events.parquet` (contains both normal and attack periods)

### Preprocessing
1. Build aggregate time series (all event types summed) at 60s bins from labeled data (~2,095 bins)
2. Also build per-channel time series for top-3 event types

### Algorithm

```python
from statsmodels.tsa.seasonal import STL

def run_v6(ts: pd.Series, attack_mask: pd.Series, period: int = 60) -> dict:
    """
    Args:
        ts: Time series values (integer index, 60s bins)
        attack_mask: Boolean, True = attack bin
        period: STL seasonal period in bins. 60 bins = 60 minutes (1 hour).
    """
    # STL decomposition
    stl = STL(ts, period=period, robust=True)
    result = stl.fit()

    raw = ts.values
    remainder = result.resid.values
    trend = result.trend.values
    seasonal = result.seasonal.values

    # Anomaly detection on raw vs remainder
    # Method: Z-score based (simple, isolates the STL effect)
    def zscore_anomaly_scores(x):
        # Use first 25% as "baseline" period (assuming it's mostly normal)
        baseline = x[:len(x)//4]
        mu, sigma = baseline.mean(), baseline.std() + 1e-10
        return np.abs((x - mu) / sigma)

    scores_raw = zscore_anomaly_scores(raw)
    scores_remainder = zscore_anomaly_scores(remainder)

    from sklearn.metrics import roc_auc_score
    auc_raw = roc_auc_score(attack_mask.values, scores_raw)
    auc_stl = roc_auc_score(attack_mask.values, scores_remainder)

    return {
        'auc_raw': auc_raw,
        'auc_stl_remainder': auc_stl,
        'improvement': auc_stl - auc_raw,
        'seasonal_strength': float(1 - np.var(remainder) / np.var(raw - trend)),
        'trend_strength': float(1 - np.var(remainder) / np.var(raw - seasonal)),
        'stl_components': {
            'trend': trend.tolist(),
            'seasonal': seasonal.tolist(),
            'remainder': remainder.tolist(),
        },
    }
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| STL period | 60 bins (= 60 min, 1 hour) | Test hourly seasonality |
| STL period (alt) | 120 bins (= 2 hours) | Test longer cycle |
| STL robust | True | Resistant to outliers from attacks |
| Baseline window | First 25% of time series | Labeled data starts with normal, attacks begin ~6h in |

### Expected Outputs
1. **`stl_components.png`**: 4-panel plot: Original, Trend, Seasonal, Remainder for aggregate time series.
2. **`raw_vs_stl_roc.png`**: ROC curves for raw vs STL remainder, per channel.
3. **`v6_report.json`**: AUC raw vs AUC STL, seasonal strength, improvement delta.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| Seasonal strength > 0.1 | > 0.1 | Meaningful seasonal component exists |
| AUC(STL remainder) > AUC(raw) | Improvement > 0.0 | STL helps |
| AUC improvement >= 0.03 | delta >= 0.03 | Meaningful improvement |

**PASS**: STL remainder AUC improves over raw by >= 0.03 on aggregate time series.
**PARTIAL PASS**: Improvement exists but < 0.03 (seasonal component is weak).
**FAIL**: STL remainder AUC is worse or seasonal strength < 0.05. **Fallback**: The 35-hour labeled span may lack enough cyclic repetitions for STL. This is expected -- with only ~1.5 days of data, strong daily seasonality is hard to capture. Document as a data limitation, not a method failure.

### Estimated Compute Time
- STL fitting: ~5s per series
- Scoring: < 2s
- **Total: < 30 seconds**

### Risk Assessment
- **Risk**: 35 hours of data may not have enough repetitions for STL to find seasonality. STL recommends at least 2 full periods. For hourly period, 35h gives ~35 repetitions (fine). For daily period, 35h gives 1.5 repetitions (too few).
- **Mitigation**: Use period=60 (hourly) as primary. Daily seasonality is out of scope for this dataset. Document this limitation.

---

## V7: EWMA Adaptive Baseline

### Objective
Compare static baseline vs EWMA-updated baseline for anomaly detection, specifically at regime change boundaries (normal-to-attack transitions).

### Input Data
- `data/labeled/train/events.parquet` (chronologically ordered, normal then attack)

### Preprocessing
1. Build 6-channel time series at 60s bins from labeled data
2. Identify transition points: bins where the attack fraction jumps from 0 to >0
3. Split into segments: pre-attack, transition, sustained-attack

### Algorithm

```python
def ewma_baseline(
    x: np.ndarray,
    lam: float = 0.2,      # smoothing parameter
    warmup: int = 60,       # bins for initial baseline (1 hour)
) -> tuple[np.ndarray, np.ndarray]:
    """EWMA adaptive mean and variance tracking.
    Returns: (ewma_mean, ewma_var) arrays of same length as x.
    """
    n = len(x)
    mu = np.zeros(n)
    var = np.zeros(n)

    # Warmup: use simple statistics
    mu[warmup-1] = np.mean(x[:warmup])
    var[warmup-1] = np.var(x[:warmup])

    for i in range(warmup, n):
        mu[i] = lam * x[i] + (1 - lam) * mu[i-1]
        var[i] = lam * (x[i] - mu[i])**2 + (1 - lam) * var[i-1]

    # Fill warmup period
    mu[:warmup] = mu[warmup-1]
    var[:warmup] = var[warmup-1]

    return mu, var

def compare_static_vs_ewma(
    ts: np.ndarray,
    attack_mask: np.ndarray,
    normal_end_idx: int,  # index where normal period ends
    lam: float = 0.2,
) -> dict:
    # Static baseline: fixed from normal period
    static_mu = np.mean(ts[:normal_end_idx])
    static_std = np.std(ts[:normal_end_idx]) + 1e-10
    static_scores = np.abs((ts - static_mu) / static_std)

    # EWMA baseline: adapts over time
    ewma_mu, ewma_var = ewma_baseline(ts, lam=lam, warmup=min(60, normal_end_idx))
    ewma_std = np.sqrt(ewma_var) + 1e-10
    ewma_scores = np.abs((ts - ewma_mu) / ewma_std)

    from sklearn.metrics import roc_auc_score

    # Overall metrics
    auc_static = roc_auc_score(attack_mask, static_scores)
    auc_ewma = roc_auc_score(attack_mask, ewma_scores)

    # Transition window metrics (first 60 bins after attack starts)
    trans_start = normal_end_idx
    trans_end = min(trans_start + 60, len(ts))
    if trans_end > trans_start and attack_mask[trans_start:trans_end].sum() > 0:
        auc_static_trans = roc_auc_score(
            attack_mask[trans_start:trans_end], static_scores[trans_start:trans_end])
        auc_ewma_trans = roc_auc_score(
            attack_mask[trans_start:trans_end], ewma_scores[trans_start:trans_end])
    else:
        auc_static_trans = auc_ewma_trans = None

    # False positive rate in normal period
    threshold_99 = np.percentile(static_scores[:normal_end_idx], 99)
    static_fp_normal = np.mean(static_scores[:normal_end_idx] > threshold_99)
    ewma_fp_normal = np.mean(ewma_scores[:normal_end_idx] > threshold_99)

    return {
        'auc_static': auc_static,
        'auc_ewma': auc_ewma,
        'auc_static_transition': auc_static_trans,
        'auc_ewma_transition': auc_ewma_trans,
        'fp_rate_normal_static': static_fp_normal,
        'fp_rate_normal_ewma': ewma_fp_normal,
        'lambda': lam,
    }
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| EWMA lambda values to test | [0.05, 0.1, 0.2, 0.3, 0.5] | Range from slow to fast adaptation |
| Warmup period | 60 bins (1 hour) | Minimum baseline per idea doc Sec 5.3 |
| Normal period end | First bin with attack events | From labeled data (attacks start ~6h in) |
| Transition window | 60 bins after attack onset | 1 hour transition analysis |

### Expected Outputs
1. **`static_vs_ewma.png`**: Time series plot with anomaly scores from both methods overlaid, attack periods shaded.
2. **`false_positive_timeline.png`**: FP rate over time (rolling 30-bin window) for static vs EWMA.
3. **`lambda_sensitivity.png`**: AUC vs lambda parameter sweep.
4. **`v7_report.json`**: AUC comparison, FP rates, best lambda.

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| EWMA reduces false positives in normal period vs static | EWMA FP <= static FP | Adaptation helps during normal |
| EWMA maintains detection during transition | EWMA transition AUC >= 0.60 | Does not adapt away the attack signal too fast |
| Best lambda exists in [0.1, 0.3] | empirical | Sweet spot between stability and adaptation |

**PASS**: EWMA achieves lower FP rate in normal period AND transition AUC >= 0.60.
**PARTIAL PASS**: One of the two criteria met.
**FAIL**: EWMA is strictly worse than static in all metrics. **Fallback**: The labeled dataset may have too abrupt a transition (normal -> massive brute force). Test with scenario-specific subsets where the transition is more gradual.

### Estimated Compute Time
- Per lambda: < 5s
- 5 lambda values: < 30s
- **Total: < 1 minute**

---

## V8: Graph Spectral Approach

### Objective
Build a table/event_type co-occurrence graph from normal traffic, compute Graph Laplacian eigenvalues, and check if the spectral gap changes during attacks.

### Input Data
- `data/labeled/train/events.parquet` (columns: timestamp, event_type, db, table, is_attack)

### Preprocessing

**Critical constraint**: The `table` column is only non-null for 22,490 / 14.5M events (0.16%). This severely limits a pure table co-occurrence graph.

**Workaround**: Build graphs using `(event_type, db)` pairs instead, which have much higher coverage:
- event_type: always populated (10 values)
- db: populated for ~557K events (dvwa, ecommerce, banking, healthcare)

**Alternative graph construction** (fallback): Use `(event_type, log_source)` pairs which are always populated.

### Algorithm

```python
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import laplacian
from numpy.linalg import eigvalsh

def build_cooccurrence_graph(
    df: pd.DataFrame,
    time_window: str = '5min',
    node_col: str = 'event_type',  # or composite '(event_type, db)'
) -> tuple[np.ndarray, list[str]]:
    """Build co-occurrence adjacency matrix from events within time windows.
    Two nodes co-occur if they appear in the same time window.
    Returns: (adjacency_matrix, node_labels)
    """
    df = df.copy()
    df['window'] = df.timestamp.dt.floor(time_window)

    # Get unique nodes
    nodes = sorted(df[node_col].dropna().unique())
    node_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = np.zeros((n, n))

    for _, group in df.groupby('window'):
        present = group[node_col].dropna().unique()
        indices = [node_idx[p] for p in present if p in node_idx]
        for i in range(len(indices)):
            for j in range(i+1, len(indices)):
                adj[indices[i], indices[j]] += 1
                adj[indices[j], indices[i]] += 1

    return adj, nodes

def compute_spectral_features(adj: np.ndarray) -> dict:
    """Compute Graph Laplacian spectral features."""
    # Normalize adjacency
    deg = adj.sum(axis=1)
    deg_safe = np.where(deg > 0, deg, 1)
    adj_norm = adj / np.sqrt(np.outer(deg_safe, deg_safe))

    # Laplacian
    L = np.diag(np.ones(len(adj))) - adj_norm  # Normalized Laplacian

    # Eigenvalues (sorted ascending)
    eigenvalues = np.sort(eigvalsh(L))

    # Spectral gap = lambda_2 - lambda_1 (lambda_1 should be ~0)
    spectral_gap = eigenvalues[1] - eigenvalues[0] if len(eigenvalues) > 1 else 0

    return {
        'eigenvalues': eigenvalues.tolist(),
        'spectral_gap': float(spectral_gap),
        'algebraic_connectivity': float(eigenvalues[1]) if len(eigenvalues) > 1 else 0,
        'largest_eigenvalue': float(eigenvalues[-1]),
        'num_zero_eigenvalues': int(np.sum(eigenvalues < 1e-10)),
    }

def spectral_gap_timeline(
    df: pd.DataFrame,
    snapshot_window: str = '30min',
    cooccurrence_window: str = '5min',
    node_col: str = 'event_type',
) -> pd.DataFrame:
    """Compute spectral features per time snapshot."""
    snapshots = []
    for snapshot_start, group in df.groupby(pd.Grouper(key='timestamp', freq=snapshot_window)):
        if len(group) < 10:
            continue
        adj, nodes = build_cooccurrence_graph(group, cooccurrence_window, node_col)
        features = compute_spectral_features(adj)
        features['timestamp'] = snapshot_start
        features['n_events'] = len(group)
        features['attack_fraction'] = group.is_attack.mean()
        snapshots.append(features)
    return pd.DataFrame(snapshots)
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| Node definition (primary) | event_type (10 nodes) | Always populated, 10x10 adjacency matrix |
| Node definition (secondary) | (event_type, db) pairs | ~40 nodes (10 types x 4 dbs), but only events with db non-null |
| Co-occurrence window | 5 min | Events within 5 min of each other are co-occurring |
| Snapshot window | 30 min | Compute one graph per 30-min block |
| Total snapshots (labeled, 35h) | ~70 snapshots | Sufficient for timeline analysis |

### Expected Outputs
1. **`spectral_gap_timeline.png`**: Spectral gap (lambda_2) over time, with attack periods shaded. Separate lines for event_type graph and (event_type, db) graph.
2. **`eigenvalue_distributions.png`**: Box plots of eigenvalue distributions for normal-period vs attack-period snapshots.
3. **`v8_report.json`**: Mean spectral gap in normal vs attack periods, statistical significance (Mann-Whitney U test p-value).

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| Spectral gap differs between normal and attack periods | Mann-Whitney U p < 0.05 | Statistically significant |
| Effect size (Cohen's d) of spectral gap difference | d > 0.5 | Medium or larger effect |
| Visual timeline shows discernible pattern change during attacks | Qualitative | Human-verifiable |

**PASS**: Statistically significant spectral gap difference (p < 0.05) with effect size d > 0.5.
**PARTIAL PASS**: Significant p-value but small effect size (d 0.2-0.5), or only works for specific scenarios.
**FAIL**: No significant difference. **Fallback**: The event_type graph has only 10 nodes -- the Laplacian is 10x10 and may be too coarse. Try using thread_id-based session graphs (one node per active session, edge = same db access) for higher resolution. Or try building a bipartite graph (event_type x db) and using its projection.

### Estimated Compute Time
- Data loading (only needed columns): ~20s
- Graph construction per snapshot: ~2s
- 70 snapshots: ~140s
- Eigenvalue computation (10x10 matrix): negligible per snapshot
- **Total: ~3-4 minutes**

### Risk Assessment
- **Risk**: With only 10 event_types, the graph is very small (10x10). Spectral gap changes may be dominated by noise.
- **Mitigation**: Also try the (event_type, db) graph (~40 nodes). The additional dimension may reveal finer-grained structural changes.
- **Risk**: The `table` column being 99.8% null means we cannot build meaningful table co-occurrence graphs directly.
- **Mitigation**: Use (event_type, db) or (event_type, log_source) as documented above. The table sparsity is a dataset limitation, not a method limitation.

---

## V9: Transfer Entropy Causality

### Objective
Measure directed information flow (Transfer Entropy) between event_types in normal traffic and check if it changes during attacks.

### Input Data
- `data/normal_only/events.parquet` (baseline TE matrix)
- `data/labeled/train/events.parquet` (comparison during attacks)

### Preprocessing
1. Build per-event_type time series at 60s bins for both datasets
2. For normal_only: use all 1,018 bins (QUERY_slow, QUERY_general, CONNECT, CONNECT_FAILED types with > 100 events)
3. For labeled: use the same event_types, compute TE in rolling 120-bin windows

### Algorithm

```python
def transfer_entropy(
    source: np.ndarray,
    target: np.ndarray,
    k: int = 1,        # history length for target
    l: int = 1,        # history length for source
    n_bins: int = 8,   # discretization bins for histogram estimation
) -> float:
    """Transfer entropy TE(source -> target) using histogram-based estimation.
    TE = H(target_future | target_past) - H(target_future | target_past, source_past)

    Discretize continuous values into bins, then estimate conditional entropies
    from joint frequency tables.
    """
    N = len(source)
    if N < k + l + 1:
        return 0.0

    # Discretize
    def discretize(x, n_bins):
        if x.std() == 0:
            return np.zeros_like(x, dtype=int)
        edges = np.linspace(x.min() - 1e-10, x.max() + 1e-10, n_bins + 1)
        return np.digitize(x, edges) - 1

    src_d = discretize(source, n_bins)
    tgt_d = discretize(target, n_bins)

    # Build joint arrays
    # target_future[t] = tgt_d[t]
    # target_past[t] = tgt_d[t-1:t-k:-1] (k history values)
    # source_past[t] = src_d[t-1:t-l:-1] (l history values)
    max_lag = max(k, l)
    n = N - max_lag

    tgt_future = tgt_d[max_lag:]
    tgt_past = np.column_stack([tgt_d[max_lag-i-1:N-i-1] for i in range(k)])
    src_past = np.column_stack([src_d[max_lag-i-1:N-i-1] for i in range(l)])

    # Convert multi-dim indices to single index for histogram
    def to_index(arr, base):
        idx = arr[:, 0]
        for i in range(1, arr.shape[1]):
            idx = idx * base + arr[:, i]
        return idx

    tgt_past_idx = to_index(tgt_past, n_bins) if tgt_past.ndim > 1 else tgt_past
    src_past_idx = to_index(src_past, n_bins) if src_past.ndim > 1 else src_past

    # Joint distributions via histograms
    # H(future | past) - H(future | past, source)
    # = H(future, past) - H(past) - H(future, past, source) + H(past, source)

    def entropy_from_counts(counts):
        p = counts / counts.sum()
        p = p[p > 0]
        return -np.sum(p * np.log2(p))

    from collections import Counter

    # H(future, target_past)
    joint_ft = Counter(zip(tgt_future, tgt_past_idx))
    h_ft = entropy_from_counts(np.array(list(joint_ft.values())))

    # H(target_past)
    h_t = entropy_from_counts(np.array(list(Counter(tgt_past_idx).values())))

    # H(future, target_past, source_past)
    joint_fts = Counter(zip(tgt_future, tgt_past_idx, src_past_idx))
    h_fts = entropy_from_counts(np.array(list(joint_fts.values())))

    # H(target_past, source_past)
    joint_ts = Counter(zip(tgt_past_idx, src_past_idx))
    h_ts = entropy_from_counts(np.array(list(joint_ts.values())))

    te = h_ft - h_t - h_fts + h_ts
    return max(0.0, te)  # TE >= 0 by definition

def compute_te_matrix(
    ts_df: pd.DataFrame,
    k: int = 1,
    l: int = 1,
    n_bins: int = 8,
) -> pd.DataFrame:
    """Compute pairwise Transfer Entropy matrix.
    Returns: DataFrame where [i,j] = TE(channel_j -> channel_i).
    """
    channels = ts_df.columns.tolist()
    n = len(channels)
    te_mat = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                te_mat[i, j] = transfer_entropy(
                    ts_df[channels[j]].values,
                    ts_df[channels[i]].values,
                    k=k, l=l, n_bins=n_bins,
                )
    return pd.DataFrame(te_mat, index=channels, columns=channels)
```

### Parameters

| Parameter | Value | Rationale |
|---|---|---|
| History length k, l | 1 | Single-lag TE (simplest, most robust) |
| Discretization bins | 8 | Balance resolution vs estimation reliability with ~1000 samples |
| Channels for normal_only | QUERY_slow, QUERY_general, CONNECT, CONNECT_FAILED | 4 channels with > 100 events |
| Channels for labeled | QUERY, CONNECT, AUTH_FAILURE, CONNECT_FAILED, SERVER_WARNING, QUIT | 6 channels with > 1000/min |
| Rolling window size | 120 bins (2 hours) | Enough samples for TE estimation |
| Rolling step | 30 bins (30 min) | ~70 windows from 35h |

### Expected Outputs
1. **`te_matrix_normal.png`**: Heatmap of TE matrix for normal_only data.
2. **`te_matrix_attack.png`**: Heatmap of TE matrix for a representative attack window.
3. **`te_change_timeline.png`**: Total TE (sum of all off-diagonal entries) over time, with attack periods shaded. Also individual TE(source->target) pairs that change most.
4. **`v9_report.json`**: Normal TE matrix, attack TE matrix, significance of change (permutation test or Mann-Whitney).

### Success/Failure Criteria

| Criterion | Threshold | Rationale |
|---|---|---|
| TE matrix is non-trivial in normal period | At least 2 pairs with TE > 0.1 bits | Causal structure exists |
| Total TE changes significantly during attacks | Mann-Whitney p < 0.05 comparing normal vs attack window TE sums | Attacks disrupt causal patterns |
| At least 1 specific TE pair shows > 50% change during attacks | relative change > 0.50 | Identifiable disrupted relationship |

**PASS**: TE matrix is non-trivial AND total TE changes significantly during attacks.
**PARTIAL PASS**: TE matrix exists but change during attacks is not significant (p > 0.05).
**FAIL**: TE matrix is near-zero everywhere (no detectable causal structure). **Fallback**: Use finer bin size (30s or 10s) to capture faster causal dynamics. Or try conditional mutual information instead of TE.

### Estimated Compute Time
- Normal TE matrix (4x4, 1018 samples): ~10s
- Labeled rolling TE (6x6, 70 windows x 120 samples each): ~5 min
- **Total: ~6 minutes**

### Risk Assessment
- **Risk**: TE estimation with 120 samples and 8 bins may have high variance. Histogram-based TE is notoriously noisy for short time series.
- **Mitigation**: Use permutation test for significance (shuffle source, recompute TE, repeat 100 times to build null distribution). Report confidence intervals.
- **Risk**: normal_only has very few CONNECT/CONNECT_FAILED events (~0.7/min and ~0.6/min). At 60s bins, most bins will be 0 or 1 for these types. Discretization into 8 bins is meaningless for such sparse data.
- **Mitigation**: For normal_only, reduce to 2 channels (QUERY_slow, QUERY_general) which have ~500/min. For labeled data, AUTH_FAILURE and CONNECT_FAILED have ~1300/min, which is fine.
- **Risk**: With k=l=1 and 8 bins, the joint histogram has 8^3 = 512 cells but only 120 samples per window. Most cells will be empty.
- **Mitigation**: Reduce to n_bins=4 for windowed computation (4^3 = 64 cells, more manageable). Keep n_bins=8 only for the full normal_only computation (1018 samples).

---

## Global Risk Assessment

| Risk | Impact | Probability | Mitigation |
|---|---|---|---|
| normal_only dominated by QUERY (99.7%) | V1, V9 have limited channel diversity | HIGH | Use log_source sub-channels; focus multi-channel on labeled data |
| 17h normal_only span too short for daily periodicity | V1 may show no strong periodicity | MEDIUM | Look for sub-hourly patterns; document as data limitation |
| Labeled data 68% attack | Baseline contamination in V2-V7 | HIGH | Use time-ordered split: first ~6h is normal, rest has attacks |
| Table column 99.8% null | V8 graph limited to event_type/db | HIGH | Use (event_type, db) nodes; graph has ~40 nodes max |
| No networkx or entropy packages | V8 manual graph, V9 manual TE | MEDIUM | scipy.sparse.csgraph + numpy sufficient for small graphs; manual TE implemented above |
| SampEn O(N^2) per window | V2 slow for large windows | LOW | Window capped at 64 bins (4096 comparisons, fast) |
| features_v3 has one-hot categoricals | PCA in V3 Track B may be dominated by categoricals | MEDIUM | Test both full features and continuous-only subset |

---

## Execution Checklist

```
Phase 1:
  [ ] V1: Implement shared/common.py (data loading, binning utilities)
  [ ] V1: Run FFT + Welch on normal_only, generate plots and report
  [ ] V1: Gate check: Does periodicity exist?

Phase 2 (parallel):
  [ ] V2: Implement DWT/FFT/SampEn/MP sliding window feature extraction
  [ ] V2: Run anomaly detection comparison, generate ROC curves
  [ ] V8: Implement graph construction and spectral analysis
  [ ] V8: Run spectral gap timeline, generate plots
  [ ] V9: Implement Transfer Entropy
  [ ] V9: Run TE matrix + rolling timeline, generate plots

Phase 3 (parallel, after V2):
  [ ] V3: Build composite features (Track A from V2 + Track B from features_v3)
  [ ] V3: Run PCA analysis, generate scree plot and projections
  [ ] V5: Extract per-technique spectral signatures
  [ ] V5: Run classification, generate confusion matrix
  [ ] V6: Run STL decomposition, compare raw vs remainder detection

Phase 4 (parallel, after V3):
  [ ] V4: Implement all 6 anomaly metrics
  [ ] V4: Run comparison, generate ROC curves and TPR tables
  [ ] V7: Implement EWMA baseline with lambda sweep
  [ ] V7: Compare static vs EWMA, generate timeline plots

Final:
  [ ] Compile results/summary/experiment_summary.json
  [ ] Write results/summary/final_report.md
```

---

## Summary of Key Design Decisions

1. **Primary bin size: 60 seconds**. Gives 1,018 bins for normal_only (sufficient for FFT) and 2,095 for labeled. Avoids over-sparsity of rare event types.

2. **normal_only channel strategy**: Since 99.7% is QUERY, split by log_source (slow vs general) to get 2 meaningful high-volume channels. Sparse types included for completeness but not relied upon.

3. **Labeled data time-ordering**: The first ~6 hours of labeled data is purely normal (attacks start at 2026-03-08 09:46). This natural structure is used for baseline vs anomaly comparison without data leakage.

4. **Graph nodes = event_type (not table)**: Table column is 99.8% null. event_type gives 10 nodes; (event_type, db) gives up to 40 nodes. This is a dataset limitation.

5. **Manual SampEn and TE implementations**: No external entropy libraries available. Implementations are included in the plan code outlines. Both are straightforward with numpy.

6. **features_v3 as Track B in V3**: Provides a second validation path using pre-extracted 46-dim features, independent of our time-series construction quality.
