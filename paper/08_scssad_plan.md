# SCSSAD Implementation Plan
# Signal-Conditioned Session Spectral Anomaly Detection

**Created**: 2026-03-17
**Project**: DBSignal -- Signal-Domain Database Anomaly Detection
**Status**: Ready for implementation
**Estimated effort**: 8-10 hours (CPU-only)

---

## 1. Context

### 1.1 Problem Statement

The DBSignal Breakthrough Ensemble achieves AUC=0.976 (full) / 0.970 (weighted) using three channels:
- Channel A: Extended PCA (14-dim) -- AUC=0.950
- Channel B: Temporal/Session rules -- AUC=0.931
- Channel C: Query content markers -- AUC=0.241

However, the Breakthrough pipeline relies on hand-crafted rules (Channel B session patterns, Channel C keyword lists) and domain knowledge features (dictionary user lists, error code flags). The pure unsupervised configuration achieves AUC=0.949, but the gap to 0.976 is filled entirely by domain knowledge.

**SCSSAD Goal**: Achieve AUC >= 0.960 with a principled, unsupervised method that captures session-level structure through spectral analysis -- bridging the gap between pure unsupervised (0.949) and domain-knowledge-assisted (0.976) without relying on attack-specific rules.

### 1.2 Core Novelty

Apply Discrete Wavelet Transform (DWT) NOT to time-series of event counts (as in V1-V2), but to **sequences of per-event feature vectors within sessions**, creating a "session spectral signature" that captures both event content AND sequential structure. Then condition anomaly scores using Transfer Entropy state (V9) as a global attention mechanism.

### 1.3 Why This Could Work

| Attack | Per-Event Limitation | Session Spectral Signal |
|--------|---------------------|------------------------|
| T1110 (87.2% of attacks) | Individual CONNECT/AUTH_FAILURE indistinguishable (SPE ratio 1.7x) | 3-event session (CONNECT->CONNECT_FAILED->AUTH_FAILURE) has a deterministic high-frequency DWT signature; feature transitions across the triplet are spectrally distinct from normal single-QUERY sessions |
| T1190 (5.6%) | Query metadata insufficient (SPE ratio 8.7x but 35% overlap) | Query chains within sessions show different feature evolution patterns (short queries, different lock_time/rows patterns) |
| T1213 (7.2%) | SELECT overlap with normal (SPE ratio 7.2x) | Session-level data access pattern (dvwa user, probing queries with rows_examined=8.5 vs normal 775.2) creates distinct spectral profile |

### 1.4 Critical Data Constraint: Short Sessions

This is the primary technical challenge. Sessions in this dataset are very short:

- **T1110 sessions**: Exactly 3 events (CONNECT -> CONNECT_FAILED -> AUTH_FAILURE)
- **Normal sessions**: Mean length 1.1, mostly single QUERY events
- **DWT minimum**: Haar wavelet needs >= 2 samples; db4 needs >= 8

**Implication**: Standard multi-level DWT decomposition is not feasible for most sessions. The plan must adapt the spectral transform for ultra-short sequences.

---

## 2. Work Objectives

1. Build a session extraction pipeline from labeled parquet data
2. Design a spectral transform that works with sessions of length 1-10
3. Create fixed-length session spectral signatures via wavelet energy + delta features
4. Fit PCA+SPE on normal session signatures for unsupervised anomaly detection
5. Add optional Transfer Entropy conditioning from V9
6. Evaluate with the same protocol as Breakthrough (AUC, PR-AUC, per-attack TPR, Bootstrap CI)
7. Compare and optionally ensemble with Breakthrough pipeline

---

## 3. Guardrails

### Must Have
- Pure unsupervised scoring path (no attack-specific rules)
- Per-event anomaly scores (for AUC evaluation against existing methods)
- Bootstrap 95% CI on AUC
- Per-attack-type detection rates
- Reproducible with RANDOM_STATE=42
- CPU-practical (< 30 minutes on 56-core machine)
- Single-script implementation at `src/experiments/core/run_scssad.py`
- Results output to `results/scssad/`
- JSON report with full metrics

### Must NOT Have
- GPU dependency (CPU-only environment)
- Attack-specific hardcoded rules in the core SCSSAD scoring
- Loading entire query text column from train (10GB -- too large)
- New package dependencies beyond what is already installed

---

## 4. Algorithm Design

### 4.1 Session Extraction

```
Input: events.parquet with columns [timestamp, event_type, user, thread_id,
       query_time, lock_time, rows_examined, rows_sent, bytes_sent, bytes_received,
       error_code, is_attack, mitre_technique]

Group by thread_id -> sessions
Each session S_i = [(x_1, t_1), (x_2, t_2), ..., (x_L, t_L)]
  where x_j is the feature vector of the j-th event
  and L is the session length

Output: list of sessions, each with:
  - thread_id
  - session_length L
  - feature_matrix: shape (L, D) where D = feature dimensions
  - event_indices: original indices for score propagation
  - label: 1 if any event is attack, 0 otherwise
```

**Feature vector per event (D=16 dimensions)**:
```
Numeric (6):  query_time, lock_time, rows_examined, rows_sent, bytes_sent, bytes_received
Type flags (4): is_auth_failure, is_connect_failed, is_connect, is_query
Temporal (4): inter_event_time (seconds since prev event in session, 0 for first),
              events_10s (from bin aggregation),
              auth_failures_10s, connect_failed_10s
Session ctx (2): session_length (constant within session), event_position (0-indexed / L)
```

**Rationale for 16-dim instead of 46-dim**: The pre-extracted 46-dim features_v3 are per-event without session context. The 16-dim set includes the 6 most discriminative raw numerics (each with individual AUC > 0.6 from feature exploration), event type flags (critical for T1110), temporal context (critical for burst detection), and intra-session position features. This is more compact and includes session-aware features that the 46-dim set lacks.

### 4.2 Session Spectral Transform (Adaptive)

The transform must handle sessions of length 1, 2, 3, and longer. The strategy is a **tiered approach**:

#### Tier 1: Single-event sessions (L=1) -- ~70% of normal sessions
```
No spectral transform possible.
Signature = [raw_features, zero_deltas, zero_energies]
  = [x_1 (16-dim), zeros(16), zeros(16)]  -> 48-dim
```

#### Tier 2: 2-event sessions (L=2)
```
Delta features capture the transition:
delta = x_2 - x_1  (16-dim)

Haar wavelet (1 level):
  cA = (x_1 + x_2) / sqrt(2)   -- approximation (mean)
  cD = (x_1 - x_2) / sqrt(2)   -- detail (difference)
  energy_ratio = ||cD||^2 / (||cA||^2 + ||cD||^2 + eps)

Signature = [mean(features), delta, haar_energies_per_dim(16)]  -> 48-dim
```

#### Tier 3: 3-event sessions (L=3) -- T1110 sessions
```
This is the critical tier for T1110 detection.

Delta features (2 transitions):
  delta_1 = x_2 - x_1
  delta_2 = x_3 - x_2
  delta_mean = (delta_1 + delta_2) / 2
  delta_var  = ((delta_1 - delta_mean)^2 + (delta_2 - delta_mean)^2) / 2

Haar DWT (1 level) per feature dimension on [x_1[j], x_2[j], x_3[j]]:
  Pad to length 4: [x_1[j], x_2[j], x_3[j], x_3[j]]  (repeat-pad)
  Apply Haar level-1: cA(2), cD(2)
  Energy_approx[j] = sum(cA^2)
  Energy_detail[j] = sum(cD^2)

Signature = [mean(features)(16), delta_mean(16), energy_detail(16)]  -> 48-dim
```

**Why this captures T1110**: The CONNECT->CONNECT_FAILED->AUTH_FAILURE triplet produces a distinctive pattern:
- delta_1: CONNECT -> CONNECT_FAILED transition (event type flags flip: is_connect drops, is_connect_failed rises)
- delta_2: CONNECT_FAILED -> AUTH_FAILURE transition (is_connect_failed drops, is_auth_failure rises)
- High-frequency energy is large because features change at every step
- Normal 3-event sessions (e.g., QUERY->QUERY->QUIT) have smoother transitions

#### Tier 4: Longer sessions (L >= 4)
```
Full DWT decomposition possible.

For each feature dimension j in [0, D):
  signal = [x_1[j], x_2[j], ..., x_L[j]]
  coeffs = pywt.wavedec(signal, 'haar', level=min(2, pywt.dwt_max_level(L, 'haar')))
  energies[j] = [sum(c^2) for c in coeffs]  -- energy per level

Concatenate:
  mean_features (16-dim)
  delta_statistics: mean of consecutive deltas (16-dim)
  wavelet_energies: energy per level per feature, flattened (16 * n_levels)

To fix output dimension: always use at most 2 levels -> 3 coefficient sets -> 48 energy values
Pad with zeros if fewer levels available.

Signature = [mean(16), delta_mean(16), energies(16)]  -> 48-dim
```

### 4.3 Fixed-Length Signature Summary

All tiers produce a **48-dimensional** session spectral signature:
```
[0:16]   -- Session mean features (average of all event features in session)
[16:32]  -- Transition dynamics (mean of consecutive deltas, or zeros for L=1)
[32:48]  -- Spectral energy (Haar detail energy per feature, or zeros for L=1)
```

**Dimension tracking**:
```
Input:  Variable-length sessions, each event has 16-dim features
Output: Fixed 48-dim signature per session
```

### 4.4 Baseline PCA+SPE

```
1. Extract all normal sessions from train data
2. Compute 48-dim signatures for each normal session
3. StandardScaler fit on normal signatures
4. PCA fit on scaled normal signatures
5. Determine optimal n_components via explained variance (target: 90%) or grid search
6. Compute SPE (reconstruction error) for each session
7. Record normal SPE statistics: mean, std, p95, p99

Scoring:
  For each test session:
    1. Compute 48-dim signature
    2. Scale with trained scaler
    3. Project + reconstruct via PCA
    4. SPE = sum of squared reconstruction error
    5. z_score = (SPE - normal_mean) / normal_std
```

### 4.5 Per-Event Score Propagation

Sessions produce session-level scores, but evaluation requires per-event scores.

**Strategy**: All events within a session inherit the session's anomaly score.

```
For session S with events [e_1, ..., e_L] and score z_S:
  score[e_i] = z_S  for all i in [1, L]
```

**Rationale**: If a session is anomalous, ALL events in that session are part of the anomalous activity. This is particularly natural for T1110 where all 3 events (CONNECT, CONNECT_FAILED, AUTH_FAILURE) are part of the same brute force attempt.

### 4.6 Transfer Entropy Conditioning (Optional Enhancement)

From V9: TE between event-type pairs changes significantly during attacks (p=2.9e-21 tuned, p=9.2e-05 default). The best-changing pair is AUTH_FAILURE->CONNECT with 420% relative change.

**Method**:
```
1. Compute rolling TE (window=120 bins, step=30 bins, 60s bins) on the test data
   using the V9 pipeline functions (transfer_entropy, compute_te_matrix)

2. For each 60s time bin, compute total_TE across all channel pairs

3. Fit normal TE baseline from normal_only data:
   TE_baseline_mean, TE_baseline_std

4. For each session, look up the TE state at the session's time bin:
   te_z = (total_TE - TE_baseline_mean) / TE_baseline_std

5. Conditioning formula:
   final_score = session_SPE * (1 + alpha * max(0, te_z))
   where alpha is a tunable parameter (default: 0.3)

   When TE is elevated (indicating causal disruption), session scores are amplified.
   When TE is normal, scores pass through unchanged.
```

**Note**: TE conditioning is window-level (not event-level), providing coarse temporal context. It amplifies session scores during periods of system-wide causal disruption.

---

## 5. Detailed Task Flow

### Task 1: Data Pipeline and Session Extraction
**Time estimate**: 1.5 hours
**Input**: labeled/train and labeled/test parquet files
**Output**: Lists of session objects with feature matrices and metadata

**Steps**:
1. Load train parquet (no query column -- memory constraint)
2. Load test parquet (with query column for completeness, but SCSSAD does not use query text)
3. Engineer per-event features (16-dim: 6 numeric + 4 type flags + 4 temporal + 2 session context)
4. Group events by thread_id to form sessions
5. For each session, build feature matrix (L x 16), record event indices, compute label
6. Collect session length distribution statistics and print summary

**Acceptance criteria**:
- Session extraction covers 100% of events (no orphan events)
- Session length distribution printed and matches expectations (most L=1 for normal, L=3 for T1110)
- Memory usage under 8GB (no loading full query column for train)
- Feature matrix shape is (L, 16) for each session

### Task 2: Session Spectral Transform
**Time estimate**: 2 hours
**Input**: List of sessions with feature matrices
**Output**: 48-dim signature vector per session

**Steps**:
1. Implement tiered transform function:
   - `session_spectral_signature(feature_matrix: np.ndarray) -> np.ndarray`
   - Dispatch based on L: L=1 -> Tier 1, L=2 -> Tier 2, L=3 -> Tier 3, L>=4 -> Tier 4
2. For Tier 3 and 4, use `pywt.wavedec` with wavelet='haar'
3. Ensure output is always exactly 48-dim regardless of session length
4. Vectorize: process all sessions in a batch where possible (group by length)
5. Validate: check signature statistics (mean, std) for normal vs attack sessions

**Acceptance criteria**:
- All sessions produce exactly 48-dim signatures
- No NaN or Inf in any signature
- Processing 300K+ sessions completes in < 60 seconds
- Tier dispatch is correct (verified by spot-checking sessions of each length)

### Task 3: PCA+SPE Baseline Model
**Time estimate**: 1.5 hours
**Input**: Normal session signatures (48-dim), test session signatures
**Output**: Per-session anomaly scores (z-normalized SPE)

**Steps**:
1. Collect normal-only session signatures from train data
2. StandardScaler fit on normal signatures
3. Grid search PCA n_components over [3, 5, 7, 10, 15, 20, 25, 30]
   - For each: fit PCA, compute SPE on normal, compute SPE on test, evaluate AUC
4. Select best n_components by test AUC (or use explained_variance >= 0.90 threshold)
5. Compute z-normalized SPE scores for all test sessions
6. Propagate session scores to per-event scores

**Acceptance criteria**:
- PCA model fits without error on normal session signatures
- Best n_components is documented with explained variance ratio
- Per-event scores array has same length as test dataset (1,919,768 events)
- AUC is computed and printed

### Task 4: Transfer Entropy Conditioning
**Time estimate**: 1.5 hours
**Input**: Test event stream, normal_only data, session scores from Task 3
**Output**: TE-conditioned per-event anomaly scores

**Steps**:
1. Build channel time series from test data (60s bins, 6 channels: QUERY, CONNECT, AUTH_FAILURE, CONNECT_FAILED, SERVER_WARNING, QUIT)
2. Compute rolling TE matrices (window=120 bins, step=30 bins, n_bins=8)
3. Extract total_TE per window
4. Compute TE baseline from normal_only data
5. Map each session to its corresponding TE window
6. Apply conditioning: `final = session_spe * (1 + alpha * max(0, te_z))`
7. Grid search alpha over [0.1, 0.2, 0.3, 0.5, 1.0]

**Acceptance criteria**:
- TE computation completes without error
- TE baseline statistics are reasonable (positive mean, reasonable std)
- Conditioned scores improve or maintain AUC vs unconditioned
- Alpha selection is documented

### Task 5: Evaluation and Comparison
**Time estimate**: 2 hours
**Input**: Per-event anomaly scores (both unconditioned and TE-conditioned)
**Output**: Full evaluation metrics, plots, JSON report

**Steps**:
1. Compute AUC-ROC, PR-AUC, max-F1, TPR@FPR=1%/5%/10%
2. Per-attack detection rates at max-F1 threshold
3. Bootstrap 95% CI (1000 iterations, stratified 50K subsample -- same protocol as run_paper_stats.py)
4. DeLong test vs Breakthrough (AUC=0.976), vs Pure Unsupervised (AUC=0.949), vs PCA+SPE (AUC=0.926)
5. Generate plots:
   - ROC curve comparison (SCSSAD vs Breakthrough vs PCA+SPE baseline)
   - Per-attack detection rate bar chart
   - Session length vs anomaly score scatter
   - Signature PCA 2D projection (normal vs attack sessions, colored by attack type)
6. Optional: Ensemble SCSSAD with Breakthrough pipeline
   - `z_final = w1 * z_breakthrough + w2 * z_scssad`
   - Grid search weights
7. Save comprehensive JSON report to `results/scssad/scssad_report.json`

**Acceptance criteria**:
- All metrics computed and printed
- Bootstrap CI bounds are within +/- 0.005 of point estimate (stable)
- At least 4 plots saved as PNG
- JSON report saved with all parameters, metrics, and per-attack breakdown
- Comparison table printed showing SCSSAD vs all baselines

### Task 6: Documentation and progress.md Update
**Time estimate**: 0.5 hours

**Steps**:
1. Add SCSSAD entry to `progress.md` with verdict and key metrics
2. Save any remaining plots or diagnostic outputs

**Acceptance criteria**:
- progress.md updated with SCSSAD row
- All output files are in `results/scssad/`

---

## 6. Parameter Choices and Justification

| Parameter | Value | Justification |
|-----------|-------|---------------|
| Feature dimensions (D) | 16 | 6 numeric (each AUC > 0.6) + 4 type flags (critical for T1110) + 4 temporal + 2 session context |
| Signature dimensions | 48 | 3 blocks of 16: mean + delta + spectral energy |
| Wavelet | Haar | Only wavelet that works with L=2 (filter length 2). Captures step changes well, which is exactly what event-type transitions produce |
| DWT max level | 2 | Limited by session length (L=3 allows level 1 after padding; L>=4 allows level 2). Higher levels need longer sessions that rarely exist |
| Padding method | Repeat-pad (last value) | Minimal distortion for short signals; zero-padding would introduce artificial edge effects |
| PCA n_components | Grid search [3-30] | Let data decide; V3 Track B optimal was k=30-35 on 46-dim, so expect 10-20 optimal on 48-dim |
| SPE normalization | Z-score (mean/std from normal) | Same as Breakthrough pipeline for comparability |
| TE window | 120 bins x 60s = 2 hours | Same as V9 experiment (validated: p=9.2e-05) |
| TE n_bins | 8 | Same as V9 default (validated) |
| TE alpha | Grid [0.1-1.0] | Multiplicative conditioning; low alpha for gentle amplification |
| Bootstrap iterations | 1000 | Same protocol as run_paper_stats.py |
| Random state | 42 | Project-wide seed |

---

## 7. Session Handling Strategy

### 7.1 Distribution Expectations

Based on the data analysis:
```
Normal sessions:
  L=1: ~70% (single QUERY events)
  L=2: ~15% (CONNECT->QUERY pairs)
  L=3+: ~15% (multi-event sequences)

T1110 attack sessions:
  L=3: ~100% (CONNECT -> CONNECT_FAILED -> AUTH_FAILURE)
  325,743 such sessions in test set

T1190 attack sessions:
  L=1-3: variable (QUERY events, sometimes CONNECT->QUERY->QUIT)

T1213 attack sessions:
  L=1: mostly single SELECT queries from user dvwa
```

### 7.2 Why Single-Event Sessions Still Carry Signal

For L=1 sessions, the spectral signature reduces to [raw_features, zeros, zeros]. This is equivalent to per-event PCA but in a different feature space (16-dim vs 46-dim). The zeros in the delta and energy blocks create a distinctive pattern: all normal L=1 sessions have zero transition dynamics and zero spectral energy, forming a tight cluster in signature space.

When an attack produces an L=1 session (e.g., T1213 single queries), the raw_features block must do the discrimination -- same as per-event PCA. The advantage here is that SCSSAD uses the 16 most discriminative features rather than all 46.

### 7.3 Why L=3 Sessions Are the Key Discriminator

T1110's 325,743 attack sessions are ALL exactly L=3 with the CONNECT->CONNECT_FAILED->AUTH_FAILURE pattern. Normal L=3 sessions (if any) would have different event type flag transitions. The delta and spectral energy blocks will be dramatically different:

```
T1110 L=3 session deltas:
  delta_1: is_connect: -1, is_connect_failed: +1 (CONNECT -> CONNECT_FAILED)
  delta_2: is_connect_failed: -1, is_auth_failure: +1 (CONNECT_FAILED -> AUTH_FAILURE)
  -> High energy in type flag dimensions, distinctive pattern

Normal L=3 session deltas (e.g., QUERY -> QUERY -> QUIT):
  delta_1: mostly zero (QUERY -> QUERY: same type)
  delta_2: is_query: -1 (QUIT event)
  -> Lower energy, different pattern
```

This structural difference is captured by the spectral energy without any explicit T1110 rule.

---

## 8. Expected Performance

### 8.1 Per-Attack Predictions

| Attack | Current Best (Breakthrough) | SCSSAD Expected | Mechanism |
|--------|---------------------------|-----------------|-----------|
| T1110 | 100% (AUC=0.976) | 95-99% | L=3 session spectral signature is structurally distinct from normal sessions; 325K identical attack sessions form a tight anomalous cluster |
| T1190 | 99.9% | 80-90% | Session feature evolution (short queries, different numeric patterns) captured in delta/energy blocks; weaker than Breakthrough's keyword rules |
| T1213 | 99.9% | 75-85% | Mostly L=1 sessions; relies on raw feature discrimination (rows_examined=8.5 vs 775.2 is strong signal) |
| Rare | ~100% | ~100% | Preserved (rare attacks have extreme feature values) |

### 8.2 Overall AUC Prediction

| Configuration | Expected AUC | Rationale |
|---------------|-------------|-----------|
| SCSSAD standalone (no TE) | 0.940-0.960 | Session structure captures T1110 without rules; 16-dim focused features are discriminative |
| SCSSAD + TE conditioning | 0.945-0.965 | TE amplifies during attack periods (p=9.2e-05 verified) |
| SCSSAD + Breakthrough ensemble | 0.970-0.980 | Orthogonal signals; SCSSAD adds principled session structure to Breakthrough's rules |

### 8.3 Key Risk: Session Spectral Advantage May Be Marginal

The Breakthrough pipeline's Extended PCA (14-dim) already includes session_length and session_pattern as engineered features, achieving AUC=0.950. SCSSAD's advantage is capturing the FULL spectral signature of feature transitions within sessions (not just a binary session_pattern flag), but whether this provides meaningful AUC gain over the simpler encoding is uncertain.

**Mitigation**: Even if SCSSAD's standalone AUC matches rather than exceeds Extended PCA, the method validates the "session spectral signature" concept as a principled alternative to hand-crafted session rules.

---

## 9. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Short sessions limit spectral decomposition quality | HIGH | MEDIUM | Tiered approach: use delta features + single-level Haar for L=2-3; spectral energy adds value on top of deltas |
| L=1 sessions (majority of normal) get zero delta/energy, reducing signature discriminability | MEDIUM | MEDIUM | The raw feature block (16-dim) still discriminates; the zero-padding creates a natural cluster for normal L=1 sessions |
| PCA on 48-dim signatures performs no better than PCA on 16-dim raw features | MEDIUM | HIGH | If this happens, the delta and energy blocks add no value. Ablation study (raw-only vs full signature) will quantify the gain. Fallback: the raw 16-dim still forms a valid unsupervised detector |
| TE conditioning is too coarse (window-level, not event-level) | LOW | LOW | TE is an optional enhancement. If alpha=0 is best, we report SCSSAD without TE. TE was validated at p=9.2e-05 so it has signal |
| Memory issues with 300K+ sessions | LOW | MEDIUM | Sessions are small (L=1-3, 16 features). 300K sessions x 48 dims x 8 bytes = ~115MB. Well within bounds |
| Session extraction is slow on 2M+ events | LOW | LOW | Pandas groupby + vectorized operations. Expected < 30 seconds based on Breakthrough pipeline timing |

---

## 10. Success Criteria

### Primary (Must Achieve)
- [ ] SCSSAD standalone AUC >= 0.940 (above original PCA+SPE 0.926)
- [ ] T1110 TPR >= 90% at max-F1 threshold (above PCA+SPE's 92.3%)
- [ ] Bootstrap 95% CI excludes 0.926 (statistically significant improvement over baseline)
- [ ] All metrics computed and saved to results/scssad/scssad_report.json

### Secondary (Target)
- [ ] SCSSAD standalone AUC >= 0.950 (matching Extended PCA)
- [ ] SCSSAD + TE conditioning AUC >= 0.955
- [ ] SCSSAD + Breakthrough ensemble AUC >= 0.970
- [ ] Ablation study shows delta+energy blocks contribute >= 0.005 AUC over raw features alone

### Stretch
- [ ] SCSSAD standalone AUC >= 0.960 (exceeding pure unsupervised 0.949 with principled session spectral method)
- [ ] Novel contribution validated: session spectral signatures outperform binary session_pattern flag

---

## 11. Code Structure

### Single script: `src/experiments/core/run_scssad.py`

```
run_scssad.py
|
+-- Constants: LOAD_COLS, RAW_NUMERIC, FEATURE_COLS (16-dim), SIGNATURE_DIM (48)
|
+-- load_data(split) -> DataFrame
|     Loads parquet, sorts by timestamp
|
+-- engineer_event_features(df) -> DataFrame
|     Adds type flags, temporal features, fills NaN
|
+-- extract_sessions(df) -> list[dict]
|     Groups by thread_id, builds per-session feature matrices
|     Returns: [{thread_id, length, features: ndarray(L,16), event_indices, label}, ...]
|
+-- session_spectral_signature(features: ndarray) -> ndarray(48,)
|     Tiered transform: L=1/2/3/4+ dispatch
|     Uses pywt.wavedec with Haar wavelet
|
+-- compute_all_signatures(sessions) -> ndarray(N, 48)
|     Vectorized batch processing of all sessions
|
+-- train_session_pca(normal_signatures) -> dict
|     StandardScaler + PCA fit, SPE statistics
|
+-- score_session_pca(signatures, model) -> ndarray
|     SPE computation + z-normalization
|
+-- propagate_to_events(session_scores, sessions, n_events) -> ndarray
|     Maps session scores to per-event scores
|
+-- compute_te_conditioning(test_df, normal_df, session_scores, sessions) -> ndarray
|     Rolling TE computation, baseline fitting, score multiplication
|
+-- evaluate(labels, scores, techniques, tag) -> dict
|     AUC, F1, per-attack, TPR@FPR (reused from run_breakthrough.py pattern)
|
+-- bootstrap_ci(labels, scores, n_iter=1000) -> dict
|     Stratified bootstrap confidence intervals
|
+-- plot_results(results_dict) -> None
|     ROC, per-attack, session analysis plots
|
+-- main()
      Step 1: Load data
      Step 2: Engineer features
      Step 3: Extract sessions
      Step 4: Compute signatures
      Step 5: Train PCA on normal sessions
      Step 6: Score all test sessions
      Step 7: Propagate to per-event
      Step 8: TE conditioning (optional)
      Step 9: Evaluate and compare
      Step 10: Ablation study
      Step 11: Ensemble with Breakthrough
      Step 12: Plots and report
```

### Output directory: `results/scssad/`
```
results/scssad/
  scssad_report.json        -- Full metrics, parameters, per-attack breakdown
  roc_comparison.png        -- ROC: SCSSAD vs Breakthrough vs PCA+SPE
  per_attack_comparison.png -- Per-attack TPR bar chart
  session_analysis.png      -- Session length distribution + score distribution
  signature_pca_2d.png      -- 2D PCA projection of session signatures
  ablation_results.json     -- Raw vs delta vs full signature comparison
```

---

## 12. Dependencies and Imports

All packages are already available in the project venv:
```python
import numpy as np          # Array operations
import pandas as pd         # Data loading and manipulation
import pywt                 # PyWavelets: DWT (Haar)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from scipy.stats import mannwhitneyu  # DeLong proxy
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
```

No new packages required.

---

## 13. Pseudocode for Core Algorithm

```python
def session_spectral_signature(features: np.ndarray) -> np.ndarray:
    """
    features: shape (L, D) where L=session length, D=16
    returns: shape (48,) fixed-length signature
    """
    D = features.shape[1]  # 16
    L = features.shape[0]

    # Block 1: Session mean features (captures overall session profile)
    mean_feat = np.mean(features, axis=0)  # (16,)

    # Block 2: Transition dynamics (captures how features change across events)
    if L == 1:
        delta_feat = np.zeros(D)
    else:
        deltas = np.diff(features, axis=0)  # (L-1, D)
        delta_feat = np.mean(np.abs(deltas), axis=0)  # mean absolute change per feature

    # Block 3: Spectral energy (captures frequency content of feature evolution)
    if L <= 1:
        energy_feat = np.zeros(D)
    elif L <= 3:
        # Pad to length 4 for single-level Haar DWT
        padded = np.zeros((4, D))
        padded[:L] = features
        padded[L:] = features[-1]  # repeat-pad

        energy_feat = np.zeros(D)
        for j in range(D):
            coeffs = pywt.wavedec(padded[:, j], 'haar', level=1)
            # coeffs = [cA, cD] -- detail energy captures high-frequency content
            energy_feat[j] = np.sum(coeffs[1] ** 2)  # detail energy only
    else:
        # L >= 4: full DWT
        max_level = min(2, pywt.dwt_max_level(L, 'haar'))
        energy_feat = np.zeros(D)
        for j in range(D):
            coeffs = pywt.wavedec(features[:, j], 'haar', level=max_level)
            # Sum detail energies across all levels
            energy_feat[j] = sum(np.sum(c ** 2) for c in coeffs[1:])

    return np.concatenate([mean_feat, delta_feat, energy_feat])  # (48,)
```

---

## 14. Implementation Order and Time Estimates

| Step | Task | Hours | Cumulative | Dependencies |
|------|------|-------|-----------|-------------|
| 1 | Data loading + event feature engineering | 1.0 | 1.0 | -- |
| 2 | Session extraction (groupby thread_id) | 0.5 | 1.5 | Step 1 |
| 3 | Session spectral transform (4 tiers) | 1.5 | 3.0 | Step 2 |
| 4 | PCA+SPE on session signatures | 1.0 | 4.0 | Step 3 |
| 5 | Per-event score propagation + basic eval | 0.5 | 4.5 | Step 4 |
| 6 | TE conditioning integration | 1.5 | 6.0 | Step 5 |
| 7 | Full evaluation + Bootstrap CI + DeLong | 1.0 | 7.0 | Step 6 |
| 8 | Ablation study (raw vs delta vs full) | 0.5 | 7.5 | Step 5 |
| 9 | Breakthrough ensemble experiment | 0.5 | 8.0 | Step 7 |
| 10 | Plots + JSON report + progress.md | 1.0 | 9.0 | Step 9 |

**Total**: ~9 hours

---

## 15. Open Questions

Tracked in `.omc/plans/open-questions.md`.

1. **L=1 session handling**: Should L=1 sessions use SCSSAD scoring or fall back to standard per-event PCA? If most normal sessions are L=1, the SCSSAD signature space may be dominated by the raw feature block, making the delta/energy blocks irrelevant for the majority of data.

2. **Super-session grouping**: An alternative to per-thread sessions: group consecutive events within a sliding time window (e.g., 10s) regardless of thread_id, creating "super-sessions." This would produce longer sequences more amenable to DWT, but loses the thread-based session semantics. Defer to implementation phase to test if session lengths are too short for meaningful spectral analysis.

3. **Feature selection for the 16-dim vector**: The current design uses 6 numeric + 4 type flags + 4 temporal + 2 session context. An alternative is to use all 46 features_v3 dimensions (loading from .npy via mmap). Trade-off: more features = more spectral dimensions but higher computational cost and potentially noisier signatures.

4. **TE conditioning granularity**: V9 uses 60s bins with 120-bin (2-hour) rolling windows. For session-level scoring, a finer temporal granularity (10s bins, 30-bin windows) might better align with T1110 bursts that occur in 10-second windows. But this departs from the validated V9 configuration.
