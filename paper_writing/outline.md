# DBSignal Paper Outline -- RAID 2026

**Target Venue**: RAID 2026 (International Symposium on Research in Attacks, Intrusions and Defenses)
**Format**: LNCS (Springer Lecture Notes in Computer Science), 18 pages max
**Deadline**: 2026-04-16

---

## Title

"Beyond Per-Event Features: Breaking the Anomaly Detection Ceiling in Database Transaction Monitoring via Multi-Modal Signal Analysis"

---

## Abstract (~200 words)

- **Problem**: Database anomaly detection systems based on per-event feature analysis face a fundamental detection ceiling -- 66.7% of attack events are statistically indistinguishable from normal traffic at the individual event level, with dominant brute-force attacks (T1110) producing an SPE ratio of only 1.7x versus normal.
- **Approach**: We propose a multi-modal signal analysis framework that transforms database transaction logs into structured signals across three orthogonal channels: (1) extended PCA on enriched per-event features with signal-domain transforms (DWT, SampEn), (2) temporal/session-level aggregation scoring, and (3) query content analysis. We systematically verify signal-domain transforms (9 experiments, 1,188 hyperparameter configurations) before constructing the ensemble.
- **Results**: On the DB-Forensic-Hybrid dataset (14.5M events, 15 MITRE ATT&CK techniques), our unsupervised baseline achieves AUC 0.949, and the knowledge-augmented ensemble reaches AUC 0.976. LOSO 8-fold cross-validation confirms generalizability (mean AUC 0.937 +/- 0.039). Cross-domain validation on SMD (28 servers, 38-dim) achieves PA-F1 = 0.917, competitive with OmniAnomaly and USAD.
- **Validation**: All improvements are statistically significant (DeLong p < 0.001, Bootstrap 95% CI non-overlapping). We provide the first systematic evaluation of signal-domain methods for database intrusion detection.
- **Keywords**: Database anomaly detection, signal-domain analysis, PCA subspace, multi-modal ensemble, MITRE ATT&CK

---

## 1. Introduction (2 pages)

### Key Points
- Database security is critical: DB breaches remain the most costly incident type; insider threats and sophisticated attacks bypass traditional rule-based monitoring
- Existing per-event detection approaches (feature extraction per log entry + anomaly scoring) have an inherent ceiling when attack events are structurally similar to normal events
- **The detection ceiling problem**: We quantify that 66.7% of attack events fall below the normal 95th percentile SPE threshold; for T1110 (brute force, 87.2% of attacks), individual CONNECT/AUTH_FAILURE events are indistinguishable from legitimate failed logins (SPE ratio = 1.7x)
- **Key insight**: The attack signal exists not in individual events but in temporal patterns (4,300 events/10s bursts), session structures (deterministic 3-event sequences), and query content (SQL injection markers) -- modalities invisible to per-event feature vectors
- Signal processing techniques (DWT, FFT, entropy measures) proven in network traffic anomaly detection (Barford 2002, Lakhina 2004) have never been systematically applied to database transaction monitoring

### Contributions (4 points)
1. **Modality gap analysis**: First quantitative characterization of the per-event detection ceiling in DB anomaly detection, showing distribution overlap percentages per attack type across 15 MITRE ATT&CK techniques
2. **Signal-domain verification**: Systematic evaluation of 7 signal-domain methods (DWT, FFT, SampEn, Matrix Profile, Graph Spectral, Transfer Entropy, PCA subspace) for DB transactions through 9 controlled experiments with 1,188 hyperparameter configurations
3. **Multi-modal ensemble**: Three-channel architecture (Extended PCA + Temporal/Session + Query Content) that breaks the per-event ceiling, achieving AUC 0.976 (knowledge-augmented) and 0.949 (pure unsupervised)
4. **Cross-domain validation**: Demonstration of pipeline generalizability on SMD benchmark (PA-F1 = 0.917) with statistical significance testing (Bootstrap CI, DeLong tests)

### Page Budget: 2 pages

---

## 2. Related Work (1.5 pages)

### 2.1 Database and Log Anomaly Detection
- DeepLog (Du et al., CCS 2017): LSTM-based log sequence prediction -- pioneering but relies on raw event sequences without signal-domain analysis
- LogBERT (Guo et al., 2021): Transformer pre-training on log data -- requires massive pre-training corpus
- OneLog (2024): End-to-end character-level CNN -- no signal decomposition
- LogMS (2024): Multi-source fusion for log AD -- similar multi-source philosophy but web-focused
- FFAD (WWW 2025): Multi-modal + frequency domain for web services -- closest conceptual work but different domain
- Gap: No systematic application of signal-domain transforms to DB transaction monitoring

### 2.2 Signal-Domain Anomaly Detection
- Barford et al. (2002): DWT decomposition of network traffic into frequency bands -- direct inspiration for DBSignal
- Lakhina et al. (2004): PCA subspace separation for network-wide traffic anomalies -- foundation for our PCA+SPE approach
- WETEN (2026): Wavelet-enhanced encoding for time series AD -- general time series, not DB-specific
- DWT + Dual GAT (2024): Wavelet + graph attention for IoT -- IoT domain
- Gap: These techniques are proven in network/IoT/industrial domains but unexplored for DB transactions

### 2.3 Multi-Modal and Ensemble Methods
- Selective ensemble for AD (Scientific Reports, 2024): Parallel learning ensembles enhance detection
- Heterogeneous ensemble methods (Syracuse): Combining diverse models outperforms individuals
- Gap: Multi-modal ensembles combining per-event, temporal, session, and query-content channels for DB detection are absent from literature

### 2.4 Transfer Entropy for Monitoring
- Schreiber (2000): Original Transfer Entropy formulation -- nonlinear generalization of Granger causality
- CGAD (ACM TIST, 2025): TE + GCN causal graphs for multivariate TS AD -- uses TE for graph structure learning
- Gap: TE applied to DB transaction causal relationships (e.g., CONNECT triggers QUERY) for detecting business logic violations is unexplored

### Page Budget: 1.5 pages

---

## 3. Problem Analysis: The Per-Event Detection Ceiling (2 pages)

### 3.1 Formal Problem Definition
- Database transaction log as a stream of events: $e_i = (t_i, \text{type}_i, \text{user}_i, \text{thread}_i, \text{query}_i, \mathbf{x}_i)$
- Per-event feature vector $\mathbf{x}_i \in \mathbb{R}^{46}$ (pre-extracted numeric features)
- Anomaly detection as scoring function $s: \mathbb{R}^{46} \to \mathbb{R}$ with threshold $\tau$
- PCA+SPE baseline: project onto $k$-dim normal subspace, compute squared prediction error

### 3.2 Distribution Overlap Analysis
- **Overall**: 66.7% of attack events have SPE < normal 95th percentile (0.0059)
- **T1110 (Brute Force)**: 970,465 events (87.2% of attacks), SPE ratio = 1.7x -- nearly absent signal at per-event level
  - Individual CONNECT or AUTH_FAILURE events are structurally identical to legitimate failed logins
  - Attack exists only in temporal pattern (4,300 events/10s burst) and behavioral pattern (100 dictionary usernames)
- **T1190 (SQL Injection)**: 61,646 events, SPE ratio = 8.7x -- moderate signal
  - Query content signals (UNION, SLEEP, information_schema) invisible to 46-dim features
- **T1213 (Data Staging)**: 80,056 events, SPE ratio = 7.2x -- moderate signal
  - User concentration (99.9% from single user `dvwa`) invisible to per-event PCA
- **Table**: Per-attack SPE ratios and overlap percentages for all 15 MITRE techniques

### 3.3 Modality Gap Identification
- **Temporal modality**: Event rate patterns (burst detection), inter-event timing
- **Session modality**: Thread-level event sequences, session length distributions
- **Content modality**: Query text structure, SQL injection markers, target tables
- These three modalities are orthogonal to the per-event numeric feature space
- Formal argument: per-event feature vector $\mathbf{x}_i$ is a lossy projection of the full event $e_i$ that discards temporal, session, and content information

### Page Budget: 2 pages

---

## 4. Methodology (3 pages)

### 4.1 Signal-Domain Feature Extraction
- **DWT (Discrete Wavelet Transform)**: Daubechies db4, 4-6 resolution levels on per-channel time series
  - Multi-scale decomposition captures anomalies at different temporal scales (seconds to hours)
  - Wavelet energy features per level as anomaly indicators
- **FFT**: Power spectral density via Welch's method for periodicity characterization
  - New frequency components indicate automated attack tools; missing frequencies indicate disrupted batch processes
- **SampEn (Sample Entropy)**: Regularity quantification per sliding window
  - Normal DB: high regularity (low entropy); attacks increase irregularity (entropy spike)
  - Best single-method AUC = 0.846 in V2 comparison
- **Transfer Entropy**: Directed information flow between event type pairs
  - Measures causal disruption during attacks (e.g., CONNECT no longer followed by QUERY)
  - Verified: p = 2.9e-21 for normal vs. attack TE difference

### 4.2 PCA+SPE Anomaly Scoring
- Fit PCA on normal-only training data; retain $k$ principal components (normal subspace)
- For each observation $\mathbf{x}$: $\text{SPE} = \|\mathbf{x} - \hat{\mathbf{x}}\|^2$ where $\hat{\mathbf{x}}$ is the $k$-dim reconstruction
- Threshold from normal SPE distribution (e.g., 95th percentile)
- Baseline performance: AUC = 0.926 on 46-dim features (k=30)
- Why PCA outperforms deep learning: 46-dim pre-extracted features are near-linearly separable; FAE (AUC=0.837) and LSTM-AE (raw AUC=0.770) underperform PCA on this tabular data

### 4.3 Multi-Modal Channels

**Channel A -- Extended PCA (per-event enrichment)**:
- Augment 46-dim features with event-type indicators (is_auth_failure, is_connect_failed, is_connect, is_query), session pattern flags, session length, dictionary user flag, error code indicators
- Extended to 16-dim (pure unsupervised) or 23-dim (knowledge-augmented) feature set
- PCA+SPE on enriched feature space

**Channel B -- Temporal/Session Scoring**:
- Per-window features: AUTH_FAILURE count per 60s window, distinct users per window, event rate per 10s bin
- Session-level features: session length distribution, event sequence pattern (CONNECT->CONNECT_FAILED->AUTH_FAILURE triple detection)
- Temporal burst detector: events per 10s bin (T1110 bursts: up to 5,568 events/10s vs. normal ~1)

**Channel C -- Query Content Analysis**:
- Query length (log-transformed), SQL injection keyword flags (UNION, SLEEP, information_schema, -- comments)
- Subquery depth, string literal ratio, target database identification

### 4.4 Ensemble Strategy
- **Z-normalization**: Each channel score normalized using normal-only statistics
- **Weighted combination**: $z_{\text{combined}} = \alpha \cdot z_A + (1-\alpha) \cdot z_B$ (optimal $\alpha = 0.9$)
- **Alternative**: Rank fusion, max-score, stacking with logistic regression on validation set
- Ablation shows A+B achieves AUC 0.970; adding C provides no marginal gain over A+B

### 4.5 Transfer Entropy Causal Analysis
- Compute pairwise TE between top event-type pairs in sliding windows
- TE drop indicates causal relationship disruption (e.g., attacks break normal CONNECT->QUERY flow)
- Standalone: CUSUM on TE achieves AUC 0.847; serves as interpretability layer
- Can be used as scaling factor: $\text{score}_{\text{final}} = \text{score}_{\text{ensemble}} \times (1 + \beta \cdot \Delta\text{TE})$

### Page Budget: 3 pages

---

## 5. Experimental Setup (1.5 pages)

### 5.1 DB-Forensic-Hybrid Dataset
- **Scale**: 14.5M events total; 516K normal-only events (baseline); labeled train/val/test splits
- **Attack coverage**: 15 MITRE ATT&CK techniques -- T1110 (Brute Force, 87.2%), T1190 (SQLi, 5.6%), T1213 (Data Staging, 7.2%), plus 12 rare techniques
- **Features**: 46-dim pre-extracted numeric features + raw event metadata (timestamp, event_type, user, thread_id, query, error_code)
- **Structure**: 4 databases (dvwa, ecommerce, banking, healthcare), 229 users, 10 event types
- **Limitation note**: All traffic from 127.0.0.1 (single host)

### 5.2 SMD Benchmark (Cross-Domain Validation)
- Su et al., KDD 2019 (OmniAnomaly)
- 28 servers, 38-dim server metrics (CPU, RAM, disk, network), 5-week duration
- Point-level binary labels with anomaly-contributing dimension labels
- Train/test split per server; used for cross-domain generalizability assessment

### 5.3 Evaluation Metrics
- **AUC-ROC**: Primary metric for threshold-independent comparison
- **PA-F1 (Point-Adjust F1)**: Standard for time-series AD benchmarks (SMD)
- **Bootstrap 95% CI**: 1,000 iterations, stratified 50K subsampling
- **DeLong test**: Pairwise AUC significance (2,000 bootstrap iterations)
- **Per-attack TPR**: Detection rate per MITRE ATT&CK technique at fixed FPR thresholds

### 5.4 Baselines
- **Isolation Forest**: 200K normal training samples, 100 trees (sklearn) -- AUC = 0.818
- **One-Class SVM**: 50K normal samples, RBF kernel, nu = 0.01 -- AUC = 0.665
- **DeepLog (LSTM)**: Event-type sequence prediction, window = 10 -- AUC = 0.500 (near-random; normal and attack share same event-type distribution)
- **PCA+SPE (46-dim)**: Our unsupervised baseline -- AUC = 0.926
- **SOTA references for SMD**: OmniAnomaly (PA-F1 = 0.85), USAD (PA-F1 = 0.88), Anomaly Transformer, TranAD

### Page Budget: 1.5 pages

---

## 6. Results (4 pages)

### 6.1 Signal-Domain Effectiveness (V1-V2)
- **V1 (Periodicity)**: DB transactions exhibit structured periodic patterns (Fisher p = 4.7e-208, power concentration 58%) -- validates signal-domain framing
- **V2 (Transform Comparison)**: SampEn achieves best single-method AUC = 0.846, followed by Matrix Profile (0.772), DWT (0.674), FFT (0.644)
- Key insight: resolution (bin_size, window_size) matters more than algorithm choice

### 6.2 Per-Event PCA+SPE Baseline
- AUC = 0.926 (k=30) on 46-dim features
- Max-F1 threshold: TPR = 90.6%, FPR = 9.6%, F1 = 0.917
- LOSO 8-fold: mean AUC = 0.937 +/- 0.039 (range 0.864-0.977)
- **Table**: Val AUC = 0.922, Test AUC = 0.926 (train-test gap < 1.5%)

### 6.3 Ceiling Analysis
- 66.7% overlap at normal 95th percentile
- Per-attack breakdown table: T1110 SPE ratio 1.7x (near-invisible), T1059 ratio 305x (easily detected)
- T1110 at FPR <= 1%: 0.0% detection -- completely invisible to per-event PCA
- **Figure 2**: Distribution overlap histograms (normal vs. attack SPE)

### 6.4 Multi-Modal Breakthrough
- **Pure unsupervised (16-dim)**: AUC = 0.949, Bootstrap CI [0.947, 0.951]
- **Knowledge-augmented (23-dim)**: AUC = 0.976, Bootstrap CI [0.975, 0.977]
- **Delta**: +0.027 from knowledge features (statistically significant, DeLong p < 0.001)
- Knowledge-only (7-dim): AUC = 0.934 -- lower than pure unsupervised, confirming PCA signal is stronger than rules alone
- **Figure 3**: ROC curves for all methods on same axes

### 6.5 Unsupervised vs. Knowledge-Augmented
- Pure unsupervised AUC = 0.949 exceeds 0.90 threshold comfortably
- Knowledge features add modest +0.027 boost
- This separation demonstrates the framework works without attack-specific knowledge
- **Table**: 4-config comparison (pure, weak-knowledge, full, knowledge-only)

### 6.6 Ablation Study
- Channel A alone: AUC = 0.950
- Channel B alone: AUC = 0.931
- Channel C alone: AUC = 0.241
- A + B: AUC = 0.970 (equals A+B+C)
- A + C: AUC = 0.369; B + C: AUC = 0.893
- **Conclusion**: A x B synergy drives all improvement; Channel C provides no marginal gain over A+B
- **Figure 4**: Ablation bar chart

### 6.7 Cross-Domain Validation (SMD)
- PCA+SPE: AUC = 0.832 +/- 0.113, PA-F1 = 0.917
- Signal domain (DWT+SampEn): AUC = 0.900 +/- 0.110
- Baselines: IF AUC = 0.773, OCSVM AUC = 0.774
- Competitive with SOTA: OmniAnomaly PA-F1 = 0.85, USAD PA-F1 = 0.88
- **Figure 7**: SMD method comparison chart

### 6.8 Statistical Significance
- Bootstrap CI (1,000 iterations): all method CIs non-overlapping for key comparisons
- DeLong tests: Breakthrough vs. PCA+SPE p < 0.001; Ch.A vs. PCA+SPE p < 0.001
- **Figure 6**: Bootstrap CI comparison plot
- **Table**: Pairwise DeLong p-values matrix

### Page Budget: 4 pages

---

## 7. Discussion (2 pages)

### 7.1 Why PCA Outperforms Deep Learning on Tabular Features
- FAE AUC = 0.837 vs. PCA+SPE AUC = 0.926 (delta = -0.089)
- LSTM-AE raw AUC = 0.770 (CUSUM-smoothed AUC = 0.847)
- 46-dim pre-extracted features are near-linearly separable; nonlinear methods add noise rather than signal
- Consistent with recent findings that linear methods match or exceed deep learning on well-engineered tabular features
- **Negative result**: SCSSAD session spectral signatures add no marginal value over per-event PCA because 97% of normal sessions are length-1 (single events), making spectral features zero in training

### 7.2 SCSSAD Negative Result and Implications
- Session spectral signatures (DWT on within-session feature evolution) evaluated
- AUC = 0.951 achieved, but spectral blocks contribute nothing beyond per-event PCA
- Root cause: extreme session length imbalance (97% L=1 normal sessions)
- Session-mean score averaging provides +0.004 gain via noise reduction, not spectral analysis
- Implication: spectral methods require sufficient sequence length diversity in training data

### 7.3 Limitations
- **Single primary dataset**: DB-Forensic-Hybrid is the main evaluation; SMD provides cross-domain but not same-domain validation
- **Short observation window**: 17h normal, 35h labeled -- insufficient for seasonal/weekly pattern verification (V6 STL initially failed)
- **Loopback IP**: All traffic from 127.0.0.1 eliminates IP-based detection strategies
- **T1110 dominance**: 87.2% of attacks are brute force; results heavily weighted by this single technique
- **Knowledge-augmented features**: `is_auth_failure`, `session_pattern`, `is_dictionary_user` are closely correlated with attack definitions; we mitigate by separating unsupervised (AUC=0.949) and knowledge-augmented (AUC=0.976) results

### 7.4 Practical Deployment Considerations
- Resolution is more important than algorithm choice (bin_size, window_size dominate performance variation)
- Slow EWMA (lambda=0.01) is critical: baseline must not adapt to ongoing attacks
- PCA+SPE is computationally lightweight: O(nk) per event, suitable for real-time deployment
- Transfer Entropy provides interpretable causal disruption signals for operator investigation

### Page Budget: 2 pages

---

## 8. Conclusion (1 page)

### Summary of Contributions
1. Identified and quantified the per-event detection ceiling in DB anomaly detection (66.7% distribution overlap)
2. Conducted the first systematic evaluation of signal-domain methods (DWT, FFT, SampEn, TE, Graph Spectral, Matrix Profile, PCA) for DB transaction monitoring (9 experiments, 1,188 HP configurations)
3. Designed a multi-modal ensemble that breaks the ceiling: AUC 0.949 (unsupervised) / 0.976 (knowledge-augmented), with all improvements statistically significant
4. Demonstrated cross-domain generalizability on SMD benchmark (PA-F1 = 0.917)

### Future Work
- Additional DB-specific datasets (DBPA, DB-MAGS) for same-domain validation
- Sequence-aware data augmentation for spectral methods (addressing SCSSAD limitation)
- Online/streaming deployment with adaptive thresholding
- Extension to distributed database systems (multi-node TE analysis)

### Page Budget: 1 page

---

## References (~40 references)

See `references/references.bib` for complete BibTeX entries.

---

## Figure List

| # | Description | Source | Section |
|---|-------------|--------|---------|
| Fig 1 | System architecture: 3-channel ensemble pipeline | New (to be drawn) | 4 |
| Fig 2 | Distribution overlap: normal vs. attack SPE distributions | `results/validation/validation_comprehensive.png` | 3 |
| Fig 3 | ROC comparison: all methods on same axes | `results/paper_baselines/roc_comparison.png` | 6 |
| Fig 4 | Ablation bar chart: channel combination AUC | `results/paper_stats/ablation_chart.png` | 6 |
| Fig 5 | Per-attack detection heatmap: 15 techniques x methods | `results/separation/per_attack_heatmap.png` | 6 |
| Fig 6 | Bootstrap CI comparison plot | `results/paper_stats/ci_comparison.png` | 6 |
| Fig 7 | SMD cross-domain results | `results/smd/method_comparison.png` | 6 |

## Table List

| # | Description | Section |
|---|-------------|---------|
| Tab 1 | Per-attack SPE ratios and overlap percentages (15 MITRE techniques) | 3 |
| Tab 2 | Signal-domain method comparison (V2 results) | 6.1 |
| Tab 3 | Main results: AUC, F1, TPR@FPR for all methods | 6.4 |
| Tab 4 | Unsupervised vs. knowledge-augmented comparison (4 configs) | 6.5 |
| Tab 5 | Ablation: channel combinations | 6.6 |
| Tab 6 | SMD results vs. SOTA | 6.7 |
| Tab 7 | Statistical significance: DeLong p-values | 6.8 |
| Tab 8 | LOSO 8-fold cross-validation results | 6.2 |

---

## Page Budget Summary

| Section | Pages |
|---------|-------|
| Abstract | 0.5 |
| 1. Introduction | 2.0 |
| 2. Related Work | 1.5 |
| 3. Problem Analysis | 2.0 |
| 4. Methodology | 3.0 |
| 5. Experimental Setup | 1.5 |
| 6. Results | 4.0 |
| 7. Discussion | 2.0 |
| 8. Conclusion | 1.0 |
| References | 0.5 |
| **Total** | **18.0** |
