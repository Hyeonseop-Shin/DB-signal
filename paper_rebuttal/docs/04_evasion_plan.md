# Reinforcement 2: Threat Model + Evasion Analysis — Implementation Plan

**Created**: 2026-03-18
**Target output**: `paper_rebuttal/results/evasion/` + LaTeX sections
**Estimated runtime**: ~5 minutes compute + ~2 hours writing
**Dependencies**: Reinforcement 1 (Dataset Bias) complete, breakthrough pipeline code as reference

---

## Part A: Threat Model Definition (Writing Task)

### Objective
Add a formal threat model subsection to Section 3 (Problem Analysis) that defines attacker capabilities, satisfying RAID's mandatory security-conference checklist.

### Structure: Section 3.4 "Threat Model"

```latex
\subsection{Threat Model}\label{sec:threat_model}

% Paragraph 1: Attacker goal and knowledge levels
% Three tiers: Black-box, Gray-box, White-box
% This paper evaluates under black-box (primary) and gray-box (evasion analysis)

% Paragraph 2: Attacker constraints
% - Must use legitimate DB functions (cannot bypass MySQL protocol)
% - Must achieve attack objective (brute force needs auth attempts, SQLi needs injection payload)
% - Evasion cost: reducing attack rate reduces attack effectiveness

% Paragraph 3: Defense positioning
% - Anomaly detection as one layer in defense-in-depth
% - Complements rule-based IDS and network-level monitoring
% - Not designed as sole defense against adaptive adversaries
```

### Key Content Points

**Attacker Knowledge Levels:**

| Level | Knowledge | Scope in Paper |
|-------|-----------|----------------|
| Black-box | Attacker unaware of monitoring system | Primary evaluation (all experiments) |
| Gray-box | Attacker knows PCA+SPE detection exists but not parameters (k, threshold, feature set) | Evasion analysis (Part B) |
| White-box | Attacker knows full model parameters | Out of scope; discussed as future work |

**Attacker Constraints (DB-specific):**
- Brute-force (T1110): Must send AUTH_FAILURE events; cannot authenticate without attempting credentials
- SQL injection (T1190): Must deliver payload via query string; cannot execute arbitrary code without injection syntax
- Data exfiltration (T1041): Must issue SELECT queries; transfer volume bounded by query results
- Log tampering (T1070): Can modify/delete log entries after the fact

**Defense-in-Depth Positioning:**
- Our system targets the "DB audit log analysis" layer
- Complementary to: network IDS (Snort/Suricata), application WAF, endpoint detection
- Honest admission: no single-layer detector defeats all adaptive adversaries

### Acceptance Criteria
- [ ] Subsection defines three attacker knowledge levels with clear boundaries
- [ ] Constraints specific to DB attacks are stated (not generic)
- [ ] Paper positions system as one defense layer, not a complete solution
- [ ] ~0.5 page in LNCS format

---

## Part B: Evasion Experiments

### Pre-requisite: Files to Read Before Implementation

| File | Purpose |
|------|---------|
| `src/experiments/core/run_breakthrough.py` | **Already read.** Channel B scoring logic (lines 248-294), Channel C scoring (lines 311-350), feature engineering (lines 94-189) |
| `results/breakthrough/breakthrough_report.json` | **Already read.** Normal temporal stats, per-attack TPR, channel AUC values |
| `data/features_v3/metadata.json` | **Already read.** Label mapping: 2=T1110, 1=T1190, 14=T1070, 11=T1041 |
| `paper_rebuttal/experiments/run_dataset_bias.py` | **Already read.** PCA+SPE scoring pattern to reuse |

### Code Architecture

Single file: `paper_rebuttal/experiments/run_evasion.py`

```
run_evasion.py
  |
  +-- Part 1: Low-rate T1110 simulation
  |     +-- load test parquet (with temporal features)
  |     +-- for each attack_rate in [original, 100/10s, 50/10s, 20/10s, 10/10s, 5/10s, 1/10s]:
  |     |     +-- modify temporal features for T1110 events in that window
  |     |     +-- re-score Channel B
  |     |     +-- re-score ensemble (0.9*ChA_ext + 0.1*ChB_modified)
  |     |     +-- compute T1110 TPR at FPR<=1%, AUC
  |     +-- plot: rate vs TPR curve ("evasion curve")
  |     +-- find crossover: at what rate does T1110 become undetectable?
  |
  +-- Part 2: Mimicry T1190 simulation
  |     +-- for T1190 events: zero out query content features
  |     +-- re-score Channel C (should drop to ~0)
  |     +-- re-score Channel A (per-event features unchanged)
  |     +-- evaluate: can Channel A alone detect T1190 without keyword markers?
  |     +-- compare: original T1190 TPR vs mimicry T1190 TPR
  |
  +-- Part 3: Existing evasion evidence (T1070, T1041 analysis)
  |     +-- extract T1070 and T1041 events from test set
  |     +-- compute their SPE scores, channel scores, ensemble scores
  |     +-- analyze WHY they evade (feature profile comparison to normal)
  |     +-- quantify: SPE ratio, z-scores per channel
  |
  +-- Report generation + plots
```

---

### Experiment 2B-1: Low-Rate T1110 Simulation

#### Background
- Channel B detects T1110 via temporal burst features, primarily:
  - `auth_failures_10s`: z-score against normal mean=0.0, std=1.0 (std is fallback; normal data has zero auth failures)
  - `events_10s`: z-score against normal mean=671.1, std=605.5
  - `unique_users_60s`: z-score against normal mean=26.4, std=16.4
  - NOTE: `connect_failed_10s` is computed but NOT used by `score_channel_b()` — do NOT simulate this feature
  - `session_pattern`: binary flag (1 = CONNECT->CONNECT_FAILED->AUTH_FAILURE triple)
  - `is_dictionary_user`: binary flag
  - `has_my010926`: binary flag (MySQL error code for failed auth)
- Current T1110: ~4,300 events per 10s window (data shows up to 5,568)
- Channel B AUC=0.931, T1110 TPR=100% at best-F1 threshold

#### What "Low-Rate" Means Technically
A low-rate brute force attacker spreads authentication attempts over time. This changes ONLY the temporal/session features. The per-event features of each individual AUTH_FAILURE event remain unchanged (same query_time=0, bytes_sent, etc.).

#### Simulation Approach: Modify Temporal Context Features

**Method**: For T1110 events in the test set, replace their temporal bin features with simulated low-rate values. This simulates what would happen if the same attack events occurred at a lower rate.

**Concrete steps:**

1. Load test parquet with all columns (same as `run_breakthrough.py`)
2. Run feature engineering to get temporal features
3. Identify T1110 events (mitre_technique == 'T1110')
4. For each simulated rate level `R` events per 10s window:
   - Compute simulated `auth_failures_10s = R` for T1110 events
   - Compute simulated `events_10s = normal_mean + R` (attack adds R to normal baseline)
   - Compute simulated `connect_failed_10s = R` (each auth failure has a connect_failed)
   - Keep `session_pattern = 1` (the 3-event pattern is per-session, independent of rate)
   - Keep `is_dictionary_user = 1` (per-event, rate-independent)
   - Keep `has_my010926 = 1` (per-event, rate-independent)
   - Compute simulated `unique_users_10s` scaled proportionally
   - Recompute 60s rolling features from modified 10s features
5. Re-score Channel B with modified features using `score_channel_b()`
6. **Z-normalize** modified z_b using normal-event statistics (mean/std of z_b on normal events) before weighting — code line 708 of run_breakthrough.py
7. Re-score ensemble: `0.9 * z_ext + 0.1 * z_b_normalized`
7. Evaluate T1110-specific TPR at FPR<=1% and overall AUC

**Rate levels to test:**

| Label | auth_failures_10s | events_10s (approx) | Rationale |
|-------|-------------------|---------------------|-----------|
| Original | ~4,300 | ~5,000 | Actual data |
| 100/10s | 100 | ~771 | 10 attempts/sec |
| 50/10s | 50 | ~721 | 5 attempts/sec |
| 20/10s | 20 | ~691 | 2 attempts/sec |
| 10/10s | 10 | ~681 | 1 attempt/sec (target scenario) |
| 5/10s | 5 | ~676 | Below normal event rate |
| 1/10s | 1 | ~672 | Barely above normal |
| 0/10s | 0 | ~671 | Theoretical minimum (no temporal signal) |

**Channel B z-score prediction at 10/10s:**
- `z_af = (10 - 0.0) / 1.0 = 10.0` -- still high because normal auth_failures mean is ~0
- `z_ev = (681 - 671.1) / 605.5 = 0.016` -- negligible (within normal noise)
- Pattern score: `session_pattern(1) * 5.0 + dict_auth * 3.0 + has_err * 2.0 = 10.0`
- Channel B score = max(10.0, 10.0) = 10.0 -- STILL HIGH

**Key insight**: Channel B's `auth_failures_10s` has normal mean ~0 and std ~1. Even 1 auth failure per 10s gives z=1.0. The session_pattern flag alone gives score=5.0. So the rate reduction alone may not be sufficient for evasion.

**Therefore, also simulate removing session/user indicators:**
- Variant A: Rate reduction only (temporal features modified, session_pattern/dict_user unchanged)
- Variant B: Rate reduction + session_pattern=0 (attacker uses normal session structure)
- Variant C: Rate reduction + session_pattern=0 + is_dictionary_user=0 (attacker uses legitimate username)
- Variant D: Rate reduction + ALL Channel B indicators zeroed (theoretical maximum evasion)

This creates a 2D evasion space: rate x indicator_evasion.

#### Expected Results
- Variant A (rate only): T1110 likely still detected even at 1/10s due to session_pattern flag
- Variant B (rate + no triple): Detection degrades significantly
- Variant C (rate + no triple + legitimate user): Detection drops to near-zero from Channel B
- Variant D (full evasion): Channel B score ~0; detection falls back to Channel A's per-event SPE

**Paper narrative**: "Evading the temporal channel requires not just reducing rate, but also mimicking normal session structure and using legitimate credentials -- which fundamentally changes the attack from automated brute force to targeted credential guessing, significantly reducing attack throughput."

#### Evaluation Metrics
- T1110 TPR at FPR<=1% for each (rate, variant) combination
- T1110 TPR at FPR<=5%
- Overall AUC for each combination
- Channel B AUC for each combination (isolated)
- Crossover rate: the rate at which TPR drops below 50% (for each variant)

#### Output Artifacts
- `evasion_report.json`: all metrics in structured format
- `fig_evasion_rate_curve.png`: x=rate, y=T1110 TPR, lines for each variant
- `fig_evasion_heatmap.png`: 2D heatmap (rate x variant) showing TPR

---

### Experiment 2B-2: Mimicry T1190 (SQL Injection Without Markers)

#### Background
- Channel C detects T1190 via SQL injection keyword flags:
  - `has_union` (weight 4.0), `has_sleep` (weight 5.0), `has_info_schema` (weight 4.0)
  - `has_comment` (weight 2.0), `has_concat` (weight 4.0), `has_or_inject` (weight 3.0)
  - Plus `query_len_log` anomaly and `dvwa` user indicator
- Channel C alone: AUC=0.241 (poor overall, but T1190 TPR=100%)
- Channel A Extended PCA: T1190 TPR=98.6% (SPE ratio 6.7x (measured; was 8.7x in earlier 46-dim analysis))
- Ensemble: T1190 TPR=99.9%

#### What "Mimicry" Means
A sophisticated attacker crafts SQL injection payloads WITHOUT the common markers:
- No `UNION SELECT` (use blind injection instead)
- No `SLEEP()` (use heavy computation for time-based blind)
- No `information_schema` references
- No comment markers (`--`)
- No `CONCAT()` calls
- No `' OR ` patterns

#### Simulation Approach

**Method**: For T1190 events in the test set, zero out all Channel C keyword features while keeping Channel A per-event features unchanged.

**Two scenarios:**

**Scenario 1: Remove keyword markers only (Channel C features zeroed)**
- For T1190 events: set `has_union=0, has_sleep=0, has_info_schema=0, has_comment=0, has_concat=0, has_or_inject=0`
- Keep `query_len_log` unchanged (query length is structural, hard to hide)
- Keep dvwa user indicator
- Re-score Channel C
- Re-score ensemble
- **Question**: Does Channel A (SPE ratio 6.7x (measured; was 8.7x in earlier 46-dim analysis)) still detect T1190?

**Scenario 2: Full mimicry (keyword markers + query length normalized)**
- Zero all keyword features
- Set `query_len_log` to normal mean (attacker pads injection to normal query length)
- Keep per-event features (query_time, bytes_sent, etc.) -- these reflect actual DB processing
- Re-score all channels
- **Question**: At what point does T1190 become undetectable?

**Implementation detail -- working with raw parquet data:**
The breakthrough pipeline loads raw parquet and engineers features from scratch. For the mimicry experiment:
1. Load test parquet (same as breakthrough)
2. Run feature engineering normally
3. For T1190 events, modify the Channel C feature columns in the DataFrame
4. Re-score Channel C with modified features
5. Channel A and Channel B scores remain unchanged (their features are not modified)
6. Recompute ensemble

**Alternative: work with pre-extracted features_v3:**
The 46-dim features_v3 does NOT contain the Channel B/C features (temporal, session, query content). It only contains per-event features used by Channel A's 46-dim PCA.

So for the mimicry experiment:
- Channel A impact: use features_v3 (46-dim) -- T1190 SPE ratio 6.7x (measured; was 8.7x in earlier 46-dim analysis) comes from per-event features like query_time, rows_examined etc. which are NOT affected by keyword removal
- Channel C impact: simulate by zeroing keyword features in the breakthrough pipeline

**Therefore the key finding is already partially known:**
- T1190 SPE ratio = 8.7x in Channel A Extended PCA (14-dim)
- This comes from: `is_auth_failure=0, is_connect_failed=0, is_connect=0, is_query=1, session_length, session_pattern=2 (multi-event non-T1110), is_dictionary_user` -- these are session/type features, NOT keyword features
- Plus the 6 raw numeric features: `query_time` (injection queries have different timing), `bytes_sent/received` (different payload sizes)

**The experiment confirms**: Channel A's 8.7x SPE ratio for T1190 is independent of Channel C's keyword features.

#### Expected Results
- Scenario 1 (no keywords): Channel C score drops to ~0 for T1190, but Channel A still detects at ~98.6% TPR. Ensemble TPR drops slightly (Channel C was providing marginal signal).
- Scenario 2 (full mimicry): Same as Scenario 1 because Channel A's detection of T1190 comes from query execution characteristics (timing, byte counts), not keywords.
- **Narrative**: "SQL injection fundamentally alters query execution characteristics (processing time, result sizes) that are captured by per-event features. Keyword obfuscation removes content-based markers but cannot hide these execution-level anomalies."

**NOTE**: T1190 SPE ratio 6.7x (measured; was 8.7x in earlier 46-dim analysis) is from narrative docs only (not in breakthrough_report.json). The evasion experiment must **recompute** this ratio directly: mean SPE of T1190 events / mean SPE of normal events.

#### Evaluation Metrics
- T1190 TPR at FPR<=1% for: original, Scenario 1, Scenario 2
- Channel C AUC for T1190-only: original vs mimicry
- Channel A AUC for T1190-only: should be unchanged
- Ensemble AUC: original vs each scenario

#### Output Artifacts
- Metrics appended to `evasion_report.json`
- `fig_mimicry_comparison.png`: bar chart comparing T1190 TPR across scenarios and channels

---

### Experiment 2B-3: Existing Evasion Evidence (T1070, T1041)

#### Background
- T1070 (Indicator Removal/Log Tampering): 8 events in test set
  - Ensemble TPR = 0.0% (0/8 detected)
  - These are events that DELETE or MODIFY log entries
- T1041 (Exfiltration Over C2 Channel): 4 events in test set
  - Ensemble TPR = 0.5 (2/4 detected at best-F1 threshold, 0% at FPR<=1%)
  - Slow, low-volume data transfer queries

#### Analysis Approach (No Simulation Needed)

**Method**: Extract these events from the test set and profile their feature values to explain WHY they evade detection.

1. Load test parquet for T1070 and T1041 events
2. Compute their feature values (46-dim + extended breakthrough features)
3. Compare to normal event distributions:
   - SPE score vs normal distribution (percentile rank)
   - Channel B temporal features (z-scores)
   - Channel C content features
4. For each attack type, identify WHICH features are anomalous and which are normal-looking

**T1070 analysis hypothesis:**
- Log tampering events likely have normal query_time, normal byte counts
- They may look like regular DELETE/UPDATE queries
- No temporal burst (8 events total across entire test period)
- No session pattern anomaly
- No SQL injection markers

**T1041 analysis hypothesis:**
- Data exfiltration via normal SELECT queries
- Query timing and result sizes within normal range (small, gradual transfers)
- No temporal burst (4 events)
- Queries look like normal data access

#### Expected Output
A qualitative analysis table:

| Feature Category | T1070 (Log Tampering) | T1041 (Exfiltration) | Why Normal-Looking |
|------------------|-----------------------|----------------------|--------------------|
| Per-event (Ch.A) | SPE within normal range | SPE within normal range | Events mimic normal DB operations |
| Temporal (Ch.B) | No burst (8 events in 17h) | No burst (4 events in 17h) | Rate indistinguishable from normal |
| Content (Ch.C) | No SQLi markers | No SQLi markers | Standard SQL syntax |
| Session (Ch.B) | Normal session structure | Normal session structure | Single-event sessions |

**Paper narrative**: "T1070 and T1041 represent naturally evasive attacks that succeed without adversarial intent. Log tampering events are structurally identical to normal administrative queries, and slow exfiltration produces traffic indistinguishable from routine data access. These attacks require fundamentally different detection approaches: T1070 through log integrity verification (e.g., append-only audit logs), T1041 through cumulative volume monitoring over extended time horizons."

#### Evaluation Metrics
- Per-event SPE percentile rank for T1070/T1041 vs normal distribution
- Feature-by-feature comparison (mean, std) against normal
- Channel B/C scores for these events
- Distance to normal centroid in PCA space

#### Output Artifacts
- Analysis appended to `evasion_report.json`
- `fig_evasion_profiles.png`: feature profile comparison (radar/parallel coordinates chart)

---

## Parallelism Analysis

```
[Can run in parallel]
  Part B-1 (Low-rate T1110)  ─── requires test parquet + breakthrough feature engineering
  Part B-2 (Mimicry T1190)   ─── requires test parquet + breakthrough feature engineering
  Part B-3 (T1070/T1041)     ─── requires test parquet + breakthrough feature engineering

  => All three share the same data loading + feature engineering step
  => Best approach: single script that loads data ONCE, then runs all three experiments sequentially
  => Feature engineering takes ~2 min; total runtime ~5 min

[Must be sequential]
  Part A (Threat Model writing) depends on Part B results to reference specific numbers
  => Run experiments first, write threat model section after
```

**Recommended execution order:**
1. Run `run_evasion.py` (all three experiments, ~5 min)
2. Analyze results
3. Write threat model text (Part A) with concrete numbers from experiments
4. Write Discussion "Evasion Resistance" subsection

---

## Output Artifacts Summary

### Code
- `paper_rebuttal/experiments/run_evasion.py` -- single experiment script

### Results
- `paper_rebuttal/results/evasion/evasion_report.json` -- all metrics
- `paper_rebuttal/results/evasion/fig_evasion_rate_curve.png` -- T1110 rate vs TPR
- `paper_rebuttal/results/evasion/fig_evasion_heatmap.png` -- 2D evasion space
- `paper_rebuttal/results/evasion/fig_mimicry_comparison.png` -- T1190 mimicry results
- `paper_rebuttal/results/evasion/fig_evasion_profiles.png` -- T1070/T1041 feature profiles

### LaTeX Sections
- `paper_writing/sections/problem_analysis.tex` -- add Section 3.4 "Threat Model" (~0.5 page)
- `paper_writing/sections/discussion.tex` -- add "Evasion Resistance" subsection (~0.75 page)
- Total page impact: ~1.25 pages (within 20-page LNCS budget: current 18p + 1.25p = 19.25p)

---

## Risks and Mitigations

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Loading test parquet is slow (2GB with query column) | Medium | 5-10 min delay | Use column selection; only load what's needed per experiment |
| Channel B still detects T1110 at all rates due to session_pattern flag | High | Changes narrative | This is actually a GOOD finding: "evasion requires changing attack structure, not just rate" |
| T1190 mimicry has no effect on detection | High | Changes narrative | This is also GOOD: "execution characteristics are harder to hide than content markers" |
| T1070/T1041 sample sizes too small (8 and 4 events) | High | Weak statistical claims | Frame as case studies, not statistical analysis. Use "illustrative" language. |
| Memory issues loading full parquet | Low | Script crashes | Batch processing; column selection; free DataFrames after use |

---

## Success Criteria

| Criterion | Measurement |
|-----------|-------------|
| Low-rate T1110 experiment produces clear evasion curve | Rate-vs-TPR plot shows monotonic decrease in at least one variant |
| Crossover rate is identified | Specific rate where TPR crosses 50% (or "not reached" if Channel B too strong) |
| Mimicry T1190 shows Channel A resilience | T1190 TPR from Channel A alone > 80% even with all keywords removed |
| T1070/T1041 profiles explain evasion | Feature comparison shows events within normal distribution bounds |
| Threat model is RAID-appropriate | Three knowledge levels, DB-specific constraints, defense-in-depth positioning |
| Total page budget met | Added sections fit within 20-page LNCS limit |

---

## Detailed TODO Checklist

### Phase 1: Experiment Code (~2 hours)

- [ ] Create `paper_rebuttal/experiments/run_evasion.py` skeleton
- [ ] Implement data loading (reuse breakthrough pattern: load parquet, engineer features)
- [ ] Implement Part B-1: low-rate T1110 simulation
  - [ ] Modify temporal features for each rate level
  - [ ] Implement variants A-D (rate-only through full evasion)
  - [ ] Re-score Channel B and ensemble for each combination
  - [ ] Compute T1110-specific TPR at FPR<=1% and FPR<=5%
- [ ] Implement Part B-2: mimicry T1190
  - [ ] Zero keyword features for T1190 events (Scenario 1)
  - [ ] Zero keywords + normalize query_len_log (Scenario 2)
  - [ ] Re-score Channel C and ensemble
  - [ ] Compute T1190-specific TPR
- [ ] Implement Part B-3: T1070/T1041 profiling
  - [ ] Extract events and compute all channel scores
  - [ ] Compare feature profiles to normal distribution
  - [ ] Compute SPE percentile ranks
- [ ] Generate all plots (4 figures)
- [ ] Save comprehensive JSON report

### Phase 2: Experiment Execution (~5 min)

- [ ] Run `run_evasion.py`
- [ ] Verify output files in `paper_rebuttal/results/evasion/`
- [ ] Sanity-check numbers against predictions in this plan

### Phase 3: Writing (~2 hours)

- [ ] Write Section 3.4 "Threat Model" in `problem_analysis.tex`
- [ ] Write "Evasion Resistance" subsection in `discussion.tex`
- [ ] Reference concrete experiment numbers
- [ ] Add figure references (if any plots go into the paper body vs appendix)
- [ ] Verify page budget (target: under 20 pages total)

### Phase 4: Verification

- [ ] Recompile LaTeX (`cd paper_writing && pdflatex + bibtex + pdflatex + pdflatex`)
- [ ] Check page count
- [ ] Cross-reference numbers between JSON report and LaTeX text
- [ ] Update `paper_rebuttal/progress.md` with results
