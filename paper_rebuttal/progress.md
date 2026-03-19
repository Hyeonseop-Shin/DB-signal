# Paper Rebuttal Progress Tracker

**Start Date**: 2026-03-18
**Target**: RAID 2026 (deadline 2026-04-16)
**Plan**: [00_rebuttal_plan.md](docs/00_rebuttal_plan.md)

---

## Week 1: Must-Have (Reject Prevention)

### Reinforcement 1: Dataset Bias Experiment ✅ DONE (2026-03-18)
| Task | Status | Notes |
|---|---|---|
| 1A: Balanced Attack Ratio | **Done** | AUC=0.911 [0.909, 0.914] > 0.90 ✓ |
| 1B: Rare Attack (No T1110) | **Done** | AUC=0.901 [0.898, 0.904] > 0.90 ✓ |
| 1C: Non-Dominant (T1110=20%) | **Done** | AUC=0.907 [0.904, 0.909] > 0.90 ✓ |
| Bootstrap CI | **Done** | All 4 settings, 1000 iterations |
| Per-attack TPR table | **Done** | TPR patterns consistent across all settings |
| Results JSON + PNG | **Done** | paper_rebuttal/results/dataset_bias/ (4 PNGs) |
| Paper integration | Pending | paper_writing/sections/ |

**Key Results:**

| Setting | AUC | 95% CI | Overlap | n_T1110 |
|---|---|---|---|---|
| Original | 0.926 | [0.923, 0.928] | 0.369 | 970,465 |
| 1A Balanced | 0.911 | [0.909, 0.914] | 0.412 | 80,056 |
| 1B No T1110 | 0.901 | [0.898, 0.904] | 0.437 | 0 |
| 1C T1110=20% | 0.907 | [0.904, 0.909] | 0.422 | 35,522 |

**Conclusion**: Ceiling persists across all settings (AUC > 0.90). Per-attack TPR patterns identical. T1110 dominance does NOT artificially inflate AUC — the detection ceiling is universal.

### Reinforcement 2: Threat Model + Evasion ✅ Experiments Done (2026-03-18)
| Task | Status | Notes |
|---|---|---|
| 2A: Threat Model definition | **Done** | threat_model_draft.md (260 lines, LaTeX-ready) |
| 2B-1: Low-rate T1110 simulation | **Done** | 8 rates × 4 variants. Sharp cliff: 75.4%→0% at 100/10s |
| 2B-2: Mimicry SQL injection | **Done** | Keyword removal has no effect on A+B ensemble. SPE ratio=6.67x |
| 2B-3: Existing evasion evidence | **Done** | T1070: SPE 0.71x, T1041: SPE 0.79x, both 19/21 features normal |
| Results JSON + PNG | **Done** | 4 PNGs + evasion_report.json |
| Verification | **Done** | CONDITIONAL PASS — cliff explained, SPE ratio fixed |
| Paper integration | Pending | Section 3 + Discussion |

**B-1 Key Results (Low-Rate T1110):**

| Rate | Variant A TPR@1% | AUC |
|---|---|---|
| Original (~4300/10s) | 75.43% | 0.970 |
| 100/10s | 0.00% | 0.868 |
| 10/10s | 0.00% | 0.856 |
| 0/10s | 0.00% | 0.855 |

Sharp cliff at 100/10s — all variants identical at reduced rates. Evasion curve is binary, not gradual.

**B-2 Key Results (Mimicry T1190):**
- SPE ratio: **6.67x** (not 8.7x from narrative — uses 14-dim Extended PCA, not 46-dim)
- Keyword removal: Ch.C AUC unchanged (dominated by dvwa user flag)
- Ensemble A+B: 4.83% → 4.83% (unchanged, Ch.C not in formula)
- Ensemble A+B+C hypothetical: 57.3% → 57.3% (dvwa flag still active)

**B-3 Key Results (T1070/T1041):**
- T1070: 8 events, SPE 0.71x (more normal than average), 19/21 features normal
- T1041: 4 events, SPE 0.79x, 19/21 features normal
- Structurally identical to normal DB operations

**Resolved Issues:**
- ~~SPE ratio 6.67x ≠ 8.7x~~ → Fixed: all docs updated to 6.7x (14-dim Extended PCA vs earlier 46-dim)
- B-1 cliff explained: z-normalization + 0.1 weight compresses Channel B signal; variant differences visible in channel_b_auc but not ensemble TPR. Paper needs explanatory paragraph.

### Reinforcement 3: Novelty Reframing ✅ DONE (2026-03-18)
| Task | Status | Notes |
|---|---|---|
| Reframing draft | **Done** | paper_rebuttal/docs/novelty_reframing.md (483 lines) |
| Introduction contributions | **Done** | 4 contributions: Ceiling Theory, Modality Prescription, Empirical Validation, Negative Result |
| Problem Analysis strengthening | **Done** | Proposition (LaTeX-ready) + 5-algorithm convergence table |
| SCSSAD "When Spectral Fails" | **Done** | Spectral applicability criterion: Pr[L>=4] > 0.20 |
| Paper integration | Pending | paper_writing/sections/ |

**Sections in novelty_reframing.md:**
- A: New 4-contribution framing + comparison table (before/after)
- B: LaTeX-ready Proposition (Per-Event Detection Ceiling) with overlap coefficient
- C: SCSSAD "When Spectral Methods Fail" expanded subsection
- D: Three LaTeX-ready Introduction paragraph replacements
- E: Problem Analysis restructured outline + Section 3.2 content
- F: Verified numbers reference table with JSON source attribution
- G: Integration checklist + page budget impact (+1p, within margin)

---

## Week 2: Nice-to-Have (Accept Probability)

### Reinforcement 4: Additional Datasets ✅ Experiments Done (2026-03-18), Verification In Progress
| Task | Status | Notes |
|---|---|---|
| DBPA acquisition | **Done** | GitHub clone, 7z extraction, pickle parsing |
| DBPA PCA+SPE evaluation | **Done** | AUC=1.0 (⚠️ verifying — may be trivially separable) |
| PSM acquisition | **Done** | CSV from eBay/RANSynCoders |
| PSM PCA+SPE evaluation | **Done** | AUC=0.799, PA-F1=0.906 |
| Verification | **Done** | DBPA AUC=1.0 legitimate (27x separation gap, zero overlap). PSM correct. |

**DBPA Results (PostgreSQL, SIGMOD 2023, 110-dim, 9 anomaly types):**

| Method | AUC | F1 |
|---|---|---|
| PCA+SPE (k=5) | 1.000 | 0.999 |
| Isolation Forest | 0.997 | 0.997 |
| OCSVM | 1.000 | 1.000 |

9/9 anomaly types detected at 100% TPR. Likely due to injected anomalies causing dramatic metric changes.

**PSM Results (eBay, 25-dim server metrics):**

| Method | AUC | PA-F1 | raw-F1 |
|---|---|---|---|
| PCA+SPE (k=10) | 0.799 | 0.906 | 0.347 |
| Isolation Forest | 0.712 | 0.923 | 0.298 |
| OCSVM | 0.717 | 0.916 | 0.344 |

PA-F1 inflation confirmed: all methods ~0.91 due to long anomaly segments (mean 338.6 points).

### SMD Multi-Modal Validation ✅ DONE (2026-03-19)
| Task | Status | Notes |
|---|---|---|
| Multi-modal framework on SMD | **Done** | 28 servers, Ch.A per-point + Ch.B temporal |
| Results JSON | **Done** | paper_rebuttal/results/smd_multimodal/smd_multimodal_report.json |
| Paper integration | **Done** | results.tex, discussion.tex, intro, conclusion, abstract |

**Key Results:**
- Ch.A (per-point PCA+SPE): mean AUC = 0.826
- Ch.B (temporal PCA+SPE): mean AUC = 0.885
- Ensemble (A+B): mean AUC = 0.890 (+0.065 over Ch.A)
- 28/28 servers improved (100%)
- Resolves limitation: multi-modal framework no longer single-dataset

### Two-Tier Deployment ✅ DONE (2026-03-19)
| Task | Status | Notes |
|---|---|---|
| Two-tier experiment | **Done** | Baseline OR Ensemble at Max-F1 thresholds |
| Results JSON | **Done** | paper_rebuttal/results/two_tier/two_tier_report.json |
| Paper integration | **Done** | results.tex, abstract |

**Key Results:**
- Two-tier macro-TPR: 97.6% (vs baseline 91.9%, ensemble 70.9%)
- 12/14 attacks at 100% TPR
- FPR: 25.7%
- Recovers rare-attack sensitivity lost by ensemble

### 0.976 Narrative Fix ✅ DONE (2026-03-19)
| Task | Status | Notes |
|---|---|---|
| Fix abstract | **Done** | Clarified 0.976 = ensemble, not standalone |
| Fix methodology | **Done** | Corrected Ch.A Full claim; added standalone vs ensemble |
| Fix results tables | **Done** | Relabeled main table, separation table with Ch.A standalone column |
| Fix introduction | **Done** | "knowledge-augmented ensemble" language |
| Fix discussion | **Done** | Updated limitation re SMD multi-modal |
| Fix conclusion | **Done** | Updated contribution #3 |
| Verify all 0.976 refs | **Done** | All correctly labeled as ensemble |
| Compile check | **Done** | 0 errors, 20pp main body |

### Reinforcement 5: Explainability
| Task | Status | Notes |
|---|---|---|
| PCA loadings attribution | Pending | |
| Per-attack feature heatmap | Pending | |

### Reinforcement 6: Latency/Online
| Task | Status | Notes |
|---|---|---|
| IncrementalPCA online | Pending | |
| Latency/throughput measurement | Pending | |

---

## Timeline

| Date | Planned | Actual |
|---|---|---|
| 3/18 | Dataset Bias code + run, Novelty Reframing draft | ✅ Both done. Bias: 2.3min, Reframing: 483-line draft |
| 3/19 | Dataset Bias continue | ✅ 0.976 narrative fix, SMD multi-modal + two-tier integration, paper recompile (20pp, 0 errors) |
| 3/20 | Dataset Bias results, Evasion code | Skipped — completed 3/18 |
| 3/21 | Evasion run + results | Skipped — completed 3/18 |
| 3/22 | Evasion analysis, Threat Model draft | |
| 3/23 | Integration to paper_writing/ | |
| 3/24 | Verify + recompile | |
