# Paper Figures -- DBSignal RAID 2026

This directory contains (or will contain) all figures for the paper.
Below is the complete figure list with source paths and production status.

---

## Figure List

### Fig 1: System Architecture Overview
- **Description**: Three-channel multi-modal ensemble pipeline diagram showing Channel A (Extended PCA), Channel B (Temporal/Session), Channel C (Query Content), and ensemble fusion
- **Source**: New figure -- to be drawn (TikZ or draw.io)
- **Section**: 4 (Methodology)
- **Status**: TO BE CREATED
- **Notes**: Should show data flow from raw DB transaction log through feature extraction, three parallel scoring channels, z-normalization, and weighted ensemble combination. Include signal-domain transforms (DWT, SampEn) feeding into Channel A.

### Fig 2: Distribution Overlap -- Normal vs. Attack SPE
- **Description**: Overlapping histograms/density plots of SPE scores for normal and attack events, highlighting the 66.7% overlap region. Shows why per-event detection has a ceiling.
- **Source**: `results/validation/validation_comprehensive.png`
- **Alternative**: `results/separation/roc_overlay.png` (ROC curves for pure vs. knowledge-augmented)
- **Section**: 3 (Problem Analysis)
- **Status**: EXISTS -- needs reformatting for LNCS column width
- **Notes**: Consider a two-panel figure: (a) overall SPE distribution overlap, (b) per-attack-type SPE ratio bar chart

### Fig 3: ROC Comparison -- All Methods
- **Description**: ROC curves on same axes for: Isolation Forest (AUC=0.818), OCSVM (AUC=0.665), DeepLog (AUC=0.500), PCA+SPE baseline (AUC=0.926), Pure Unsupervised (AUC=0.949), Knowledge-Augmented Ensemble (AUC=0.976)
- **Source**: `results/paper_baselines/roc_comparison.png`
- **Additional**: `results/separation/roc_overlay.png` (unsupervised vs. knowledge-augmented)
- **Section**: 6.4 (Multi-Modal Breakthrough)
- **Status**: EXISTS -- may need to merge baseline and breakthrough ROC curves into single figure
- **Notes**: Use consistent line styles: baselines in dashed, our methods in solid. Include AUC values in legend.

### Fig 4: Ablation Bar Chart
- **Description**: Bar chart showing AUC for each channel combination: A only (0.950), B only (0.931), C only (0.241), A+B (0.970), A+C (0.369), B+C (0.893), A+B+C (0.970)
- **Source**: `results/paper_stats/ablation_chart.png`
- **Section**: 6.6 (Ablation Study)
- **Status**: EXISTS -- ready for paper
- **Notes**: Highlights that A+B synergy drives all improvement; C adds no marginal value

### Fig 5: Per-Attack Detection Heatmap
- **Description**: Heatmap of detection rates: rows = MITRE ATT&CK techniques (15), columns = detection methods (PCA+SPE, IF, OCSVM, Pure Unsupervised, Full Ensemble). Color intensity = TPR at fixed FPR threshold.
- **Source**: `results/separation/per_attack_heatmap.png`
- **Additional**: `results/validation/per_attack_detection.png`
- **Section**: 6.3/6.4 (Ceiling Analysis / Breakthrough)
- **Status**: EXISTS -- needs reformatting for grayscale compatibility
- **Notes**: T1110 row should be prominently visible (0% for PCA+SPE at FPR<=1%, 100% for ensemble). Include attack event counts in row labels.

### Fig 6: Bootstrap CI Comparison
- **Description**: Forest plot or error bar chart showing Bootstrap 95% confidence intervals for each method's AUC. Non-overlapping CIs demonstrate statistical significance.
- **Source**: `results/paper_stats/ci_comparison.png`
- **Additional**: `results/separation/bootstrap_ci.png`
- **Section**: 6.8 (Statistical Significance)
- **Status**: EXISTS -- ready for paper
- **Notes**: PCA+SPE CI [0.923, 0.929], Breakthrough CI [0.969, 0.971] -- clearly non-overlapping

### Fig 7: SMD Cross-Domain Results
- **Description**: Comparison of methods on SMD benchmark: PCA+SPE (AUC=0.832, PA-F1=0.917), Signal Domain DWT+SampEn (AUC=0.900), IF (AUC=0.773), OCSVM (AUC=0.774). Include reference lines for OmniAnomaly (PA-F1=0.85) and USAD (PA-F1=0.88).
- **Source**: `results/smd/method_comparison.png`
- **Additional**: `results/smd/roc_examples.png` (per-server ROC examples)
- **Section**: 6.7 (Cross-Domain Validation)
- **Status**: EXISTS -- ready for paper
- **Notes**: Dual-metric comparison (AUC and PA-F1) on same figure

---

## Existing Source Figures

### From `results/validation/`
| File | Description |
|------|-------------|
| `validation_comprehensive.png` | Multi-panel validation overview (SPE distributions, ROC, thresholds) |
| `loso_auc_by_fold.png` | LOSO 8-fold AUC bar chart |
| `loso_k_sensitivity.png` | PCA dimension k vs. AUC sensitivity |
| `per_attack_detection.png` | Per-attack detection rates at multiple FPR thresholds |
| `threshold_optimization.png` | Threshold selection: TPR/FPR/F1 trade-off curves |
| `auc_by_k_split.png` | AUC by PCA k for different data splits |

### From `results/paper_baselines/`
| File | Description |
|------|-------------|
| `roc_comparison.png` | ROC curves: IF, OCSVM, DeepLog, PCA+SPE |

### From `results/paper_stats/`
| File | Description |
|------|-------------|
| `ablation_chart.png` | Channel ablation bar chart |
| `ci_comparison.png` | Bootstrap CI comparison plot |

### From `results/separation/`
| File | Description |
|------|-------------|
| `bootstrap_ci.png` | Bootstrap CI for unsupervised vs. knowledge-augmented |
| `config_comparison.png` | 4-config (pure/weak/full/knowledge-only) comparison |
| `per_attack_heatmap.png` | Per-attack detection heatmap across configurations |
| `roc_overlay.png` | ROC overlay: pure vs. knowledge-augmented |

### From `results/smd/`
| File | Description |
|------|-------------|
| `method_comparison.png` | SMD method comparison (PCA, Signal, IF, OCSVM) |
| `roc_examples.png` | Per-server ROC curve examples |

### From `results/breakthrough/`
| File | Description |
|------|-------------|
| `roc_comparison.png` | Breakthrough ROC: baseline vs. ensemble |
| `per_attack_comparison.png` | Per-attack improvement from breakthrough |
| `feature_importance.png` | Extended feature importance analysis |

---

## Production Notes

1. **LNCS format**: Single column, max width ~12.2cm. Figures should be at minimum 300 DPI.
2. **Grayscale compatibility**: Ensure all figures are readable in grayscale (use patterns/markers in addition to colors).
3. **Font size**: Axis labels and legends must be readable at print size (minimum 8pt after scaling).
4. **File format**: PDF preferred for vector graphics (architecture diagram); PNG at 300+ DPI for raster plots.
5. **Figure count**: 7 figures total. LNCS 18-page limit accommodates this comfortably with careful placement.
