# Paper Weakness Analysis & Improvement Proposals (Rev.6 — Final)

**Paper**: "Breaking the Per-Event Detection Ceiling in Database Monitoring via Multi-Modal Feature Analysis"
**Authors**: Shin & Kim
**Analysis Date**: 2026-03-19 (6th review)
**Estimated Accept Probability**: 55-65% (변동 없음)

---

## 이번 리비전 변경점

- **Two-tier FPR 운영 caveat 추가**: "In production, the elevated FPR would require threshold tuning to balance alert volume against coverage requirements." (p.13) → 이전 MINOR #1 **해소**

---

## 잔존 약점 — MINOR 3건 (reject 사유 없음)

#### 1. DL baseline 학습 데이터 규모 차이
- PCA 4.58M vs DL 80-200K events. FAE 5,422 params. Section 7.1에서 설명(linear manifold + analytical solution)하고 있으나 공정 비교는 아님.
- **리스크**: DL 전문 리뷰어가 "DL에 더 많은 데이터와 튜닝을 주면 ceiling이 깨질 수 있다"고 지적 가능. 단, [37] (Xu et al. TKDE 2023) 인용으로 linear methods의 tabular data 우위 근거 제시 중.

#### 2. SMD multi-modal channel 정의 차이
- Limitations(p.17-18)에서 정직하게 인정: "channel definitions differ from the primary dataset (per-point PCA vs. temporal PCA rather than enriched features vs. burst scoring)".
- **리스크**: 리뷰어가 "같은 method가 아니라 PCA variant 결합"으로 볼 수 있음. 단, 핵심 insight(temporal aggregation이 per-point에 complementary)의 일반화가 목적이므로 방어 가능.

#### 3. LOSO CV 높은 분산
- Range 0.864-0.977, std=0.039. Appendix C에서 fold별 attack composition으로 설명하고 있으나 fold-weighted mean 미보고.

---

## 논문 완성도 최종 평가

| 평가 항목 | 상태 |
|---------|------|
| Claim-Evidence 정합성 | 우수 — "empirical ceiling", "candidate/two effective", Ch.A standalone vs ensemble 명확 분리 |
| 실험 rigour | 양호 — 8 algorithms, LOSO CV, dataset composition sensitivity, DeLong tests, SMD multi-modal 검증 |
| 정직성/투명성 | 우수 — Channel C 실패, T1070/T1041 미탐지, evasion conservative simulation, PA-F1 inflation 모두 인정 |
| Cross-dataset 일반화 | 양호 — PCA+SPE: 3 datasets, Multi-modal: 2 datasets (DB-Forensic-Hybrid + SMD) |
| Novelty | 보통 — PCA+SPE + feature engineering 기반. 단, modality gap analysis + spectral applicability criterion이 차별점 |
| 실용성 | 양호 — O(dk) per event, <1ms latency, 90x headroom, unsupervised config 제공 |

**제출 준비 상태**: 제출 가능. 초기 CRITICAL 4건 + MAJOR 6건이 6회 리비전을 통해 전부 해소됨. 잔존 MINOR 3건은 모두 non-fatal이며 정직한 limitation 기술로 방어되고 있음.

**Target venue 권장**:
- **Primary**: RAID 2026, ACSAC 2026, AsiaCCS 2026
- **Stretch**: USENIX Security, CCS (novelty concern이 유일한 리스크)
- **Alternative**: IEEE TDSC, ACM TIST (journal, 페이지 제한 없음 — 실험 depth에 유리)
