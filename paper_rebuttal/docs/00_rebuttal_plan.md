# RAID 논문 보강 실행 계획 (필수 항목)

**목표**: 3가지 필수 보강으로 RAID reject 방지
**기간**: 2026-03-18 ~ 03-24 (Week 1)
**기준**: `paper/EX02_보강_전략.md`의 🔴 항목

---

## 필수 보강 1: Dataset Bias 실험 (2-3일)

### 문제
- T1110이 전체 공격의 87.2% → AUC=0.970이 brute force 탐지에 지배됨
- 리뷰어: "이건 dataset artifact 아닌가?"

### 실험 설계

#### Exp 1A: Balanced Attack Ratio
- T1110을 서브샘플링하여 각 주요 공격이 ~33%씩 차지하도록 조정
- T1110 ~37K, T1190 ~37K, T1213 ~37K (+ 나머지 소수 공격)
- 동일 파이프라인(PCA+SPE, Breakthrough) 적용
- **검증**: AUC가 유지되면 "ceiling is universal"

#### Exp 1B: Rare Attack Setting
- T1110 완전 제거 → T1190 + T1213 + 소수 공격만
- Per-event PCA+SPE에서 ceiling이 여전히 존재하는지 확인
- **검증**: 66.7% 분포 중첩이 T1110 없이도 유지?

#### Exp 1C: Non-Dominant Setting
- T1110을 전체 공격의 20%로 축소 (현실적 비율)
- 나머지 80%를 T1190/T1213/소수 공격으로 구성
- **검증**: Breakthrough 앙상블의 AUC 변화

### 평가 메트릭
- 각 설정별: AUC, PR-AUC, per-attack TPR
- 기존 결과와 비교표
- Bootstrap 95% CI
- "Ceiling 유지 여부" = 핵심 결론

### 코드
- `paper_rebuttal/experiments/run_dataset_bias.py`
- 입력: `data/features_v3/test_features.npy`, `test_anomaly_labels.npy`, `test_labels.npy`
- 출력: `paper_rebuttal/results/dataset_bias/`

### 데이터 처리
```python
# Test set에서 서브샘플링 (train은 정상만 사용하므로 변경 불필요)
# 1A: Balanced — T1110/T1190/T1213 각 min(n_T1190, n_T1213) ≈ 62K씩
# 1B: No-T1110 — T1110 제거, 나머지만
# 1C: Non-dominant — T1110을 20%로 축소
# 각 설정에서 PCA(k=30) 재학습 없이 기존 모델로 scoring
```

---

## 필수 보강 2: Threat Model + Evasion 분석 (2-3일)

### 문제
- 공격자 모델 정의 없음 → RAID 리뷰어 필수 체크 항목
- Adaptive attacker 고려 없음

### 추가할 내용

#### 2A: Threat Model 정의 (논문 섹션 추가)
```
Attacker Capabilities:
- Black-box: 탐지 시스템의 존재는 알지만 내부 파라미터 모름
- Goal: 정상 트래픽처럼 보이면서 공격 수행
- Constraints: DB 기능은 정상적으로 사용해야 함 (완전 은닉 불가)
```

#### 2B: Evasion 시뮬레이션 실험
1. **Low-rate T1110**: 초당 1건 brute force (현재 4,300건/10초)
   - AUTH_FAILURE를 정상 비율(~0.6/분)로 줄여서 주입
   - Breakthrough 앙상블이 탐지하는지 확인

2. **Mimicry attack**: T1190 SQL injection에서 sleep()/union 제거
   - 정상 쿼리와 동일한 길이/키워드 분포로 변환
   - Channel C 없이도 탐지 가능한지

3. **분석**: 기존 데이터에서 이미 evasion 증거
   - T1070 (log tampering): TPR=0% → 이미 성공적 evasion
   - T1041 (data transfer): TPR=0% → 저속 유출 감지 불가

### 코드
- `paper_rebuttal/experiments/run_evasion.py`
- 출력: `paper_rebuttal/results/evasion/`

### 논문 반영
- Section 3 (Problem Analysis) 뒤에 "Threat Model" 서브섹션 추가
- Discussion에 "Evasion Resistance" 서브섹션 추가

---

## 필수 보강 3: Novelty Reframing (2일)

### 문제
- "multi-modal framework" → 기존 개념
- 리뷰어: "incremental 아닌가?"

### 리프레이밍 전략

#### Before (현재)
```
"We propose a multi-modal signal analysis framework..."
→ method contribution
```

#### After (개선)
```
"We prove the existence of a detection ceiling in per-event DB anomaly
detection (66.7% overlap, algorithm-agnostic across 5 methods) and
prescribe which modalities break it..."
→ theoretical contribution + empirical validation
```

### 구체적 변경

#### Introduction contributions 수정
```
현재:
1. Signal-domain verification
2. Modality gap analysis
3. Multi-modal ensemble
4. Cross-domain validation

개선:
1. Detection Ceiling Theory:
   per-event methods have a provable AUC ceiling,
   demonstrated across 5 independent algorithms (PCA, IF, OCSVM, FAE, LSTM-AE)
2. Modality Prescription:
   identification of exactly which missing modalities
   (temporal burst, session structure, query content)
   break the ceiling, with quantified per-modality contribution
3. Empirical validation on 2 datasets (DB-Forensic-Hybrid, SMD)
4. Negative result: spectral methods require sequence diversity (SCSSAD)
```

#### Problem Analysis 강화
- "Theorem"-스타일로 ceiling을 formal하게 서술
- "5개 알고리즘이 동일 ceiling에 수렴" = algorithm-agnostic proof

#### SCSSAD 강화 (Issue #9 포함)
- "When Spectral Methods Fail" 소제목
- 일반 원칙: "spectral analysis requires minimum sequence diversity"
- L=1 dominance → wavelet degeneracy → 정량적 증거

### 코드 불필요 — 순수 글쓰기 작업
- `paper_rebuttal/docs/novelty_reframing.md` 에 초안
- 이후 `paper_writing/sections/` 에 반영

---

## 실행 순서

```
Day 1-2 (3/18-19):
  [병렬] Dataset Bias 실험 코드 작성 + 실행
  [병렬] Novelty Reframing 초안 작성

Day 3-4 (3/20-21):
  Dataset Bias 결과 분석 + 문서화
  Evasion 실험 코드 작성 + 실행

Day 5-6 (3/22-23):
  Evasion 결과 분석
  Threat Model 섹션 초안

Day 7 (3/24):
  전체 통합 → paper_writing/ 반영
  검증 + 재컴파일
```

---

## 성공 기준

| 보강 | 성공 조건 |
|---|---|
| Dataset Bias | Balanced에서도 AUC > 0.90, ceiling 유지 |
| Threat Model | 명확한 attacker 정의 + 최소 2가지 evasion 분석 |
| Novelty | "ceiling theory" 프레이밍으로 4 contributions 재구성 |
| SCSSAD | "when spectral fails" 일반 원칙 도출 |

---

## 리스크

| 리스크 | 확률 | 대응 |
|---|---|---|
| Balanced에서 ceiling 사라짐 | 낮음 | T1190/T1213도 7-9x ratio로 분포 겹침 존재 → 유지 예상 |
| Low-rate evasion 탐지 실패 | 높음 | 이것이 정직한 limitation → RAID에서 오히려 좋음 |
| Reframing이 overclaim | 중간 | 5개 알고리즘 수렴 증거로 뒷받침 |
