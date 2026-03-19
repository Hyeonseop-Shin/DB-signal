# 비지도 vs 지식증강 분리 실험 계획

## 목적

Breakthrough 앙상블(AUC=0.970)의 성능을 **순수 비지도(unsupervised)** 성분과 **도메인 지식(knowledge-augmented)** 성분으로 분리하여, 각각의 기여도를 정량화한다. 이는 논문에서 "우리 방법론이 단순 규칙 기반이 아닌가?"라는 리뷰어 질문에 대한 핵심 방어 자료가 된다.

---

## 현재 Breakthrough 특성 분류

### Tier 1: 순수 비지도 (Unsupervised) — 정상 데이터에서 자동 학습
| 특성 | 유형 | 근거 |
|---|---|---|
| query_time | 연속형 수치 | 정상 분포에서 자동 학습 |
| lock_time | 연속형 수치 | 정상 분포에서 자동 학습 |
| rows_examined | 연속형 수치 | 정상 분포에서 자동 학습 |
| rows_sent | 연속형 수치 | 정상 분포에서 자동 학습 |
| bytes_sent | 연속형 수치 | 정상 분포에서 자동 학습 |
| bytes_received | 연속형 수치 | 정상 분포에서 자동 학습 |
| is_auth_failure | 이벤트 타입 | 정상 데이터에도 AUTH_FAILURE 존재, 빈도만 다름 |
| is_connect_failed | 이벤트 타입 | 동일 |
| is_connect | 이벤트 타입 | 동일 |
| is_query | 이벤트 타입 | 동일 |
| session_length | 세션 통계 | thread_id 기준 자동 계산 |
| event_rate_10s | 시간 통계 | 시간 빈도, 정상에서 baseline 학습 |
| auth_failures_10s | 시간 통계 | 시간 빈도 |
| connect_failed_10s | 시간 통계 | 시간 빈도 |
| unique_users_10s | 시간 통계 | 시간 빈도 |
| query_len_log | 쿼리 통계 | 길이만, 내용 해석 없음 |

### Tier 2: 약한 도메인 지식 (Weak Knowledge) — 일반적 보안 상식
| 특성 | 유형 | 근거 |
|---|---|---|
| has_union | SQL 키워드 | "UNION은 SQL injection에 사용됨"은 일반 보안 지식 |
| has_sleep | SQL 키워드 | "SLEEP()은 blind injection 기법" |
| has_info_schema | SQL 키워드 | "information_schema 접근은 의심" |
| has_comment | SQL 키워드 | "-- 주석은 injection 탈출" |
| session_pattern | 세션 패턴 | "3-event triple은 brute force" — 데이터에서 발견 가능하지만 해석에 도메인 지식 필요 |

### Tier 3: 강한 도메인 지식 (Strong Knowledge) — 이 데이터셋/공격 특화
| 특성 | 유형 | 근거 |
|---|---|---|
| is_dictionary_user | 사전 목록 | 특정 username 목록 (root, admin 등) — 외부 지식 |
| has_my010926 | 에러 코드 | MY-010926이 brute force 특이적이라는 지식 |

---

## 실험 설계: 4단계 Ablation

### Config 1: Pure Unsupervised (Tier 1 only)
```
특성: 6 numeric + 4 event_type + session_length + 4 temporal rates + query_len_log
= 16차원
방법: StandardScaler → PCA(k) → SPE
Channel B: event_rate_10s > threshold (통계적 burst 탐지, 규칙 없음)
```

### Config 2: + Weak Knowledge (Tier 1 + 2)
```
특성: Config 1 + 4 SQL keywords + session_pattern
= 21차원
```

### Config 3: + Strong Knowledge (Tier 1 + 2 + 3) = Full Breakthrough
```
특성: Config 2 + is_dictionary_user + has_my010926
= 23차원 (현재 Breakthrough와 동일)
```

### Config 4: Knowledge-Only (Tier 2 + 3 only)
```
특성: SQL keywords + session_pattern + dictionary_user + error_code
= 7차원
목적: 도메인 지식만으로 어디까지 가능한지 측정
```

---

## 평가 프로토콜

### 데이터
- Train: `data/labeled/train/events.parquet` (정상만 학습)
- Test: `data/labeled/test/events.parquet` (전체 평가)
- Breakthrough 스크립트의 feature engineering 재사용: `src/experiments/core/run_breakthrough.py`

### 메트릭 (각 Config에 대해)
1. AUC-ROC
2. PR-AUC
3. F1 (Max F1 threshold, val에서 선택)
4. TPR at FPR=1%, 5%
5. Per-attack detection rate (Max F1 기준)
   - T1110, T1190, T1213 (주요 3개)
   - 나머지 소수 공격

### 앙상블 평가
각 Config에 대해:
- Channel A 단독 (PCA+SPE)
- Channel A + Channel B (temporal rules)
- 최적 가중치 앙상블

### Bootstrap CI
- 각 Config의 AUC에 대해 95% CI (1000회)
- Config 간 DeLong test (paired comparison)

---

## 코드 구조

### 파일: `src/experiments/core/run_unsupervised_separation.py`

```python
# Phase 1: Feature engineering (breakthrough 코드 재사용)
# Phase 2: Config별 특성 선택
CONFIGS = {
    'pure_unsupervised': [...tier1 features...],
    'weak_knowledge': [...tier1 + tier2...],
    'full_breakthrough': [...tier1 + tier2 + tier3...],
    'knowledge_only': [...tier2 + tier3...],
}
# Phase 3: 각 Config에서 PCA+SPE + 앙상블 평가
# Phase 4: Bootstrap CI + DeLong test
# Phase 5: 비교표 + 시각화
```

### 출력: `results/separation/`
```
separation_report.json      전체 결과
config_comparison.png       4 Config AUC 비교 바 차트
per_attack_heatmap.png     Config × Attack 탐지율 히트맵
roc_overlay.png            4 Config ROC 곡선 겹침
bootstrap_ci.png           AUC + 95% CI 에러바
```

---

## 기대 결과

| Config | 예상 AUC | 근거 |
|---|---|---|
| Pure Unsupervised | 0.93-0.95 | Extended PCA만으로 0.950 (현재 Channel A) |
| + Weak Knowledge | 0.95-0.96 | SQL 키워드가 T1190 개선 |
| Full Breakthrough | 0.970 | 현재 결과 |
| Knowledge-Only | 0.85-0.90 | 규칙만으로는 일부 공격만 탐지 |

### 핵심 논문 주장 (기대)
> "순수 비지도 접근만으로 AUC=0.94+ 달성. 도메인 지식 추가 시 0.970으로 향상.
> 이는 기본 방법론의 강건성을 입증하며, 도메인 지식은 성능을 증폭하는 보완적 역할."

---

## 리스크 및 대응

| 리스크 | 대응 |
|---|---|
| Pure Unsupervised가 0.90 미만 | event_type 플래그 자체가 강한 판별자이므로 가능성 낮음. 만약 낮으면 "이벤트 타입 분포 변화가 핵심 신호"로 프레이밍 |
| Knowledge-Only가 0.95+ | "도메인 지식이 대부분의 성능을 설명"이 됨 → 정직하게 보고하되, "비지도 방법이 도메인 지식 없이도 합리적 성능"을 강조 |
| Config 간 차이가 통계적으로 유의하지 않음 | Bootstrap CI 겹침 → "비지도와 지식증강의 차이가 작다 = 비지도만으로 충분"으로 프레이밍 |

---

## 성공 기준

| 기준 | 임계값 |
|---|---|
| Pure Unsupervised AUC | > 0.90 (비지도만으로 실용적) |
| Full - Pure 차이 | < 0.05 (도메인 지식 기여 제한적 = 좋은 결과) |
| 또는 Full - Pure 차이 | > 0.05이지만 Pure > 0.90 (도메인 지식이 보완적) |
| Config 간 DeLong p | < 0.05 (차이 유의미) |
| 4 Config 전체 보고 | 누락 없이 정직한 보고 |

---

## 일정

| 단계 | 내용 | 예상 시간 |
|---|---|---|
| Feature engineering | Breakthrough 코드에서 Config별 특성 분리 | 1시간 |
| 4 Config 평가 | PCA+SPE + 앙상블 × 4 configs | 2시간 |
| 통계 검정 | Bootstrap CI + DeLong × 6 pairs | 1시간 |
| 시각화 + 보고서 | 4개 플롯 + JSON | 1시간 |
| **총** | | **5시간** |
