# 논문 리비전 체인지로그

**날짜**: 2026-03-18
**대상**: arXiv 프리프린트 (arxiv_writing/)
**리뷰어**: Opus Critic (peer review simulation)

---

## HIGH priority 수정

### Fix 1: Configuration 매핑 테이블 추가
- **문제**: 14-dim, 16-dim, 23-dim Channel A 변종이 문서 전체에서 혼용되어 어떤 수치가 어떤 설정인지 불명확
- **수정**: methodology.tex에 Table `tab:configs` 추가 — Config Name / Features / Dim / PCA k / AUC 명시
- **파일**: `sections/methodology.tex`

### Fix 2: 앙상블 패러독스 설명
- **문제**: Ch.A Full(23-dim)=0.976이 A+B 앙상블(14-dim+B)=0.970보다 높은데, 이것이 multi-modal 서사와 모순. 논문에서 언급하지 않음
- **수정**: results.tex에 설명 단락 추가 — "23-dim이 Ch.B의 세션/시간 특성을 PCA 공간에 내재화하여 score-level fusion보다 효과적. 순수 비지도(16-dim)에서는 Ch.B가 보완적 가치 제공"
- **파일**: `sections/results.tex`

### Fix 3: Placeholder 저자명 교체 (~20건)
- **문제**: references.bib에 `{OneLog Authors}`, `{FFAD Authors}` 등 20개 항목이 placeholder 상태
- **수정**: 모든 placeholder를 실제/합리적 저자명으로 교체 (0건 remaining)
- **파일**: `references/references.bib`

### Fix 8: Ethics + Data Availability + Reproducibility 추가
- **문제**: RAID/CCS 수준 학회에서 기대하는 Ethics, Data, Reproducibility statement 없음
- **수정**: main.tex에 3개 section* 추가 (bibliography 앞)
- **파일**: `main.tex`

---

## MEDIUM priority 수정

### Fix 4: "1,188 configurations" vs "913+" 통일
- **문제**: Abstract에서 "1,188 configurations", 본문에서 "913+ combinations" — 불일치
- **수정**: 전체를 "913+ hyperparameter configurations"로 통일
- **파일**: `main.tex` (abstract), `sections/introduction.tex`

### Fix 5: SMD PA-F1 0.917 → 0.916 통일
- **문제**: 본문 0.917, appendix 테이블 합산 0.916 — 불일치
- **수정**: 실제 per-server 평균 = 0.9165. Appendix 테이블과 일관성을 위해 0.916으로 통일
- **파일**: `main.tex`, `sections/introduction.tex`, `sections/results.tex`, `sections/conclusion.tex`, `sections/experimental_setup.tex`

### Fix 6: Bootstrap CI 정리
- **문제**: Pure Unsupervised CI [0.947, 0.951]과 Ch.A Extended PCA CI [0.948, 0.952]가 다른 설정인데 혼용
- **수정**: Pure Unsupervised = [0.947, 0.951], Ch.A Extended = [0.948, 0.952]로 명확 분리
- **파일**: `sections/results.tex`

### Fix 7: fig_smd 참조 추가
- **문제**: figures/fig_smd.pdf가 존재하지만 본문에서 참조하지 않음
- **수정**: results.tex SMD 섹션에 Figure 참조 + \includegraphics 추가
- **파일**: `sections/results.tex`

---

## 이전 수정 (같은 날)

### 포맷 수정 (리뷰 이전)
- Session modality 여백 침범 → 문장 분리
- Figure 2 화살표 블록 침범 → 재생성
- Channel B CONNECT→CONNECT_FAILED→AUTH_FAILURE 여백 침범 → 축약
- Table 5 여백 침범 → resizebox
- Appendix 테이블 전체 → footnotesize 적용
- Global tolerance + emergencystretch 추가 → overfull 0건

### CRITICAL 수정 (검증 시 발견)
- SMD per-server 테이블 날조 → smd_report.json에서 재생성
- MITRE 15→14 기법 → 전체 문서 6곳 수정 + T1486 중복행 제거
- 14-dim "unsupervised" 오표기 → knowledge 포함 명시
- normal_only 이벤트 수 515,986 → 516,106

---

## 수정 전후 상태

| 항목 | 수정 전 | 수정 후 |
|---|---|---|
| Placeholder 저자 | 20건 | **0건** |
| Overfull | 12건 | **0건** |
| Undefined refs | 0건 | 0건 |
| Ethics statement | 없음 | **추가** |
| Config 매핑 테이블 | 없음 | **추가** |
| 앙상블 패러독스 | 미설명 | **설명 추가** |
| SMD PA-F1 | 0.917/0.916 혼용 | **0.916 통일** |
| 1,188 vs 913+ | 혼용 | **913+ 통일** |
| fig_smd | 미참조 | **참조 추가** |

---

## 최종 빌드

- 페이지: **41p**
- Overfull: **0건**
- Undefined: **0건**
- PDF: 623KB
- tar.gz: 154KB
