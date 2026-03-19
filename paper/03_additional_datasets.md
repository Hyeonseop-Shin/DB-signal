# 추가 데이터셋 조사

**조사일**: 2026-03-17
**목적**: DBSignal 이상 탐지 시스템의 추가 평가를 위한 벤치마크 데이터셋 조사
**배경**: 현재 DB-Forensic-Hybrid 단일 데이터셋(AUC=0.970)만 사용 중이며, 논문 출판을 위해 최소 1-2개 추가 데이터셋 필요

---

## 1. DB/로그 전용 데이터셋

### 1.1 DBPA (Database Performance Anomalies Benchmark)

| 항목 | 내용 |
|------|------|
| **출처** | Huang et al., SIGMOD 2023 |
| **DB 시스템** | PostgreSQL (+ MySQL 지원) |
| **규모** | 9개 단일 이상 + 6개 복합 이상, 4가지 하드웨어 구성 (32_128, 32_256, 64_128, 64_256) |
| **특성** | DB 성능 메트릭 (throughput, latency, CPU, memory, I/O 등) 시계열 |
| **이상 유형** | (1) Concurrent Inserts, (2) Missing Indexes, (3) Heavy Workloads, (4) Vacuum, (5) Concurrent Commits, (6) Lock Waits, (7) Too Many Indexes, (8) Small Shared Buffer, (9) I/O Saturation |
| **복합 이상** | Missing Indexes + Concurrent Commits, Heavy Workloads + I/O Saturation 등 6개 조합 |
| **라벨** | Binary (normal/anomaly) + 이상 유형 라벨 |
| **포맷** | Pickle 파일 (Python), CSV (메트릭) |
| **라이선스** | MIT License |
| **다운로드** | https://github.com/hjhhsy120/DBPA_dataset |
| **논문** | https://dl.acm.org/doi/abs/10.1145/3588926 |
| **DBSignal 호환성** | **높음** -- DB 성능 메트릭 시계열 데이터로 PCA+SPE, DWT 분석 직접 적용 가능 |
| **적응 난이도** | **낮음** -- 시계열 메트릭이 이미 수치형, 윈도우 기반 분석 바로 가능 |
| **인용 수** | SIGMOD 2023 발표, DB 이상 탐지 벤치마크의 표준 |

**평가**: DBSignal에 가장 직접적으로 관련된 데이터셋. PostgreSQL 트랜잭션 성능 이상을 재현 가능하며, 복합 이상 시나리오가 다중 모달리티 앙상블의 효과를 검증하기에 적합하다. 다만 보안 공격이 아닌 성능 이상에 초점을 두므로, DBSignal의 "공격 탐지" 스토리와는 관점이 다르다.

---

### 1.2 DB-MAGS (Multi-Anomaly Data Generation System)

| 항목 | 내용 |
|------|------|
| **출처** | Shen et al., VLDB 2024 (Demo) |
| **DB 시스템** | 트랜잭션 DB (TPC-C 워크로드 기반) |
| **규모** | 5대 카테고리, 18개 세부 이상 유형, 인과/동시 복합 이상 생성 가능 |
| **특성** | DB 성능 모니터링 메트릭 (사용자 정의 가능) |
| **이상 유형** | 5대 카테고리: Record Locks, Missing Indexes, Slow Queries, I/O 문제, 리소스 경합 등 (18개 세부) |
| **라벨** | Binary + 근본 원인(root cause) 라벨 |
| **포맷** | 생성 시스템 (Python + Web UI) |
| **라이선스** | 미명시 (학술 사용 가능) |
| **다운로드** | https://github.com/qifeng1128/DB-MAGS |
| **논문** | https://dl.acm.org/doi/10.14778/3685800.3685909 |
| **DBSignal 호환성** | **높음** -- 트랜잭션 DB 메트릭 직접 생성 가능 |
| **적응 난이도** | **중간** -- 데이터 생성 시스템이므로 환경 구축 후 데이터 생성 필요 |

**평가**: DBPA의 후속 연구로, 더 다양한 이상 유형과 복합 이상을 생성할 수 있다. 단, 사전 생성된 데이터셋이 아닌 생성 시스템이므로 환경 구축이 필요하다.

---

### 1.3 MultiLog Dataset (분산 DB 로그)

| 항목 | 내용 |
|------|------|
| **출처** | Zhang et al., KDD 2024 |
| **DB 시스템** | 분산 데이터베이스 (구체 DBMS 미공개) |
| **규모** | **216 GB, 9억 레코드**, 11개 이상 카테고리 |
| **특성** | 시스템 로그 (다변량, 노드별) |
| **이상 유형** | 시스템 이상 6종: CPU Saturation, IO Saturation, Memory Saturation, Network Bandwidth Limited, Network Partition, Machine Down; DB 이상 5종: Slow Query, Export Operations, Import Operations, Resource-Intensive Compaction, Frequent Disk Flushes |
| **라벨** | 다중 클래스 (11개 이상 유형) |
| **포맷** | Zenodo (4가지 변형: Single2Single, Single2Multi, Multi2Single, Multi2Multi) |
| **라이선스** | 미명시 (학술 사용 가능) |
| **다운로드** | https://github.com/AIOps-LogDB/MultiLog-Dataset |
| **논문** | https://dl.acm.org/doi/10.1145/3637528.3671725 |
| **DBSignal 호환성** | **중간** -- 로그 기반(텍스트)이므로 수치형 특성 추출 필요 |
| **적응 난이도** | **높음** -- 분산 DB 로그에서 DBSignal 파이프라인용 수치 특성 추출이 복잡 |

**평가**: KDD 2024 발표의 최신 DB 전용 데이터셋. 규모가 매우 크고 (216GB, 9억 레코드) 다양한 이상 유형을 포함하나, 로그 텍스트 기반이므로 DBSignal의 수치 특성 파이프라인에 맞게 변환이 필요하다. 분산 DB의 노드 간 관계 분석에 Transfer Entropy 적용 가능성이 있다.

---

### 1.4 Superviz25-SQL (SQL Injection 탐지)

| 항목 | 내용 |
|------|------|
| **출처** | ANUBIS Workshop, 2025 |
| **규모** | Train: 335,306 정상 쿼리; Test: 3,017,390 정상 + 336,281 악성 + 1,089 내부 공격 |
| **특성** | SQL 쿼리 텍스트, 공격 기법 정보, 사용자 입력 필드, 확장 메타데이터 |
| **이상 유형** | SQL Injection 기법별 다중 클래스 |
| **라벨** | Binary (정상/악성) + 공격 기법 라벨 |
| **포맷** | CSV |
| **라이선스** | MIT License |
| **다운로드** | https://zenodo.org/records/17086037 |
| **DBSignal 호환성** | **낮음-중간** -- SQL 텍스트 기반, DBSignal의 Channel C(Query Content)와 관련 |
| **적응 난이도** | **높음** -- 이벤트 메타데이터(timestamp, session, duration 등)가 없어 시계열 분석 불가 |

**평가**: 비지도 SQL Injection 탐지 평가용으로 설계된 최신 데이터셋. 쿼리 내용 분석(Channel C)의 효과를 검증할 수 있으나, 시계열/세션 구조가 없어 DBSignal의 핵심 파이프라인(PCA+SPE, DWT)은 적용 불가.

---

### 1.5 SQL Injection Detection Dataset (IEEE DataPort)

| 항목 | 내용 |
|------|------|
| **출처** | IEEE DataPort, 2025 |
| **규모** | 244,068 SQL 쿼리 (136,740 악성 + 107,328 정상) |
| **특성** | SQL 쿼리 텍스트 |
| **라벨** | Binary (악성/정상) |
| **다운로드** | https://ieee-dataport.org/documents/sql-injection-detection-dataset |
| **DBSignal 호환성** | **낮음** -- 쿼리 텍스트만, 시계열/세션 정보 없음 |
| **적응 난이도** | **높음** |

---

## 2. 시스템 로그 벤치마크

### 2.1 HDFS (Hadoop Distributed File System)

| 항목 | 내용 |
|------|------|
| **출처** | Xu et al., SOSP 2009 |
| **규모** | **11.1M 로그 라인, ~575,000 블록/세션** |
| **이상 비율** | 2.93% (약 16,838 이상 블록) |
| **특성** | 로그 메시지 (29개 고유 이벤트 템플릿), 블록 ID별 세션 구조 |
| **라벨** | Binary (normal/anomaly), 블록 단위 라벨링 |
| **포맷** | 텍스트 로그 파일 |
| **라이선스** | 공개 (학술 사용) |
| **다운로드** | https://zenodo.org/records/8196385 (Loghub) |
| **DBSignal 호환성** | **중간** -- 세션 구조(블록 ID)가 존재, 이벤트 타입 추출 후 시계열 분석 가능 |
| **적응 난이도** | **중간** -- 로그 파싱 후 이벤트 시계열 변환 필요 |
| **인용 수** | 로그 이상 탐지 분야 표준 벤치마크, DeepLog/LogBERT/OneLog 등 거의 모든 연구에서 사용 |

**평가**: 로그 이상 탐지 분야의 사실상 표준(de facto standard) 벤치마크. 블록 ID 기반 세션 구조가 DBSignal의 thread_id 기반 세션 분석과 유사하다. 29개 이벤트 템플릿을 "트랜잭션 타입"으로 매핑하면 DBSignal 파이프라인 적용이 가능하다. **논문에서 가장 많이 인용되는 벤치마크이므로 비교 실험에 필수적이다.**

---

### 2.2 BGL (Blue Gene/L)

| 항목 | 내용 |
|------|------|
| **출처** | Oliner & Stearley, 2007 (Lawrence Livermore National Labs) |
| **규모** | **4.7M 로그 라인** |
| **특성** | 슈퍼컴퓨터 시스템 로그, alert/non-alert 태그 |
| **라벨** | Binary (alert/non-alert), 메시지 단위 라벨링 |
| **포맷** | 텍스트 로그 |
| **라이선스** | 공개 (학술 사용) |
| **다운로드** | https://zenodo.org/records/3227177 (Loghub) |
| **DBSignal 호환성** | **낮음-중간** -- 메시지 단위 라벨링, 세션 구조 부재 |
| **적응 난이도** | **중간-높음** -- 세션 구조가 없어 시간 윈도우 기반 분석만 가능 |

---

### 2.3 Thunderbird

| 항목 | 내용 |
|------|------|
| **출처** | Oliner & Stearley, 2007 (Sandia National Labs) |
| **규모** | **211M 로그 라인** |
| **특성** | 슈퍼컴퓨터 시스템 로그, alert/non-alert 태그 |
| **라벨** | Binary (alert/non-alert) |
| **다운로드** | Loghub (https://zenodo.org/records/3227177) |
| **DBSignal 호환성** | **낮음** -- 규모만 크고 DB 구조 없음 |
| **적응 난이도** | **높음** |

---

### 2.4 Spirit

| 항목 | 내용 |
|------|------|
| **출처** | Sandia National Labs |
| **규모** | **172M+ 로그 라인** (일반적으로 처음 5M 라인 사용: 4.2M 정상 + 765K 이상) |
| **특성** | 슈퍼컴퓨터 시스템 로그 |
| **라벨** | Binary (normal/anomalous), 메시지 단위 |
| **다운로드** | Loghub/Zenodo |
| **DBSignal 호환성** | **낮음** |
| **적응 난이도** | **높음** |

---

### 2.5 OpenStack

| 항목 | 내용 |
|------|------|
| **출처** | Loghub |
| **규모** | 2,069 시퀀스 |
| **특성** | 클라우드 시스템 로그, 세션(시퀀스) 단위 |
| **라벨** | Binary, 세션 단위 |
| **주의사항** | **극심한 불균형** -- 2,069 시퀀스 중 4개만 이상. 정상/이상 간 98.5% 이벤트 중첩 (Landauer et al. 2024) |
| **DBSignal 호환성** | **매우 낮음** -- 이상 샘플 부족으로 유의미한 평가 불가 |

**평가**: OpenStack은 극심한 불균형으로 벤치마크로 부적합하다는 것이 최근 연구에서 확인되었다.

---

## 3. 네트워크 침입 탐지 데이터셋

### 3.1 NSL-KDD

| 항목 | 내용 |
|------|------|
| **출처** | UNB (University of New Brunswick) |
| **규모** | Train: ~125,973, Test: ~22,544 (전체 ~1.07M 포함 변형) |
| **특성** | **41개 특성** (9 기본 + 13 내용 + 19 트래픽), 수치형 + 범주형 |
| **이상 유형** | 4대 카테고리: DoS, Probe, U2R, R2L (24 훈련 + 14 테스트 전용 공격) |
| **라벨** | Binary (normal/attack) + 공격 유형 |
| **포맷** | CSV, ARFF |
| **라이선스** | 공개 (학술 사용) |
| **다운로드** | https://www.unb.ca/cic/datasets/nsl.html , https://www.kaggle.com/datasets/hassan06/nslkdd |
| **DBSignal 호환성** | **중간** -- 41개 수치/범주 특성으로 PCA+SPE 직접 적용 가능 |
| **적응 난이도** | **낮음** -- tabular 데이터, 즉시 사용 가능 |
| **인용 수** | 침입 탐지 분야에서 가장 많이 인용된 데이터셋 중 하나 |

**평가**: 가장 오래되고 가장 많이 사용된 IDS 벤치마크. 41개 수치 특성에 PCA+SPE를 직접 적용할 수 있어 DBSignal 파이프라인 검증에 용이하다. 다만 1999년 KDD Cup 데이터에 기반하여 현대 공격 패턴을 반영하지 못하며, 시간적 순서(temporal ordering)가 없다는 한계가 있다.

---

### 3.2 UNSW-NB15

| 항목 | 내용 |
|------|------|
| **출처** | UNSW (University of New South Wales), 2015 |
| **규모** | **2,540,044 레코드** (Train: 175,341, Test: 82,332) |
| **특성** | **49개 특성** (flow 기반 + 내용 기반 + 시간 기반) |
| **이상 유형** | 9종: Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms |
| **라벨** | Binary (0/1) + 공격 카테고리 |
| **포맷** | CSV (4개 파일) |
| **라이선스** | 공개 (학술 사용) |
| **다운로드** | https://research.unsw.edu.au/projects/unsw-nb15-dataset , https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15 |
| **DBSignal 호환성** | **중간** -- 49개 수치 특성으로 PCA+SPE 적용 가능, 타임스탬프 존재 |
| **적응 난이도** | **낮음** -- tabular 데이터, flow 단위 |

**평가**: NSL-KDD의 현대적 대안으로 더 다양한 공격 유형을 포함한다. 49개 특성의 tabular 데이터에 PCA+SPE를 적용하면 DBSignal의 부분공간 이상 탐지 효과를 네트워크 도메인에서 검증할 수 있다.

---

### 3.3 CICIDS 2017

| 항목 | 내용 |
|------|------|
| **출처** | Canadian Institute for Cybersecurity, UNB |
| **규모** | **2.8M+ 인스턴스**, 5일간 트래픽 |
| **특성** | **78개 수치 특성** (CICFlowMeter 추출) + Label |
| **이상 유형** | 14개 카테고리 (Brute Force, DoS, DDoS, Web Attack, Bot, Infiltration 등) |
| **라벨** | 다중 클래스 (14개 공격 유형 + BENIGN) |
| **포맷** | CSV, PCAP |
| **라이선스** | 공개 |
| **다운로드** | https://www.unb.ca/cic/datasets/ids-2017.html |
| **DBSignal 호환성** | **중간-높음** -- 78개 수치 특성 + 타임스탬프 + Brute Force/Web Attack 포함 |
| **적응 난이도** | **낮음** |

**평가**: MITRE ATT&CK 기반 공격 시나리오를 포함하며, Brute Force와 Web Attack(SQL Injection)이 DBSignal의 T1110/T1190과 유사하다. 78개 수치 특성에 PCA+SPE를 적용하고 시간순 정렬하면 temporal burst 탐지도 가능하다.

---

### 3.4 CSE-CIC-IDS2018

| 항목 | 내용 |
|------|------|
| **출처** | CIC + CSE (Communications Security Establishment), 2018 |
| **규모** | **16,233,002 인스턴스**, 10일간 트래픽, ~17% 공격 |
| **특성** | **79-83개 특성** (파일별 상이) |
| **이상 유형** | 7종: Brute-force, Heartbleed, Botnet, DoS, DDoS, Web attacks, Infiltration |
| **라벨** | 다중 클래스 |
| **포맷** | CSV (AWS S3 호스팅) |
| **라이선스** | 공개 |
| **다운로드** | `aws s3 sync --no-sign-request "s3://cse-cic-ids2018/" dest-dir` |
| **DBSignal 호환성** | **중간-높음** -- 대규모 + 다양한 공격 유형 |
| **적응 난이도** | **낮음-중간** |

---

## 4. 시계열 이상 탐지 벤치마크

### 4.1 SMD (Server Machine Dataset)

| 항목 | 내용 |
|------|------|
| **출처** | Su et al., KDD 2019 (OmniAnomaly) |
| **규모** | 28대 서버, 각 38개 메트릭, 5주간 데이터, Train/Test 동일 크기 |
| **특성** | **38차원** -- CPU, RAM, 네트워크 트래픽 등 서버 리소스 메트릭 |
| **라벨** | 포인트 단위 binary + 이상 기여 차원 라벨 |
| **포맷** | TXT (공백 구분) |
| **라이선스** | 공개 |
| **다운로드** | https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset |
| **DBSignal 호환성** | **높음** -- 다변량 서버 메트릭 시계열, PCA+SPE와 DWT 직접 적용 가능 |
| **적응 난이도** | **매우 낮음** -- 이미 수치 시계열, 윈도우 분할만 필요 |

**평가**: DBSignal 파이프라인에 가장 직접적으로 적용 가능한 시계열 데이터셋. 38차원 서버 메트릭은 DB 트랜잭션의 다차원 특성 벡터와 구조적으로 유사하다. PCA 부분공간 분석, DWT 다중스케일 분석, EWMA baseline 등을 바로 적용할 수 있다.

---

### 4.2 MSL / SMAP (NASA 위성 텔레메트리)

| 항목 | 내용 |
|------|------|
| **출처** | Hundman et al., KDD 2018 (NASA) |
| **규모** | **55개 엔터티, 각 25차원** |
| **특성** | 위성 텔레메트리 (전력, 방사선 등), [-1, 1] 정규화 |
| **라벨** | 포인트 단위 binary |
| **포맷** | NPY (NumPy) |
| **라이선스** | 공개 |
| **다운로드** | https://github.com/khundman/telemanom , https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl |
| **DBSignal 호환성** | **높음** -- 다변량 시계열, PCA+SPE 적용 가능 |
| **적응 난이도** | **매우 낮음** |

---

### 4.3 SWaT (Secure Water Treatment)

| 항목 | 내용 |
|------|------|
| **출처** | iTrust, SUTD (Singapore University of Technology and Design) |
| **규모** | **11일** (7일 정상 + 4일 공격), 136,805+ 행, 1초 간격 |
| **특성** | **51개** (25 센서 + 26 액추에이터) |
| **이상 유형** | 사이버-물리 공격 시나리오 (다중) |
| **라벨** | Binary (normal/attack) |
| **포맷** | CSV |
| **라이선스** | 공개 (요청 필요, 무료, 3일 내 승인) |
| **다운로드** | https://itrust.sutd.edu.sg/itrust-labs_datasets/ (요청 필요) |
| **DBSignal 호환성** | **높음** -- 51차원 센서 시계열, PCA+SPE에 이상적 |
| **적응 난이도** | **낮음** -- 수치 시계열, 공격 라벨 완비 |

**평가**: 산업 제어 시스템 보안 분야의 표준 벤치마크. 51차원 센서/액추에이터 데이터에 PCA+SPE를 적용하면 DBSignal의 부분공간 이상 탐지를 ICS 도메인에서 검증할 수 있다. 공격 시나리오가 다중이므로 스펙트럼 시그니처 분화도 검증 가능하다.

---

### 4.4 PSM (Pooled Server Metrics)

| 항목 | 내용 |
|------|------|
| **출처** | Abdulaal et al., KDD 2021 (eBay) |
| **규모** | Train: 13주, Test: 8주, **25차원** |
| **특성** | 서버 메트릭 (CPU, 메모리 등) |
| **라벨** | 테스트 세트에 수동 라벨 (엔지니어/전문가) |
| **포맷** | CSV |
| **라이선스** | 공개 |
| **다운로드** | https://github.com/eBay/RANSynCoders (data 폴더), https://www.kaggle.com/datasets/ljolm08/pooled-server-metrics-psm |
| **DBSignal 호환성** | **높음** -- 서버 메트릭 시계열, SMD와 유사 |
| **적응 난이도** | **매우 낮음** |

---

### 4.5 Yahoo S5 (Webscope)

| 항목 | 내용 |
|------|------|
| **출처** | Yahoo Labs |
| **규모** | 4개 폴더 (A1-A4): 실제 + 합성 시계열 |
| **특성** | 단변량 시계열 (서비스 메트릭) |
| **라벨** | 포인트 단위 binary |
| **포맷** | CSV |
| **라이선스** | Yahoo Webscope 이용약관 (학술 사용, 계정 필요) |
| **다운로드** | https://webscope.sandbox.yahoo.com/catalog.php?datatype=s&did=70 |
| **DBSignal 호환성** | **낮음** -- 단변량이므로 PCA 불가 |
| **적응 난이도** | **중간** -- 단변량 DWT/FFT/SampEn 분석만 가능 |

---

### 4.6 NAB (Numenta Anomaly Benchmark)

| 항목 | 내용 |
|------|------|
| **출처** | Numenta, 2015 |
| **규모** | 50+ 시계열 파일 (실제 + 인공) |
| **특성** | 단변량 시계열 |
| **라벨** | 포인트 단위 + 실시간 탐지 평가 스코어링 메커니즘 |
| **포맷** | CSV |
| **라이선스** | AGPL-3.0 |
| **다운로드** | https://github.com/numenta/NAB |
| **DBSignal 호환성** | **낮음** -- 단변량 |
| **적응 난이도** | **중간** |

---

## 5. 적합성 비교표

| Dataset | 도메인 | 규모 | 특성 차원 | 라벨 | 가용성 | DBSignal 호환성 | 적응 난이도 | 커뮤니티 인지도 |
|---------|--------|------|----------|------|--------|----------------|-----------|--------------|
| **DBPA** | DB 성능 | 중간 | 다수 메트릭 | Binary + 유형 | GitHub (MIT) | **높음** | **낮음** | 높음 (SIGMOD) |
| **DB-MAGS** | DB 성능 | 생성 가능 | 사용자 정의 | Binary + 근본원인 | GitHub (생성) | **높음** | 중간 | 중간 (VLDB Demo) |
| **MultiLog** | 분산 DB | 216GB / 9억 | 다변량 로그 | 다중 클래스 | Zenodo | 중간 | 높음 | 높음 (KDD) |
| **Superviz25-SQL** | SQL Injection | 3.7M 쿼리 | 텍스트+메타 | Binary + 기법 | Zenodo (MIT) | 낮음-중간 | 높음 | 낮음 (신규) |
| **HDFS** | 시스템 로그 | 11.1M 라인 | 29 이벤트 | Binary (세션) | Zenodo | 중간 | 중간 | **매우 높음** |
| **BGL** | 시스템 로그 | 4.7M 라인 | 다수 이벤트 | Binary (메시지) | Zenodo | 낮음-중간 | 중간-높음 | 높음 |
| **NSL-KDD** | 네트워크 IDS | ~1M | 41 | Binary + 유형 | UNB/Kaggle | 중간 | **낮음** | **매우 높음** |
| **UNSW-NB15** | 네트워크 IDS | 2.54M | 49 | Binary + 유형 | UNSW/Kaggle | 중간 | **낮음** | 높음 |
| **CICIDS 2017** | 네트워크 IDS | 2.8M+ | 78 | 다중 클래스 | UNB | 중간-높음 | **낮음** | 높음 |
| **CSE-CIC-IDS2018** | 네트워크 IDS | 16.2M | 79-83 | 다중 클래스 | AWS S3 | 중간-높음 | 낮음-중간 | 높음 |
| **SMD** | 서버 메트릭 | 28대 x 5주 | **38** | Binary + 차원 | GitHub | **높음** | **매우 낮음** | 높음 (KDD) |
| **MSL/SMAP** | NASA 텔레메트리 | 55 엔터티 | **25** | Binary | GitHub/Kaggle | **높음** | **매우 낮음** | 높음 (KDD) |
| **SWaT** | 산업 제어 | 11일 | **51** | Binary | iTrust (요청) | **높음** | 낮음 | **매우 높음** |
| **PSM** | 서버 메트릭 | 21주 | **25** | Binary | GitHub/Kaggle | **높음** | **매우 낮음** | 높음 (KDD) |
| **Yahoo S5** | 서비스 메트릭 | 수백 시계열 | 1 (단변량) | Binary | Yahoo (계정) | 낮음 | 중간 | 높음 |
| **NAB** | 다양 | 50+ 시계열 | 1 (단변량) | Binary | GitHub (AGPL) | 낮음 | 중간 | 높음 |

---

## 6. Top 3 권장 데이터셋

### 1순위: SMD (Server Machine Dataset)

**선정 이유:**

1. **DBSignal 파이프라인 직접 적용 가능**: 38차원 다변량 서버 메트릭 시계열은 DBSignal의 46차원 per-event 특성과 구조적으로 거의 동일하다. PCA+SPE, DWT 다중스케일 분석, EWMA baseline, Mahalanobis distance를 수정 없이 적용할 수 있다.
2. **적응 비용 최소**: 이미 수치 시계열 형태이므로 로그 파싱이나 특성 추출 단계가 불필요하다. 윈도우 분할만 추가하면 즉시 실험 가능하다.
3. **커뮤니티 인지도 높음**: KDD 2019(OmniAnomaly) 이후 수백 편의 논문에서 벤치마크로 사용. 이상 탐지 분야의 표준 데이터셋 중 하나이다.
4. **이상 차원 라벨**: 어떤 차원이 이상에 기여하는지 라벨이 있어, DBSignal의 PCA loadings 분석과 비교 가능하다.
5. **28대 서버 각각 독립 평가**: 서버별로 train/test가 분리되어 있어 일반화 능력을 28회 독립 평가할 수 있다.

**적용 전략:**
- 각 서버의 38차원 메트릭을 DBSignal의 특성 벡터로 사용
- PCA+SPE 기반 부분공간 이상 탐지 적용
- DWT 계수 기반 다중스케일 분석 적용
- Transfer Entropy로 메트릭 간 인과 관계 변화 탐지
- 기존 SOTA(OmniAnomaly, Anomaly Transformer 등)와 직접 비교 가능

**다운로드**: https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset

**예상 소요 시간**: 1-2주

---

### 2순위: SWaT (Secure Water Treatment)

**선정 이유:**

1. **보안 공격 시나리오 포함**: 사이버-물리 공격이 포함되어 DBSignal의 "공격 탐지" 논문 스토리와 직접 연결된다. DBPA/SMD는 성능 이상이지만 SWaT는 실제 보안 공격이다.
2. **51차원 다변량 시계열**: DBSignal의 46-60차원 특성 공간과 유사한 차원수. PCA+SPE에 이상적이다.
3. **표준 벤치마크**: 산업 제어 시스템 보안 분야에서 가장 많이 사용되는 데이터셋이며, 이상 탐지 전반에서도 표준적으로 사용된다.
4. **시간 구조 완비**: 1초 간격, 11일간의 연속 데이터로 시계열 분석, 윈도우 기반 분석, CUSUM/EWMA 등을 완전히 적용할 수 있다.
5. **다중 공격 시나리오**: 여러 공격 유형이 포함되어 스펙트럼 시그니처 분화를 검증할 수 있다.

**적용 전략:**
- 51차원 센서/액추에이터 데이터에 PCA+SPE 적용
- 7일 정상 데이터로 baseline 학습 -> 4일 공격 구간 탐지
- DWT로 공격 유형별 주파수 대역 시그니처 분석
- Transfer Entropy로 센서 간 인과 관계 파괴 탐지

**다운로드**: https://itrust.sutd.edu.sg/itrust-labs_datasets/ (요청 필요, 무료, 3일 내 승인)

**예상 소요 시간**: 2-3주 (데이터 접근 요청 3일 + 실험)

---

### 3순위: HDFS (Hadoop Distributed File System Logs)

**선정 이유:**

1. **사실상 표준 벤치마크**: 로그 이상 탐지 분야의 DeepLog, LogBERT, OneLog 등 거의 모든 연구에서 사용. 이 데이터셋에서의 결과가 없으면 비교가 불완전하다고 리뷰어가 지적할 가능성이 높다.
2. **세션(블록) 구조**: 블록 ID 기반 세션 구조는 DBSignal의 thread_id 기반 세션 분석과 직접 대응된다. "세션 내 이벤트 시퀀스"를 특성으로 변환하는 DBSignal의 접근을 자연스럽게 적용할 수 있다.
3. **이벤트 타입 기반 분석**: 29개 이벤트 템플릿을 "트랜잭션 타입"으로 매핑하면, 타입별 빈도 시계열에 DWT/FFT를 적용하는 DBSignal의 핵심 아이디어를 검증할 수 있다.
4. **11.1M 라인의 충분한 규모**: DBSignal의 14.5M 이벤트와 유사한 규모.
5. **논문 비교 용이**: DeepLog(F1~0.95), LogBERT(F1~0.97) 등 기존 결과와 직접 비교 가능하다.

**적용 전략:**
- 로그 파싱으로 이벤트 템플릿 추출 (Drain/Spell 파서 사용)
- 블록 ID 별로 이벤트 타입 시퀀스 구성 (= 세션)
- 이벤트 타입별 빈도 시계열 구축 -> DWT/FFT 분석
- 세션 수준 특성 벡터(이벤트 타입 분포, 길이, 엔트로피 등) 추출 -> PCA+SPE
- Transfer Entropy로 이벤트 타입 간 인과 관계 분석

**다운로드**: https://zenodo.org/records/8196385

**예상 소요 시간**: 3-4주 (로그 파싱 + 특성 추출 + 실험)

---

### 차순위 후보

| 순위 | 데이터셋 | 이유 |
|------|---------|------|
| 4순위 | **DBPA** | DB 도메인 직접 관련, 하지만 성능 이상 (보안 공격 아님) |
| 5순위 | **CICIDS 2017** | Brute Force/Web Attack 포함, 78차원 수치 특성 |
| 6순위 | **MSL/SMAP** | 25차원 다변량 시계열, 적응 매우 쉬움 |
| 7순위 | **PSM** | 서버 메트릭, SMD와 유사하지만 차원이 적음 |

---

## 7. 실행 계획

### Phase 1: SMD 실험 (1-2주)

```
1일차: SMD 데이터 다운로드 및 탐색
       - git clone OmniAnomaly repo
       - 28대 서버 데이터 구조 파악
       - 38차원 메트릭 통계 분석

2-3일차: DBSignal 파이프라인 적용
       - PCA+SPE baseline 적용
       - 윈도우 크기 최적화 (V4 방법론 활용)
       - AUC, F1, Precision, Recall 측정

4-5일차: 확장 분석
       - DWT 다중스케일 분석 (V2 방법론)
       - Transfer Entropy 메트릭 간 인과 분석 (V9 방법론)
       - EWMA baseline 적응 실험

6-7일차: 비교 및 보고
       - OmniAnomaly, Anomaly Transformer 등 기존 결과와 비교
       - 서버별 성능 분산 분석
       - 결과 정리 및 report 생성
```

### Phase 2: SWaT 실험 (2-3주)

```
1일차: 데이터 접근 요청 (iTrust 웹사이트)
       -> 승인까지 최대 3일 소요

4-5일차: 데이터 탐색 및 전처리
       - 51차원 센서/액추에이터 데이터 분석
       - 정상(7일)/공격(4일) 분리

6-8일차: DBSignal 파이프라인 적용
       - PCA+SPE (정상 7일로 학습)
       - DWT 공격 유형별 시그니처 분석
       - Transfer Entropy 센서 간 인과 관계

9-10일차: 비교 및 보고
       - USAD, GDN 등 기존 SWaT 결과와 비교
       - 공격 유형별 탐지 성능 분석
```

### Phase 3: HDFS 실험 (3-4주)

```
1-3일차: 로그 파싱
       - Drain/Spell 파서로 이벤트 템플릿 추출
       - 29개 이벤트 타입 매핑

4-7일차: 특성 추출
       - 블록 ID별 세션 구성
       - 이벤트 타입 빈도 시계열 구축
       - 세션 수준 특성 벡터 추출

8-12일차: DBSignal 파이프라인 적용
       - PCA+SPE (세션 특성)
       - DWT (이벤트 빈도 시계열)
       - Transfer Entropy (이벤트 간 인과)

13-14일차: 비교 및 보고
       - DeepLog, LogBERT 등과 비교
       - DBSignal의 로그 도메인 일반화 능력 평가
```

### 총 예상 기간: 6-9주

### 논문 기여 프레이밍

**추가 데이터셋 실험이 논문에 주는 가치:**

1. **일반화 증명**: "DBSignal의 signal-domain 접근법은 DB 트랜잭션뿐 아니라 서버 메트릭(SMD), 산업 제어 시스템(SWaT), 시스템 로그(HDFS) 등 다양한 도메인에서 유효하다"
2. **방법론 비교 확장**: 각 도메인의 SOTA와 직접 비교하여 경쟁력 입증
3. **리뷰어 핵심 우려 해소**: "단일 데이터셋" 약점을 완전히 해소
4. **도메인 전이 분석**: 어떤 DBSignal 컴포넌트가 도메인 전이에 강하고, 어떤 것이 DB 특화인지 분석

---

## 참고 문헌

### DB/로그 전용
- Huang et al., "DBPA: A Benchmark for Transactional Database Performance Anomalies", SIGMOD 2023
- Shen et al., "DB-MAGS: Multi-Anomaly Data Generation System for Transactional Databases", VLDB 2024
- Zhang et al., "Multivariate Log-based Anomaly Detection for Distributed Database", KDD 2024

### 시스템 로그
- Xu et al., "Detecting large-scale system problems by mining console logs", SOSP 2009 (HDFS)
- Oliner & Stearley, "What supercomputers say: A study of five system logs", DSN 2007 (BGL, Thunderbird, Spirit)
- He et al., "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", 2020

### 네트워크 침입 탐지
- Tavallaee et al., "A Detailed Analysis of the KDD CUP 99 Data Set", IEEE CISDA 2009 (NSL-KDD)
- Moustafa & Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection systems", MilCIS 2015
- Sharafaldin et al., "Toward Generating a New Intrusion Detection Dataset", ICISSP 2018 (CICIDS 2017)

### 시계열 이상 탐지
- Su et al., "Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network", KDD 2019 (SMD)
- Hundman et al., "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding", KDD 2018 (MSL/SMAP)
- Goh et al., "A Dataset to Support Research in the Design of Secure Water Treatment Systems", CRITIS 2016 (SWaT)
- Abdulaal et al., "Practical Approach to Asynchronous Multivariate Time Series Anomaly Detection and Localization", KDD 2021 (PSM)

---

**조사 완료**: 2026-03-17
**다음 단계**: 1순위 SMD 데이터셋부터 실험 시작
