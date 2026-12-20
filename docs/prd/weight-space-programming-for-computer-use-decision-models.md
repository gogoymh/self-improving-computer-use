# Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models

> 프로젝트 이름: **Self-Improving Computer Use**. 이 문서의 경로(`docs/prd/weight-space-programming-for-computer-use-decision-models.md`)는 기존 링크를 지키기 위해 그대로 둔다.

## 배경과 목표

### 배경
현재 Computer-Use 작업은 주로 macOS(MacBook)와 Windows 데스크톱 환경에서 이루어지며, 상당수 사용자는 전용 GPU가 없는 일반 노트북이나 PC를 사용한다. Claude, Codex, Antigravity, Grok 같은 대형 상용 AI 모델에 전적으로 의존하면 토큰 비용과 응답 지연이 크다. 반면 2B급 소형 Decision Model은 단일 포워드 패스로 동작해 GPU가 없는 일반 컴퓨터에서도 충분히 로컬 실행할 수 있지만, Computer-Use 벤치마크와 실제 GUI 작업에 특화되어 있지 않아 단독 사용 시 정확도가 떨어진다. 로컬 컴퓨터에 상시 올려두려면 런타임 오버헤드와 메모리 점유를 최소화해야 하므로, 전체 시스템을 **Rust 기반의 메모리 효율적인 단일 네이티브 구조**로 설계한다.

### 컨셉 전환: WSP 단독에서 하이브리드(파인튜닝 + WSP)로
v1은 Weight-Space Programming(WSP)만으로 가중치를 고쳤다. WSP는 사람이 읽을 수 있는 소수의 편집(채널 스케일, 저랭크 델타, 리드아웃 보정)만 시도하므로 학습 메모리가 거의 들지 않지만, 한 번에 바꿀 수 있는 자유도가 작고 가설 하나하나를 전체 평가로 검증해야 해서 개선 폭에 한계가 있다(v1 리포트: `reports/wsp-v1-report.json`). 반대로 그래디언트 파인튜닝은 같은 데이터에서 훨씬 많은 파라미터를 한 번에 맞추지만, 학습 중 메모리가 추론보다 크게 들 수 있어 16GB 노트북에서는 실패할 수 있다.

그래서 v2부터는 **메모리가 허락하면 파인튜닝을 먼저 시도하고, 메모리가 모자라면 WSP로 내려가는 하이브리드 전략**을 쓴다.
- **메모리 플래너**가 체크포인트 헤더(가중치를 읽지 않음)와 시스템의 전체·가용 메모리(통합 메모리, 외장 GPU VRAM 포함)로 모드별 피크를 추정하고, 안전 여유분(전체의 10% 또는 1GiB 중 큰 값)을 뺀 예산 안에서 가장 강한 모드를 고른다: **full 파인튜닝 > LoRA > 리드아웃(head) 파인튜닝 > WSP**.
- 실행 중 OOM이나 발산이 나면 다음 단계로 자동 강등하고, 끝까지 실패하면 WSP만 실행한다. 모든 결정은 영어 로그로 남긴다.
- 파인튜닝 결과와 WSP 편집은 **같은 홀드아웃 게이트, 같은 NaN/Inf 가드, 같은 copy-on-write 체크포인트 기록기**를 거친다. 파인튜닝이 채택되면 그 위에서 WSP가 이어서 탐색한다(FT 먼저, WSP 다음).
- 파인튜닝은 Python 없이 순수 Rust(`candle`)로 단일 머신에서 돌린다. 범위는 결정 꼬리(마지막 레이어 MLP, 최종 노름, 코드 리드아웃)이며, 이 경로는 엔진과 수치가 일치하는 리플리카로 학습한다.

### 목표 및 단계별 우선순위

#### Phase 1 (최우선 집중 목표): Rust 기반 하이브리드 튜닝 엔진(파인튜닝 + WSP)으로 Computer-Use 벤치마크 8종 점수 극대화 및 Apache 2.0 모델 공개
1. **Computer-Use 벤치마크 8종 성능 향상 집중**: 메모리가 충분하면 로컬 파인튜닝(full, LoRA, head)으로 먼저 점수를 끌어올리고, 이어서(또는 메모리가 모자라면 단독으로) [Awesome-Weight-Space-Programming](https://github.com/Boom5426/Awesome-Weight-Space-Programming)의 방법론(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)을 참조한 WSP로 상용 AI 에이전트(Claude, Codex, Antigravity, Grok)가 로컬 2B Decision Model의 가중치를 직접 검사하고 수정해 **공식 퍼블릭 Computer-Use 벤치마크 8종**의 점수를 반복적으로 끌어올린다.
2. **메모리 인지 전략 선택**: 메모리 플래너가 실행 전에 모드별 피크 메모리를 추정해 맞는 모드만 시도하고(`sicu tune --strategy auto|finetune|wsp`, `--dry-run`으로 계획만 출력), 실행 중 OOM이 나면 다음 모드로 강등한다. 어떤 컴퓨터에서도 튜닝이 "메모리 부족"으로 끝나지 않고 최소한 WSP는 돈다.
3. **Rust 기반 메모리 효율 아키텍처**:
   - 로컬 추론 엔진(`candle` 기반 순수 Rust `safetensors` 추론), 시각 전처리(Set-of-Marks), 벤치마크 평가 하네스, 메모리 플래너, 파인튜닝 경로, WSP 오케스트레이터와 가중치 편집기를 **모두 Rust 기반**으로 구축한다.
   - `safetensors` zero-copy 메모리 매핑(mmap), 가중치 복제 최소화, 단일 포워드 패스 중간 버퍼 재사용을 통해 일반 노트북(RAM 16GB 이하, GPU 없는 CPU-only 포함)에서도 스왑 없이 안정적으로 상주할 수 있는 메모리 효율을 달성한다.
4. **듀얼 트랙 베이스 모델 및 라이선스 정책**:
   - **1차 메인 배포 타깃(순수 Apache 2.0)**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)(`Qwen/Qwen3.5-2B` 기반 2.21B 멀티모달 Decision Model, 순수 `Apache 2.0` 라이선스)를 메인 베이스 모델로 채택한다. 커스텀 리드아웃이 간결(`modeling_d3.py` 322줄)하고 표준 `safetensors`를 사용하므로 Rust `candle` 네이티브 추론으로 직접 구현한다. 네이티브 `bbox` 스키마가 없으므로 Rust 어댑터에서 Set-of-Marks 오버레이와 정규화 좌표 직렬화를 전처리로 제공한다. 하이브리드 튜닝(파인튜닝, WSP)을 마친 가중치는 원본 `LICENSE`, `NOTICE`, 수정 고지, 호환 설정 파일과 함께 패키징해 매출 제한 없는 순수 **Apache 2.0** 라이선스로 허깅페이스에 새 모델명으로 직접 업로드한다.
   - **성능 비교 베이스라인**: 로컬에 확보한 [`omlab/VLX-Decide-1.0-2B`](https://huggingface.co/omlab/VLX-Decide-1.0-2B)(2.21B, 네이티브 `bbox`, `point`, `marks`, `media` 지원, `OmAI Model License v1.0 / omai-1.0`)를 성능 상한 비교 베이스라인으로 유지한다. `omai-1.0`은 연 매출 US $10M 미만 상용 이용이 가능하나 파생 가중치에 제5조가 승계되므로 순수 `Apache 2.0`으로 재라이선스하지 않는다.
   - **프로젝트 코드 라이선스**: 본 프로젝트에서 새로 작성하는 모든 Rust 코드는 **Apache 2.0**으로 배포한다.
5. **macOS(MacBook)와 Windows(GPU 없는 CPU-only 포함) 네이티브 실행**:
   - Python 환경이나 Linux 전용 커널 빌드 없이 macOS(Apple Silicon Metal 및 CPU-only)와 Windows(CUDA 및 CPU-only)에서 단일 Rust 바이너리로 설치하고 바로 실행할 수 있어야 한다.

#### Phase 2 (후속 확장): Rust 단일 바이너리 MCP 서버 및 로컬 우선 + 상용 Fallback 자가개선 루프
- Phase 1에서 벤치마크 성능이 입증된 로컬 모델과 Rust 추론 엔진을 그대로 감싸 표준 **MCP(Model Context Protocol) 서버**로 제공한다.
- 매 스텝 상용 AI를 왕복해 토큰이 낭비되는 것을 막기 위해, 상용 AI가 하위 Computer-Use 작업 전체를 로컬 루프에 넘기는 **고수준 위임 툴(`cu_run_task`)**을 중심으로 제공한다.
- 로컬 모델이 0토큰으로 연속 실행하다가 저신뢰나 실행 실패 시에만 상용 모델(Claude, Codex, Antigravity, Grok)로 Fallback하고, 성공 트레이스를 축적해 주기적으로 같은 메모리 플래너를 쓰는 하이브리드 자가개선(파인튜닝 우선, WSP 폴백)을 수행한다.

---

## 사용자 흐름

### 흐름 1 (Phase 1 핵심): Rust CLI로 공식 벤치마크 8종 베이스라인 측정, 하이브리드 튜닝, 허깅페이스 업로드
1. 사용자가 Rust CLI(`sicu`)에서 메인 모델(`vllm-sr/d3.1-nano`)과 비교 베이스라인(`omlab/VLX-Decide-1.0-2B`), 그리고 WSP 에이전트 백엔드(Claude, Codex, Antigravity, Grok 중 선택)를 설정한다.
2. 공식 퍼블릭 Computer-Use 벤치마크 8종에서 베이스라인 점수와 실패 사례 리포트를 산출한다.
3. `sicu tune --strategy auto --dry-run`으로 이 컴퓨터에서 어떤 모드가 맞는지(모드별 추정 피크, 가용 예산, 선택 이유)를 먼저 본다. 가중치는 읽지 않는다.
4. `sicu tune`을 실행하면 플래너가 고른 모드부터 파인튜닝을 시도한다. 학습 데이터는 `train` 분할의 결정 트레이스이며, 학습 결과는 copy-on-write 후보 체크포인트로 기록되어 `val` 게이트를 통과할 때만 채택된다. OOM이나 발산이 나면 다음 모드로 자동 강등된다.
5. 이어서 WSP 루프가 (파인튜닝이 채택됐다면 그 위에서) 상용 AI 에이전트와 함께 **WSP 탐색용 벤치마크 5종**의 경량 서브셋을 기준으로 `실패 사례 분석 → 가중치 검사 및 Weight-Edit 명세/스크립트 생성 → Rust 샌드박스에서 safetensors 직접 편집 → 재평가`를 반복한다. 메모리가 모자라면 이 단계만 실행된다.
6. 탐색용 점수가 오르고 회귀가 없는 후보 체크포인트를 **일반화 검증용 홀드아웃 벤치마크 3종**으로 교차 검증해 과적합 없는 체크포인트만 채택하며, 하락하거나 오류가 난 시도는 즉시 롤백한다.
7. 목표 성능에 도달하면 `model_publish`로 `safetensors` 스키마 무결성, 원본 호환 파일(`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`), `LICENSE`, `NOTICE`, 벤치마크 8종 비교표가 담긴 `README.md`를 검증한 뒤 허깅페이스 허브에 새 모델명으로 직접 업로드한다(`d3.1-nano` 파생 모델은 순수 Apache 2.0으로 공개).

### 흐름 2 (Phase 2 확장): Rust 단일 바이너리 MCP 서버 기반 로컬 우선 Computer-Use 및 주기적 하이브리드 자가개선
1. 사용자가 macOS 또는 Windows의 MCP 호환 클라이언트(Claude, Codex, Antigravity, Grok 등)에 본 프로젝트의 Rust MCP 바이너리를 등록한다.
2. 상용 AI가 `cu_run_task`로 하위 Computer-Use 작업을 위임하면, 로컬 Rust 런타임이 화면 캡처, 후보 UI 추출, 로컬 2B 모델 추론, OS 액션을 상용 AI 호출 없이(0토큰) 연속 수행한다.
3. 저신뢰, 실행 실패, 또는 런타임 오류가 발생한 스텝에서 상용 모델로 Fallback한다. 단계별 검증 결과를 포함한 트레이스는 민감 정보 필터링 후 로컬 JSONL에 저장한다.
4. 새로운 적격 사례가 기본 50건 쌓이거나 클라이언트가 예약한 시각에 `tune_run`을 호출하면 계층 LoRA를 실행한다. 독립 검증을 통과한 체크포인트는 활성화 설정에 따라 원자적으로 전환한다.

---

## 주요 요구사항

### [Phase 1: 최우선 핵심]

#### 1. Rust 기반 메모리 효율적 추론 엔진 및 크로스 플랫폼 런타임
- **순수 Rust 네이티브 추론 (`candle`)**:
  - `vllm-sr/d3.1-nano`(`Qwen3_5Model` 24레이어 + 322줄 `D3Model` 리드아웃)를 `candle` 기반 Rust로 직접 구현해 표준 `safetensors` 가중치를 변환 없이 로드한다.
  - **1차 지원 환경**: CPU-only 일반 PC 및 노트북(macOS, Windows), macOS Apple Silicon Metal, Windows NVIDIA CUDA.
  - Linux 전용 커널(`flash-linear-attention`, `causal-conv1d`, `Triton`)과 Python 런타임 의존성을 제거해 단일 Rust 바이너리로 실행한다.
- **메모리 효율성 설계**:
  - `safetensors` zero-copy 메모리 매핑(mmap) 로딩으로 가중치 중복 적재를 방지한다.
  - 단일 포워드 패스(KV 캐시 불필요) 특성을 활용해 추론 시 중간 활성화 버퍼를 재사용하고, 추론 완료 후 임시 메모리를 즉시 회수한다.
  - 2.21B BF16 모델 기준 피크 메모리 사용량을 모델 크기(~4.4GB) + 최소 작업 버퍼 수준으로 유지해 16GB RAM 로컬 머신에서 스왑 없이 동작하도록 한다.
  - CPU-only 환경을 위해 입력 이미지 해상도 조절 프로파일(예: CPU 모드 기본 0.5~0.8MP, GPU 모드 최대 1.6MP)과 CPU 스레드 수 상한 설정을 제공한다.
- **시각 전처리 및 좌표 정규화**:
  - `d3.1-nano` 어댑터에 Rust 기반 **Set-of-Marks 렌더러**(스크린샷 위 번호 라벨 바운딩박스와 포인트 오버레이)와 **정규화 좌표(`[x1, y1, x2, y2]`) 직렬화**를 내장한다.
  - macOS Retina(HiDPI)와 Windows DPI 배율(125%~200%) 좌표 정규화 및 UTF-8 크로스 플랫폼 입출력을 보장한다.
- **비교 베이스라인 어댑터 (`omlab/VLX-Decide-1.0-2B`, `omai-1.0`)**:
  - 벤치마크 8종 성능 상한 비교를 위한 선택적 어댑터(Rust 네이티브 또는 외부 CUDA 워커 브리지)를 지원한다.

#### 2. 공식 퍼블릭 Computer-Use 벤치마크 8종 평가 하네스 (Rust)
- 아래 8개 공식 퍼블릭 벤치마크를 Rust 평가 하네스로 통합하고, **WSP 탐색용(5종)**과 **일반화 검증용 홀드아웃(3종)**으로 분리 운영해 과적합을 방지한다.
- **GUI 그라운딩 및 UI 요소 선택 (5종)**:
  1. **ScreenSpot-v2** *(WSP 탐색용)*: 데스크톱(macOS/Windows), 웹, 모바일 기본 텍스트 및 아이콘 그라운딩
  2. **ScreenSpot-Pro** *(WSP 탐색용)*: 고해상도 전문 데스크톱 앱(IDE, Office, 디자인/CAD 툴 등) 고밀도 UI 그라운딩
  3. **OSWorld-G** *(WSP 탐색용)*: 실제 데스크톱 OS 워크플로 기반 UI 요소 그라운딩 및 대상 부재 판별(Refusal)
  4. **UI-Vision** *(홀드아웃 일반화 검증용)*: 전문 데스크톱 소프트웨어 레이아웃 이해, 요소 그라운딩 및 액션 예측
  5. **VenusBench-GD** *(홀드아웃 일반화 검증용)*: 다국어 및 다중 플랫폼 계층형 GUI 그라운딩(기본 위젯 및 고급 복합 의도)
- **데스크톱 및 웹 다단계 의사결정 / 액션 예측 (3종)**:
  6. **Multimodal-Mind2Web** *(WSP 탐색용)*: 실제 웹사이트 다단계 작업의 후보 DOM과 UI 요소 선택 및 액션 예측
  7. **GUI-360° (`vyokky/GUI-360`)** *(WSP 탐색용)*: 실제 Windows 데스크톱 및 오피스 앱 기반 그라운딩, 화면 파싱, 액션 예측 3축 평가
  8. **OmniAct** *(홀드아웃 일반화 검증용)*: macOS, Windows, Linux 데스크톱과 웹을 아우르는 크로스 플랫폼 액션 예측
- 모든 평가는 시드, 모델 체크포인트 해시, 피크 RAM 사용량, 평균 추론 지연, 전처리 모드, 실패 사례 샘플, 데이터셋 버전을 함께 기록해 재현 가능해야 한다.

#### 3. Rust 하이브리드 튜닝 루프: 메모리 플래너, 로컬 파인튜닝, WSP, 가중치 편집 엔진
- **메모리 플래너 (`sicu-tune::planner`)**:
  - 시스템 전체·가용 메모리를 OS API로 읽는다(macOS `hw.memsize`와 free+inactive 페이지, Linux `/proc/meminfo`와 cgroup 한도, Windows `GlobalMemoryStatusEx`; 외장 NVIDIA GPU는 `nvidia-smi`로 VRAM을 따로 본다).
  - 체크포인트 헤더만 읽어 파라미터 수, 은닉 크기, 레이어 수를 구하고, 모드별 피크를 `max(추론 피크, 학습 피크)`로 추정한다. 학습 피크에는 가중치, 그래디언트, AdamW 상태(2배), 활성화가 들어간다.
  - 예산 = 가용 메모리 − 안전 여유분(전체의 10% 또는 1GiB 중 큰 값). `--memory-budget-gb`로 덮어쓸 수 있다.
  - 전략: `auto`(맞는 가장 강한 파인튜닝 모드, 이어서 WSP), `finetune`(파인튜닝만), `wsp`(WSP만). 포인터 헤드 모델(`VLX-Decide`)처럼 파인튜닝 경로가 지원하지 않는 모델은 WSP로 간다.
  - 실행 중 OOM(할당 실패, 패닉 포함), 예산 초과(RSS 감시), 손실 발산은 다음 모드로 강등하고, 그 외 오류는 숨기지 않고 그대로 실패시킨다.
- **로컬 파인튜닝 (`sicu-tune::finetune`)**:
  - Python과 PyTorch 없이 `candle`로 결정 꼬리(마지막 레이어 MLP, 최종 RMSNorm, 코드 리드아웃)를 학습한다. 꼬리 입력은 평가 중 엔진이 캡처한 마지막 토큰 잔차이며, 리플리카 로짓은 엔진 출력과 `max_abs_diff < 1e-3`으로 일치해야 한다.
  - 모드: full(꼬리 전체), LoRA(gate/up/down/리드아웃 어댑터를 학습 후 병합), head(리드아웃만). 손실은 후보 수로 마스킹한 교차 엔트로피, 옵티마이저는 AdamW.
  - 학습 결과는 텐서 업데이트로만 기록되어 WSP 편집과 같은 기록기, 같은 가드를 거친다.
- `Awesome-Weight-Space-Programming`의 피드백 루프(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)를 참고해, 에이전트가 가중치 텐서 통계(노름, 스펙트럼, 활성화 프로빙)를 조회하고 가중치를 직접 수정하는 파이프라인을 Rust로 구현한다.
- 상용 AI 에이전트(Claude, Codex, Antigravity, Grok)는 공통 어댑터를 통해 연결하며, 가중치 수정은 **선언적 Weight-Edit IR(레이어/텐서 단위 스케일링, 저랭크 델타, 프로젝션, 프루닝, 리드아웃 보정 등)** 또는 샌드박스 편집 프로그램으로 생성해 Rust 엔진이 메모리 효율적으로 `safetensors`에 적용한다.
- 수정 시 전체 모델을 메모리에 중복 복사하지 않고 변경 대상 텐서만 레이어 단위로 스트리밍 기록(copy-on-write 체크포인트)해 디스크와 RAM 사용을 최소화한다.
- 파인튜닝 업데이트와 WSP 편집은 하나의 편집(`CheckpointEdit`)으로 합쳐 원본 베이스에서 한 번의 스트리밍 패스로 기록한다. 기록된 BF16 값이 NaN/Inf면 체크포인트를 버린다.
- 각 반복 회차마다 방법(`finetune:<mode>` 또는 `wsp`), 실패 패턴 요약, Weight-Edit 명세 또는 학습 손실, 탐색용 5종 전후 점수, 홀드아웃 검증 점수, 채택 또는 롤백 여부를 실험 로그(`sicu-tune-report/1`)에 남긴다. 리포트에는 플래너 계획과 시도한 모드별 결과가 함께 들어간다.

#### 4. 허깅페이스 표준 패키징, 생태계 호환성, 직접 업로드 (`model_publish`)
- **표준 `safetensors` 스키마 무결성 유지**: Rust 튜닝 엔진(파인튜닝, WSP)이 저장하는 `model.safetensors`는 원본 베이스 모델과 텐서 키 이름, shape, dtype이 100% 일치해야 하며 패키징 전에 자동 검증한다.
- **Python(`transformers`) 및 Rust(`candle`) 양방향 호환 패키징**:
  - 별도의 파이썬 코드를 새로 작성하지 않고, 원본 Apache 2.0 저장소(`vllm-sr/d3.1-nano`)의 `config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`를 그대로 포함해 패키징하고 튜닝된 `model.safetensors`와 자동 생성된 `README.md`(모델 카드, 베이스 대비 벤치마크 8종 비교표, 튜닝 방법(파인튜닝 모드, WSP) 변경 요약, 사용 예시)만 교체한다.
  - 업로드된 모델은 외부 Python 사용자가 `AutoModel.from_pretrained("<user>/<model-name>", trust_remote_code=True)`로 즉시 사용할 수 있어야 하며, 동시에 본 프로젝트의 Rust(`candle`) 바이너리에서도 변환 없이 바로 로드되어야 한다.
- **라이선스 컴플라이언스 사전 검증**:
  - `vllm-sr/d3.1-nano` 파생 모델: 순수 `Apache 2.0`으로 패키징하며 원본 `LICENSE`, `NOTICE`(Qwen3.5-2B, d3-turbo/ultra, Base Labs MIT 고지 포함), 수정 고지 파일 포함을 검증한다.
  - `omlab/VLX-Decide-1.0-2B` 파생 모델: `omai-1.0`과 `NOTICE` 유지 여부를 검사하고 순수 `Apache 2.0` 오표기를 차단한다.
- **허깅페이스 허브 직접 업로드**:
  - Rust CLI의 `model_publish`에서 `HF_TOKEN` 인증, 리포지토리 생성, 대용량 `safetensors` 업로드(LFS/Xet 프로토콜), 사전 드라이런(`--dry-run`)을 지원한다.

### [Phase 2: 후속 서비스 확장]

#### 5. Rust 단일 바이너리 MCP 서버 및 고수준 작업 위임
- 표준 MCP 서버를 `stdio`(macOS와 Windows 로컬 에이전트 직접 연결) 및 로컬 `HTTP/SSE` 모드로 제공한다.
- 핵심 툴:
  - `cu_run_task` *(토큰 절감 핵심)*: 상용 AI로부터 하위 Computer-Use 작업을 통째로 위임받아 로컬 2B 모델 루프로 연속 수행하고, 막히는 스텝만 Fallback 또는 결과 반환
  - `cu_decide`, `cu_record_trace`, `bench_eval`, `tune_plan`, `tune_run`, `tune_status`, `tune_apply`, `tune_rollback`, `wsp_inspect`, `model_publish` (이전 이름 `wsp_status`, `wsp_apply`, `wsp_rollback`도 호출은 받는다)
- 실화면에서 `cu_run_task`, `cu_choose_action`, `cu_decide`, `cu_decide_batch`가 대상을 고를 때는 현재 화면 이미지, 지시, 순서가 있는 후보 목록을 함께 넣는다. 요소 이름을 후보 설명에 포함하고, 확대 검증에는 같은 이미지에서 잘라낸 후보 영역을 넣는다. 이미지가 없으면 `image_unavailable`로 조작을 보류한다. 낮은 점수나 증거 부족에도 조작을 보류한다. 오프라인 측정은 `diagnostic: true`로 기존 판단 경로를 호출할 수 있다. `cu_rank`, `cu_verify`, 벤치마크 명령, 명시적 시뮬레이션은 기존 입력을 받는다.
- 드라이버는 `{"op":"observe","image":true}` 한 응답에 이미지와 후보를 묶는다. 실행 직전에 다시 관찰해 화면 식별자, 후보나 픽셀이 달라졌으면 `screen_changed`를 반환한다.
- 공개 체크포인트의 후보 선택 헤드는 후보별 점수를 낸다. 서버는 점수와 선택된 후보의 0부터 시작하는 인덱스를 반환한다. 후보 박스는 캡처 왼쪽 위를 원점으로 한 0~1000 범위의 `[x1,y1,x2,y2]`다. 좌표를 반환하는 선택 경로의 클릭점은 박스 중심이다. `cu_locate`는 확대 영역에서 선택한 박스와 중심을 원본 이미지 좌표로 환산해 정수로 반올림한다. `cu_run_task`는 요소 핸들과 현재 캡처에 묶인 좌표로 조작한다.
- `cu_capture {}`가 현재 드라이버 이미지와 30초 동안 유효한 `capture_id`를 반환한다. `cu_locate`와 `cu_choose_action`은 판단 결과만 반환한다. 각 좌표 단계는 실행 전에 화면을 다시 읽어 캡처의 창, 범위, 이미지 및 관찰이 바뀌었는지 확인한다. 검출 결과의 `act=false`, 낮은 신뢰도, 위험하거나 민감한 대상, 권한 부족은 각 사유와 함께 반환한다.
- 예시로 `cu_run_task {"goal":"결과 탐색","steps":[{"instruction":"결과 패널","capture_id":"CAPTURE_ID","target":{"point":[710,600]},"action":{"type":"scroll","direction":"down","amount":0.5},"expect":"다음 결과"}]}`를 호출한다. `target.bbox`만 주면 중앙을 사용한다. `drag`는 `action.to`에 도착 대상의 `instruction`과 `target`을 받는다. `type`은 `text`를, `press_key`는 `key`를 받는다.
- 좌표 조작의 실행과 화면 검증 결과를 단계별로 반환한다. 입력란 포커스를 확인한 뒤 타이핑한다. 취소된 요청에서 시작한 동작은 눌린 버튼과 키를 해제하고 다음 입력을 중단한다. 실행 여부가 불분명하면 자동 재실행하지 않는다. 좌표 작업의 입력 문자열, 스크린샷과 판단 내용은 로그와 학습 기록에 저장하지 않는다.
- 공통 드라이버 계약은 `observe_coordinates`와 `act_at`이다. macOS는 명시적으로 허용한 전경 창에서 단일 클릭, 더블클릭, 우클릭, 포커스를 확인한 타이핑과 편집 키 조합, 패널 스크롤, 같은 창 안의 드래그를 지원한다. Windows와 Linux 내장 드라이버는 좌표 요청에 `unsupported`를 반환한다. 공개 MCP 검증에는 모의 캡처와 드라이버를 썼고, macOS 입력은 격리된 AppKit 창에서 확인했다. Windows와 Linux는 교차 컴파일을 확인했다.
- 화면 드라이버는 `sicu-desktop`이다. macOS는 손쉬운 사용으로 누르고, 앱이 앞으로 오면 이전 앱으로 포커스를 돌려준다. Windows UI Automation과 Linux AT-SPI는 트리를 읽고 진단을 반환하며, 포커스를 가져갈 수 있는 동작은 러너에서 확인되기 전에는 이유와 함께 거절한다. 권한이 없으면 `cu_status`가 켤 설정을 말한다.

#### 6. 로컬 우선 라우팅, 상용 Fallback, 주기적 하이브리드 자가개선 루프
- Fallback 트리거: 그 절차와 체크포인트에 대해 `val`에서 정한 게이트(없으면 Top-1 `0.90`, 마진 `0.30`), 예/아니오 증거 한계, 실행 실패 및 화면 무변화, 위험 단어 목록 또는 모델의 위험 질문, 로컬 추론 런타임 오류(OOM 등). 데모(키워드) 경로만 예전 값 `0.70` / `0.15`를 쓴다.
- `--collect-local-images`를 켠 경우에만 학습용 이미지를 보관한다. 드라이버가 민감 픽셀이 없다고 확인해 `learning_regions`로 전달한 영역만 남기고 나머지를 가린다. 판단할 수 없는 화면과 정답 박스의 픽셀이 남지 않는 이미지는 제외한다. 기본 데스크톱 드라이버는 임의 창의 픽셀이 안전한지 분류할 수 없어 보관 가능 영역을 보고하지 않는다.
- 실제 드라이버의 클릭으로 단계의 `expect`가 처음 나타나면 `traces.jsonl`에 지시와 화면 상태, 순서가 고정된 후보 이름과 박스, 정답 인덱스, 드라이버 출처, 조작 전 가림 처리한 PNG를 한 줄에 기록한다. PNG는 `visual.png_base64`에, 박스와 이름은 `visual.boxes`와 `options`에 후보 순서대로 넣는다. `verified_click.option_index`는 이 순서의 0부터 시작하는 정답 인덱스이고, `verified_click.driver`에는 `external`을 쓴다. PNG의 긴 변은 최대 320픽셀이다. 기존 마스킹과 민감 화면 제외를 적용한다. 이미지 없는 기존 기록과 호출자 보고는 읽을 수 있으며 시각 학습에서는 제외한다. 적격 기록에 기존 중복 및 충돌 검사, 30일 만료와 삭제를 적용한다.
- 수동 또는 예약 실행에서는 같은 상태 디렉터리를 쓰는 MCP 서버에서 `tune_run`에 `{"local":true,"min_examples":50,"activate":true}`를 전달한다. 수집을 켠 서버에 `--local-tune-auto`를 붙이면 적격 신규 사례 50건부터 실행한다. `--local-tune-auto 100`으로 건수를 바꾸고, 옵션을 빼면 자동 실행을 끈다. `tune_status`의 `pending_local_examples`, `last_local_run`, `active`에서 결과를 확인한다. `cu_trace_purge`에 `{"all":true}`를 전달하면 저장된 트레이스와 처리 기록을 삭제한다. 이미 학습한 체크포인트와 클릭 재생에 쓰는 `experience.json`은 별도로 관리한다.
- 검증 사례는 메모리 플래너가 고른 Rust 계층 LoRA의 입력으로만 쓴다. 현재 체크포인트 대비 독립 공개 벤치마크 `val`, 홀드아웃, 지시문 바꿔치기 검사를 통과하면 요청에 따라 로컬 `safetensors` 체크포인트를 채택한다. 검증에 실패하면 현재 체크포인트를 계속 쓴다. 공개 허브에 업로드하는 단계는 없다.
- 서버 실행과 재현 명령은 [README의 로컬 학습 절](../../README.md#train-from-verified-desktop-clicks)을 따른다.

---

### 스크린샷 단독 검출기 평가

검출기는 화면 픽셀만 받아 최대 48개의 박스를 반환한다. 학습과 체크포인트 선발에는 2B 선택기, 지시문, 접근성 트리, DOM, OCR 정답 힌트를 사용하지 않는다. 개발 세트에서 IoU 0.5 Recall@48, 평균 최고 IoU, 추론 지연 순서로 비교한다. 정답은 예측 파일을 봉인한 뒤 채점할 때 결합한다. 부동소수점 중심 적중과 실제 반올림한 픽셀 좌표 적중을 따로 집계한다.

### 과거 영어 웹 화면 통합 실험 (WCD-90)

검출기는 원본 화면 픽셀에서 왼쪽 위를 원점으로 한 0~1000 좌표의 박스와 신뢰도를 반환한다. 공개 BF16 2B 모델은 화면, 영어 지시와 최대 48개 후보를 받아 하나를 선택한다. 운영 좌표 변환으로 얻은 박스 중심을 원본 화면 픽셀로 반올림해 채점한다. 보류한 점도 채점하며 실험은 OS 입력을 보내지 않는다.

Rust/Candle 학습기는 부분 주석, 확인한 양성 박스, 근거와 출처가 있는 배경, 무시 영역을 구분한다. 경계 후보 보정 방식과 전체 화면 검출 방식을 같은 노출 예산에서 비교한다. 데이터와 모델 지문, 노출 순서와 AdamW 상태를 보관한다. 공개 모델과 별도 경로에 체크포인트를 저장한다.

개발 세트에서 조건별 세 시드의 중앙 적중률로 대표 모델을 고른다. 독립 시험에서는 고정한 모델 하나와 Tile을 같은 화면에서 비교한다. 예측 파일을 닫은 뒤 정답을 결합한다. 사이트 단위로 10,000회 복원 추출한 95% 신뢰구간의 하한이 0보다 크고 적중률 차이가 +5%p 이상일 때 교체 후보로 추천한다. 시험 규모가 부족하면 채택 판단을 유보한다.

## 범위에서 제외할 것

- 모델 양자화(INT8/INT4, GGUF, ONNX 변환 등) 파이프라인 (1차 버전은 원본 BF16/FP16/FP32 `safetensors` 가중치로 검증하고 양자화는 후속 단계에서 검토)
- 대규모 멀티노드 GPU 클러스터 기반 사전학습(Pre-training)과 분산 학습. 단일 머신 로컬 파인튜닝(full, LoRA, head)은 범위에 포함한다.
- 비전 인코더와 디코더 전 레이어를 학습하는 전체 모델 파인튜닝(1차 파인튜닝 범위는 결정 꼬리)
- 멀티테넌트 클라우드 SaaS 운영 및 사용자 화면과 트레이스 데이터의 외부 서버 자동 업로드
- 모바일 OS(Android, iOS) 네이티브 제어 드라이버 및 모바일 전용 벤치마크(1차 범위는 macOS와 Windows 데스크톱 및 웹 Computer Use에 집중)
- `omai-1.0` 기반 파생 가중치에 대한 임의의 Apache 2.0 재라이선스
- 상용 AI 모델 자체의 가중치 수정(상용 모델은 WSP 에이전트 및 Fallback 추론 용도로만 사용)
- 클라우드 GPU 임대나 원격 학습 서버로 학습 데이터를 보내는 기능

---

## 예외 상황과 주의점

1. **로컬 메모리 압박 및 OOM 방지 (최우선 비기능 요구사항)**:
   - 2.21B BF16 모델은 ~4.4GB를 차지하므로 가중치를 이중 로딩하거나 대형 이미지 텐서를 누적하면 16GB RAM 노트북에서 즉시 스왑이나 OOM이 발생한다.
   - `safetensors` mmap zero-copy 로딩, 배치 크기 1 기본값, 추론 후 버퍼 즉시 재사용, 레이어 단위 스트리밍 가중치 편집을 강제하고 벤치마크 리포트마다 피크 RSS 메모리를 기록한다.
   - 파인튜닝은 학습 상태(그래디언트, AdamW 2배) 때문에 추론보다 메모리를 더 쓸 수 있다. 플래너는 시작 전에 맞지 않는 모드를 건너뛰고, 학습 중에도 매 스텝 RSS를 예산과 비교해 넘으면 즉시 멈추고 다음 모드로 강등한다. 다른 앱이 메모리를 쓰고 있어도 사용자의 컴퓨터를 스왑으로 몰지 않는 것이 우선이다.
   - 2B 모델에서는 결정 꼬리만 학습하므로 추론 피크(추정 약 6.9GiB)가 학습 피크보다 크다. 큰 모델이나 넓은 학습 범위에서는 반대가 될 수 있으므로 추정식은 둘 중 큰 값을 쓴다.
2. **Rust `candle` 모델 구현 정합성 (`vllm-sr/d3.1-nano`)**:
   - PyTorch 원본 `modeling_d3.py` 대비 수치 오차가 발생하면 벤치마크와 WSP 결과가 왜곡된다.
   - 구현 초기 단계에서 동일 입력(텍스트 + 이미지)에 대한 PyTorch 레퍼런스 출력과 Rust `candle` 출력의 확률 분포 오차(예: `max_abs_diff < 1e-3`)를 자동 검증하는 패리티 테스트를 필수화한다.
3. **허깅페이스 업로드 및 생태계 호환성 깨짐 방지**:
   - WSP 편집 중 텐서 키 누락, dtype 변경, 메타데이터(`__metadata__`) 손상이 생기면 Python `transformers` 로드가 실패할 수 있다.
   - `model_publish`는 업로드 전에 `safetensors` 스키마 일치, 필수 파일(`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`, `README.md`) 존재 여부, 대용량 업로드 재시도 및 무결성 해시를 검증한다.
4. **가중치 손상, 발산(NaN/Inf), 벤치마크 과적합 및 Catastrophic Forgetting**:
   - 가중치 수정(파인튜닝 결과, WSP 편집)은 항상 격리된 copy-on-write 체크포인트에서 실행한다.
   - 파인튜닝 손실이 NaN/Inf가 되면 그 모드를 발산으로 기록하고 다음 모드로 내려간다. 학습 정확도가 올라도 `val` 게이트를 통과하지 못하면 채택하지 않는다(학습 데이터 과적합 방지).
   - 파인튜닝 결과는 원본 dtype(BF16)으로 반올림되어 저장된다. 게이트는 반올림 후 실제로 기록된 체크포인트를 평가한다.
   - 추론 출력에 `NaN`이나 `Inf`가 발생하거나, 탐색용 5종에만 과적합되어 홀드아웃 3종(UI-Vision, VenusBench-GD, OmniAct) 점수가 하락하면 즉시 폐기하고 직전 안정 버전으로 롤백한다.
5. **Set-of-Marks 오버레이 가림 및 해상도 손실 (`d3.1-nano`)**:
   - ScreenSpot-Pro나 UI-Vision 같은 고밀도 화면에서 라벨 박스가 텍스트를 가리거나 해상도 축소로 좌표 정밀도가 떨어질 수 있다.
   - 라벨 폰트 크기와 투명도 자동 조절, 후보 수 상한 관리, 고밀도 화면 영역 크롭(2단계 줌인) 전략을 어댑터 옵션으로 제공한다.
6. **macOS/Windows OS 특이점 및 상용 AI 비용/라이선스 리스크**:
   - macOS Retina(2x)와 Windows DPI 배율(125% 이상) 좌표 변환 테스트와 Windows UTF-8 강제를 필수화한다.
   - 튜닝 루프에는 최대 반복 횟수, 파인튜닝 에포크 상한, 최대 실행 시간, 상용 API 비용 상한(Budget Cap)을 필수 설정으로 둔다.
   - `model_publish`에서 베이스 모델 계보를 자동 검사해 `d3.1-nano` 파생 모델의 `NOTICE` 누락이나 `VLX-Decide-1.0-2B` 파생 모델의 Apache 2.0 오표기를 사전 차단한다.
7. **프라이버시 및 민감 정보 노출 (Phase 2)**:
   - 로컬 화면 트레이스 수집 시 기본 제외 앱/도메인 목록, PII 마스킹, 보관 기간(TTL), 원클릭 전체 삭제 기능을 제공한다.

---

## 완료 기준

### Phase 1 (필수 완료 기준)
- [ ] Rust(`candle`) 기반 `vllm-sr/d3.1-nano` 네이티브 추론 엔진이 `safetensors` mmap zero-copy로 로드되어 PyTorch 레퍼런스 대비 확률 분포 패리티(`max_abs_diff < 1e-3`)를 통과하고, GPU 없는 CPU-only(macOS, Windows)와 가속 환경(macOS Metal, Windows CUDA)에서 Python 없이 동작한다.
- [ ] 단일 포워드 패스 추론 및 레이어 스트리밍 가중치 편집 시 피크 RSS 메모리가 계측되며, 16GB RAM 로컬 머신에서 메모리 초과 없이 실행된다.
- [ ] 공식 퍼블릭 Computer-Use 벤치마크 8종(탐색용 5종: ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G, Multimodal-Mind2Web, GUI-360° / 홀드아웃 3종: UI-Vision, VenusBench-GD, OmniAct) 평가 하네스가 구현되어 `vllm-sr/d3.1-nano`와 `omlab/VLX-Decide-1.0-2B`의 베이스라인 비교 리포트가 재현 가능하게 산출된다.
- [ ] 메모리 플래너가 시스템 전체·가용 메모리와 체크포인트 헤더로 모드별 피크를 추정해 full > LoRA > head > WSP 순으로 맞는 모드를 고르고, 실행 중 OOM이나 발산 시 다음 모드로 강등하며, 결정을 영어 로그로 남긴다(`sicu tune --strategy auto --dry-run`, 플래너 단위 테스트).
- [ ] 순수 Rust 로컬 파인튜닝(full, LoRA, head)이 작은 모델에서 손실을 낮추고, 결과가 WSP와 같은 홀드아웃 게이트, NaN/Inf 가드, copy-on-write 기록기를 거쳐 채택 또는 롤백된다(스모크 테스트).
- [ ] 실제 `vllm-sr/d3.1-nano`와 벤치마크 8종에서 파인튜닝 경로를 실행해 v1(WSP 단독) 대비 점수를 리포트로 남긴다. 측정 전에는 점수를 주장하지 않는다.
- [ ] Claude, Codex, Antigravity, Grok 중 최소 1개 이상 상용 AI 에이전트를 연결한 Rust 하이브리드 튜닝 루프가 `vllm-sr/d3.1-nano`에서 실행되어, 탐색용 5종 평균 점수를 베이스라인 대비 유의미하게 끌어올리고 홀드아웃 3종에서도 과적합 회귀 없이 일반화 향상을 검증한다.
- [ ] 가중치 수정(파인튜닝, WSP)의 copy-on-write 실행, `NaN`/`Inf` 감지, 점수 하락 시 자동 롤백 및 실험 로그 기록이 정상 동작한다.
- [ ] macOS Retina(HiDPI)와 Windows DPI 배율 환경에서 정규화 좌표 변환이 오차 없이 일치한다.
- [ ] `model_publish`가 `d3.1-nano` 파생 모델의 `safetensors` 스키마 무결성과 원본 호환 파일(`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`), 순수 `Apache 2.0` `LICENSE`/`NOTICE`, 벤치마크 8종 모델 카드를 검증하고 허깅페이스 허브 업로드(및 `--dry-run`)를 수행하며, 업로드된 모델이 Python `transformers`와 Rust `candle` 양쪽에서 정상 로드된다. `VLX-Decide-1.0-2B` 파생 모델에 대한 순수 Apache 2.0 오표기는 차단한다.
- [ ] `CLAUDE.md`의 `<!-- preconquer:prd:start -->` ~ `<!-- preconquer:prd:end -->` 구역에 `docs/prd/weight-space-programming-for-computer-use-decision-models.md` 참조가 유지되어 있다.

### Phase 2 (후속 확장 기준)
- [ ] 단일 Rust 바이너리 MCP 서버(`stdio` 및 로컬 `HTTP/SSE`)가 macOS와 Windows에서 기동되고, 고수준 위임 툴(`cu_run_task`)과 관리 툴(`cu_decide`, `cu_record_trace`, `bench_eval`, `tune_plan`, `tune_run`, `tune_status`, `tune_apply`, `tune_rollback`, `model_publish`)이 정상 호출된다.
- [x] `cu_run_task`가 로컬 우선으로 연속 스텝을 0토큰 실행하다가 저신뢰, 실행 실패, 또는 런타임 오류 시에만 상용 모델 Fallback으로 전환되고, 프라이버시 필터링된 트레이스 저장과 추정 절감 토큰 집계가 동작한다.
- [x] 검증된 클릭 누적 또는 MCP 예약 호출로 CLI와 같은 메모리 플래너의 계층 LoRA를 실행한다. 독립 검증을 통과하면 `safetensors` 체크포인트를 원자적으로 전환할 수 있고, 미달하면 현재 체크포인트를 유지한다.
