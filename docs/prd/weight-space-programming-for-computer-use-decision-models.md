# Weight-Space Programming for Computer-Use Decision Models

## 배경과 목표

### 배경
현재 Computer-Use 작업은 주로 macOS(MacBook)와 Windows 데스크톱 환경에서 이루어지며, 상당수 사용자는 전용 GPU가 없는 일반 노트북이나 PC를 사용한다. Claude, Codex, Antigravity, Grok 같은 대형 상용 AI 모델에 전적으로 의존하면 토큰 비용과 응답 지연이 크다. 반면 2B급 소형 Decision Model은 단일 포워드 패스로 동작해 GPU가 없는 일반 컴퓨터에서도 충분히 로컬 실행할 수 있지만, Computer-Use 벤치마크와 실제 GUI 작업에 특화되어 있지 않아 단독 사용 시 정확도가 떨어진다. 로컬 컴퓨터에 상시 올려두려면 런타임 오버헤드와 메모리 점유를 최소화해야 하므로, 전체 시스템을 **Rust 기반의 메모리 효율적인 단일 네이티브 구조**로 설계한다.

### 목표 및 단계별 우선순위

#### Phase 1 (최우선 집중 목표): Rust 기반 WSP 엔진으로 Computer-Use 벤치마크 10종 점수 극대화 및 Apache 2.0 모델 공개
1. **Computer-Use 벤치마크 10종 성능 향상 집중**: [Awesome-Weight-Space-Programming](https://github.com/Boom5426/Awesome-Weight-Space-Programming)의 방법론(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)을 참조해, 상용 AI 에이전트(Claude, Codex, Antigravity, Grok)가 로컬 2B Decision Model의 가중치를 직접 검사하고 수정하며 **공식 퍼블릭 Computer-Use 벤치마크 10종**의 점수를 반복적으로 끌어올린다.
2. **Rust 기반 메모리 효율 아키텍처**:
   - 로컬 추론 엔진(`candle` 기반 순수 Rust `safetensors` 추론), 시각 전처리(Set-of-Marks), 벤치마크 평가 하네스, WSP 오케스트레이터와 가중치 편집기를 **모두 Rust 기반**으로 구축한다.
   - `safetensors` zero-copy 메모리 매핑(mmap), 가중치 복제 최소화, 단일 포워드 패스 중간 버퍼 재사용을 통해 일반 노트북(RAM 16GB 이하, GPU 없는 CPU-only 포함)에서도 스왑 없이 안정적으로 상주할 수 있는 메모리 효율을 달성한다.
3. **듀얼 트랙 베이스 모델 및 라이선스 정책**:
   - **1차 메인 배포 타깃(순수 Apache 2.0)**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)(`Qwen/Qwen3.5-2B` 기반 2.21B 멀티모달 Decision Model, 순수 `Apache 2.0` 라이선스)를 메인 베이스 모델로 채택한다. 커스텀 리드아웃이 간결(`modeling_d3.py` 322줄)하고 표준 `safetensors`를 사용하므로 Rust `candle` 네이티브 추론으로 직접 구현한다. 네이티브 `bbox` 스키마가 없으므로 Rust 어댑터에서 Set-of-Marks 오버레이와 정규화 좌표 직렬화를 전처리로 제공한다. WSP 튜닝을 마친 가중치는 원본 `LICENSE`, `NOTICE`, 수정 고지, 호환 설정 파일과 함께 패키징해 매출 제한 없는 순수 **Apache 2.0** 라이선스로 허깅페이스에 새 모델명으로 직접 업로드한다.
   - **성능 비교 베이스라인**: 로컬에 확보한 [`omlab/VLX-Decide-1.0-2B`](https://huggingface.co/omlab/VLX-Decide-1.0-2B)(2.21B, 네이티브 `bbox`, `point`, `marks`, `media` 지원, `OmAI Model License v1.0 / omai-1.0`)를 성능 상한 비교 베이스라인으로 유지한다. `omai-1.0`은 연 매출 US $10M 미만 상용 이용이 가능하나 파생 가중치에 제5조가 승계되므로 순수 `Apache 2.0`으로 재라이선스하지 않는다.
   - **프로젝트 코드 라이선스**: 본 프로젝트에서 새로 작성하는 모든 Rust 코드는 **Apache 2.0**으로 배포한다.
4. **macOS(MacBook)와 Windows(GPU 없는 CPU-only 포함) 네이티브 실행**:
   - Python 환경이나 Linux 전용 커널 빌드 없이 macOS(Apple Silicon Metal 및 CPU-only)와 Windows(CUDA 및 CPU-only)에서 단일 Rust 바이너리로 설치하고 바로 실행할 수 있어야 한다.

#### Phase 2 (후속 확장): Rust 단일 바이너리 MCP 서버 및 로컬 우선 + 상용 Fallback 자가개선 루프
- Phase 1에서 벤치마크 성능이 입증된 로컬 모델과 Rust 추론 엔진을 그대로 감싸 표준 **MCP(Model Context Protocol) 서버**로 제공한다.
- 매 스텝 상용 AI를 왕복해 토큰이 낭비되는 것을 막기 위해, 상용 AI가 하위 Computer-Use 작업 전체를 로컬 루프에 넘기는 **고수준 위임 툴(`cu_run_task`)**을 중심으로 제공한다.
- 로컬 모델이 0토큰으로 연속 실행하다가 저신뢰나 실행 실패 시에만 상용 모델(Claude, Codex, Antigravity, Grok)로 Fallback하고, 성공 트레이스를 축적해 주기적으로 WSP 자가개선을 수행한다.

---

## 사용자 흐름

### 흐름 1 (Phase 1 핵심): Rust CLI로 공식 벤치마크 10종 베이스라인 측정, WSP 반복 튜닝, 허깅페이스 업로드
1. 사용자가 Rust CLI에서 메인 모델(`vllm-sr/d3.1-nano`)과 비교 베이스라인(`omlab/VLX-Decide-1.0-2B`), 그리고 WSP 에이전트 백엔드(Claude, Codex, Antigravity, Grok 중 선택)를 설정한다.
2. 공식 퍼블릭 Computer-Use 벤치마크 10종에서 베이스라인 점수와 실패 사례 리포트를 산출한다.
3. WSP 루프를 실행하면 상용 AI 에이전트가 **WSP 탐색용 벤치마크 5종**의 경량 서브셋을 기준으로 `실패 사례 분석 → 가중치 검사 및 Weight-Edit 명세/스크립트 생성 → Rust 샌드박스에서 safetensors 직접 편집 → 재평가`를 반복한다.
4. 탐색용 점수가 오르고 회귀가 없는 후보 체크포인트를 **일반화 및 최종 검증용 벤치마크 5종(홀드아웃)**으로 교차 검증해 과적합 없는 체크포인트만 채택하며, 하락하거나 오류가 난 시도는 즉시 롤백한다.
5. 목표 성능에 도달하면 `model_publish`로 `safetensors` 스키마 무결성, 원본 호환 파일(`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`), `LICENSE`, `NOTICE`, 벤치마크 10종 비교표가 담긴 `README.md`를 검증한 뒤 허깅페이스 허브에 새 모델명으로 직접 업로드한다(`d3.1-nano` 파생 모델은 순수 Apache 2.0으로 공개).

### 흐름 2 (Phase 2 확장): Rust 단일 바이너리 MCP 서버 기반 로컬 우선 Computer-Use 및 주기적 WSP
1. 사용자가 macOS 또는 Windows의 MCP 호환 클라이언트(Claude, Codex, Antigravity, Grok 등)에 본 프로젝트의 Rust MCP 바이너리를 등록한다.
2. 상용 AI가 `cu_run_task`로 하위 Computer-Use 작업을 위임하면, 로컬 Rust 런타임이 화면 캡처, 후보 UI 추출, 로컬 2B 모델 추론, OS 액션을 상용 AI 호출 없이(0토큰) 연속 수행한다.
3. 저신뢰, 실행 실패, 또는 런타임 오류가 발생한 스텝에서만 상용 모델로 Fallback하고, 성공 트레이스를 민감 정보 필터링 후 로컬 SQLite에 저장한다.
4. 트레이스가 임계 건수(기본 50건) 쌓이거나 예약 스케줄이 도래하면 주기적 WSP를 실행해 퍼블릭 벤치마크 회귀 없음 검증 통과 시 `safetensors` 체크포인트를 원자적으로 핫스왑한다.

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
  - 벤치마크 10종 성능 상한 비교를 위한 선택적 어댑터(Rust 네이티브 또는 외부 CUDA 워커 브리지)를 지원한다.

#### 2. 공식 퍼블릭 Computer-Use 벤치마크 10종 평가 하네스 (Rust)
- 아래 10개 공식 퍼블릭 벤치마크를 Rust 평가 하네스로 통합하고, **WSP 탐색용(5종)**과 **일반화 및 최종 검증용 홀드아웃(5종)**으로 분리 운영해 과적합을 방지한다.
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
- **실제 실행 환경 End-to-End 검증 (2종)**:
  9. **OSWorld (OSWorld-Verified)** *(최종 릴리스 검증용)*: 실제 데스크톱 OS 멀티앱 워크플로 태스크 완료율
  10. **VisualWebArena** *(최종 릴리스 검증용)*: 이미지와 텍스트가 결합된 실제 웹 환경(쇼핑, 포럼, 관리 도구) 태스크 완료율
- 모든 평가는 시드, 모델 체크포인트 해시, 피크 RAM 사용량, 평균 추론 지연, 전처리 모드, 실패 사례 샘플, 데이터셋 버전을 함께 기록해 재현 가능해야 한다.

#### 3. Rust WSP 에이전트 튜닝 루프 및 가중치 편집 엔진
- `Awesome-Weight-Space-Programming`의 피드백 루프(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)를 참고해, 에이전트가 가중치 텐서 통계(노름, 스펙트럼, 활성화 프로빙)를 조회하고 가중치를 직접 수정하는 파이프라인을 Rust로 구현한다.
- 상용 AI 에이전트(Claude, Codex, Antigravity, Grok)는 공통 어댑터를 통해 연결하며, 가중치 수정은 **선언적 Weight-Edit IR(레이어/텐서 단위 스케일링, 저랭크 델타, 프로젝션, 프루닝, 리드아웃 보정 등)** 또는 샌드박스 편집 프로그램으로 생성해 Rust 엔진이 메모리 효율적으로 `safetensors`에 적용한다.
- 수정 시 전체 모델을 메모리에 중복 복사하지 않고 변경 대상 텐서만 레이어 단위로 스트리밍 기록(copy-on-write 체크포인트)해 디스크와 RAM 사용을 최소화한다.
- 각 반복 회차마다 실패 패턴 요약, Weight-Edit 명세, 탐색용 5종 전후 점수, 홀드아웃 검증 점수, 채택 또는 롤백 여부를 실험 로그에 남긴다.

#### 4. 허깅페이스 표준 패키징, 생태계 호환성, 직접 업로드 (`model_publish`)
- **표준 `safetensors` 스키마 무결성 유지**: Rust WSP 엔진이 저장하는 `model.safetensors`는 원본 베이스 모델과 텐서 키 이름, shape, dtype이 100% 일치해야 하며 패키징 전에 자동 검증한다.
- **Python(`transformers`) 및 Rust(`candle`) 양방향 호환 패키징**:
  - 별도의 파이썬 코드를 새로 작성하지 않고, 원본 Apache 2.0 저장소(`vllm-sr/d3.1-nano`)의 `config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`를 그대로 포함해 패키징하고 튜닝된 `model.safetensors`와 자동 생성된 `README.md`(모델 카드, 베이스 대비 벤치마크 10종 비교표, WSP 변경 요약, 사용 예시)만 교체한다.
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
  - `cu_decide`, `cu_record_trace`, `bench_eval`, `wsp_run`, `wsp_status`, `wsp_rollback`, `model_publish`
- macOS 접근성/화면 기록 권한과 Windows UI Automation(UIA) 권한 사전 진단을 Rust 네이티브 API로 제공한다.

#### 6. 로컬 우선 라우팅, 상용 Fallback, 주기적 WSP 자가개선 루프
- Fallback 트리거: Top-1 보정 확률 `< 0.70`, Top-1과 Top-2 마진 `< 0.15`, 액션 실행 실패 및 화면 무변화, 로컬 추론 런타임 오류(OOM 등).
- 상용 모델(Claude, Codex, Antigravity, Grok) Fallback 성공 트레이스를 비밀번호/결제 화면 제외 및 PII 마스킹 후 로컬 SQLite에 저장하고, 로컬 처리 비율과 추정 절감 토큰을 집계한다.
- 신규 트레이스 N건(기본 50건) 누적 또는 예약 스케줄 시 주기적 WSP를 실행해 퍼블릭 벤치마크 회귀 없음 검증을 통과한 체크포인트만 원자적으로 핫스왑한다.

---

## 범위에서 제외할 것

- 모델 양자화(INT8/INT4, GGUF, ONNX 변환 등) 파이프라인 (1차 버전은 원본 BF16/FP16/FP32 `safetensors` 가중치로 검증하고 양자화는 후속 단계에서 검토)
- 대규모 멀티노드 GPU 클러스터 기반 사전학습(Pre-training) 및 전통적 대규모 Gradient Descent 파인튜닝 파이프라인
- 멀티테넌트 클라우드 SaaS 운영 및 사용자 화면과 트레이스 데이터의 외부 서버 자동 업로드
- 모바일 OS(Android, iOS) 네이티브 제어 드라이버 및 모바일 전용 벤치마크(1차 범위는 macOS와 Windows 데스크톱 및 웹 Computer Use에 집중)
- `omai-1.0` 기반 파생 가중치에 대한 임의의 Apache 2.0 재라이선스
- 상용 AI 모델 자체의 가중치 수정(상용 모델은 WSP 에이전트 및 Fallback 추론 용도로만 사용)

---

## 예외 상황과 주의점

1. **로컬 메모리 압박 및 OOM 방지 (최우선 비기능 요구사항)**:
   - 2.21B BF16 모델은 ~4.4GB를 차지하므로 가중치를 이중 로딩하거나 대형 이미지 텐서를 누적하면 16GB RAM 노트북에서 즉시 스왑이나 OOM이 발생한다.
   - `safetensors` mmap zero-copy 로딩, 배치 크기 1 기본값, 추론 후 버퍼 즉시 재사용, 레이어 단위 스트리밍 가중치 편집을 강제하고 벤치마크 리포트마다 피크 RSS 메모리를 기록한다.
2. **Rust `candle` 모델 구현 정합성 (`vllm-sr/d3.1-nano`)**:
   - PyTorch 원본 `modeling_d3.py` 대비 수치 오차가 발생하면 벤치마크와 WSP 결과가 왜곡된다.
   - 구현 초기 단계에서 동일 입력(텍스트 + 이미지)에 대한 PyTorch 레퍼런스 출력과 Rust `candle` 출력의 확률 분포 오차(예: `max_abs_diff < 1e-3`)를 자동 검증하는 패리티 테스트를 필수화한다.
3. **허깅페이스 업로드 및 생태계 호환성 깨짐 방지**:
   - WSP 편집 중 텐서 키 누락, dtype 변경, 메타데이터(`__metadata__`) 손상이 생기면 Python `transformers` 로드가 실패할 수 있다.
   - `model_publish`는 업로드 전에 `safetensors` 스키마 일치, 필수 파일(`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`, `README.md`) 존재 여부, 대용량 업로드 재시도 및 무결성 해시를 검증한다.
4. **가중치 손상, 발산(NaN/Inf), 벤치마크 과적합 및 Catastrophic Forgetting**:
   - 가중치 수정은 항상 격리된 copy-on-write 체크포인트에서 실행한다.
   - 추론 출력에 `NaN`이나 `Inf`가 발생하거나, 탐색용 5종에만 과적합되어 홀드아웃 5종(UI-Vision, VenusBench-GD, OmniAct, OSWorld, VisualWebArena) 점수가 하락하면 즉시 폐기하고 직전 안정 버전으로 롤백한다.
5. **Set-of-Marks 오버레이 가림 및 해상도 손실 (`d3.1-nano`)**:
   - ScreenSpot-Pro나 UI-Vision 같은 고밀도 화면에서 라벨 박스가 텍스트를 가리거나 해상도 축소로 좌표 정밀도가 떨어질 수 있다.
   - 라벨 폰트 크기와 투명도 자동 조절, 후보 수 상한 관리, 고밀도 화면 영역 크롭(2단계 줌인) 전략을 어댑터 옵션으로 제공한다.
6. **macOS/Windows OS 특이점 및 상용 AI 비용/라이선스 리스크**:
   - macOS Retina(2x)와 Windows DPI 배율(125% 이상) 좌표 변환 테스트와 Windows UTF-8 강제를 필수화한다.
   - WSP 자동 루프에는 최대 반복 횟수, 최대 실행 시간, 상용 API 비용 상한(Budget Cap)을 필수 설정으로 둔다.
   - `model_publish`에서 베이스 모델 계보를 자동 검사해 `d3.1-nano` 파생 모델의 `NOTICE` 누락이나 `VLX-Decide-1.0-2B` 파생 모델의 Apache 2.0 오표기를 사전 차단한다.
7. **프라이버시 및 민감 정보 노출 (Phase 2)**:
   - 로컬 화면 트레이스 수집 시 기본 제외 앱/도메인 목록, PII 마스킹, 보관 기간(TTL), 원클릭 전체 삭제 기능을 제공한다.

---

## 완료 기준

### Phase 1 (필수 완료 기준)
- [ ] Rust(`candle`) 기반 `vllm-sr/d3.1-nano` 네이티브 추론 엔진이 `safetensors` mmap zero-copy로 로드되어 PyTorch 레퍼런스 대비 확률 분포 패리티(`max_abs_diff < 1e-3`)를 통과하고, GPU 없는 CPU-only(macOS, Windows)와 가속 환경(macOS Metal, Windows CUDA)에서 Python 없이 동작한다.
- [ ] 단일 포워드 패스 추론 및 레이어 스트리밍 가중치 편집 시 피크 RSS 메모리가 계측되며, 16GB RAM 로컬 머신에서 메모리 초과 없이 실행된다.
- [ ] 공식 퍼블릭 Computer-Use 벤치마크 10종(탐색용 5종: ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G, Multimodal-Mind2Web, GUI-360° / 홀드아웃 및 최종 검증용 5종: UI-Vision, VenusBench-GD, OmniAct, OSWorld-Verified, VisualWebArena) 평가 하네스가 구현되어 `vllm-sr/d3.1-nano`와 `omlab/VLX-Decide-1.0-2B`의 베이스라인 비교 리포트가 재현 가능하게 산출된다.
- [ ] Claude, Codex, Antigravity, Grok 중 최소 1개 이상 상용 AI 에이전트를 연결한 Rust WSP 튜닝 루프가 `vllm-sr/d3.1-nano`에서 실행되어, 탐색용 5종 평균 점수를 베이스라인 대비 유의미하게 끌어올리고 홀드아웃 5종에서도 과적합 회귀 없이 일반화 향상을 검증한다.
- [ ] 가중치 수정의 copy-on-write 실행, `NaN`/`Inf` 감지, 점수 하락 시 자동 롤백 및 실험 로그 기록이 정상 동작한다.
- [ ] macOS Retina(HiDPI)와 Windows DPI 배율 환경에서 정규화 좌표 변환이 오차 없이 일치한다.
- [ ] `model_publish`가 `d3.1-nano` 파생 모델의 `safetensors` 스키마 무결성과 원본 호환 파일(`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`), 순수 `Apache 2.0` `LICENSE`/`NOTICE`, 벤치마크 10종 모델 카드를 검증하고 허깅페이스 허브 업로드(및 `--dry-run`)를 수행하며, 업로드된 모델이 Python `transformers`와 Rust `candle` 양쪽에서 정상 로드된다. `VLX-Decide-1.0-2B` 파생 모델에 대한 순수 Apache 2.0 오표기는 차단한다.
- [ ] `CLAUDE.md`의 `<!-- preconquer:prd:start -->` ~ `<!-- preconquer:prd:end -->` 구역에 `docs/prd/weight-space-programming-for-computer-use-decision-models.md` 참조가 유지되어 있다.

### Phase 2 (후속 확장 기준)
- [ ] 단일 Rust 바이너리 MCP 서버(`stdio` 및 로컬 `HTTP/SSE`)가 macOS와 Windows에서 기동되고, 고수준 위임 툴(`cu_run_task`)과 관리 툴(`cu_decide`, `cu_record_trace`, `bench_eval`, `wsp_run`, `wsp_status`, `wsp_rollback`, `model_publish`)이 정상 호출된다.
- [ ] `cu_run_task`가 로컬 우선으로 연속 스텝을 0토큰 실행하다가 저신뢰, 실행 실패, 또는 런타임 오류 시에만 상용 모델 Fallback으로 전환되고, 프라이버시 필터링된 트레이스 저장과 추정 절감 토큰 집계가 동작한다.
- [ ] 누적 트레이스 기반 주기적 WSP 자가개선 루프가 검증 통과 시 `safetensors` 원자적 핫스왑, 미달 시 자동 롤백으로 동작한다.
