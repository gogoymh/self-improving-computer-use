# Weight-Space Programming for Computer-Use Decision Models

## 배경과 목표

### 배경
현재 Computer-Use 작업은 주로 macOS(MacBook)와 Windows 데스크톱 환경에서 이루어지며, 상당수 사용자는 전용 GPU가 없는 일반 노트북이나 PC를 사용한다. Claude, Codex, Antigravity, Grok 같은 대형 상용 AI 모델에 전적으로 의존하면 토큰 비용과 응답 지연이 크다. 반면 2B급 소형 Decision Model은 단일 포워드 패스로 동작해 GPU가 없는 일반 컴퓨터에서도 충분히 로컬 실행할 수 있지만, 일반적인 Computer-Use 환경과 사용자의 실제 데스크톱과 웹 작업 패턴에 특화되어 있지 않아 단독 사용 시 정확도가 떨어진다.

### 목표
1. **Weight-Space Programming(WSP) 기반 특화 모델 제작**: [Awesome-Weight-Space-Programming](https://github.com/Boom5426/Awesome-Weight-Space-Programming)의 방법론(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)을 참조해, 상용 AI 에이전트(Claude, Codex, Antigravity, Grok)가 실행 가능한 스크립트로 로컬 Decision Model의 가중치를 직접 검사하고 수정하며 벤치마크 피드백으로 반복 개선한다.
2. **GPU 없는 macOS(MacBook)와 Windows PC 우선 지원**:
   - 전용 GPU가 없는 일반 macOS와 Windows PC(CPU-only)에서도 2B 모델의 경량 추론(양자화 및 해상도 프로파일 포함)이 안정적으로 동작해야 하며, Apple Silicon MPS나 Windows NVIDIA CUDA GPU가 있으면 자동으로 가속한다.
   - 복잡한 Linux 전용 커널 빌드 없이 설치하고 바로 실행할 수 있어야 한다.
3. **듀얼 트랙 베이스 모델 및 라이선스 정책**:
   - **1차 메인 배포 타깃(순수 Apache 2.0)**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)(`Qwen/Qwen3.5-2B` 기반 2.21B 멀티모달 Decision Model, 순수 `Apache 2.0` 라이선스)를 메인 베이스 모델로 채택한다. `d3.1-nano`는 `flash-linear-attention`이 선택 사항이라 CPU-only, macOS MPS, Windows 환경 호환성이 높다. 네이티브 `bbox` 스키마가 없으므로 본 프로젝트의 어댑터 레이어에서 Set-of-Marks 오버레이와 정규화 좌표 직렬화를 전처리로 제공한다. WSP 튜닝을 마친 가중치는 원본 `LICENSE`, `NOTICE`, 수정 고지를 포함해 매출 제한 없는 순수 **Apache 2.0** 라이선스로 허깅페이스에 새 모델명으로 공개한다.
   - **성능 비교 및 선택적 고성능 어댑터**: 로컬에 확보한 [`omlab/VLX-Decide-1.0-2B`](https://huggingface.co/omlab/VLX-Decide-1.0-2B)(2.21B, 네이티브 `bbox`, `point`, `marks`, `media` 지원, `OmAI Model License v1.0 / omai-1.0`)를 성능 상한 비교 베이스라인과 CUDA 환경용 선택적 어댑터로 지원한다. `omai-1.0`은 연 매출 US $10M 미만 상용 이용이 가능하나 파생 가중치에 제5조가 승계되므로, `VLX-Decide-1.0-2B` 파생 가중치를 별도 배포할 때는 `omai-1.0` 조건을 준수하고 순수 `Apache 2.0`으로 오표기하지 않는다.
   - **프로젝트 코드 라이선스**: 본 프로젝트에서 새로 작성하는 WSP 튜닝 프레임워크, 평가 하네스, MCP 서버, 로컬 Fallback 런타임 코드는 모두 **Apache 2.0**으로 배포한다.
4. **로컬 우선 실행 + 상용 Fallback + 주기적 WSP 자가개선 루프**:
   - 일상 Computer-Use 작업은 로컬 Decision Model이 우선 처리해 상용 AI 토큰 소모를 줄인다.
   - 로컬 모델의 신뢰도가 낮거나 실행에 실패할 때만 상용 모델(Claude, Codex, Antigravity, Grok)로 자동 Fallback하고, 상용 모델이 성공한 작업 트레이스를 로컬에 저장한다.
   - 저장된 트레이스가 일정량 쌓이거나 예약된 유휴 시간이 되면 주기적으로 WSP를 실행해 로컬 모델을 자가 개선한다.
5. **MCP(Model Context Protocol) 서버화**:
   - 로컬 의사결정 추론, Fallback 라우팅, 트레이스 수집, 벤치마크 평가, WSP 실행과 롤백, 모델 패키징 기능을 모두 표준 MCP 서버로 제공해 macOS와 Windows의 Claude, Codex, Antigravity, Grok 등 MCP 호환 클라이언트에서 바로 연결해 쓸 수 있게 한다.

---

## 사용자 흐름

### 흐름 1: 초기 WSP 튜닝 및 퍼블릭 벤치마크 검증과 배포
1. 사용자가 메인 베이스 모델(`vllm-sr/d3.1-nano`) 또는 비교 모델(`omlab/VLX-Decide-1.0-2B`)과 WSP 에이전트 백엔드(Claude, Codex, Antigravity, Grok 중 선택)를 설정한다.
2. 공식 퍼블릭 Computer-Use 벤치마크 3종(ScreenSpot-v2/Pro, Multimodal-Mind2Web, OSWorld-G/OSWorld)에서 두 모델의 베이스라인 점수를 측정한다.
3. WSP 루프를 실행하면 상용 AI 에이전트가 `실패 사례 분석 → 가중치 검사 및 수정 Python 스크립트 작성과 실행 → 벤치마크 재평가`를 반복한다.
4. 점수가 오르고 회귀가 없는 체크포인트만 채택하며, 하락하거나 오류가 난 시도는 즉시 롤백한다.
5. 목표 성능에 도달하면 `model_publish`로 라이선스, `NOTICE`, 모델 카드를 자동 검증한 뒤 새 모델명으로 허깅페이스에 업로드한다(`d3.1-nano` 파생 모델은 순수 Apache 2.0으로 공개).

### 흐름 2: macOS와 Windows(GPU 유무 무관)에서 MCP 기반 로컬 우선 Computer-Use 및 상용 Fallback
1. 사용자가 MacBook(macOS) 또는 Windows PC의 MCP 호환 클라이언트(Claude, Codex, Antigravity, Grok 등)에 본 프로젝트의 MCP 서버를 등록한다.
2. 서버 기동 시 OS와 하드웨어(CPU-only, macOS MPS, Windows CUDA)를 자동 감지하고, GPU가 없는 환경에서는 경량 정밀도/양자화 프로파일(INT8/INT4 또는 BF16/FP32 CPU)과 스레드 수를 자동 설정해 `vllm-sr/d3.1-nano`를 로드한다.
3. Computer-Use 스텝마다 클라이언트가 `cu_decide` MCP 툴에 현재 화면(스크린샷과 상태), 지시문, 후보 UI 요소와 액션 목록(좌표, `bbox`, 라벨 포함)을 전달한다.
4. 모델 어댑터가 OS별 DPI 스케일링을 정규화하고 모델 형식에 맞게 전처리(예: `d3.1-nano`용 Set-of-Marks 오버레이 및 정규화 좌표 직렬화, `VLX-Decide`용 네이티브 `marks` 또는 `text` 스키마 변환)를 수행한 뒤 단일 포워드 패스로 후보별 보정 확률 분포를 계산해 반환한다.
   - **고신뢰(임계값 이상)**: 로컬 모델이 선택한 액션을 즉시 실행한다(상용 AI 토큰 미소모).
   - **저신뢰, 지연 초과, 또는 실행 실패**: `needs_fallback: true`를 반환하거나 라우터가 설정된 우선순위의 상용 AI 모델로 자동 전환한다.
5. 상용 모델이 작업을 해결하면 `cu_record_trace`가 민감 정보를 제외한 `(관찰, 후보, 성공 액션, 결과)` 트레이스를 로컬 저장소에 기록한다.

### 흐름 3: 누적 트레이스 기반 주기적 WSP 자가개선
1. 로컬 트레이스 저장소에 Fallback 성공 사례가 임계 건수(기본 50건) 이상 쌓이거나 야간 등 예약 스케줄이 도래한다.
2. 백그라운드(또는 사용자 승인 후)로 WSP 자가개선 루프가 실행되어, 누적 실패셋을 해결하도록 가중치 수정 스크립트를 탐색한다. GPU가 없는 PC에서는 경량 검증 서브셋과 CPU 스레드 상한을 적용해 시스템 부하를 제어한다.
3. 후보 체크포인트는 **누적 실패셋 정확도 향상**과 **퍼블릭 벤치마크 3종 회귀 없음**을 모두 통과해야 한다.
4. 검증을 통과하면 로컬 기본 모델로 핫스왑하고 전후 지표 및 절감된 토큰 추이를 리포트로 보여준다. 통과하지 못하면 기존 체크포인트를 유지한다.

---

## 주요 요구사항

### 1. macOS와 Windows 크로스 플랫폼 및 CPU-only 로컬 추론 엔진
- **1차 지원 환경**:
  - **CPU-only 일반 PC 및 노트북** (GPU 없는 Windows PC, Intel/Apple Silicon MacBook)
  - **macOS Apple Silicon** (PyTorch MPS 및 Unified Memory 가속)
  - **Windows 10/11 NVIDIA GPU** (CUDA 가속)
- **무컴파일 설치**: Linux 전용 네이티브 커널(`flash-linear-attention`, `causal-conv1d`, `Triton`)을 필수 설치 항목에서 제외하고, 표준 PyTorch 및 경량 추론 런타임만으로 macOS와 Windows에서 설치와 실행이 완료되어야 한다.
- **CPU-only 경량 실행 프로파일**:
  - GPU가 없는 환경에서 2B 모델이 일반 노트북 RAM(8GB~16GB) 안에 상주하도록 **양자화 추론(INT8/INT4, 예: torchao 또는 ONNX Runtime)** 옵션을 제공한다.
  - CPU 비전 인코딩 지연을 줄이기 위해 입력 이미지 해상도 자동 조절 프로파일(예: CPU 모드 기본 0.5~0.8MP, GPU 모드 최대 1.6MP)과 CPU 스레드 수 상한 설정을 제공한다.
  - 추론 지연 시간 상한(Latency Timeout)을 초과하면 상용 모델 Fallback으로 넘길 수 있게 한다.
- **OS 좌표 정규화 및 권한 진단**:
  - macOS Retina(HiDPI)와 Windows 배율(125%, 150%, 200% DPI Scaling) 환경에서 스크린샷 해상도와 실제 OS 클릭 좌표 간의 오차가 없도록 통합 좌표 정규화 계층을 제공한다.
  - macOS 접근성(Accessibility) 및 화면 기록(Screen Recording) 권한과 Windows UI Automation(UIA) 접근 권한 상태를 사전 진단하고, 미허용 시 구체적인 설정 안내를 반환한다.
  - 파일 경로(`pathlib`), 프로세스 실행, MCP `stdio` 인코딩(UTF-8) 등 모든 런타임 코드는 macOS와 Windows 양쪽에서 동일하게 동작해야 한다.

### 2. 통합 모델 어댑터 및 시각 전처리
- 공통 Model Adapter 인터페이스로 `observation(이미지/텍스트/JSON) + instruction + candidates(bbox, point, UI 라벨, 액션 목록)` 입력을 받아 단일 포워드 패스 보정 확률 분포를 반환한다.
- **메인 어댑터 (`vllm-sr/d3.1-nano`, Apache 2.0)**:
  - `d3.1-nano`는 텍스트 `criteria`와 이미지를 입력받으므로, 어댑터에 **Set-of-Marks 렌더러**(스크린샷 위에 번호가 붙은 컬러 바운딩박스와 포인트 오버레이)와 **정규화 좌표(`[x1, y1, x2, y2]`) 직렬화** 전처리기를 내장한다.
  - CPU-only(FP32/BF16/INT8/INT4), macOS MPS(FP16/BF16), Windows CUDA(BF16/FP16) 환경에서 자동 디바이스 선택과 메모리 예산 관리를 지원한다.
- **비교 및 선택 어댑터 (`omlab/VLX-Decide-1.0-2B`, `omai-1.0`)**:
  - 네이티브 `bbox`, `point`, `marks`, `media` 스키마와 Mixture of Readouts(MoR)를 활용해 성능 상한선 비교 베이스라인 및 CUDA 고성능 옵션으로 지원한다.
  - 비-CUDA 환경(CPU-only PC, MacBook 등)에서 선택 시 로컬 네트워크 CUDA GPU 워커 연결 또는 환경 진단 안내를 제공한다.

### 3. 공식 퍼블릭 Computer-Use 벤치마크 3종 평가 하네스
- 아래 3개 공식 퍼블릭 벤치마크를 표준화된 로더와 평가기로 통합한다.
  1. **ScreenSpot-v2 (및 ScreenSpot-Pro)**: 데스크톱, 웹, 모바일 GUI 그라운딩(Set-of-Marks 및 후보 UI 요소 선택 정확도)
  2. **Multimodal-Mind2Web**: 실제 웹사이트 다단계 작업의 후보 DOM과 UI 요소 선택 및 액션 예측
  3. **OSWorld (OSWorld-G + OSWorld 실행 서브셋)**: 데스크톱 OS 멀티앱 그라운딩(빠른 1차 탐색용) 및 실제 실행 환경 태스크 완료율(최종 검증용)
- CPU-only 환경에서도 반복 탐색이 가능하도록 초경량 서브셋 평가 모드와 최종 릴리스용 전체 및 실행 검증 모드를 구분해 제공한다.
- 모든 평가는 시드, 모델 체크포인트 해시, 양자화 및 전처리 모드(Set-of-Marks, 해상도 프로파일 등), 데이터셋 버전을 함께 기록해 재현 가능해야 한다.

### 4. WSP 에이전트 튜닝 루프
- `Awesome-Weight-Space-Programming`의 피드백 루프(WeightLoop, iWSP 등)를 참고해, 에이전트가 가중치 텐서, 레이어, 비전 프로젝터, 리드아웃 헤드 등을 직접 검사하고 실행 가능한 Python/PyTorch 스크립트로 수정하는 파이프라인을 구현한다.
- 가중치 수정은 원본 정밀도(BF16/FP32) 체크포인트에 적용한 뒤, CPU-only 사용자 환경을 위한 양자화 추론 아티팩트를 필요 시 자동 재생성한다.
- 상용 AI 에이전트 어댑터를 공통 인터페이스로 추상화해 **Claude, Codex, Antigravity, Grok** 중 원하는 에이전트를 선택하거나 성능을 비교할 수 있게 한다.
- 각 반복 회차마다 수정 스크립트, diff 요약, 수정 전후 벤치마크 점수, 채택 또는 롤백 여부를 실험 로그에 남긴다.

### 5. 로컬 우선 라우팅, 상용 Fallback, 트레이스 수집
- Fallback 트리거 조건을 설정 파일로 제어할 수 있어야 한다.
  - Top-1 보정 확률이 임계값 미만(기본 `< 0.70`)
  - Top-1과 Top-2 확률 마진이 임계값 미만(기본 `< 0.15`)
  - 추론 지연 시간이 설정한 상한(예: CPU 모드 3초)을 초과
  - 액션 실행 후 화면 상태 변화 없음 또는 실행 오류 발생
- 상용 모델 호출 시 사용자 설정 우선순위에 따라 Claude, Codex, Antigravity, Grok으로 전환한다.
- 로컬 처리 비율, Fallback 비율, 평균 로컬 추론 지연, 추정 절감 토큰 수 및 비용을 집계해 조회할 수 있어야 한다.
- 트레이스 저장 시 비밀번호 입력창, 결제와 인증 화면, 사용자 지정 제외 앱과 도메인은 자동 제외하고 텍스트 내 PII(이메일, 토큰, 키 등)를 마스킹한다.

### 6. 주기적 자동 WSP 자가개선 루프
- 트리거 조건: 신규 Fallback 성공 트레이스 N건(기본 50건) 누적, 크론 또는 유휴 시간 스케줄, 수동 실행(`wsp_run`).
- 게이트 조건: 누적 트레이스 홀드아웃 정확도 개선과 공식 퍼블릭 벤치마크 3종 회귀 허용치 이내(예: 각 벤치마크 -0.5pt 이내)를 모두 충족해야 한다.
- 게이트 통과 시 원자적 체크포인트 교체(핫스왑)를 수행하고, 이전 안정 버전으로 1명령 롤백(`wsp_rollback`)을 지원한다.

### 7. MCP 서버 인터페이스
- 표준 MCP(Model Context Protocol) 서버를 `stdio`(macOS와 Windows 로컬 에이전트 직접 연결) 및 로컬 `HTTP/SSE` 모드로 제공한다.
- 핵심 MCP 툴 목록:
  - `cu_decide`: 현재 관찰, 지시문, 후보 액션(좌표와 `bbox` 포함)을 받아 로컬 모델 결정, 확률 분포, `needs_fallback` 여부를 반환
  - `cu_record_trace`: 실행된 액션(특히 Fallback 성공 사례)과 결과를 프라이버시 필터링 후 로컬 저장소에 기록
  - `bench_eval`: 공식 퍼블릭 벤치마크 3종 또는 로컬 홀드아웃 셋 평가 실행 및 모델 간 비교 리포트 반환
  - `wsp_run`: 지정된 에이전트, 예산, 타깃 데이터셋으로 WSP 튜닝 세션 실행
  - `wsp_status`: 현재 활성 모델 버전, OS와 하드웨어 백엔드(CPU/MPS/CUDA) 및 양자화 상태, 누적 트레이스 수, 토큰 절감 통계, 진행 중인 WSP 상태 조회
  - `wsp_rollback`: 이전 안정 체크포인트로 즉시 롤백
  - `model_publish`: 허깅페이스 배포용 패키지 생성 및 라이선스와 모델 카드 사전 검증

### 8. 허깅페이스 패키징 및 라이선스 컴플라이언스
- 튜닝된 모델 가중치를 새 모델명으로 허깅페이스에 업로드할 수 있는 패키징 도구를 제공한다.
- 베이스 모델의 원본 라이선스를 메타데이터로 추적해 자동 검증한다.
  - `vllm-sr/d3.1-nano` 기반 파생 모델: 순수 `Apache 2.0` 라이선스로 패키징하며, 원본 `LICENSE`, `NOTICE`(Qwen3.5-2B, d3-turbo/ultra, Base Labs MIT 고지 포함), 수정 고지 파일이 포함되었는지 검증한다.
  - `omlab/VLX-Decide-1.0-2B` 기반 파생 모델: `OmAI Model License v1.0 (omai-1.0)` 사본, 원본 `NOTICE`, 수정 고지 파일 포함을 강제하며, 순수 `Apache 2.0`으로 잘못 태깅하면 배포를 차단한다.

---

## 범위에서 제외할 것

- 대규모 멀티노드 GPU 클러스터 기반 사전학습(Pre-training) 및 전통적 대규모 Gradient Descent 파인튜닝 파이프라인
- 멀티테넌트 클라우드 SaaS 운영 및 사용자 화면과 트레이스 데이터의 외부 서버 자동 업로드
- 모바일 OS(Android, iOS) 네이티브 제어 드라이버 및 모바일 전용 벤치마크(1차 범위는 macOS와 Windows 데스크톱 및 웹 Computer Use에 집중)
- `omai-1.0` 기반 파생 가중치에 대한 임의의 Apache 2.0 재라이선스
- 상용 AI 모델 자체의 가중치 수정(상용 모델은 WSP 에이전트 및 Fallback 추론 용도로만 사용)

---

## 예외 상황과 주의점

1. **GPU 없는 CPU-only 환경의 지연 시간 및 메모리 압박**:
   - 2.21B 모델도 원본 FP32 기준 ~8.8GB, BF16 기준 ~4.4GB를 차지하므로 RAM 8GB~16GB 노트북에서 스왑이 발생할 수 있다.
   - CPU-only 환경에서는 INT8/INT4 양자화 프로파일과 입력 이미지 해상도 축소, 스레드 상한, 추론 지연 타임아웃 Fallback을 기본 제공한다.
   - 양자화 적용 시 확률 보정(calibration)이 틀어질 수 있으므로, 양자화 전후 벤치마크 정확도와 Fallback 임계값 보정 검사를 포함한다.
2. **macOS와 Windows OS 특이점 (HiDPI, 권한, 경로, 배터리)**:
   - macOS Retina 디스플레이(2x)나 Windows 다중 모니터 및 배율 설정(125% 이상)에서 스크린샷 픽셀 좌표와 클릭 좌표가 어긋날 수 있으므로, 논리 좌표와 물리 좌표 변환 테스트를 필수화한다.
   - Windows에서 기본 인코딩(cp949 등) 때문에 MCP `stdio` JSON-RPC 통신이나 파일 읽기가 깨질 수 있으므로 모든 스트림과 파일 입출력에 UTF-8을 강제한다.
   - 노트북 배터리 모드에서 백그라운드 WSP 실행이 시스템을 느리게 만들 수 있으므로, 전원 연결 및 유휴 상태 확인 옵션과 메모리 사용량 상한을 둔다.
3. **가중치 손상 및 발산(NaN/Inf, Catastrophic Forgetting)**:
   - 에이전트가 생성한 가중치 수정 스크립트는 항상 격리된 복사본과 샌드박스 환경에서 실행한다.
   - 추론 출력에 `NaN`이나 `Inf`가 발생하거나, 로컬 실패셋에만 과적합되어 퍼블릭 벤치마크 점수가 하락하면 즉시 체크포인트를 폐기하고 직전 안정 버전으로 복구한다.
4. **Set-of-Marks 오버레이 가림 및 해상도 손실 (`d3.1-nano`)**:
   - `d3.1-nano`는 이미지당 최대 1.6MP 제한(CPU 모드에서는 더 낮춤)이 있고 텍스트 기반 `criteria`를 쓰므로, UI 요소가 밀집된 화면에서 라벨 박스가 텍스트를 가리거나 좌표 해상도가 떨어질 수 있다.
   - 라벨 폰트 크기와 투명도 자동 조절, 후보 수 상한 관리, 고밀도 화면 영역 크롭(2단계 줌인) 전략을 어댑터 옵션으로 제공한다.
5. **프라이버시 및 민감 정보 노출**:
   - 로컬 화면 캡처와 UI 텍스트에 비밀번호, API 키, 금융 정보, 사내 기밀이 포함될 수 있다.
   - 기본 제외 앱과 도메인 목록(비밀번호 관리자, 은행과 결제 페이지 등)과 정규식 기반 PII 마스킹을 기본 활성화하고, 트레이스 보관 기간(TTL) 설정 및 원클릭 전체 삭제 기능을 제공한다.
6. **로컬 하드웨어 호환성 (`d3.1-nano` vs `VLX-Decide-1.0-2B`)**:
   - `d3.1-nano`는 Linux 전용 커널 없이 CPU-only, macOS(MPS), Windows(CUDA)에서 직접 동작하지만, `VLX-Decide-1.0-2B`는 CUDA BF16, `flash-linear-attention`, `causal-conv1d`, `Triton` 의존성이 크다.
   - CPU-only 및 macOS 환경에서는 `d3.1-nano`를 기본값으로 두고, `VLX-Decide-1.0-2B` 선택 시 사전 환경 진단 및 원격 로컬 CUDA GPU 워커 연결을 안내한다.
7. **상용 AI 비용 폭주 및 무한 Fallback 루프**:
   - WSP 자동 루프에는 최대 반복 횟수, 최대 실행 시간, 상용 API 비용 상한(Budget Cap)을 필수 설정으로 둔다.
   - 동일 화면과 동일 스텝에서 연속 Fallback이 반복될 때를 감지하는 Circuit Breaker를 두어 무한 루프를 방지한다.
8. **라이선스 위반 리스크**:
   - `model_publish`에서 베이스 모델 계보를 자동 검사해 `d3.1-nano` 파생 모델의 `NOTICE` 누락이나 `VLX-Decide-1.0-2B` 파생 모델의 Apache 2.0 오표기를 사전 차단한다.

---

## 완료 기준

- [ ] GPU가 없는 CPU-only 환경(macOS, Windows)과 가속 환경(Apple Silicon MPS, Windows CUDA) 모두에서 Linux 전용 커널 설치 없이 MCP 서버가 기동되고, 메인 어댑터(`vllm-sr/d3.1-nano` + Set-of-Marks 및 좌표 직렬화 전처리)로 단일 포워드 패스 추론(`cu_decide`)이 정상 동작한다.
- [ ] CPU-only 경량 프로파일(INT8/INT4 양자화, 입력 해상도 조절, 스레드 상한, 지연 시간 초과 시 Fallback)이 16GB 이하 RAM 환경에서 메모리 초과 없이 동작하고, 양자화 전후 정확도 차이가 리포트에 기록된다.
- [ ] macOS Retina(HiDPI)와 Windows DPI 배율 환경에서 정규화 좌표와 실제 클릭 좌표 변환이 오차 없이 일치하고, OS 권한(접근성, 화면 기록, UIA) 사전 진단이 동작한다.
- [ ] 비교 어댑터(`omlab/VLX-Decide-1.0-2B`)가 공통 인터페이스로 로드되어 공식 퍼블릭 Computer-Use 벤치마크 3종(ScreenSpot-v2/Pro, Multimodal-Mind2Web, OSWorld-G/OSWorld)에서 `d3.1-nano`와 `VLX-Decide-1.0-2B`의 베이스라인 비교 리포트가 재현 가능하게 산출된다.
- [ ] Claude, Codex, Antigravity, Grok 중 최소 1개 이상 상용 AI 에이전트를 연결한 WSP 튜닝 루프가 `vllm-sr/d3.1-nano`에서 실행되어, 3종 벤치마크 중 하나 이상에서 베이스라인 대비 측정 가능한 점수 향상을 달성하고 나머지 벤치마크 회귀가 허용치 이내임을 검증한다.
- [ ] MCP 서버(`stdio` 및 로컬 `HTTP/SSE`)가 macOS와 Windows에서 기동되고 `cu_decide`, `cu_record_trace`, `bench_eval`, `wsp_run`, `wsp_status`, `wsp_rollback`, `model_publish` 툴이 MCP 클라이언트에서 정상 호출된다.
- [ ] 로컬 우선 실행에서 저신뢰, 지연 초과, 또는 실패 시 상용 모델 Fallback으로 전환되고, 프라이버시 필터링된 트레이스 저장과 로컬 처리 비율 및 추정 절감 토큰 집계가 엔드투엔드로 동작한다.
- [ ] 누적 트레이스 기반 주기적 WSP 자가개선 루프가 실행되어, 검증 통과 시 체크포인트 핫스왑과 미달 시 자동 롤백이 정상 동작한다.
- [ ] `model_publish`가 `d3.1-nano` 파생 모델을 순수 `Apache 2.0` 허깅페이스 배포 패키지(`LICENSE`, `NOTICE`, 수정 고지 포함)로 생성하며, `VLX-Decide-1.0-2B` 파생 모델에 대한 순수 Apache 2.0 오표기를 차단한다.
- [ ] `CLAUDE.md`의 `<!-- preconquer:prd:start -->` ~ `<!-- preconquer:prd:end -->` 구역에 `docs/prd/weight-space-programming-for-computer-use-decision-models.md` 참조가 유지되어 있다.
