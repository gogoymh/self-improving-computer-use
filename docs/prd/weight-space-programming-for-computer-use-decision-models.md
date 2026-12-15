# Weight-Space Programming for Computer-Use Decision Models

## 배경과 목표

### 배경
현재 Computer-Use 작업은 주로 macOS(MacBook)와 Windows 데스크톱 환경에서 이루어지며, 상당수 사용자는 전용 GPU가 없는 일반 노트북이나 PC를 사용한다. Claude, Codex, Antigravity, Grok 같은 대형 상용 AI 모델에 전적으로 의존하면 토큰 비용과 응답 지연이 크다. 반면 2B급 소형 Decision Model은 단일 포워드 패스로 동작해 GPU가 없는 일반 컴퓨터에서도 충분히 로컬 실행할 수 있지만, Computer-Use 벤치마크와 실제 GUI 작업에 특화되어 있지 않아 단독 사용 시 정확도가 떨어진다.

### 목표 및 단계별 우선순위

#### Phase 1 (최우선 집중 목표): WSP로 Computer-Use 벤치마크 10종 점수 극대화 및 Apache 2.0 모델 공개
1. **Computer-Use 벤치마크 10종 성능 향상 집중**: [Awesome-Weight-Space-Programming](https://github.com/Boom5426/Awesome-Weight-Space-Programming)의 방법론(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)을 참조해, 상용 AI 에이전트(Claude, Codex, Antigravity, Grok)가 실행 가능한 스크립트로 로컬 2B Decision Model의 가중치를 직접 검사하고 수정하며 **공식 퍼블릭 Computer-Use 벤치마크 10종**의 점수를 반복적으로 끌어올린다.
2. **듀얼 트랙 베이스 모델 및 라이선스 정책**:
   - **1차 메인 배포 타깃(순수 Apache 2.0)**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano)(`Qwen/Qwen3.5-2B` 기반 2.21B 멀티모달 Decision Model, 순수 `Apache 2.0` 라이선스)를 메인 베이스 모델로 채택한다. `d3.1-nano`는 `flash-linear-attention`이 선택 사항이라 GPU 없는 CPU-only, macOS MPS, Windows 환경 호환성이 높다. 네이티브 `bbox` 스키마가 없으므로 어댑터 레이어에서 Set-of-Marks 오버레이와 정규화 좌표 직렬화를 전처리로 제공한다. WSP 튜닝을 마친 가중치는 원본 `LICENSE`, `NOTICE`, 수정 고지를 포함해 매출 제한 없는 순수 **Apache 2.0** 라이선스로 허깅페이스에 새 모델명으로 공개한다.
   - **성능 비교 베이스라인**: 로컬에 확보한 [`omlab/VLX-Decide-1.0-2B`](https://huggingface.co/omlab/VLX-Decide-1.0-2B)(2.21B, 네이티브 `bbox`, `point`, `marks`, `media` 지원, `OmAI Model License v1.0 / omai-1.0`)를 성능 상한 비교 베이스라인과 CUDA 환경용 선택적 어댑터로 유지한다. `omai-1.0`은 연 매출 US $10M 미만 상용 이용이 가능하나 파생 가중치에 제5조가 승계되므로 순수 `Apache 2.0`으로 재라이선스하지 않는다.
   - **프로젝트 코드 라이선스**: 본 프로젝트에서 새로 작성하는 WSP 튜닝 프레임워크, 평가 하네스, 런타임, MCP 서버 코드는 모두 **Apache 2.0**으로 배포한다.
3. **macOS(MacBook)와 Windows(GPU 없는 CPU-only 포함) 실행 보장**:
   - Linux 전용 커널 빌드 없이 macOS와 Windows의 CPU-only, Apple Silicon MPS, Windows CUDA 환경에서 모델 로드와 추론이 동작해야 한다.

#### Phase 2 (후속 확장): MCP 서버화 및 로컬 우선 + 상용 Fallback 자가개선 루프
- Phase 1에서 벤치마크 성능이 입증된 로컬 모델을 일상 Computer-Use 작업에 바로 투입할 수 있도록 표준 **MCP(Model Context Protocol) 서버**로 감싼다.
- 로컬 모델이 우선 처리해 상용 AI 토큰을 절감하고, 저신뢰나 실행 실패 시에만 상용 모델(Claude, Codex, Antigravity, Grok)로 Fallback한 뒤 성공 트레이스를 축적해 주기적으로 WSP 자가개선을 수행한다.

---

## 사용자 흐름

### 흐름 1 (Phase 1 핵심): 공식 벤치마크 10종 베이스라인 측정 및 WSP 반복 튜닝
1. 사용자가 메인 모델(`vllm-sr/d3.1-nano`)과 비교 모델(`omlab/VLX-Decide-1.0-2B`), 그리고 WSP 에이전트 백엔드(Claude, Codex, Antigravity, Grok 중 선택)를 설정한다.
2. 공식 퍼블릭 Computer-Use 벤치마크 10종에서 두 모델의 베이스라인 점수와 실패 사례 리포트를 산출한다.
3. WSP 루프를 실행하면 상용 AI 에이전트가 **WSP 탐색용 벤치마크 5종**의 경량 서브셋을 기준으로 `실패 사례 분석 → 가중치 검사 및 수정 Python 스크립트 작성과 실행 → 재평가`를 반복한다.
4. 탐색용 점수가 오르고 회귀가 없는 후보 체크포인트를 **일반화 및 최종 검증용 벤치마크 5종(홀드아웃)**으로 교차 검증해 과적합 없는 체크포인트만 채택하며, 하락하거나 오류가 난 시도는 즉시 롤백한다.
5. 목표 성능에 도달하면 `model_publish`로 라이선스, `NOTICE`, 모델 카드를 검증한 뒤 새 모델명으로 허깅페이스에 업로드한다(`d3.1-nano` 파생 모델은 순수 Apache 2.0으로 공개).

### 흐름 2 (Phase 2 확장): MCP 기반 로컬 우선 Computer-Use, 상용 Fallback, 주기적 WSP
1. 사용자가 macOS 또는 Windows의 MCP 호환 클라이언트(Claude, Codex, Antigravity, Grok 등)에 본 프로젝트의 MCP 서버를 등록한다.
2. Computer-Use 스텝마다 `cu_decide`가 로컬 Decision Model로 후보 액션별 보정 확률을 계산해 고신뢰 시 즉시 실행하고(토큰 절감), 저신뢰나 실행 실패 시에만 상용 모델로 Fallback한다.
3. 상용 모델이 해결한 트레이스를 민감 정보 필터링 후 로컬에 누적하고, 임계 건수(기본 50건) 도달 또는 예약 스케줄 시 주기적 WSP로 로컬 모델을 업데이트한다(퍼블릭 벤치마크 회귀 없음 검증 통과 시 핫스왑).

---

## 주요 요구사항

### [Phase 1: 최우선 핵심]

#### 1. 공식 퍼블릭 Computer-Use 벤치마크 10종 평가 하네스
- 아래 10개 공식 퍼블릭 벤치마크를 표준화된 로더, 후보 전처리기, 평가기로 통합하고, **WSP 탐색용(5종)**과 **일반화 및 최종 검증용 홀드아웃(5종)**으로 분리 운영해 과적합을 방지한다.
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
- 모든 평가는 시드, 모델 체크포인트 해시, 전처리 모드(Set-of-Marks, 해상도 프로파일), 실패 사례 샘플, 데이터셋 버전을 함께 기록해 재현 가능해야 한다.

#### 2. WSP 에이전트 튜닝 루프
- `Awesome-Weight-Space-Programming`의 피드백 루프(WeightLoop, HypoLoop, iWSP, WeightCode, Scalpel and Brush 등)를 참고해, 에이전트가 가중치 텐서, 레이어, 비전 프로젝터, 리드아웃 헤드 등을 직접 검사하고 실행 가능한 Python/PyTorch 스크립트로 수정하는 파이프라인을 구현한다.
- 상용 AI 에이전트 어댑터를 공통 인터페이스로 추상화해 **Claude, Codex, Antigravity, Grok** 중 원하는 에이전트를 선택하거나 벤치마크 10종 향상 폭을 비교할 수 있게 한다.
- 각 반복 회차마다 실패 패턴 요약, 가중치 수정 스크립트, 탐색용 5종 전후 점수, 홀드아웃 검증 점수, 채택 또는 롤백 여부를 실험 로그에 남긴다.

#### 3. 통합 모델 어댑터, 시각 전처리, 크로스 플랫폼 로컬 추론
- 공통 Model Adapter 인터페이스로 `observation(이미지/텍스트/JSON) + instruction + candidates(bbox, point, UI 라벨, 액션 목록)` 입력을 받아 단일 포워드 패스 보정 확률 분포를 반환한다.
- **메인 어댑터 (`vllm-sr/d3.1-nano`, Apache 2.0)**:
  - **Set-of-Marks 렌더러**(스크린샷 위 번호 라벨 바운딩박스와 포인트 오버레이)와 **정규화 좌표(`[x1, y1, x2, y2]`) 직렬화** 전처리기를 내장한다.
  - Linux 전용 커널(`flash-linear-attention`, `causal-conv1d`, `Triton`) 없이 **CPU-only(macOS, Windows)**, **macOS Apple Silicon MPS**, **Windows CUDA**에서 표준 PyTorch(BF16/FP16/FP32)로 동작해야 한다.
  - CPU-only 환경을 위해 입력 이미지 해상도 조절 프로파일(예: CPU 모드 기본 0.5~0.8MP, GPU 모드 최대 1.6MP)과 CPU 스레드 수 상한 설정을 제공한다.
- **비교 어댑터 (`omlab/VLX-Decide-1.0-2B`, `omai-1.0`)**:
  - 네이티브 `bbox`, `point`, `marks`, `media` 스키마를 활용해 벤치마크 10종 비교 베이스라인 및 CUDA 선택 옵션으로 지원한다.
- macOS Retina(HiDPI)와 Windows DPI 배율 좌표 정규화 및 UTF-8 크로스 플랫폼 입출력을 보장한다.

#### 4. 허깅페이스 패키징 및 라이선스 컴플라이언스
- WSP로 튜닝된 가중치를 새 모델명으로 허깅페이스에 업로드할 수 있는 패키징 도구를 제공한다.
- `vllm-sr/d3.1-nano` 파생 모델은 순수 `Apache 2.0` 패키지로 생성하며 원본 `LICENSE`, `NOTICE`(Qwen3.5-2B, d3-turbo/ultra, Base Labs MIT 고지 포함), 수정 고지 파일 포함을 검증한다.
- `omlab/VLX-Decide-1.0-2B` 파생 모델은 `omai-1.0`과 `NOTICE` 유지 여부를 검사하고 순수 `Apache 2.0` 오표기를 차단한다.

### [Phase 2: 후속 서비스 확장]

#### 5. MCP 서버 인터페이스
- 표준 MCP 서버를 `stdio`(macOS와 Windows 로컬 에이전트 직접 연결) 및 로컬 `HTTP/SSE` 모드로 제공한다.
- 제공 툴: `cu_decide`, `cu_record_trace`, `bench_eval`, `wsp_run`, `wsp_status`, `wsp_rollback`, `model_publish`.
- macOS 접근성/화면 기록 권한과 Windows UI Automation(UIA) 권한 사전 진단을 포함한다.

#### 6. 로컬 우선 라우팅, 상용 Fallback, 주기적 WSP 자가개선 루프
- Fallback 트리거: Top-1 보정 확률 `< 0.70`, Top-1과 Top-2 마진 `< 0.15`, 액션 실행 실패 및 화면 무변화, 로컬 추론 런타임 오류(OOM 등).
- 상용 모델(Claude, Codex, Antigravity, Grok) Fallback 성공 트레이스를 비밀번호/결제 화면 제외 및 PII 마스킹 후 로컬 저장하고, 로컬 처리 비율과 추정 절감 토큰을 집계한다.
- 신규 트레이스 N건(기본 50건) 누적 또는 예약 스케줄 시 주기적 WSP를 실행해 퍼블릭 벤치마크 회귀 없음 검증을 통과한 체크포인트만 핫스왑한다.

---

## 범위에서 제외할 것

- 모델 양자화(INT8/INT4, GGUF, ONNX 변환 등) 파이프라인 (1차 버전은 원본 BF16/FP16/FP32 PyTorch 가중치로 검증하고 양자화는 후속 단계에서 검토)
- 대규모 멀티노드 GPU 클러스터 기반 사전학습(Pre-training) 및 전통적 대규모 Gradient Descent 파인튜닝 파이프라인
- 멀티테넌트 클라우드 SaaS 운영 및 사용자 화면과 트레이스 데이터의 외부 서버 자동 업로드
- 모바일 OS(Android, iOS) 네이티브 제어 드라이버 및 모바일 전용 벤치마크(1차 범위는 macOS와 Windows 데스크톱 및 웹 Computer Use에 집중)
- `omai-1.0` 기반 파생 가중치에 대한 임의의 Apache 2.0 재라이선스
- 상용 AI 모델 자체의 가중치 수정(상용 모델은 WSP 에이전트 및 Fallback 추론 용도로만 사용)

---

## 예외 상황과 주의점

1. **가중치 손상, 발산(NaN/Inf), 벤치마크 과적합 및 Catastrophic Forgetting**:
   - 에이전트가 생성한 가중치 수정 스크립트는 항상 격리된 복사본과 샌드박스 환경에서 실행한다.
   - 추론 출력에 `NaN`이나 `Inf`가 발생하거나, 탐색용 5종에만 과적합되어 홀드아웃 5종(UI-Vision, VenusBench-GD, OmniAct, OSWorld, VisualWebArena) 점수가 하락하면 즉시 체크포인트를 폐기하고 직전 안정 버전으로 복구한다.
2. **Set-of-Marks 오버레이 가림 및 해상도 손실 (`d3.1-nano`)**:
   - `d3.1-nano`는 이미지당 최대 1.6MP 제한(CPU 모드에서는 더 낮춤)이 있고 텍스트 기반 `criteria`를 쓰므로, ScreenSpot-Pro나 UI-Vision 같은 고밀도 화면에서 라벨 박스가 텍스트를 가리거나 좌표 해상도가 떨어질 수 있다.
   - 라벨 폰트 크기와 투명도 자동 조절, 후보 수 상한 관리, 고밀도 화면 영역 크롭(2단계 줌인) 전략을 어댑터 옵션으로 제공한다.
3. **GPU 없는 CPU-only 환경 및 macOS/Windows 특이점**:
   - 2.21B 모델은 BF16 기준 ~4.4GB(FP32 기준 ~8.8GB)를 차지하므로 CPU-only 환경에서는 BF16 우선, 해상도 축소, 스레드 상한, 메모리 사전 진단을 제공한다.
   - macOS Retina(2x)와 Windows DPI 배율(125% 이상) 좌표 변환 테스트와 Windows UTF-8 강제를 필수화한다.
   - `VLX-Decide-1.0-2B`는 CUDA 전용 커널 의존성이 크므로 비-CUDA 환경에서는 `d3.1-nano`를 기본값으로 두고 원격 CUDA 워커 연결을 안내한다.
4. **상용 AI 비용 폭주 및 라이선스 위반 리스크**:
   - WSP 자동 루프에는 최대 반복 횟수, 최대 실행 시간, 상용 API 비용 상한(Budget Cap)을 필수 설정으로 둔다.
   - `model_publish`에서 베이스 모델 계보를 자동 검사해 `d3.1-nano` 파생 모델의 `NOTICE` 누락이나 `VLX-Decide-1.0-2B` 파생 모델의 Apache 2.0 오표기를 사전 차단한다.
5. **프라이버시 및 민감 정보 노출 (Phase 2)**:
   - 로컬 화면 트레이스 수집 시 기본 제외 앱/도메인 목록, PII 마스킹, 보관 기간(TTL), 원클릭 전체 삭제 기능을 제공한다.

---

## 완료 기준

### Phase 1 (필수 완료 기준)
- [ ] 공식 퍼블릭 Computer-Use 벤치마크 10종(탐색용 5종: ScreenSpot-v2, ScreenSpot-Pro, OSWorld-G, Multimodal-Mind2Web, GUI-360° / 홀드아웃 및 최종 검증용 5종: UI-Vision, VenusBench-GD, OmniAct, OSWorld-Verified, VisualWebArena) 평가 하네스가 구현되어 `vllm-sr/d3.1-nano`와 `omlab/VLX-Decide-1.0-2B`의 베이스라인 비교 리포트가 재현 가능하게 산출된다.
- [ ] Claude, Codex, Antigravity, Grok 중 최소 1개 이상 상용 AI 에이전트를 연결한 WSP 튜닝 루프가 `vllm-sr/d3.1-nano`에서 실행되어, 탐색용 5종 평균 점수를 베이스라인 대비 유의미하게 끌어올리고 홀드아웃 5종에서도 과적합 회귀 없이 일반화 향상을 검증한다.
- [ ] 가중치 수정 스크립트의 샌드박스 실행, `NaN`/`Inf` 감지, 점수 하락 시 자동 롤백 및 실험 로그 기록이 정상 동작한다.
- [ ] GPU가 없는 CPU-only 환경(macOS, Windows)과 가속 환경(Apple Silicon MPS, Windows CUDA) 모두에서 Linux 전용 커널 설치 없이 `vllm-sr/d3.1-nano` 로컬 추론과 HiDPI/DPI 좌표 정규화가 정상 동작한다.
- [ ] `model_publish`가 `d3.1-nano` 파생 모델을 순수 `Apache 2.0` 허깅페이스 배포 패키지(`LICENSE`, `NOTICE`, 수정 고지 포함)로 생성하며, `VLX-Decide-1.0-2B` 파생 모델에 대한 순수 Apache 2.0 오표기를 차단한다.
- [ ] `CLAUDE.md`의 `<!-- preconquer:prd:start -->` ~ `<!-- preconquer:prd:end -->` 구역에 `docs/prd/weight-space-programming-for-computer-use-decision-models.md` 참조가 유지되어 있다.

### Phase 2 (후속 확장 기준)
- [ ] MCP 서버(`stdio` 및 로컬 `HTTP/SSE`)가 macOS와 Windows에서 기동되고 `cu_decide`, `cu_record_trace`, `bench_eval`, `wsp_run`, `wsp_status`, `wsp_rollback`, `model_publish` 툴이 정상 호출된다.
- [ ] 로컬 우선 실행에서 저신뢰, 실행 실패, 또는 런타임 오류 시 상용 모델 Fallback으로 전환되고, 프라이버시 필터링된 트레이스 저장과 추정 절감 토큰 집계가 동작한다.
- [ ] 누적 트레이스 기반 주기적 WSP 자가개선 루프가 검증 통과 시 핫스왑, 미달 시 자동 롤백으로 동작한다.
