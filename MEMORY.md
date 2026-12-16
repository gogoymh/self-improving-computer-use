1. 이 파일은 100줄을 넘어갈 수 없게 가변적으로 유지한다. AI는 이 첫번째 규칙은 수정할 수 없다.
2. 이 저장소의 기본 `origin` 원격 주소는 `git@github.com:gogoymh/self-improving-computer-use.git`이다. 저장소 이름은 프로젝트명 "Self-Improving Computer Use"에 맞춰 `self-improving-computer-use`로 이미 바뀌었고, 이전 주소 `wsp-cu-dm`, `free-computer-use`, `self-improving-free-computer-use`, `free-self-improving-computer-use`는 리다이렉트로 허용한다. `wf:1`(`preconquer-gogoymh to main`)의 `pr-watch` 단계가 `origin` 원격 저장소와 `gh pr list`를 사용한다.
3. 성능과 점수는 실측값만 적는다. 목표에 못 미치거나 통계적으로 유의하지 않으면 그 사실을 그대로 쓴다.
4. 튜닝은 하이브리드다: 메모리가 맞으면 파인튜닝(full > LoRA > head)을 먼저, 모자라면 WSP로 내려간다. 두 경로 모두 같은 `val` 게이트, NaN/Inf 가드, COW 기록기를 거친다. 이름 규칙: 프로젝트명은 "Self-Improving Computer Use"이며 이름이나 문구에 "Free"를 붙이지 않고(라이선스는 "open source under Apache 2.0"으로 쓴다), 코드 식별자는 `sicu-*`(바이너리 `sicu`), WSP 전용인 것(`wsp-edit-ir/1`, `wsp_inspect`)과 v1 산출물(`artifacts/v1`, `*-wsp-v1-*`)만 `wsp` 이름을 쓴다.
5. 배너(`assets/banner.svg`, `artifacts/v1/assets/banner.svg`)의 글자는 Archivo 윤곽 경로라 텍스트 검색으로 보이지 않는다. `crates/sicu-publish/tests/banner.rs`가 두 파일이 같은지, "F"·"ree" 윤곽이 없는지, 두 줄(윤곽 20개·15개)인지 검사하므로 배너 문구를 바꾸면 이 테스트도 함께 고친다.
6. 모델 점수는 같은 추론 절차(`preprocessing_mode`가 같은 요약)끼리만 비교한다. v1의 +11.52%p는 확대 검증(문항당 최대 9회 실행) 효과였고, 같은 절차로 재면 v1 가중치 효과는 val에서 −0.2%p였다.
7. WSP 개선 목표는 실제 효과로 평균 성능을 5%p 이상 올리는 것이며, 가중치 수정 방식은 자유롭게 고르되 train/val/test 분리로 치팅을 막는다.
