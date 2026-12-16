1. 이 파일은 100줄을 넘어갈 수 없게 가변적으로 유지한다. AI는 이 첫번째 규칙은 수정할 수 없다.
2. 이 저장소의 기본 `origin` 원격 주소는 `git@github.com:gogoymh/free-self-improving-computer-use.git`이며(이전 주소 `wsp-cu-dm`, `free-computer-use`, `self-improving-free-computer-use`도 리다이렉트 허용), `wf:1`(`preconquer-gogoymh to main`)의 `pr-watch` 단계가 `origin` 원격 저장소와 `gh pr list`를 사용한다.
3. 성능과 점수는 실측값만 적는다. 목표에 못 미치거나 통계적으로 유의하지 않으면 그 사실을 그대로 쓴다.
4. 튜닝은 하이브리드다: 메모리가 맞으면 파인튜닝(full > LoRA > head)을 먼저, 모자라면 WSP로 내려간다. 두 경로 모두 같은 `val` 게이트, NaN/Inf 가드, COW 기록기를 거친다. 이름 규칙: 프로젝트명 "Free Self-Improving Computer Use"는 유지하고, 코드 식별자는 `sicu-*`(바이너리 `sicu`), WSP 전용인 것(`wsp-edit-ir/1`, `wsp_inspect`)과 v1 산출물(`artifacts/v1`, `*-wsp-v1-*`)만 `wsp` 이름을 쓴다.
