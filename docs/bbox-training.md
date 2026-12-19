# 화면 검출기 단독 학습

저장소 루트에서 아래 명령을 실행한다. `data/train.json`은 검토된 양성, 배경, 제외 영역이 있는 `sicu-screen-bbox/2` 매니페스트다. 출력에는 새 경로를 쓴다.

```sh
python3 scripts/train_bbox_conditions.py --dataset data/train.json --output run-8 --exposures 8 --augmentation-seed 42 --resolutions 160,192,224
python3 scripts/train_bbox_conditions.py --dataset data/train.json --output run-16 --exposures 16 --augmentation-seed 42 --resolutions 160,192,224 --resume run-8
```

스크립트는 Mac에서 Metal 기능을 켜고 NVIDIA 도구가 있는 시스템에서는 CUDA 기능을 켠다. CLI를 직접 쓰려면 Mac에서는 `cargo build --release --locked -p sicu-cli --features metal`, CUDA 환경에서는 `--features cuda`로 빌드한다. `state.json`의 `config.device`와 `config.device_reason`에 실제 장치와 선택 이유가 남는다.

`screen_bbox dense-train`과 별칭 `experiment-train`은 기본으로 dense 검출기를 학습한다. `--anchor-checkpoint artifacts/screen-bbox-v1/model.safetensors`를 더하면 같은 배치와 재개 옵션으로 앵커 검출기를 학습한다. 에폭 단위 앵커 학습은 다음처럼 실행한다.

```sh
target/release/sicu screen_bbox train --dataset data/train.json --checkpoint artifacts/screen-bbox-v1/model.safetensors --output anchor.safetensors --epochs 2 --batch-size 4
```

동시에 처리하는 화면은 1장이다. 기본 8회 노출마다 유효 표본의 그래디언트를 평균 내고, 유효 표본이 한 장이라도 있으면 한 번 갱신한다. `--batch-size 4`, `--batch-size 16` 또는 기존 `--accumulation N`으로 간격을 바꾼다. 마지막 불완전 배치도 평균을 낸다. 재개할 때는 마지막 불완전 배치의 시작 상태에서 그 배치의 표본들을 다시 처리한다. `state.json`에서 노출 수(`exposures`), 유효 표본 수(`valid_samples`), 업데이트 수(`updates`)를 확인한다.

학습 시 배율, 크롭, 이동 중 하나와 밝기와 대비 중 하나를 적용한다. `--no-augmentation`으로 전부 끄거나 `--no-scale`, `--no-crop`, `--no-translate`, `--no-brightness`, `--no-contrast`로 각각 끈다. `--resolutions`는 dense 학습의 입력 격자 또는 앵커 후보를 검출할 이미지의 긴 변을 바꾼다. 재개 시 배치, 증강 옵션, 시드와 데이터가 체크포인트와 일치해야 한다.

WCD-90 재현 설정은 `--device cpu --batch-size 1 --no-augmentation`이다. 동결 실험의 전용 진입점은 `python3 scripts/train_bbox_conditions.py reproduce-wcd90 CACHE REPORT`다.

WCD-94 검증에서 이 Mac의 Metal GPU로 유효 표본 2장을 학습해 한 번 갱신했다. 배치 4, 8, 16에서 빈 표본이 있는 데이터로 7회 노출 후 저장하고 19회까지 재개했을 때 연속 실행과 가중치와 옵티마이저 지문 및 업데이트 수가 같았다.
