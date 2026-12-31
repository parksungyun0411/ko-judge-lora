# reports

이 폴더의 파일은 모두 스크립트가 만듭니다. 손으로 고치지 않습니다.
`make data profile`·`report`·`checks`는 `make setup-dev`가 만든 로컬 환경에서 돌고, `make budget`은 거기에 패키지 두 개가 더 필요합니다.
판정과 부하 측정(`make zeroshot`·`eval-lora`·`eval-merged`·`eval-awq`)은 GPU 서버에서 `make setup-gpu`를 먼저 해야 합니다.

| 경로 | 만드는 명령 | 상태 |
|---|---|---|
| `dataset_profile.{md,json}` | `make data profile` | 생성됨 (실제 데이터, 모델 실행 없음) |
| `gpu_budget.{md,json}` | `make budget` | 생성됨 (토큰 수는 실측, 시간은 추정). 토크나이저를 쓰므로 `uv pip install --python .venv -c requirements/train.txt transformers jinja2`를 먼저 한다 |
| `metrics/{tag}.json` | `make zeroshot·eval-lora·eval-merged·eval-awq` | kanana-1.5-2.1b 측정 완료 (Kaggle T4, 2026-10-16~26). `_fold{k}`는 커널 안에서 fold 하나씩 낸 중간 지표. 커널은 같은 `python -m ko_judge.evaluate run`을 직접 불렀고, 저장소의 `outputs/predictions/{tag}/`로 다시 내면 같은 값이 나온다(`tests/test_run_checks.py`) |
| `throughput/{tag}.json` | `make eval-merged·eval-awq` | kanana-1.5-2.1b 병합·AWQ, fold 0, 동시 32 |
| `RESULTS.md` | `make report GPU_NAME="Tesla T4" GPU_USD_PER_HOUR=0.1069 PRICE_NOTE=…` | 생성됨. Qwen3-4B 행은 측정 안 함(사유 포함) |
| `run_checks.json` | `make checks` | 생성됨. 결과 표 밖의 비교 수치(어댑터 대 병합, 시드 간, AWQ 대 병합 점수 차이, 정확도·순위 τ의 질문 표본 구간, 거짓 정보를 넣었을 때 정수 점수와 기댓값의 변화, 학습 손실·시간, vLLM 로그의 처리량·메모리). 입력은 KUDGE(`make data`), `outputs/predictions`, `outputs/lora/*/*/train_summary.json`, `reports/metrics`, `docs/kaggle_t4/`의 vLLM 로그 |
