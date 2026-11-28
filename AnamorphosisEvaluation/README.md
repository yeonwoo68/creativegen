# AnamorphosisEvaluation

아나모르포시스(원통 거울 착시) 평가 체계와 사람 평가 도구. 기존 AN·LG 연구 코드는 바꾸지 않는다. `src/lg`는 AN_v7 샘플러의 복사본이며, 중간 시점 예측 이미지를 저장하는 기능(`snap_fracs`)만 추가했다.

모든 명령은 이 폴더에서 실행한다. 모델은 캐시만 쓴다: `export HF_HOME=/dev/shm/creativegen-hf HF_HUB_OFFLINE=1`.

## 폴더

| 경로 | 내용 |
|---|---|
| `configs/pairs.json` | E2/E3 프롬프트 4쌍과 샘플러 설정 (생성 전 고정) |
| `configs/concepts.json` | 다중 후보 인식용 개념 65개 (결과를 보기 전 고정) |
| `configs/thresholds_v0.json` | E0 반례로 정한 통과 조건 (E2/E3 결과를 보기 전 고정, 07:18 UTC) |
| `configs/e3_decision_rule.md` | E2 seed 0을 본 뒤 추가한 E2b와 E3 설정 결정 규칙 (전체 결과를 보기 전 기록) |
| `metrics/core.py` | 지표: 반사 인식(M1), 다중 크기 누출(M2), 상대 선명도(M4), 기존 A/C |
| `metrics/evaluate.py` | items → 이미지별 지표 CSV (+ 누출 히트맵) |
| `benchmark/` | 평가 대상 목록(items_*.json), 사람 평가 그림 목록(human_set.json) |
| `experiments/` | 생성(generate.py)·E0 반례·E2/E3 분석 스크립트, 생성 이미지 `experiments/E*/images/` |
| `results/` | 지표 CSV와 판정 JSON |
| `human_eval/app/` | 평가 웹페이지 (index.html + manifest.js + images/) — 배포용 |
| `human_eval/admin/` | 정답·출처(key.json), 자유 응답 채점 기준(answer_key.json) — **배포 금지** |
| `human_eval/dist/` | 팀원에게 보낼 ZIP |
| `human_eval/aggregate.py` | 평가 결과 JSON 합치기·HASR·일치도·지표 검증 |
| `tests/test_human_pipeline.py` | 가짜 응답으로 집계 파이프라인 시험 (실제 결과 폴더와 분리) |
| `reports/` | 보고서 그림·PDF 생성기 |
| `logs/` | tmux 실행 로그 (각 로그 끝 `EXIT=<code>`), `run_all.log`에 순서 기록 |

## 재현 순서

```bash
# E0: 기존 이미지 평가 + 반례 보정 (CPU/GPU 약 10분)
python benchmark/build_items.py existing
python metrics/evaluate.py results/metrics_existing.csv benchmark/items_existing.json --heat diagnostics/heatmaps
python experiments/e0_make_synthetic.py
python metrics/evaluate.py results/metrics_E0.csv benchmark/items_E0.json
python experiments/e0_thresholds.py            # configs/thresholds_v0.json (이미 있으면 덮어쓰지 않음)
# 생성 전 궁합 점수
python experiments/compat_score.py && python metrics/evaluate.py results/metrics_compat.csv benchmark/items_compat.json
# E2: 배치 x 궁합 (GPU 약 30분)
bash experiments/run.sh E2 E2
bash experiments/eval_e2.sh
# E2b + E3 (GPU 약 40분)
bash experiments/run.sh E2b E2b --layouts paper --seeds 0-1 --plain_seeds '' --plain_b_seeds '' --cfg 10 --prio 0 --tag strong
bash experiments/run_e2b_e3.sh
# 사람 평가 패키지
python benchmark/make_human_set.py
python human_eval/build_package.py v1-20261127
python tests/test_human_pipeline.py
# 사람 평가 결과가 모이면 (human_eval/results/*.json)
python human_eval/aggregate.py --metrics results/metrics_human_set.csv
# 보고서
python reports/make_figures.py e0 existing e2 e3
python reports/make_report.py
```
