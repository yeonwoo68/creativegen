# AN_v10 — Composition / A-first / Regional / Patch generation

SDXL Base 1.0을 사용하는 독립 연구 코드. AN_v8·AN_v9 원본은 변경하지 않는다. 실험 성공과 기능 구현을 구분한다.

- 실행 전 계획·수식·예산: [PLAN.md](PLAN.md)
- 기존 코드·보고서 감사: [audit/review_findings.md](audit/review_findings.md)
- 논문/공개 구현 검토: [audit/source_review.txt](audit/source_review.txt)
- 단위 테스트: `tests/test_ops.py`; GPU 테스트: `tests/gpu_sanity.py`
- 실제 실행 상태: `logs/*.exitcode`, `logs/*.start`, `logs/*.end`
- 실제 코드 snapshot: `audit/source_snapshots/`; 모델·의존성: `audit/runtime_versions.txt`

## 핵심 코드

| 대상 | 파일/함수 | 실제 변경 |
|---|---|---|
| E25 | `ops.compatibility`, `experiments/run.py:e25`, `sampler.LG10._sample` | 후보 이미지를 생성·기하 비교하고 matching-noise B state로 주입 |
| E26 | `sampler.LG10._sample` a_only, persistent_b | A-only 후 W(A)로 B 초기화; B-compatible clean을 다음 B state에 전달 |
| E27 | `sampler.LG10.eps`, `ops.regional_blend`, `ops.mirror_bands` | 사물별 별도 U-Net prediction·mask 정규화; mirror band correction |
| E27-E | `experiments/constrained_detail.py`, `detail_refine.py` | graph-safe LPW forward와 실제 adjoint, 정규화 CG detail correction. 실제 완료 상태는 detail_sanity/detail_refinement 로그 확인 |
| E28 | `sampler.LG10.eps`, `ops.aggregate_patches` | 동일 noisy latent의 overlapping patches를 같은 timestep에서 합의 |
| APG | `ops.apg`, `_guide_one` | x0 parameterization·norm clip·negative momentum·parallel suppression |
| CFG++ | `ops.ddim`, `_guide_one`, `_sample` | lambda guidance + unconditional renoising |
| PAG | `enhance.IdentitySelfAttention`, `perturbed_attention` | 실제 midblock self-attention I perturbation, 별도 conditional prediction |
| FreeU | `enhance.freeu` | diffusers 지원 backbone/skip reweight를 A view에만 적용·원복 |
| 재개 | `_state`, `atomic_save`, `runner.Runner.run` | config/source/input hashes, latent/RNG/momentum, 완료 산출물 검사 |

## 실행

모든 테스트·실험은 tmux에서 실행한다. 예:

```bash
tmux new-session -d -s anv10_review_unit 'bash /root/creativegen/AN_v10/run_stage_v2.sh review_unit .venv/bin/python AN_v10/tests/test_ops.py'
tmux new-session -d -s anv10_review_e28 'bash /root/creativegen/AN_v10/run_stage_v2.sh review_e28 .venv/bin/python AN_v10/experiments/run.py e28'
```

최초 pipeline은 `e23 e25 e26 e27 e28 e24` 순서. 기본 2쌍×seed8/9, 후속 소재 확장과 held-out은 별도 driver. 개별 stage는 `experiments/run.py e25 --pairs lego_cheetah_p1 --seeds 8`. 이전에 완료한 의존 결과가 필요하다. **동시에 GPU 작업을 겹쳐 실행하지 않는다.** `run_stage.sh`, `run_pilot.sh`는 최초 실행의 역사적 파일이며 재사용하지 않는다. 새 실행은 반드시 `run_stage_v2.sh`와 새 로그 이름을 사용한다. 진행 중인 셸 파일은 편집하지 않는다.

재개는 같은 명령을 다시 실행하면 마지막 atomic `checkpoint.pt`부터 진행한다. `result.json`과 이미지 hash가 일치하는 완료 run은 건너뛴다. 설정/입력/source hash가 바뀌면 새 이름 또는 새 실험 폴더를 사용한다. 코드 변경을 숨기고 기존 결과를 덮어쓰지 않는다. 재개 시 CUDA atomic scatter 때문에 bit equality는 보장되지 않으며, deterministic 감사 연산에서는 exact resume를 검증했다.

가중치: `stabilityai/stable-diffusion-xl-base-1.0`, fp16 U-Net/text, fp32 VAE. 기존 환경의 HF_HOME=`/dev/shm/creativegen-hf`. 새 생성 가중치 없음. CLIP는 평가만 사용한다.

## 결과 해석

`paper.png`가 최종 원본. `mirror.png`/`scene.png`는 이 PNG를 다시 읽어 계산한 반사/배치이며 **실물 촬영 아님**. `crop_inside.png`/`crop_outside.png`는 고정 규칙 crop. `trajectory.jpg`는 각 시점의 순서를 한 이미지에 모은 것. B 단독 이미지를 반사 결과로 대신하지 않는다.

`unet_calls`는 실제 forward 호출 수, `unet_samples`는 배치 내 샘플 합(conditional/unconditional 포함), `unet_latent_pixels`는 해상도 차이를 드러내는 보조 계산량이다. 단순 denoising step 수와 혼동하지 않는다. `seconds`는 sampling, `wall_seconds_including_save`는 저장 포함. 재개 run의 counts는 누적, 시간은 해당 invocation이므로 별도 실행 로그와 함께 해석한다.

사람 평가·실물 촬영은 실제 수행 전 미실시다. 자동 reveal/leak/Q score만으로 성공을 확정하지 않는다. 최종 한국어 PDF·모든 결과 부록·번호순 이미지 폴더는 저장소 `보고서/`에 생성한다.
