# AN_v10 실행 전 계획 — 2026-11-28 UTC

목표: 일반 SDXL 수준의 종이 사물·구도와 계산 반사 B의 인식, 형태 은닉을 함께 개선한다. 논문 19–21쪽은 시각 목표이며 달성 여부를 점수로 대신하지 않는다. 기존 v8/v9를 변경하지 않는다.

## 사전 감사 및 중복
`audit/inventory.json`에 AN_v1–9 코드 함수 목록·결과 수·실행 records를 기록했다. 보고서 전체 페이지 텍스트는 audit에 보존했다. v1 LPW 재현, v2 주파수/아르침볼도, v3 원통 다방향, v4 조각 은닉, v5 말아 세운 종이, v6 거울 모양, v7 논문 원통 기하, v8 동기화·Mirror-first·주파수·prompt·CFG, v9 negative·재생성·후보 선택을 확인한다. v9 E20는 `reinterpret` 직후 `project(cut3,beta1)`이며 저장 before/after에 projection 전 이미지가 없다. 원인 확정에는 추가 계측이 필요하다.

## 파일과 수식
- `src/ops.py`: APG, DDIM/CFG++, noise mixing, overlap aggregation, regional masks, compatibility, band correction의 순수 연산.
- `src/sampler.py`: SDXL Base만 사용. sequential conditional/unconditional U-Net, APG의 x0 공간 적용, PAG self-attention identity 교체, FreeU A-view scoped 적용. baseline v9 계산 순서 유지하는 sampler와 새 독립 state 경로.
- `src/runner.py`, `experiments/run.py`: 실험 명세 hash, atomic 단계 checkpoint, RNG/APG momentum/진행 index 복원, 완료 산출물 검증, NFE/시간/VRAM 기록.
- `tests/test_ops.py`, `tests/gpu_sanity.py`: 수학·지원 기능·baseline 동등성·실제 SDXL·중단 재개 검증.
- `reports/build.py`: 한국어 PDF, 큰 비교·고정 crop·모든 결과 부록, 실제 계산 반사임을 명시.

기호: W는 기존 광학 forward LPW, V는 정규화 scatter 기반 inverse LPW (엄밀한 역행렬이나 adjoint로 부르지 않는다), L_c는 pyramid c번째부터 재구성한 lowpass, E/D는 VAE.
기준 RS: C=A+β V[(L_c(B)-L_c(WA))valid], 종이 correction blur=2. 기존 latent residual 동기화도 유지한다.
E25: 각 B_j에 대해 J_j=mean_valid|L_4(B_j-WA)| + 0.5 mean_fp|V L_3(B_j-WA)| + 0.25 edge mismatch. 이는 의미 평가가 아닌 수정량 proxy다. 각 후보의 B 단독·inverse warp·composition/cost를 모두 저장한다. 선택된 **이미지** E(B_j)를 matching t에서 sqrt(a)E(B_j)+sqrt(1-a)noise로 B state에 주입, 이후 B denoiser에 계속 전달한다. 같은 후보 예산의 무작위 후보 대조 및 후보 전부 완성 비교를 둔다. B가 작아지는 편법은 시각 검토에서 탈락한다.
E26: 최초 q=0.2/0.4 동안 A만 denoise. 전환 직전 예측 A의 W(A)를 encode하고 그 step의 a_t에 맞추어 B를 re-noise한다. 추가 AF5는 B_clean=E[B+γ L_c(WA-B)]+B latent residual을 다음 B step에 직접 전달하고 A는 RS 결과로 진행한다. B state를 매번 W(C)로 덮지 않아 단일 β 축소와 다르다. A-only와 full A SDEdit를 분리하고 기존 v8 E8와 차이를 기록한다.
E27: ε_A=(ε_global+λ Σ M_r ε_r)/(1+λ Σ M_r). 각 ε_r는 서로 다른 사물 prompt로 실제 별도 U-Net 평가. mask는 footprint의 고정 deterministic 영역 분할에서 유도, 겹침 정규화. 지역 조건은 기존의 global footprint prompt와 다르다. 선택적 midband 보호: d=C-A; d'=d-κ region (L_2(d)-L_4(d)); 이는 제약 완화이며 null-space 또는 새 사물 생성 자체로 주장하지 않는다.
E28: 동일 noisy global latent의 overlapping crops에서 ε_p 예측, Σ scatter(w_p ε_p)/Σ scatter(w_p), global ε와 혼합. 모든 patch는 같은 t, 하나의 global update. patch마다 사물 prompt를 사용하고 crop 좌표 SDXL conditioning을 기록. 1024 image SDEdit refinement와 1536 coarse-to-fine을 구분. mirror constraint는 clean prediction에서 cut4 보정; 무제약/제약 동일 noise 비교. M1 bicubic, M2 1536 direct, M3 patch, M4 patch+constraint. M5/6는 시각 개선이 있을 때만 확대.
APG: D_c/u=(z-sqrt(1-a)ε_c/u)/sqrt(a); m=D_c-D_u+μm_prev; m를 L2 radius r로 clip; projection m_parallel=<m,D_c>/||D_c||² D_c; D_apg=D_c+(s-1)(m_perp+ηm_parallel). SDXL 논문 설정 η=0,r=15,μ=-0.5, s=15의 소규모 시험 + 동일 scale CFG 대조.
CFG++: ε_λ=ε_u+λ(ε_c-ε_u), λ=0.6; z_prev=sqrt(a_prev)x0_sync+sqrt(1-a_prev)ε_u. synchronization 결합은 custom extension이며 원논문의 보장으로 부르지 않는다.
PAG: ε=ε_CFG+s_pag(ε_c-ε_perturbed), mid-block self-attention map을 I로 바꾸어 V만 통과시키며 cross-attention은 유지. perturbation forward 수를 별도 기록.
FreeU: SDXL 권장 b1=1.3,b2=1.4,s1=.9,s2=.2. backbone 채널 및 skip FFT 저주파 재가중. diffusers 지원 연산 사용, A view 직후 원복.
E29: clean estimate와 noise residual 분리 후 n'=sqrt(1-ρ²)n+ρξ, scheduler matching re-noise. 모델 residual n은 정확한 표준정규라고 보장하지 않으며 분산 보존 주장은 독립 표준정규 입력 테스트에 한정. 30/50/70% 분기 4개 끝까지 완료, 동일 forward 예산 독립 seed 대조.

## 테스트와 판정
1. APG η1/μ0/r∞=CFG, projection orthogonality·norm cap·momentum reset.
2. CFG++ unconditional direction과 표준 DDIM 차이, a_prev=1 terminal.
3. affine noising mean/variance, overlap coverage·상수 보존·순서 불변, region 바깥 동일성.
4. E25 실제 B latent 변화, E26 off=baseline 및 B 전달이 다음 prediction을 바꿈, band identity, FreeU/PAG restoration.
5. 실제 GPU 256/512 sanity + 1024 baseline 재현. 모든 기능 off에서 기존 v8/v9 same seed 결과 비교. full vs interrupted resume 동일성.
6. 원본과 계산 반사·scene·고정 내부/외부 crop, 단계별 이미지·latent 저장. 자동 점수는 진단. AI 시각 검토와 사람 평가를 구별.

## 실행 순서/예산 (실제 pilot 시간으로 수정)
A10020GB 단일 GPU, 초기 약 6 GPU시간 (엄격 한도 아님). seed8,9 개발; seed12,13 일반화. 30 DDIM steps, baseline time travel=2 (20–80%).
E23 감사·동등성·연산 진단 ~0.6h; E24 single view + 2쌍×2seed 소규모 ~0.6h; E25 2쌍 후보4부터 시작, 유망시 4쌍×8 ~1.2h; E26 2쌍×2seed 후 확장 ~1.2h; E27 ~0.9h; E28 ~0.9h; E29/E30 ~0.6h. 후보·baseline 준비 비용 포함. 많은 반복보다 core E25–28 각각의 실행 증거 우선.
B0–B5 정확히 일치하는 기존 run은 재사용. 새 seed baseline은 v8/v9 둘 다 생성. core pilot이 실패하면 구도/state/patch 기작을 분석하고 수정, CFG/beta 무작위 sweep으로 돌아가지 않는다.
모든 실험·테스트는 새 tmux 세션 `anv10_20261128_*`에서 실행, logs/*.log와 *.exitcode 기록. 기존 tmux 세션 변경 금지. 최대 할당 20GB 미만, patch/view sequential. 기존 pretrained 생성 가중치 외 추가 없음.

## 보고/독립 검토
모든 실행 상태는 완료/실패/미실행/조건부보류로 분리한다. 구현했다고 할 때는 unit + GPU sanity가 모두 통과한 기능만 의미한다. 사람 평가·실물 촬영은 실제 확보 전 미실시. 최종 3–5개 출력용 파일은 실제 원통 치수·기하에서 환산하며 실물 품질 주장 금지.

## 구현 전후 감사 수정 (첫 결과 생성 전)
- E27 band 제어는 사용자 명세에 맞춰 **거울 공간**으로 통일했다. 위 초안의 종이 공간 d' midband 보호는 실행하지 않는다. 실제 `mirror_bands`: L5, L4-L5, L3-L4, I-L3의 네 band. F0=(1,1,1,0)은 정확히 L3, 시험 F3=(1,.5,.25,0). cutoff의 대략적 픽셀 크기는 이상적 brick-wall 필터가 아니다.
- 저장장치 여유 약 2.9GB 확인. 기존 결과를 삭제하지 않는다. 최종 종이/계산 반사/scene/crop은 PNG, trajectory는 순서가 고정된 한 JPEG, branch checkpoint는 latent/RNG/momentum만 보존한다. 실행 중 진단 tensor는 checkpoint에 일시 보관하고 완료 후 중복된 진단 payload만 제거한다. E23 원본 연산 tensor는 별도 보존한다.
- 첫 GPU 실행은 HF_HOME 미지정으로 실패(exit1), 기존 `/dev/shm/creativegen-hf` 캐시로 해결. 초기 exact equality 실패는 CUDA grid_sample backward 및 pyramid resize backward의 atomic reduction 비결정성으로 분리했다. 두 연산을 CPU deterministic으로 교체한 **감사용** SDXL GPU 테스트에서 v8/v9 maxdiff=0을 얻었다. 실제 생성은 기존 GPU 연산을 유지한다.
- 256 sanity에서 cut5 pyramid 길이 부족을 발견, band decomposition의 최소 깊이를 6으로 지정했다. 1024 생산 조건의 필터는 변하지 않는다.
- FreeU는 설치된 diffusers의 constant backbone scaling 구현을 사용한다. 공식 README의 spatially normalized backbone scaling과 동일하다고 부르지 않는다. FFT skip filtering 및 decoder 첫 두 stage reweight는 동일한 계열이며 보고서에 구현 차이를 명시한다.

## 첫 baseline 시각 검토 후 추가 (E25 후보 생성 전)
새 seed8/9 LEGO에서는 일반 B는 정상이나 baseline 계산 반사에서 치타가 유지되지 않는 실패가 관찰되었다. 따라서 E23의 최초 LEGO 진단 외에 B 얼굴이 남는 lion seed8 진단도 추가한다. 이미 완료한 lion baseline/단독 A/B는 재사용한다. 기존 sampler의 생산 CUDA repeat2회도 추가해 낮은 반사 품질이 새로운 loop 오류인지 반복 편차인지 검증한다. 이 추가 원인검사 비용은 별도 기록한다.

## E23 시각 진단 중 수정
LEGO와 lion 모두 img2img 직후에는 A 장면이 돌아오지만 projection 직후 큰 B 형태/색상과 곡선이 복귀했다. 이는 수치 energy를 의미 사물 수로 해석한 결과가 아니라 저장된 연산별 이미지의 AI 시각 검토다. cut별로 새 변화 d, P(edited)-P(before), 제거된 차이를 동일 색 범위로 표시하고 위치별 RMS도 기록한다. 위치별 RMS는 null-space의 엄밀한 증명이 아니다.
생산 CUDA 30-step 반복의 legacy-new PSNR 22.28 dB, legacy-legacy 22.63 dB는 비결정성이 작지 않음을 보여준다. 두 반복만으로 분포의 동등성을 통계적으로 입증했다고 주장하지 않는다. 결정론적 감사에서 별도로 loop 수식 일치(maxdiff0)를 확인했다.

## Pilot 진행 중 확정한 후속 비교
- E23 누락 B0–B3를 LEGO/lion seed8에서 추가한다. B4/B5는 같은 seed의 완료 v8/v9를 재사용. 40/80% hard transition과 C3도 같은 두 사례만 추가한다(광범위 CFG/cut sweep 아님).
- E29는 30/50/70%별 4개 후보를 전부 완성하고 seed108–111 독립4개와 비용을 함께 기록한다. 최종 후보를 하나만 골라 방법 우월로 해석하지 않는다.
- E30는 사전 확정된 ceramic garden→owl, miniature harbor→dolphin 및 seed12/13을 사용한다. 일반 SDXL A/B 먼저 생성·시각 검토. 이후 별도 final_protocol.json에 pilot에서 선택한 A-first/local 및 조합을 고정한 뒤 7조건 비교. 새로운 dolphin은 기존65개 label에 없으므로 자동 의미 평가 미실시, 사람 평가 필요로 표시한다.
- 이 후속 실행은 pilot 완료/exit0 뒤 순차 실행한다. 20GB GPU에 모델 여러 개를 동시에 적재하지 않는다.

## E28 시작 전 해상도 통제 수정
1536에서 native cut2/3는1024와 물리 cutoff가 다르다. `experiments/resolution.py`에 L_c^R = U_R L_c^1024 D_1024를 정의했다(area downsample/bilinear upsample). correction blur도1024 기준으로 실행한다. normalized physical geometry는 그대로다. 1024에서는 기존 project를 그대로 호출한다. 이 모듈은 src_hash 외 별도SHA256을 highres manifest.dependencies에 저장한다. 1536 4-step 실제 SDXL sanity 및 reference identity/linearity/constant/frequency응답 검사 후 direct1536를 실행한다. highres grid sampling 자체는1024와 같지 않으며 이 제어가 모든 scale 효과를 제거하지는 않는다.

## E25 시각 검토 중 추가한 기작 대조
처음 나온 후보는 실제 포즈를 바꾸지만 종이의 blur/큰 곡선은 남는다. 프롬프트 효과와 latent 주입 효과를 섞어 주장하지 않도록, 기하 cost로 선택한 후보의 **동일 prompt, 동일 seed, B image 주입 OFF** 대조를 추가한다(E25_ablation, 최대4개). 기본 candidate0의 주입OFF는 이미 v8 baseline이므로 재사용한다. 이는 사후 기작 진단이며 실행 전 pilot 목록의 일부였다고 표현하지 않는다.

## 01:50 UTC 후속 소재 확장 확정 (해당 이미지 생성 전)
초기16개 E25 공동 생성은 pose 변화가 뚜렷하지만 세 성공 조건을 동시에 충족하지 못했다. 고양잇과 두 소재만으로 구도/재료 호환성 가설 전체를 기각하지 않도록 목판화 마을→부엉이, 자수 꽃밭→벌새를 추가한다. 일반 A/B 및 v8/v9 대조, 4구도×seed8/9의 모든 후보를 완성하여 총4쌍×8개 B pool을 확보한다. 자동 cost의 실패를 숨기거나 새 점수로 사후 최적화하지 않는다.
E26는 early20(덜 파괴적인 초기 조건)와 state40(별도 B-state 기작), E27은 regional_P3와 regional_band를 같은새소재/seed에서 비교한다. E24는 처음 두쌍 pilot에서만 수행한다. 열대우림/흑표범과 산호초/문어의 추가 개발 확장은 이번 단계에서는 보류; 새 두 소재를 먼저 선택해 고양잇과 편중을 줄인다. 추정 추가GPU비용0.7~0.9h, 초기6h 예산 내.
래퍼 재진입 사고 이후의 재개/로그 규칙은 audit/wrapper_incident/README.md 및 run_stage_v2.sh를 따른다. 원래 생성 결과를 다시 만들지 않는다.
Held-out 이미지 생성 전 object prompt의 형식을 개발쌍과 동일하게 맞췄다: 각 지역 문구 앞에 원래 A scene/style prompt를 붙인다. 전역 scene을 유지하는 지역 생성이라는 비교 조건을 맞춘 변경이며 held-out 결과를 보고 바꾼 것이 아니다. 주제/seed/A/B/후보 구도는 원래 사전 목록 그대로다.
02:18 UTC 이전 후속 수정: 초기 E26 전체16개를 본 결과 SDEdit+adaptive는 LEGO에서 점무늬/곡선 아티팩트를 만들지만 lion에서는 종이 재질과 반사 얼굴을 더 분명히 유지한다(여전히 형태 누출 실패). 소재 의존성을 확인하기 위해 추가 두 소재에서도 이 조건4개를 포함한다. AF1 대조는 기존 E8 lgsdedit_proj3_60 수식 그대로 새 p1/seed8,9에 적용한다: 일반 A/B에서 proj3 composite를 만든 뒤 C3 joint SDEdit strength.6. 원래0/1seed 결과는 재생성하지 않는다. 기존 기법으로 명시하고 composite float tensor를 캐시해 재개 시 재계산 편차를 막는다. 추가예상0.15h.
E28 최초 GPU 사전검사: reference identity의 bitwise assert가4.47e-8 max error로 실패(exit1). LPW down의 CUDA resize-adjoint atomic reduction은 반복 비결정적이다. CPU exact 비교는 유지하고 GPU float32 비교는atol2e-7,rtol1e-5로 명시해 재시험한다. 아직1536 본 실험은 시작되지 않았다. 실패로그 e28.log 보존, 재시험 e28_retry1, 후속 remaining_v3/development_wait2. 실행 중인 셸 파일은 수정하지 않았다.

## 02:23 UTC 이후 E28 관찰에 따른 확장
M3/M4는 LEGO 창문·지붕·화분, lion의 종이 나무와 산악 층을 실제로 복원한다. 동시에 B 소실/형태 누출이 남아 성공은 아니다. 이 사물 생성 가능성을 근거로 M5 1024→1536 shared patch를 두 소재 seed8에서 실행한다. M6는 M5 그림 확인 전에는 허용하지 않는다. `configs/multiscale_decision.json`에 근거와 비교 대조를 저장했다.
지역 prediction과 단순 cutoff 완화의 효과를 분리하기 위해 두 소재 seed8에서 후기 cut4/5만 바꾼 네 대조도 추가한다. 기존 low-pass family이며 새로운 알고리즘으로 세지 않는다. 개발 소재 확장 및 M5 뒤 순차 실행한다.

## E25 같은 pool 선택 비교의 사후 분석 규칙
초기 두 소재의 결과를 이미 본 뒤 `composition_summary.py`의 무작위 규칙을 고정했다: Python `random.Random(f'ANv10:{pair}:{seed}:20261128').randrange(pool_size)`. 기하 cost 최저/최고/이 무작위 후보/원래 구도 후보를 이미 모두 완성한 같은 pool에서 비교한다. 초기 두 소재에서 사전 등록된 무작위 검증이라고 주장하지 않는다. 결과를 보고 다시 추첨하지 않는다. 새 목판화/자수 pool은 아직 생성 전이다. 모든 정책 비용에 동일한 일반 A와 전체 B 후보 생성 비용을 포함한다.

후속 schema 검사에서 잘못된 공통 가정을 발견했다. `pairs_v10.json`의 원래 held-out 구성은 소재별/seed별 B 후보2개, 지역 prompt4개이며 개발 소재의 B4개와 다르다. config는 바꾸지 않고 검사와 완료 수/비용 계산을 실제 구성에 맞춘다. Held-out E25는 같은 cost/state 전달 규칙을 사용하되 더 작은 후보 예산이라는 한계를 명시한다. 최종 E30 예상은 단독/후보 포함40run이다.

## 03:30 UTC E27-E 조건 충족에 따른 추가 구현 (GPU 실행 전)
M3/M4의 실제 창문·화분·종이 나무 생성은 명세의 '새 사물 생성 가능성'을 충족한다. 동시 성공은 아직 아니지만 이를 이유로 E27-E까지 보류하지 않고 정규화 detail projection을 추가한다. 실행 중인 src는 그대로 두고 `experiments/constrained_detail.py`에 L=mirror LPF4 ∘ 실제 LPW forward와 adjoint L*를 구현한다. 기존 `lpw.down`의 graph 단절을 피하는 factor2 [1,3,3,1]/8 separable 연산은 원래 forward와 수치 일치 검사를 거친다. 정규화 해 d'=d−ρL*(LL*+λI)^−1Ld, ρ=1,λ=.01,CG 최대24회/rtol1e−4. 정확한 pseudoinverse나 null-space projector로 부르지 않고 수렴 여부·clamp 후 잔차·최종 PNG 저주파 변화를 기록한다.
CPU6검사(adjoints/directional derivative/forward value/dense solve/zero/rho0/detail retention) exit0. 실제 GPU adjoint와 SDXL sanity는 별도 대기 중이며 통과 전 기능 완료를 주장하지 않는다. 기존 M3/M4와 같은 seed·baseline·patch·strength.45로 초기2소재×seed8/9 총4개를 비교한다. 신규 학습 가중치 없음. 예상 추가5~15GPU분. 기존 cut_controls 뒤 순차 실행, driver/module hash를 각 manifest에 기록한다. 이 결과까지 본 뒤 최종 일반화 protocol을 고정한다.
03:40 UTC 수치검사 후, GPU 실행 전 수정: 기존 lion M3−baseline의1024px delta를 CPU에서24회 CG로 시험했다. mirror LPF delta RMS .123902→.003210, 변화 energy .6945이나 선형계 상대잔차 .01895로 목표1e−4에 미달했다. 이 수렴 한계 때문에 production/sanity 상한을64회로 높인다. 연산 정의/λ/ρ는 그대로이고, 24회 진단 JSON과 로그를 보존한다. 추가64회 CPU검사도 별도 로그로 실행하며 수렴 실패를 숨기지 않는다. 낮은 L4 잔차/energy 보존은 실제 사물 보존 또는 작품성의 증거가 아니다.
64회 CPU probe는 상대잔차4.7805e−4로 여전히1e−4 미달, L4 RMS .002262, delta energy .6934였다. 목표 tolerance를 낮추지 않는다. production은 명시된64회 근사로 실행하고 실제 수렴 실패를 그대로 표시한다. 추가 GPU sanity에 중단/재개 및 step 진단prefix 보존 검사를 포함한다. native CUDA adjoint scatter의 비결정성을 고려해 이 새 operator의 GPU 재개 비교는atol=rtol=2e−4이며, 기존 deterministic-audit exact 검사를 대체하지 않는다.

## 03:54 UTC 일반화 이전 조합 검증 추가
새로운 held-out에서 조합을 처음 시험하지 않도록 개발4소재 seed8에서 E25 선택B + A-only20% + persistent adaptive B + regional P3를 먼저 실행한다. 새로운 수식이 아니라 검증한 기작들의 결합이다. 이 조합에서 전환 시 B는 W(A) 대신 선택한 B 이미지로 초기화된다는 차이를 명시한다. actual256px GPU sanity 후1024px4개를 실행하고 결과를 본 뒤 final_protocol을 고정한다. 추가 예상5~8GPU분. 새개발 driver는 detail_wait 완료 뒤 순차 실행하며, 최종7조건의 조합은 이 개발 근거를 참고한다. 기존 code/결과 수정 없음; 새 stage `E30_development_combination`.

## 04:35 UTC E25 자수 관찰에 따른 패치 적용 소재 확장
E25 네 소재 공동 후보32개를 모두 확인한 뒤, 자수 seed9의 꽃/잎 경계와 벌새 반사가 상대적으로 함께 유지되는 것을 관찰했다. 큰 날개·몸통이 종이에 남아 성공은 아니므로, 이미 구현한 M4 및 regularized-adjoint 패치를 이 소재의 **고정 기하 규칙 선택 후보**에 적용한다. seed8/9 모두 실행해 한 장의 우연만 골라 재생성하지 않는다. 새 알고리즘이 아닌 부모 이미지/소재 확장이며, 초기 두 소재의 patch 실험으로 소급하지 않는다.
`experiments/material_refinement.py`, `E28_material_refinement` 네 run, 같은768patch/512stride/.65mix/.45strength/cut4. 기존 normalized inverse beta.5와 rho1/lambda.01/CG64를 비교한다. GPU detail sanity 통과와 개발 조합 완료 후 순차 실행, 추가 예상4–6 GPU분. E25 부모 비용에는 일반 A와 전체 B 후보 생성까지 포함한다. 이후 held-out protocol을 고정한다. M6를 추가하면 이 단계까지 끝난 후 실행하여 GPU 중복을 피한다.

04:44 UTC M5 두 결과/crop 검토 후: LEGO의 치타 소실과 넓은 흐림, lion의 큰 얼굴/U형 형태와 층상 흐림이 남으며 의미 있는 추가 사물 회복을 확인하지 못했다. M6 2048은 실행하지 않는다. 이는 실제 M5 그림에 따른 조건부 중단이며, 2048 driver 경로는 미시험으로 명시한다. configs/multiscale_decision.json의1536 결정 근거는 보존하고 별도2048 근거/시각을 추가했다.
