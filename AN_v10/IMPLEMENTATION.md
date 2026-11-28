# AN_v10 독립 검토용 구현 설명

실행 전 계획은 PLAN.md, 외부 구현 대조는 audit/source_review.txt, 실제 실행 소스는 audit/source_snapshots/에 있다. 이 문서는 기존 기법의 최초 발명을 주장하지 않는다. 모든 생성 backbone은 기존 SDXL Base 1.0이다.

## 좌표와 상태
- 종이 A와 거울 B는 별도 view의 latent를 갖는다. `W` = 기존 LPW 광학 forward, `V` = 정규화 scatter 기반 inverse. `V`를 역행렬/adjoint/pseudoinverse로 부르지 않는다.
- `a_t` = scheduler cumulative alpha. `x0=(z_t-sqrt(1-a_t)*eps)/sqrt(a_t)`.
- 기존 synchronization의 DDIM은 수정한 x0에서 direction을 다시 구한다. CFG++ 적용 A view만 direction=eps_unconditional로 교체한다. 이는 원래 CFG++와 geometry synchronization을 결합한 custom extension이다.
- baseline은 `runner.base`: CFG A/B 7.5/10, 30 DDIM steps, time-travel 20–80% 2회, early cut2 beta.5, late60% cut3 beta1, paper correction blur2. v9 negative는 원래 대상별 PARTS 목록과60%시작을 사용한다.

## E25: 후보 이미지 전달
`experiments/run.py:e25`, `ops.compatibility`, `sampler.LG10._sample`의 `target_img`/`b_initialized`.

A 단독을 먼저 고정하고 각 B_j에 대해 아래 cost를 사용한다.

J_j = mean_valid |L4(B_j-W(A))| + 0.5 mean_fp |V[L3(B_j-W(A))*valid]| + 0.25 mean_valid |Dx(B_j)-Dx(W(A))|.

`Dx`는 수평 인접 차이다. 이 수치는 의미 인식·분할·실제 사물 보존을 측정하지 않는다. subject_proxy는 border median과의 RGB 차이>.25인 영역으로, segmentation이 아니다. 무조건 작거나 흐린 B가 이득을 얻을 위험이 남아 있다. 후보 이미지와 inverse warp, overlay, 영역 proxy를 저장하고 시각 판정에서 별도 확인한다.

주입: 첫 frac>=.2에서 z_B=sqrt(a_t)E(B_j)+sqrt(1-a_t)xi. 그 뒤 일반 두-view denoising이 진행된다. 한 번의 실제 이미지-state 전달이며 프롬프트만 바꾼 실험이 아니다. target을 매 step 고정하는 방식은 아니다. 후보 모두를 완성하므로 selection vs random/사후 최선의 차이를 같은 후보 묶음에서 검토할 수 있다.

## E26: A-first / 독립적으로 이어지는 B 상태
`sampler._sample`, `a_only`, `persistent_b`.

1. f<q에서 A만 denoise(q=.2/.4).
2. 전환하는 현재 timestep에서 A의 clean을 새로 예측한다. raw noisy latent를 이미지로 해석하지 않는다.
3. B_init=W(D(x0_A))를 E로 encode하고 같은 a_t에서 re-noise한다.
4. 기본 초기화 대조에서는 이후 기존 RS 경로로 돌아간다.
5. persistent 대조에서는 B*=B+gamma(1-f)L3((W(A)-B)*valid), gamma=.5. 다음 B clean latent는 E(B*)+dz_B이다. 기존처럼 W(canonical A)로 매번 덮어쓰지 않는다.

같은 step의 B를 A 쪽으로 섞은 뒤 다시 A에 projection만 하는 것은 beta 축소와 대수적으로 같을 수 있다(단위 테스트로 확인). 여기서는 다음 step의 B denoiser 입력이 달라지며 실제 SDXL 다음 prediction 차이를 검증했다. A-first SDEdit는 일반 A 완성 이미지를 strength .7에서 재노이징하는 별도 대조이며 SDEdit 자체는 새 방법이 아니다.

## E27: 실제 regional prediction / mirror bands
`sampler.eps`, `ops.region_masks/regional_blend/mirror_bands`.

4개 서로 다른 사물 prompt마다 실제 conditional/unconditional SDXL forward를 계산한다. 공유된 noisy latent에서 얻은 eps_r를 soft footprint mask M_r로 결합한다.

eps_A = (eps_global + lambda sum_r M_r eps_r) / (1+lambda sum_r M_r), lambda=3.

M_r의 합은 soft footprint이다. 수동 사물 위치 annotation 없이 footprint bounding box의 네 중심에 따른 soft 거리 분할을 사용한다. 개별 사물의 올바른 의미·크기는 보장하지 않는다.

mirror residual bands: B0=L5, B1=L4-L5, B2=L3-L4, B3=I-L3. 가중치(1,1,1,0)는 정확히 L3. 실험(1,.5,.25,0)은 중간 구조의 제약을 약화한다. 이 band 변경만으로 새 사물 생성이나 null-space 보존을 주장하지 않는다.

## E28: 겹치는 patch / 다중 해상도
`sampler.eps`, `ops.patch_boxes/patch_window/aggregate_patches`.

같은 global noisy latent z_t에서 여러 overlapping crops를 추출한다. crop별 prompt와 원래 전체 해상도 및 crop좌표의 SDXL time_ids를 사용한다. epsilon patch를 positive-floor separable Hann weight로 scatter하고 weight합으로 나눈다. eps=(1-mix)eps_global+mix*eps_patches이며 하나의 global DDIM update를 한다.

1024 refinement: 768patch,512stride,mix.65,strength.45. M3는 A-only refinement, M4는 각 clean estimate에 기존 저장 PNG의 계산 반사를 anchor로 cut4 beta.5 보정한다. 원래 E20처럼 단일 whole-footprint img2img 후 끝에 한번 P3를 적용하는 것과 다르다. 생성 중 mirror 보정도 여전히 사물 구조를 손상시킬 수 있다. Bicubic M1은 생성으로 집계하지 않는다. M2 직접1536는 별도 조건, M5/6확대는 실제 시각 결과에 따라 결정한다.

## 문헌 기법
- APG `ops.apg`: x0 domain, negative momentum -.5(clip 전 accumulator 유지), L2 radius15, orthogonal projection(double precision), eta0, scale15. 특별조건 eta1/mu0/r=infty에서 CFG와 같다.
- CFG++ `sampler._guide_one/_sample`: lambda .6 guided clean, eps_u direction. view A 한정 후기 사용 대조와 단독 생성 검증.
- PAG `enhance.IdentitySelfAttention/perturbed_attention`: mid-block self-attn에서 attention map I, value/out projection/residual 유지. 추가 conditional forward 1개. cross-attn 유지, finally 원복.
- FreeU `enhance.freeu`: 설치된 diffusers constant-backbone reweight + skip Fourier filter. 공식 README의 spatial normalization과 차이를 명시한다. s1=.9,s2=.2,b1=1.3,b2=1.4. A view만 적용하고 원복.

## E29 예산
30/50/70% checkpoint마다 네 후보. j0은 현재 latent 그대로, 나머지는 현재t의 clean/noise residual을 분리해 sqrt(1-rho²)n+rho*xi(rho.25)로 재노이징한다. 예측 residual의 Gaussian 정규성을 주장하지 않는다. 독립 표준정규 두 입력에서 분산 보존을 검사했다.

분기 result의 누적 unet_samples에는 trunk가 들어 있다. 집계할 때 각 후보에서 parent counts를 빼고 trunk를 한 번만 더해야 한다. 현재 clean을 구한 공유4sample도 더한다. 독립4개와 branch4개는 동일한 개수이나 정확히 같은 FLOPs는 아니므로 실제 비용을 표시한다. U-Net batch sample수, Python forward수, latent-pixel evaluations, wall seconds를 구별한다. VAE와 LPW비용은 U-Net 수에 포함되지 않는다.

## 재현성과 제한
단위20개, GPU feature sanity, v8/v9 feature-off 및1024 비교, APG+persist 중단 재개, feature prediction/원복 계약 검사가 있다. exact equality는 테스트용 CPU scatter 및 resize backward와 GPU SDXL로 검사했다. 실제 CUDA baseline의 atomic 연산은 반복마다 다르며 30-step 반복 PSNR 약22.6dB가 관측됐다. 두번만으로 통계적 동등성을 주장하지 않는다.

각 run manifest는 prompt/seed/config/source/input tensor hash를 저장하고 완료 파일hash를 검증한다. source가 달라진 동일 이름 run은 거부한다. 실패로그를 지우지 않는다. 최종 mirror.png는 저장한 quantized paper.png에서 계산한다. 진단 xB/mirror_target은 MODEL 거울 좌표 예측이며 print로 쓰지 않는다(trace_semantics.json 참고). 인간 평가 및 실물 촬영 미실시를 성공으로 대신하지 않는다.

### E23 계측의 clamp 경계
저장된 before tensor는 projection의 raw 출력이지만 실제 reinterpret 입력은 clamp(-1,1)이다. 변화량 분석의 기준은 이 실제 clamped 입력으로 통일했다. raw projection 차이 P(edited)-P(before)의 energy와 후속 clamp까지 포함한 energy를 따로 기록한다. 최초 raw-before denominator로 계산했던 중간 분석은 audit/projection_diagnosis_before_clamp_audit.json에 보존한다. 모든 표시 PNG도 [-1,1] 범위를 clamp/quantize하므로 raw tensor energy를 곧바로 시각 사물 보존률이라고 해석하지 않는다.

### 고해상도 비교의 교란
같은 정수 seed라도 1024와1536의 noise grid 차원이 달라 동일한 물리 좌표의 초기 noise 또는 동일 구도를 뜻하지 않는다. direct1536는 한 seed/소재의 feasibility 대조이며 해상도만의 인과 효과를 통계적으로 분리하지 못한다. M1/M3/M4/M5는 저장된 같은 coarse PNG에서 출발하여 초기 구조를 더 직접적으로 통제한다. CLI/보고서에서 bicubic을 새로운 diffusion 생성으로 집계하지 않는다.

### Patch 경계의 실제 overlap
요청 stride512는 창 시작점의 기본 간격이다. 마지막 창은 끝 경계에 붙인다. 따라서1024/patch768에서는 실제 시작점이0,256이고 overlap은66.7%이다. 1536에서는0,512,768로 마지막 overlap이 더 크다. 명목상 stride만으로 모든 창의 overlap이33%라고 주장하지 않는다. `patch_layout_geometry.json`/`patch_layout_native.png`에 실제 창을 기록한다. 모든 경계가 덮이는지와 분모 양수, 순서 불변을 단위 검사했다.

### E27-E 정규화 detail update (추가 구현)
`experiments/constrained_detail.py`: L=LPF4∘LPW forward, L*는 autograd로 계산한 실제 transpose다. `down_graph`는 power-of-two 격자에서 기존 normalized bilinear up-adjoint와 같은 [1,3,3,1]/8 필터이며 입력 graph를 유지한다. 기존 src/lg/lpw.py의 forward와 값은 일치하지만 기존 normalized inverse와는 같은 연산이 아니다(상수 배율로도 일치하지 않는다는 검사 포함).

고정 부모 A0와 현재 patch clean 예측 Ac에 대해 d=Ac−A0, d'=d−ρL*(LL*+λI)^−1Ld, Ac'=A0+d'. ρ=1, λ=.01, CG64회/rtol1e−4의 정규화 근사다. 정확한 pseudoinverse 또는 정확한 null-space 연산으로 부르지 않는다. 계산은 pixel clean prediction에 적용하며 VAE·latent residual·clamp 뒤에도 정확히 유지된다고 보장하지 않는다. step별 CG 잔차·수렴/저주파 delta·clamp 후 delta, 최종 PNG의 delta를 모두 별도 저장한다.

ρ=1에서 반복 오차가 없는 해는 `min_u 0.5||u−d||² + (1/(2λ))||Lu||²`의 유일한 최소점이다. 정상방정식 `(I+L*L/λ)u=d`와 행렬 항등식으로 `u=d−L*(LL*+λI)^−1Ld`를 얻는다. λ>0이므로 정확히 풀어도 일반적으로 Lu=0은 아니다. ρ<1은 이 정규화 해와 원래 d의 선형 보간이다. 실제 코드는 이미지 전체 채널을 하나의 벡터로 보고 `LL*+λI`에 CG를 적용하며, dense 행렬의 직접 해와 비교하는 단위 검사가 이 대응을 확인한다. CG 선형계 잔차와 최종 거울 저주파 변화는 서로 다른 지표다.

CPU 수학 검사7개 `tests/test_adjoint.py`, 로그 `adjoint_math2.exitcode=0`. GPU 검사는 `detail_refine.py sanity`, matched M3/M4 비교는 `detail_refine.py experiments`; 실제 완료는 로그/JSON을 확인한다. 이 파일을 기록한 시점에는 GPU 대기 중이다. sampler src는 바꾸지 않고 scoped project10 교체/복구로 연결하며 외부 모듈과 driver SHA256을 manifest에 포함한다. 재개 시 기존 checkpoint의 counts 안에 step 진단을 함께 보존한다. 새로운 학습 가중치나 새로운 문헌 최초 기법을 주장하지 않는다.
