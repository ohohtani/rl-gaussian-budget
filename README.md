# 가우시안 예산 정책의 강화학습: Feed-forward 3DGS(MVSplat)에서 어느 블록을 병합할까?

> 강화학습 과제 · 양시헌 (120260614) · 정민주 (120260620)
> **처음이면 [빠른 시작](#빠른-시작-처음-실행하는-분을-위한-5단계)부터** · 보고서: [REPORT.md](REPORT.md) · 발표 자료: [docs/gaussian_budget_rl.pdf](docs/gaussian_budget_rl.pdf) ([.pptx](docs/gaussian_budget_rl.pptx)) · 학습된 정책: [rl_ffgs_policies.zip](#학습된-정책-내려받기)

**무엇을 하나.** MVSplat은 사진 2장으로 3D 장면을 한 번에 만들고, 픽셀마다 가우시안을 하나씩 둔다(131,072개). 이 저장소는 그중 2×2 블록의 75%를 병합해 가우시안을 **43.75%**로 줄일 때, **어느 블록을 병합할지**를 강화학습 정책으로 고른다.
- 행동은 32,768개의 이진 결정이고, 보상은 렌더 품질이다.
- 장면 PSNR 하나를 보상으로 주면 1만 개의 서로 다른 결정이 0.03 dB의 차이를 나눠 갖는다. 이 credit assignment 문제를 **블록 보상**으로 푼다: 블록마다 자기 가우시안이 그려지는 자리의 오차를 보상으로 준다.
- 블록 보상의 효과는 REINFORCE, PPO, GRPO 세 추정량 모두에서 검증했다.

## 빠른 시작: 처음 실행하는 분을 위한 5단계

처음 실행할 때는 이 절의 5단계만 따라 하면 된다. 학습된 정책을 받아 테스트 장면 5개에서 결과를 직접 확인한다.
- 걸리는 시간: 설치 약 10~20분, 데이터 약 1 GB, 데모 약 1분.
- 학습은 필요 없다.
- 아래 명령은 Windows 기준이다. cmd와 PowerShell 어느 쪽에서도 그대로 된다. Linux는 각 단계의 괄호 안 명령을 쓴다.

**준비물** (미리 설치):

| 준비물 | 확인 명령 | 비고 |
|---|---|---|
| NVIDIA GPU + 드라이버 | `nvidia-smi` | 데모는 GPU 메모리 약 2 GB(실측 1.9 GB). 학습·결과는 RTX 3090 24 GB에서 했다 |
| CUDA Toolkit 13.x | `nvcc --version` | rasterizer 컴파일용. Linux는 12.6도 가능 |
| Visual Studio 2022 Build Tools, "C++를 사용한 데스크톱 개발" | — | Windows만 필요. rasterizer 컴파일용 |
| [uv](https://docs.astral.sh/uv/) | `uv --version` | Python 3.12 가상환경을 자동으로 만든다 |
| git | `git --version` | |

**1. 저장소 받기**
```bash
git clone https://github.com/ohohtani/rl-gaussian-budget.git
cd rl-gaussian-budget
```

**2. 설치**: 가상환경, PyTorch, MVSplat, rasterizer를 한 번에 설치한다. 명령 프롬프트(cmd)와 PowerShell 모두 아래 그대로 입력한다.
```bat
.\setup_windows.bat
```
(Linux: `TORCH_CUDA=cu130 bash setup_linux.sh`)

마지막 줄이 `OK 2.13.0+cu130 True`이면 성공이다. `True`는 GPU를 찾았다는 뜻이다.

**3. 데이터와 MVSplat 체크포인트 받기** (평가용만, 약 1 GB). 받은 파일의 SHA-256 검사도 자동으로 한다.
```bat
.venv\Scripts\python download_data.py --test_only
```
(Linux: `.venv/bin/python download_data.py --test_only`)

**4. 학습된 정책 받기**
- [rl_ffgs_policies.zip](https://github.com/ohohtani/rl-gaussian-budget/releases/download/v1.0/rl_ffgs_policies.zip)(30 MB)을 받는다.
- 저장소 폴더에 그대로 압축을 푼다. `runs\lgrpo_m0.75_s0_fix.pt` 같은 파일 41개가 생기면 된다.

명령으로 받으려면 다음과 같이 한다.
```bat
curl.exe -L -o rl_ffgs_policies.zip https://github.com/ohohtani/rl-gaussian-budget/releases/download/v1.0/rl_ffgs_policies.zip
tar -xf rl_ffgs_policies.zip
```
(Linux: `curl -L -O <위 주소> && unzip rl_ffgs_policies.zip`)

**5. 데모 실행**
```bat
.venv\Scripts\python demo.py
```
- 대표 방법(블록 보상 GRPO, 시드 0) 정책을 테스트 장면 5개에 적용한다.
- 같은 예산(가우시안 43.75%)의 colvar 규칙, 병합하지 않은 원본과 비교한다.
- 이 저장소의 RTX 3090에서는 아래처럼 나온다.

```
mean over 5 scenes (PSNR dB / SSIM / LPIPS, lower LPIPS is better)
  no merging    131072 Gaussians  25.341 / 0.8854 / 0.1098
  colvar rule    57344 Gaussians  23.539 / 0.8390 / 0.1846
  policy         57344 Gaussians  24.014 / 0.8557 / 0.1760
  policy - colvar: PSNR +0.474 dB, better in 3/5 scenes
check vs runs/eval130.json (5 scenes): max |difference| = 0 (identical)
```
- 마지막 줄은 데모 수치를 보고서 표의 원천 값(`runs/eval130.json`)과 대조한 결과다. 같은 GPU와 torch에서는 0이 나오고, 다른 GPU에서는 0.01 안팎의 차이가 날 수 있다.
- `demo_out\scene0.png` ~ `scene4.png`에 비교 그림이 저장된다. 그림은 정답 | 원본 | colvar 규칙 | 정책 순서다.
- 장면 수나 정책을 바꿀 수 있다: `python demo.py --n 20`, `python demo.py --policy runs\ppo_m0.75_s0_loc.pt`.
- 5장면은 맛보기라서 평균이 130장면 표와 다르다. 130장면 전체 결과(colvar 대비 +1.13 dB)를 확인하는 방법은 아래 [실행](#실행)의 A에 있다.

**자주 막히는 곳**

| 증상 | 해결 |
|---|---|
| `Visual Studio C++ build tools not found` | VS 2022 Build Tools에서 "C++를 사용한 데스크톱 개발" 워크로드를 설치한다 |
| 2단계 마지막 줄이 `... False` | GPU 드라이버가 CUDA 13을 지원하는지 `nvidia-smi`로 확인한다 (드라이버 580 이상) |
| `policy not found` | 4단계의 zip을 **저장소 폴더 바로 아래**에 풀었는지 확인한다 (`runs\*.pt`가 있어야 함) |
| `SHA-256 mismatch` | 다운로드가 깨진 것이다. 해당 파일을 지우고 3단계를 다시 실행한다 (다 받은 파일은 건너뜀) |
| 그 밖의 명령에서 `python`이 가리키는 것 | 이 README의 `python`은 모두 `.venv\Scripts\python`(Linux `.venv/bin/python`)이다. 가상환경을 켜려면 `.venv\Scripts\activate` |

학습을 처음부터 다시 하는 방법과 전체 평가는 아래 [실행](#실행)에 있다. 학습에는 train 데이터 약 3 GB가 더 필요하다(`download_data.py`).

## 결과 (RE10K 테스트 130장면 = 개발 40 + 하이퍼파라미터 선택에 쓰지 않은 90, 가우시안 43.75%, 최종 step 정책)

| 추정량 | 보상 | 시드 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| (기준) 원본, 병합 없음 | – | – | 27.223 | 0.887 | 0.115 |
| (규칙) 무작위 | – | – | 21.581 | 0.694 | 0.361 |
| (규칙) colvar: 색 변화가 작은 블록부터 | – | – | 22.022 | 0.787 | 0.236 |
| REINFORCE | 장면 | 5 | 21.444 ±0.494 | 0.818 | 0.212 |
| REINFORCE | 블록 | 5 | 22.982 ±0.075 | 0.815 | 0.220 |
| PPO | 장면 | 5 | 22.473 ±0.227 | 0.813 | 0.220 |
| PPO | 블록 | 5 | **23.199** ±0.016 | 0.809 | 0.232 |
| GRPO | 장면 | 5 | 22.505 ±0.039 | 0.818 | 0.216 |
| GRPO | 장면, −MSE (대조군) | 5 | 22.460 ±0.101 | 0.820 | 0.214 |
| **GRPO** | **블록 (대표 방법)** | 5 | 23.155 ±0.044 | 0.818 | 0.220 |
| GRPO | 블록, MSE + 0.05·LPIPS | 3 | 22.966 ±0.088 | **0.826** | 0.208 |
| PPO | 블록, MSE + 0.05·LPIPS | 3 | 22.999 ±0.096 | 0.825 | 0.209 |
| (참고) 장면별 최적화, 렌더 150회 | – | – | 23.789 | 0.822 | 0.225 |

±는 시드 평균들의 95% 신뢰구간이다. 전체 표, 장면별 쌍대 t-검정, 하이퍼파라미터 선택에 쓰지 않은 90장면만의 결과, 직접 비교(Holm 보정, 시드 수준 Welch 검정)는 [runs/summary130.txt](runs/summary130.txt)에 있다.

- **블록 보상은 추정량과 무관하게 PSNR을 올린다.** 그룹 baseline을 쓰는 PPO·GRPO에서 +0.73, +0.65 dB, REINFORCE에서 +1.54 dB이고, 130장면 중 123~128장면에서 오른다. 단, 장면 보상 REINFORCE는 모든 평가(RE10K 세 예산, DTU)에서 시드 평균 PSNR이 무작위 규칙보다도 낮은 약한 기준선이다(130장면 21.444 vs 21.581). 하이퍼파라미터 선택에 쓰지 않은 90장면만 보면 86~89장면이고, 세 추정량 모두 블록 보상의 가장 나쁜 시드가 장면 보상의 가장 좋은 시드보다 높다.
- **블록 보상 GRPO(대표 방법)**는 colvar 규칙 대비 PSNR +1.13 dB(119/130 장면)이고, SSIM과 LPIPS도 더 좋다. 렌더 150회짜리 장면별 최적화와의 차이의 64%를 렌더 1회로 메우고, LPIPS는 그보다 낮다.
- **보상과 추정량에 따라 PSNR과 지각 품질 사이의 위치가 달라진다** (LPIPS 가중치는 0.05 하나만 시험했고, 연속적인 조절은 확인하지 않았다).
  - PPO + 블록 보상: 학습된 정책 중 PSNR 최고(렌더 150회짜리 장면별 최적화보다는 낮음). 대신 SSIM·LPIPS 손해. 손해는 배치당 반복(epoch) 4회 이상에서 나타나며, 반복을 1~2회로 줄이면 LPIPS는 39/40, SSIM은 38/40 장면에서 회복되고 PSNR 차이는 검출되지 않는다(40장면, 보고서 4.5절)
  - 블록 보상 GRPO: PSNR/SSIM/LPIPS의 trade-off를 고려해 고른 대표 방법
  - 블록 보상에 LPIPS를 섞은 버전: 같은 예산의 방법 중 SSIM 1위, LPIPS는 학습한 정책 중 1위 (GRPO와 PPO 모두에서 같은 결과)
- **일반화**: 하이퍼파라미터 선택에 쓰지 않은 90장면과, 학습하지 않은 예산(m=0.5, 0.9)에서도 같은 추정량끼리 블록 보상 > 장면 보상의 순서가 유지된다(방법 전체의 순위는 m=0.5에서 일부 바뀐다).
- **다른 데이터셋 (DTU, 재학습 없음)**: RE10K에서 학습한 정책을 MVSplat의 교차 데이터셋 프로토콜로 DTU 15 scan(60예제)에 그대로 적용했다.
- (부속) **−MSE 대조군**: 장면 보상을 PSNR 대신 −MSE로 바꾼 GRPO는 22.460 / 0.820 / 0.214로 장면 PSNR 보상과 거의 같다. 그룹 표준화 아래에서 PSNR과 −MSE는 1차 근사로 같은 어드밴티지를 주므로(그룹 안 MSE 변동 약 0.7%) 예상된 결과이고, 로그 변환이 개선의 원인이 아님을 확인할 뿐이다. 블록 보상 GRPO는 이 대조군보다 PSNR +0.70 dB(126/130 장면)이며, 블록 보상의 어느 요소(공간 국소성, 블록별 centering, 정규화, 가시성)가 기여했는지는 분리하지 않았다.

  | DTU (재학습 없음) | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
  |---|---|---|---|
  | 원본, 병합 없음 (MVSplat 논문 13.94 / 0.473 / 0.385 재현) | 13.992 | 0.478 | 0.384 |
  | colvar 규칙 | 13.305 | 0.422 | 0.440 |
  | REINFORCE: 장면 → 블록 보상 | 12.880 → 13.434 | 0.442 → 0.445 | 0.434 → 0.429 |
  | PPO: 장면 → 블록 보상 | 13.271 → **13.495** | 0.447 → 0.436 | 0.435 → 0.429 |
  | GRPO: 장면 → 블록 보상 | 13.275 → 13.467 | 0.451 → 0.441 | 0.432 → 0.427 |
  | 장면별 최적화, 렌더 150회 | 13.605 | 0.440 | 0.425 |

  블록 보상이 세 추정량 모두에서 PSNR을 올리고(+0.19~+0.55 dB, scan 14~15/15), 블록 보상 정책만 colvar 규칙을 세 지표 모두에서 이긴다. 전체 표: [runs/summary_dtu.txt](runs/summary_dtu.txt).
- **보상 해킹**: 처음 설계에서는 정책이 logit을 포화시켜 예산 제약을 우회했다(최종 정책의 실제 병합률 사실상 0%). 장면별 logit 표준화와 매 step 검사로 고쳤다. 보고서 3.3절에 정리했다.

![trade-off](figs/fig10_tradeoff.png)
![3x2: estimator x reward unit](figs/fig8_2x2.png)

## 설치

GPU(CUDA)가 필요하다. 학습은 Windows 11(RTX 3090)과 Linux GPU 서버에서 돌렸다. `setup_windows.bat`은 저장소 파일만 있는 빈 폴더에서 설치부터 테스트·학습·평가 재현까지 확인했다. `setup_linux.sh`는 같은 단계를 Linux용으로 옮긴 것이다.

**Windows** (uv, git, Visual Studio 2022 Build Tools의 C++ 도구, CUDA Toolkit 13.x 필요. Visual Studio 위치는 `vswhere`로 찾는다):
```bat
.\setup_windows.bat
```
**Linux** (uv, git, nvcc 필요. `TORCH_CUDA`는 설치된 nvcc 버전에 맞춘다. torch 2.13.0의 Linux 휠은 cu126과 cu130에만 있다):
```bash
TORCH_CUDA=cu130 bash setup_linux.sh    # 또는 cu126
```
두 스크립트는 같은 단계를 밟는다. Linux 스크립트는 Windows에서처럼 실행해 확인하지는 않았다.
- torch 2.13.0·torchvision 0.28.0(결과를 만든 버전)으로 고정한다.
- MVSplat(커밋 `01f9a28`)과 수정판 rasterizer(커밋 `1250c42`)를 고정 커밋으로 받는다.
- `.venv`를 만들고 [requirements.txt](requirements.txt)를 설치한다.

**데이터와 MVSplat 체크포인트** (공개 Hugging Face 미러, 표준 라이브러리만 사용, 중단 후 다시 실행하면 다 받은 파일은 건너뜀):
```bash
.venv/Scripts/python download_data.py              # 체크포인트 + RE10K test 청크 0-9 + train 청크 0-29 (~4 GB)
.venv/Scripts/python download_data.py --test_only  # 평가만 할 때 (~1 GB)
```
받은 파일은 [data_sha256.txt](data_sha256.txt)(보고한 결과를 만든 파일들의 SHA-256)와 대조하고, 다르면 오류로 멈춘다(`--verify_only`: 검사만).
(Linux에서는 `.venv/bin/python`. 이하 `python`은 이 가상환경의 python을 뜻한다.)

**DTU 데이터 (교차 데이터셋 평가에만 필요)**: [DTU MVS 데이터셋](https://roboimagedata.compute.dtu.dk/)의 Rectified 이미지(scan마다 `rect_XXX_3_r5000.png` 49장)와 `Calibration/cal18/pos_XXX.txt`를 받아 `convert_dtu_local.py --rect <scan 폴더들의 상위> --calib <cal18 폴더> --skip 1`로 변환한다(보고 수치는 scan1을 뺀 15 scan; 16 scan 모두 쓰려면 `--skip`을 뺀다). MVSplat의 `convert_dtu.py`가 쓰는 MVSNet 배포본과 같은 이미지·카메라를 공식 파일에서 다시 만들고, 같은 카메라 정규화를 쓴다(병합 없는 MVSplat이 논문 수치를 재현하는지로 확인했다).

## 학습된 정책 내려받기

[rl_ffgs_policies.zip](https://github.com/ohohtani/rl-gaussian-budget/releases/download/v1.0/rl_ffgs_policies.zip)(30 MB, 31,020,076 bytes)을 받아 **저장소 폴더에 그대로 압축을 푼다**. `runs/*.pt`가 생긴다.
- 표에 나온 모든 run의 최종 정책(41개, 각 0.8 MB; 대조군 5개 포함)이 들어 있다.
- SHA-256: `1d99a5a46b25511945192d3cb12796bd60a9d7b21ee8e17d07b540aa989685c7` (받은 뒤 `sha256sum rl_ffgs_policies.zip` 또는 `certutil -hashfile rl_ffgs_policies.zip SHA256`으로 대조)
- 보상 해킹이 일어났던 run의 정책 1개도 그림 2용으로 들어 있다.

```python
import torch, grpo
grpo.Policy.KAPPA = 2.0                       # 학습 때와 같은 logit 표준화
pol = grpo.Policy().cuda().eval()
pol.load_state_dict(torch.load("runs/lgrpo_m0.75_s0_fix.pt"))   # 블록 보상 GRPO, 시드 0
```

## 실행

테스트 (어느 경로든 먼저):
```bash
python test_core.py --data         # 단위 테스트 14개: 블록 순서, 병합 수, 예산, 표준화, log-prob, 블록 보상 함수(합성 렌더로 직접 호출),
                                   #   top-k 행동, 세 추정량의 어드밴티지(학습 코드의 함수), PPO surrogate, 실제 PPO 갱신이 정확히 E회인지,
                                   #   비유한 손실·기울기 거부, 명령줄 기본값·인자 검사, 실제 장면 투영(--data).
                                   #   데이터가 없어 건너뛴 테스트가 있으면 0이 아닌 값으로 끝난다
python test_integrity.py           # 결과 무결성 18개(CPU, 임시 폴더): 평가 캐시 저장 중단·재시작, run 완료 판정, 옛 json의 설정 대조,
                                   #   정책 출처 검사(정확 일치·허용오차), --partial 표, 표 검증 (18개)
```

**A. 평가와 표만 다시 만들기 (학습된 정책 사용, 학습 없음)**: [정책 zip](#학습된-정책-내려받기)을 저장소에 푼 뒤
```bash
python eval130.py                  # 모든 정책·규칙·장면별 최적화를 130장면에서 평가 -> runs/eval130.json (결과가 이미 있으면
                                   #   새로 계산하지 않음; 정책 파일의 SHA-256을 runs/eval130_manifest.json에 두고, 바뀐 정책만 다시 평가)
python summarize130.py             # runs/summary130.txt (전체 / 새 90장면 / 앞 40장면, 쌍대 t-검정, 직접 비교)
python eval_budget.py              # m=0.5, 0.9 예산 이전 -> runs/eval_budget.json, 이어서 표 runs/summary_budget.txt
                                   #   (표만: python eval_budget.py --summary)
python eval_dtu.py                 # RE10K 정책을 재학습 없이 DTU에서 평가 -> runs/eval_dtu.json (DTU 데이터 필요, 위 설치 절)
python summarize_dtu.py            # runs/summary_dtu.txt
python summarize40.py              # runs/summary40.txt  (학습 중 평가, 하이퍼파라미터 표; run json만 사용)
```
저장소에는 평가 결과(`runs/eval*.json`)가 들어 있으므로, 위 명령은 **캐시를 재사용**한다(정책 해시만 확인하고 새로 계산하지 않음). 처음부터 다시 계산해 정식 표와 대조하려면 새 파일에 평가하고 그 파일로 표를 만든다(정식 표는 덮어쓰지 않는다):
```bash
python eval130.py --out runs/eval130_fresh.json
python summarize130.py --res runs/eval130_fresh.json                 # -> runs/summary130_eval130_fresh.txt
diff runs/summary130.txt runs/summary130_eval130_fresh.txt
python eval_budget.py --out runs/eval_budget_fresh.json --r130 runs/eval130_fresh.json   # -> runs/summary_budget_eval_budget_fresh.txt
python eval_dtu.py --out runs/eval_dtu_fresh.json
python summarize_dtu.py --res runs/eval_dtu_fresh.json --r130 runs/eval130_fresh.json   # -> runs/summary_dtu_eval_dtu_fresh.txt
```
같은 기기·같은 환경(RTX 3090, torch 2.13.0)에서는 정책·규칙 행이 결정적이라 비트 단위로 같은 값이 나온다. 다른 GPU나 torch 빌드에서는 끝자리가 달라질 수 있어, `--res`/`--r130`로 준 새 결과의 출처 검사는 장면·지표별 허용오차(PSNR 0.01 dB, SSIM·LPIPS 0.001; `integrity.PROV_TOL`)를 쓴다(다른 기기에서는 실행해 보지 않았다). 장면별 최적화 행(`opt_ctx`)은 rasterizer 역전파를 거치므로 다시 계산하면 비트 단위로 같지 않을 수 있다. 평가 스크립트는 등록된 run이 하나라도 complete가 아니면 이유를 출력하고 멈춘다(`--allow_missing`: 나머지만 평가).
표 스크립트는 기본이 엄격 모드다. 등록된 시드가 모두 jobs_all.txt의 등록 설정으로 끝난 run이고, 정책 파일이 평가 manifest의 해시와 같고, 모든 run은 평가한 `.pt`가 학습 중 마지막 평가를 재현하고(정식 캐시는 비트 단위, 새 결과는 허용오차 안; 아래 '체크포인트 해시'), 모든 시드·규칙이 [runs/eval_ids.json](runs/eval_ids.json)의 평가 목록(RE10K 130장면 = 개발 40 + 새 90, DTU 15 scan × 4)과 정확히 같은 장면에서 유한한 지표 세 개를 가질 때만 표를 쓴다. 하나라도 어긋나면 이유를 출력하고 멈춘다. `--partial`은 모든 문제를 파일 머리에 적고, 문제가 걸린 run(설정 불일치, 가중치 해시 불일치, 출처 검사 실패 등)은 표에서 뺀 채 나머지로 `*_partial.txt`를 쓴다. 정식 표는 덮어쓰지 않는다. `python make_eval_ids.py --check`는 이 평가 목록을 디스크의 데이터에서 다시 뽑아 대조한다.

**B. 처음부터 학습하기**
```bash
python run_jobs.py --list          # jobs_all.txt의 모든 run과 상태(complete / partial / no_weights / broken / conflict)
python run_jobs.py --gpus 0        # 표의 모든 run을 같은 인자·이름으로 학습 (GPU 여러 장, --shard로 기기 분할 가능)
python run_jobs.py --gpus 0 --retrain   # no_weights·broken·conflict run도 다시 학습 (기존 json·pt는 runs/_set_aside/로 옮김);
                                        #   complete run은 --retrain이어도 다시 학습하지 않는다
```
- 저장소에는 모든 run의 결과 json이 들어 있다. 정책 zip을 풀었으면 표의 run 41개는 complete라 건너뛴다. zip이 없거나 하이퍼파라미터 실험 run(가중치 미배포)은 no_weights로 표시되고, `--retrain` 없이는 학습하지 않는다.
- run_jobs.py와 grpo.py는 같은 판정([integrity.py](integrity.py)의 `run_status`)을 쓴다. 끝난 run(complete)은 grpo.py를 `--overwrite`로 직접 실행할 때만 다시 학습하고, run_jobs.py는 `--retrain`이어도 건너뛴다. 설정이 다른 같은 이름(conflict), 가중치가 없거나 기록된 해시와 다른 run은 `--overwrite`(run_jobs는 `--retrain`) 없이는 학습하지 않는다. 중간에 끊긴 run은 처음부터 다시 학습한다. 옮겨지는 파일은 지우지 않고 `runs/_set_aside/`에 둔다.
- 실패한 run이나 `--retrain`이 필요한 run이 있으면 목록을 출력하고 0이 아닌 값으로 끝난다.
- run 하나는 RTX 3090 단독으로 11~13분, LPIPS 혼합 17~22분 걸린다(GPU를 다른 run과 나눠 쓰면 더 걸린다).

run 하나만 따로 돌려 보려면 (태그를 붙여 표의 run과 이름이 겹치지 않게 한다):
```bash
python grpo.py --mode lgrpo --seed 0 --tag _demo                    # 블록 보상 GRPO (대표 방법)
python grpo.py --mode ppo --local --seed 0 --tag _demo               # PPO + 블록 보상
python grpo.py --mode lgrpo --lpips_w 0.05 --seed 0 --tag _demo_lp   # 블록 보상에 LPIPS 혼합
#   --mode grpo | lgrpo | reinforce | ppo,  --local: reinforce/ppo에 블록 보상
#   --kappa 2 (logit 표준화; 0 이하로 끄면 logit이 포화되어 예산 검사가 학습을 멈춘다: 시드 0에서 step 33)
#   --scene_reward mse (장면 보상을 PSNR 대신 −MSE로 바꾼 대조군, 보고서 4.1절)
```

**분석과 그림**
```bash
python rule_check.py               # 정책이 배운 전략을 손규칙으로 옮겨 비교 -> runs/rule_check130.json
python analyze_masks.py            # 정책이 어떤 블록을 남기나 -> runs/mask_analysis.json, figs/fig7_keep.png
python reward_snr.py               # 장면 보상의 신호 크기 측정 -> runs/reward_snr.json
python block_bias.py               # 블록 보상의 편향 측정(블록 하나씩 뒤집어 렌더) -> runs/block_bias.json
python headroom2.py --n 40         # 학습 없는 기준선 (무작위, colvar, 장면별 최적화, 오라클) -> runs/headroom2.json
python make_figures.py             # figs/fig1~fig13 (--no_gpu: 렌더가 필요한 그림 제외)
python make_slides.py              # docs/gaussian_budget_rl.pptx
```

## 파일

| 파일 | 내용 |
|---|---|
| [demo.py](demo.py) | 빠른 확인: 학습된 정책 하나를 테스트 장면 N개에 적용해 원본·colvar 규칙과 비교하고 그림 저장 |
| [grpo.py](grpo.py) | MDP(상태 지도, 정책 네트워크, 예산 shift), 블록 보상, 네 가지 학습 모드, 평가 |
| [merge.py](merge.py) | 2×2 블록 병합(대표 가우시안 + 공분산 ×4), 블록 색 변화량 |
| [common.py](common.py) | MVSplat 모델·RE10K 로더(저자 코드 사용), 렌더, PSNR/SSIM/LPIPS |
| [headroom2.py](headroom2.py) | 학습 없는 기준선과 장면별 최적화 |
| `eval130.py` · `summarize*.py` · `eval_budget.py` | 최종 평가와 표 |
| [integrity.py](integrity.py) | run 완료 판정(학습·run_jobs·평가 공통), 평가 캐시 해시·저장 순서, 표의 완전성·출처 검사 |
| [registry.py](registry.py) | 표의 각 행을 이루는 run(시드) 목록과 등록 설정 대조 (MVSplat 없이 import됨) |
| `make_eval_ids.py` · `runs/eval_ids.json` | 표가 덮어야 하는 평가 목록(RE10K 130장면, 개발 40장면, DTU 60예제)을 데이터에서 추출 |
| `test_core.py` · `test_integrity.py` | 핵심 연산 테스트 · 결과 무결성 테스트 |
| `analyze_masks.py` · `rule_check.py` · `reward_snr.py` · `block_bias.py` | 분석 |
| `convert_dtu_local.py` · `eval_dtu.py` · `summarize_dtu.py` | DTU 교차 데이터셋 평가 |
| [jobs_all.txt](jobs_all.txt) | 표에 쓰인 모든 학습 run의 명령 (run의 저장된 인자에서 생성) |
| [data_sha256.txt](data_sha256.txt) | 받는 데이터·체크포인트의 SHA-256 (`download_data.py`가 대조) |
| `runs/<run>.json` | run마다 학습 설정, 학습 곡선(250 step마다), 테스트 장면별 지표 |
| `runs/*.json`, `runs/summary*.txt` | 평가 결과와 표. `runs/*_manifest.json`: 평가 캐시를 만든 정책 파일의 SHA-256 |
| `figs/` · `docs/` | 그림 13장 · 발표 자료 |

**run 이름**은 `<mode>_m0.75_s<seed><tag>`이다. 태그(`_fix`, `_x`, `_alg`, `_loc`, ...)는 run이 시작된 배치만 구분한다. 어떤 run이 표의 어느 행인지는 [registry.py](registry.py)의 `POL_ALL`에 있다.

## 재현에 관한 참고
- **비결정성**: 렌더와 평가는 결정적이다(같은 기기·환경에서 같은 정책을 다시 평가하면 비트 단위로 같다). 학습은 cuDNN 역전파가 비결정적이라 같은 시드도 조금씩 다른 정책이 나온다. 그래서 주요 결과는 시드 5개의 평균과 신뢰구간으로 보고했다. `torch.backends.cudnn.deterministic = True`로 두면 같은 시드의 학습도 비트 단위로 같아진다(20 step으로 확인; 보고한 run들은 기본 설정으로 학습했다).
- **기기**: 블록 보상 GRPO의 하이퍼파라미터 실험(lr 1e-4·1e-3, G 4·16)은 GPU 2장짜리 서버에서, 나머지(기준 lr 3e-4·G 8 run, PPO의 반복 횟수·clip 실험 포함)는 RTX 3090에서 돌렸다. 서버의 GPU 모델·OS·PyTorch 버전은 기록하지 않았다. 그래서 lr과 G의 효과는 GPU 환경 차이와 분리되지 않는다(기기만 바꾼 비교는 하지 않았다). 서버의 G 4·16 곡선이 같은 시드의 로컬 G 8 곡선과 평균 0.01 dB(최대 0.04 dB) 차이로 겹쳐, G에 대해서는 두 요인을 합친 영향이 작았다는 것까지만 말할 수 있다.
- **동시 실행**: 평가(eval*.py)는 정책 파일을 한 번 읽은 바이트로 해시를 기록하고, 끝날 때 파일이 바뀌었으면 멈춘다(바뀐 정책은 다음 실행에서 다시 평가). 그래도 평가 중에는 같은 이름의 run을 `--overwrite`로 다시 학습하지 말 것. 같은 출력 파일에 평가 두 개, 같은 run 이름에 학습 두 개를 동시에 돌리는 것은 잠금 파일(`*.lock`, 예외·Ctrl+C에도 지워짐)로 막는다. 비정상 종료로 잠금이 남으면 그 프로세스가 없는지 확인하고 지운다.
- **평가 캐시의 범위**: 캐시는 정책 가중치의 해시만 추적한다. 평가 코드·MVSplat 체크포인트·데이터를 바꿨다면 캐시를 재사용하지 말고 위의 `--out`/`--res` 경로로 새로 평가한다. 출처 검사(아래)는 정책 행의 앞 40장면만 덮는다. 나머지 90장면, 다른 예산, DTU, 규칙 행의 캐시 값은 manifest(정책 해시)에만 기댄다. 캐시에 이미 있는 장면은 규칙 행이 모두 있다고 보고 정책만 채우므로, 규칙 행이 빠졌다면(표 검사가 알려 준다) 새 `--out`으로 평가한다.
- **옛 인자**: 가장 먼저 돌린 run들의 json에는 이전 버전 스크립트의 인자 3개(`temp=1.0`, `init=None`, `feat2=False`)가 기록되어 있다. 모두 효과가 없는 기본값이고, 현재 `grpo.py`의 동작과 같다. 반대로 나중에 생긴 옵션(`local`, `ppo_epochs`, `ppo_clip`, `ema`, `lpips_w`, `scene_reward`)은 그 전에 돌린 run의 json에 없다. 그 run을 학습한 스크립트에는 해당 옵션이 없어서 기본값과 같이 동작했다. `integrity.py`는 빠진 키를 두 경우에만 기본값으로 읽는다. 하나는 그 모드에서 효과가 없는 옵션(예: GRPO의 `ppo_epochs`)이고, 다른 하나는 옵션이 생기기 전에 학습한 것으로 이름이 등록된 run(`LEGACY_PREDATES`)이다. 그 밖에서 키가 빠지면 conflict다(`jobs_all.txt`의 모든 줄이 저장된 설정과 일치함을 `test_integrity.py`가 확인). 읽을 수 없는 json은 broken으로 본다(json은 항상 임시 파일에 통째로 쓴 뒤 이름을 바꾸므로, 쓰다 끊긴 파일이 아니다).
- **체크포인트 해시**: 이번 판부터 학습은 마지막 평가 때 저장한 `.pt`의 SHA-256과 step을 run json에 기록한다. 표의 run들은 그 전에 학습해서 이 기록이 없다. 이 run들은 `.pt`가 정책 구조(키·shape·유한값)를 만족하면 complete로 본다. 그 `.pt`가 마지막 step의 것인지는 표 스크립트가 해시 기록 유무와 상관없이 모든 run에 대해 확인한다(`integrity.final_step_provenance`). 평가한 `.pt`의 앞 40장면 결과가 run json에 기록된 학습 중 마지막 평가와 같아야 한다(정식 캐시는 비트 단위, 다른 기기에서 새로 평가한 결과는 허용오차 안). 다른 step이나 다른 run의 `.pt`라면 값이 달라진다. 표의 41개 run이 모두 이 검사를 통과한다.
- **보상 해킹 run**: `runs/invalid_budgetleak/`의 run은 예산을 우회한 무효 run이다. 그림 2를 그리는 데만 쓰고, 표에는 쓰지 않는다.

## 한계
- 정책은 view 간 정보와 target 시점 정보를 보지 않는다.
- 블록 보상은 대리 신호다. 블록 하나를 뒤집었을 때 국소 오차 변화가 장면 오차 변화와 부호 98.9% 일치하지만(유한차분 측정, `block_bias.py`), 타깃 뷰에서 큰 가우시안의 블록은 효과가 창 밖으로 번져 커진다(그런 블록이 많은 1장면에서 상관 0.26). 가림은 처리하지 않는다.
- MSE형 보상은 LPIPS를 일부 희생한다. m=0.9에서는 블록 보상 정책 3종(MSE)과 장면 PSNR 보상 GRPO·PPO의 LPIPS가 colvar 규칙보다 +0.003~+0.008 나쁘다.
- 기본 설정(lr 3e-4, κ=2, G=8, 창 9, 2000 step)은 블록 보상 쪽 개발 과정에서 정했고, 장면 보상 기준선(REINFORCE의 EMA 계수, 장면 보상 PPO의 epoch 수 등)은 따로 탐색하지 않았다. 하이퍼파라미터 실험도 블록 보상 GRPO와 PPO + 블록 보상에만 했다.
- 평가는 공식 RE10K 평가 목록(6,474장면) 중 test 청크 10개 분량인 130장면이다.
- 학습은 예산 하나(m=0.75)로만 했다. 학습은 기대 예산(E[병합]=0.75), 테스트는 정확한 예산(top-k)이고, 예산 shift의 기울기는 쓰지 않는다(stop-gradient).
- PPO는 블록별 확률비를 따로 clip하는 인자별(factor-wise) surrogate다. 결합 행동 전체의 확률비를 쓰는 표준 PPO와 다르다.
- 단순한 2×2 병합이라, 근사 오라클(150회 최적화 후 상위 75%)로 골라도 원본보다 1.7 dB 낮다. 조합 최적해가 아니므로 이 값을 병합 연산의 이론적 상한으로 단정할 수는 없다.

자세한 내용은 [REPORT.md](REPORT.md) 7절에 있다.

## 출처와 라이선스
- [MVSplat](https://github.com/donydchen/mvsplat) (Chen et al., ECCV 2024): 모델 코드, 설정, RE10K 로더, 사전학습 체크포인트를 쓴다. setup 스크립트가 받아 오고, 이 저장소에는 포함하지 않는다.
- [diff-gaussian-rasterization-modified](https://github.com/dcharatan/diff-gaussian-rasterization-modified): Inria의 3DGS rasterizer(비상업 연구용 라이선스)를 MVSplat 저자가 수정한 것이다. setup 스크립트가 받아 온다.
- RE10K (Zhou et al., SIGGRAPH 2018). 데이터는 MVSplat의 `.torch` 청크 형식 미러에서 받는다.
- GRPO (Shao et al., 2024), PPO (Schulman et al., 2017), REINFORCE (Williams, 1992), LPIPS (Zhang et al., 2018).
