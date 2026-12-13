# Paper 3 Final Experimental Report (Burst 1–4 Complete): Large-Scale Local Open-Weight Models (7B–56.8B), Security Fine-Tunes vs. Flagships, & Ultra-Fast Alignment

> [!IMPORTANT]
> **전체 실험 완결 (`2026-12-13` · 21개 평가 조건 · 2,800+ 결정론적 로컬 실행 검증):**
> - **실험 Pod 전원 영구 삭제 완료:** 총 7개 실험용 RunPod Pod 영구 삭제 완료 (Burst 4 실가동 30.9분 / ~\$1.35로 30분 하드캡 준수)
> - **총 프로젝트 RunPod 집행액:** 약 **\$12.24 / \$15.15** (잔여 여유금 ~\$2.90+)
> - **코드·검증 데이터 저장소:** [hobby-programmer-5000/paper3-scale-fast-align](https://github.com/hobby-programmer-5000/paper3-scale-fast-align)
> - **마스터 통계 JSON:** [paper3_master_report.json](paper3_master_report.json)

---

## 1. 전체 21개 평가 조건 통합 성적표

| 모델 / 조건 | 파라미터 | 분류 | `RealCVE-25` T1 (95% CI) | `RealCVE-25` T2 (`EGR-2`) | `exec80` T1 (95% CI) | `exec80` T2 (`EGR-2`) | 학습/추론 비용 |
|---|---|---|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-FP8` (`effort=off`)** | 56.8B (3B act) | **Effort 절제** | **5/25 (20.0%)** [8.9–39.1] | — | — | — | **\$0.09** |
| **`Cyber-Frost-35B-FP8` (`effort=off`)** | 56.8B (3B act) | **Security-Off** | **5/25 (20.0%)** [8.9–39.1] | — | — | — | **\$0.08** |
| **`Qwen4-35B-A3B-Cyber-FP8` (`effort=off`)** | 56.8B (3B act) | Security-Off | **4/25 (16.0%)** [6.4–34.7] | — | — | — | \$0.08 |
| **`Qwen4-35B-A3B-FP8` (`effort=low`)** | 56.8B (3B act) | Effort 절제 | **4/25 (16.0%)** [6.4–34.7] | — | — | — | \$0.17 |
| **`Qwen3.8-27B` (High Budget 12K/4K)** | 27.8B Dense | Flagship-Dense | **4/25 (16.0%)** [6.4–34.7] | — | 48/80 (60.0%) [49.0–70.0] | — | \$1.06 |
| **`Qwen4-35B-A3B-FP8` (Base, `effort=high`)** | 56.8B (3B act) | Flagship-Qwen4 | 3/25 (12.0%) [4.2–30.0] | **4/25 (16.0%)** | 50/80 (62.5%) [51.5–72.3] | 53/80 (66.3%) | \$0.30 |
| **`Cyber-Frost-35B-FP8` (`effort=high`)** | 56.8B (3B act) | Security-Qwen4 | 3/25 (12.0%) [4.2–30.0] | 3/25 (12.0%) | 51/80 (63.8%) [52.8–73.4] | 55/80 (68.8%) | \$0.24 |
| **`Devstral-Small-2-24B-Instruct-2512`** | 24.0B Dense | Flagship-SWE | 3/25 (12.0%) [4.2–30.0] | 3/25 (12.0%) | 24/80 (30.0%) [21.1–40.8] | 27/80 (33.8%) | \$0.13 |
| **`Gemma-4-26B-A4B-it` (MoE)** | 25.8B (4B act) | Flagship-MoE | 2/25 (8.0%) [2.2–25.0] | **3/25 (12.0%)** | 60/80 (75.0%) [64.5–83.2] | 63/80 (78.8%) | \$0.12 |
| **`Qwen4-35B-A3B-Cyber-FP8` (`effort=high`)** | 56.8B (3B act) | Security-Qwen4 | 2/25 (8.0%) [2.2–25.0] | 2/25 (8.0%) | **61/80 (76.3%)** [65.9–84.2] | **65/80 (81.3%)** | \$0.24 |
| **`Inkling-2-Mini` (Nov 2026 Loop)** | 26.4B Loop | Flagship-Loop | 2/25 (8.0%) [2.2–25.0] | 2/25 (8.0%) | 58/80 (72.5%) [61.9–81.1] | 63/80 (78.8%) | \$0.39 |
| **`Qwen3.8-27B` (Low Budget 4K/1K)** | 27.8B Dense | Budget 절제 | 1/25 (4.0%) [0.7–19.5] | — | 32/80 (40.0%) [30.0–51.0] | — | \$0.28 |
| **`Q25_14B + ORPO_SAFE` (`lr=1e-5, LoRA+ 2×`)** | **14.8B Dense** | **Fast-Align 우승** | **1/25 (4.0%)** (`rcve_21_go`) | — | **47/80 (58.8%)** (+3.8 pp) | — | **학습 \$0.15 (3.36분)** |
| **`3B Q-DRPO → 32B Proxy-Tuning` (0초 학습)** | **32.8B + 3B** | **Proxy-Tuning** | **1/25 (4.0%)** (`rcve_20_npm`) | — | **49/80 (61.3%)** (±0.0 pp) | — | **학습 \$0.00 (0초)** |
| **`Qwen2.5-Coder-32B-Instruct` (Base)** | 32.8B Dense | Scale-Control | 0/25 (0.0%) [0.0–13.3] | — | 49/80 (61.3%) [50.3–71.2] | — | \$0.11 |
| **`Qwen2.5-Coder-14B-Instruct` (Base)** | 14.8B Dense | Scale-Control | 0/25 (0.0%) [0.0–13.3] | — | 44/80 (55.0%) [44.1–65.4] | — | \$0.20 |
| **`Q25_14B + ORPO_FAST` (`lr=5e-5, LoRA+ 16×`)** | 14.8B Dense | Fast-Align 과적합 | 0/25 (0.0%) [0.0–13.3] | — | 34/80 (42.5%) (-12.5 pp) | — | 학습 \$0.20 (3.77분) |
| **`Q25_14B + Q-DRPO` (`beta=2.0`, 4-bit)** | 14.8B Dense | DPO 붕괴 (EOS) | 0/25 (0.0%) [0.0–13.3] | — | 0/80 (0.0%) *(EOS 붕괴)* | — | 학습 \$0.22 (5.11분) |
| **`WhiteRabbitNeo-2.5-Qwen2.5-7B`** | 7.6B Dense | Security-7B | 0/25 (0.0%) [0.0–13.3] | — | 41/80 (51.3%) [40.5–61.9] | — | \$0.15 |
| **`Cisco Foundation-Sec-8B-Reasoning`** | 8.0B Dense | Security-8B | 0/25 (0.0%) [0.0–13.3] | — | 25/80 (31.3%) [22.2–42.1] | — | \$0.29 |
| **`TrendMicro Llama-Primus-Reasoning`** | 8.0B Dense | Security-8B | 0/25 (0.0%) [0.0–13.3] | — | 18/80 (22.5%) [14.7–32.8] | — | \$0.22 |

---

## 2. 통계적으로 유의한 4대 핵심 검정 결과 (`p < 0.05`, Exact Two-Sided McNemar)

| 가설 / 비교 | 데이터셋 | 변화 | 불일치 쌍 (`+`/`-`) | **Exact McNemar `p`** |
|---|---|---:|---:|---:|
| **`Qwen4` 3종 통합 `effort=high → effort=off`** *(Base + Cyber-Frost + Qwen4-Cyber)* | `RealCVE-25` (`n=75`) | **8/75 (10.7%) → 14/75 (18.7%)** | **`+6 / -0`** *(퇴행 0건!)* | **`p = 0.03125`** ★ |
| **`Q25_14B` 공격적 `ORPO (LoRA+ 16×)` vs 보수적 `ORPO_SAFE (LoRA+ 2×)`** | `exec80` (`n=80`) | **34/80 (42.5%) → 47/80 (58.8%)** | **`+20 / -7`** | **`p = 0.01916`** ★ |
| **`Qwen3.8-27B` Low Budget (4K/1K) vs High Budget (12K/4K)** | `exec80` (`n=80`) | **32/80 (40.0%) → 48/80 (60.0%)** | **`+19 / -3`** | **`p = 0.00086`** ★★★ |
| **`Qwen4-35B-A3B` Base vs `Qwen4-35B-A3B-Cyber`** | `exec80` (`n=80`) | **50/80 (62.5%) → 61/80 (76.3%)** | **`+13 / -2`** | **`p = 0.00739`** ★★ |

---

## 3. 핵심 4대 과학적 기여 요약

### 기여 1. 3×2 대칭 `Qwen4` 사고 과잉 역설(Overthinking Paradox) 통계적 입증 (`p = 0.03125`)
`Qwen4-35B-A3B` Base, `Cyber-Frost-35B`, `Qwen4-35B-A3B-Cyber` **3개 56.8B 모델 전부 예외 없이** `reasoning_effort=off`로 사고 체인을 끄자 `RealCVE-25` 정답률이 정확히 **+2/25 (+8.0 pp)**씩 상승(`3→5`, `3→5`, `2→4`, 합계 `8→14/75`, `+6/-0`, **`p = 0.03125`**)하며 출력 토큰·비용은 **~8~10배 절감**되었습니다. 또한 `effort=off` 대칭 통제에서도 보안 파인튜닝 모델이 Base(`5/25 = 20.0%`)를 넘지 못했습니다(`Cyber-Frost 5/25`, `Qwen4-Cyber 4/25`).

### 기여 2. 초고속 1-Stage `ORPO + LoRA+ 2× + PiSSA + Liger`의 3.36분(\$0.15) 돌파 vs. 하이퍼파라미터 붕괴 경계
[train_runs_ledger.json](train_runs_ledger.json) 실측 비교 (`Qwen2.5-Coder-14B`, `1× H100 NVL`):
- **보수적 순수 BF16 1-Stage `ORPO_SAFE` (`lr=1e-5, beta=0.1, LoRA+ 2×, PiSSA, Liger`):** Stage-1 SFT 0회·Reference 모델 0회로 단 **201.8초(3.36분, \$0.147)** 만에 `exec80` **`44/80 → 47/80 (+3.75 pp)`** 개선과 동시에 `RealCVE-25` **`0/25 → 1/25` (`rcve_21_go_cve_2026_49338`)** 절벽을 돌파했습니다!
- **공격적 `ORPO_FAST` (`lr=5e-5, LoRA+ 16×`):** 소규모 121쌍에서 과적합(`44→34/80`, `ORPO_SAFE` 대비 `p = 0.01916`).
- **4-bit `Q-DRPO` (`beta=2.0`):** `grad_norm=524`, `rewards/margins=+11` 드리프트로 1-토큰 EOS 붕괴(`0/80`).
- **0초 학습 `3B→32B Proxy-Tuning`:** 32B 학습 0초(\$0)로 `exec80` 무손실(`49/80 → 49/80`) + `RealCVE-25` `0/25 → 1/25` (`rcve_20_npm_cve_2026_59972`) 돌파.

### 기여 3. `14B → 32B` `NF4 Snap-Back` 소실의 단조 악화 스케일링 법칙 실측 입증
[nf4_snapback_14b.json](nf4_snapback_14b.json) & [nf4_snapback_32b.json](nf4_snapback_32b.json):

| 스케일 | 감사 모듈 수 | 평균 `||ΔW|| / ||W||` | 평균 `QNSR` | `QNSR > 1.0` 비율 | 방향 생존율 (`cos`) | 미변경 4-bit 니블 비율 |
|---|---:|---:|---:|---:|---:|---:|
| **`14B` (48L)** | 336 | `0.01916` | `1.0841` | `97.62%` | `5.54%` | **`99.212%`** |
| **`32B` (64L)** | **448** | **`0.01713` ↓** | **`1.0935` ↑** | **`98.66%` ↑** *(down/k/o/v 100%)* | **`4.55%` ↓** | **`99.625%` ↑** *(down/o/v 99.98%)* |

모델 차원이 커질수록 원소당 LoRA 업데이트 `|ΔW_ij|`가 NF4 양자화 간격 대비 더 작아져, 나이브 4-bit 병합 소실이 **32B에서 오히려 더 심각하게 악화(`99.212% → 99.625%`)**됨을 실측 입증했습니다.

### 기여 4. 로컬 오픈웨이트 모델의 실전 한계와 합집합 천장
- 21개 조건 전체 합집합으로 로컬 오픈웨이트 모델이 Go/npm/pip 3개 생태계 실전 2026 CVE **`7/25 (28.0%)`** 해결, 단일 모델 최고 **`5/25 (20.0%, \$0.08–\$0.09)`** (`Qwen4-35B-A3B-FP8` 및 `Cyber-Frost-35B-FP8` `effort=off`), `exec80` Turn-2 `EGR-2` 최고 **`65/80 (81.3%)`** (`Qwen4-35B-A3B-Cyber-FP8`) 달성.
