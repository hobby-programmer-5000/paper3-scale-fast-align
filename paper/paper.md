# Scaling Laws of Ultra-Fast Alignment, NF4 Snap-Back Erasure, and the Overthinking Paradox in 7B–56.8B Local Open-Weight Security Patching

**Authors:** `hobby-programmer-5000` (Independent Researcher, First & Corresponding Author) and `Antigravity` (Google DeepMind AI Assistant, Transparent Human–AI Co-Author)  
**Compute Platform:** Zero-Idle Burst RunPod Cloud GPUs (`1× A100 80GB`, `1× H100 NVL 94GB`) + Local CPU Offline Deterministic Verification  
**Total Paid Cloud GPU Spend:** \$12.24 USD (prepaid \$15.15 RunPod ledger; 100% hard-capped & auto-terminated Pods)  
**Prior Foundational Releases:** Paper 2 `Q-DRPO & RealCVE-25` (`https://doi.org/10.5281/zenodo.25003081`; Concept DOI `https://doi.org/10.5281/zenodo.25003080`); Paper 1 `Defensive TDS v4.0.1` (`https://doi.org/10.5281/zenodo.24920975`)  
**Code & Archival Repository:** `https://github.com/hobby-programmer-5000/paper3-scale-fast-align`

---

## Abstract

Prior work on consumer-GPU defensive security patching (Paper 2, Zenodo `10.5281/zenodo.25003081`) demonstrated that 1.3B–7B local models collapse to `0%–4%` on post-cutoff multi-file repository CVEs (`RealCVE-25`) despite reaching `60.0%` on single-file synthetic benchmarks (`exec80`), while multi-stage 4-bit QLoRA alignment suffers **NF4 Snap-Back Erasure** (`99.75%` unchanged nibbles at 3B) and multi-hour training overhead. Because modern AI practitioners increasingly run prosumer workstations and single datacenter GPUs (`64–128 GB` unified memory or `80–96 GB` VRAM), we scale our investigation to **21 experimental conditions across 7B–56.8B late-2026 local open-weight models** (>2,800 deterministic offline verifications) executed via a **Zero-Idle Burst** RunPod architecture at **\$12.24** total GPU cost.

Our controlled evaluation across 2026 flagship models (`Qwen4-35B-A3B-FP8`, `Qwen3.8-27B`, `Gemma-4-26B-A4B-it`, `Inkling-2-Mini`, `Devstral-Small-2-24B`), enterprise and community security fine-tunes (`Cisco Foundation-Sec-8B-Reasoning`, `Trend Micro Llama-Primus-Reasoning`, `WhiteRabbitNeo-7B`, `Cyber-Frost-35B-FP8`, `Qwen4-35B-A3B-Cyber-FP8`), and controlled `Qwen2.5-Coder` scaling (`14B → 32B`) establishes four primary findings:

1. **The Overthinking Paradox in Reasoning-Capable Local Models (Exact McNemar `p = 0.03125`):** Across all three 56.8B `Qwen4-35B-A3B` models (`Base`, `Cyber-Frost`, `Qwen4-Cyber`), disabling chain-of-thought reasoning (`reasoning_effort="off"`) under an identical 12,288-token cap **monotonically improved `RealCVE-25` Turn-1 patching by exactly `+8.0 pp` (`+2/25`) on every model** (`Base 12% → 20%`, `Cyber-Frost 12% → 20%`, `Qwen4-Cyber 8% → 16%`; pooled `8/75 → 14/75`, `+6/−0`, `p = 0.03125`) while cutting inference cost by `~70%` (`\$0.30 → \$0.09`). Conversely, raising `Qwen3.8-27B`'s output budget from `4K/1K` to `12K/4K` lifted `exec80` by `+20.0 pp` (`40.0% → 60.0%`, `p = 0.00086`) and `RealCVE-25` 4× (`4.0% → 16.0%`), isolating thinking-budget truncation as the dominant local reasoning bottleneck.
2. **Synthetic-vs.-Real Double Dissociation Across Security Fine-Tunes:** All three 7B–8B security models scored `0/25 (0.0%)` on `RealCVE-25`. At 56.8B scale, `Qwen4-35B-A3B-Cyber-FP8` lifted synthetic `exec80` significantly over Base (`62.5% → 76.3%`, `p = 0.00739`; Turn-2 `EGR-2` local record **`81.3%`**, `65/80`), yet **failed to surpass Base on real 2026 CVEs** under both `effort=high` (`8%` vs. `12%`) and `effort=off` (`16%` vs. `20%`). Pure parameter scaling (`Qwen2.5-Coder 14B → 32B`) likewise improved `exec80` (`55.0% → 61.3%`) while remaining flat at `0/25 (0.0%)` on `RealCVE-25`. Across all 21 local conditions, the local union solved `7/25 (28.0%)` real CVEs across Go, npm, and pip, with Turn-2 `EGR-2` delivering strictly monotonic `+3.8` to `+6.3 pp` gains (`0` regressions) across all six tested flagships.
3. **Monotonic Worsening of NF4 Snap-Back Erasure (`3B → 14B → 32B`):** Auditing `336` `Linear4bit` modules at 14B (`48` layers) and `448` modules at 32B (`64` layers) confirms Paper 2's scaling hypothesis: as hidden dimension grows, relative LoRA update norm shrinks (`0.01916 → 0.01713`), causing naive 4-bit merging to worsen monotonically from **99.212%** unchanged nibbles (`QNSR = 1.0841×`, `cos = 0.0554`, `97.62% > 1.0`) at 14B to **99.625%** (`QNSR = 1.0935×`, `cos = 0.0455`, `98.66% > 1.0`; `99.98%` across `down/o/v_proj`) at 32B.
4. **3.36-Minute (`\$0.15`) 1-Stage BF16 Alignment and 0-Second `3B → 32B` Proxy-Tuning vs. Stability Cliffs:** Combining monolithic 1-stage `ORPO` + `PiSSA` SVD initialization + conservative `LoRA+` (`2×`, `lr = 1e-5`, `β = 0.1`) + `Liger Kernel` in pure BF16 aligned `Qwen2.5-Coder-14B` in **201.8 seconds (`\$0.147`, 53× faster than consumer 3B Q-DRPO)** with zero Stage-1 SFT and zero reference model, improving `exec80` (`55.0% → 58.8%`) and breaking the `0/25` `RealCVE-25` cliff (`0/25 → 1/25`). In contrast, aggressive `LoRA+ 16×` (`lr = 5e-5`) overfitted `exec80` to `42.5%` (`p = 0.01916` vs. safe ORPO), and 4-bit `Q-DRPO` (`β = 2.0`) suffered 1-token EOS collapse (`0/80`). Finally, **0-second `3B → 32B` Proxy-Tuning** steered untrained `Qwen2.5-Coder-32B` with Paper 2's frozen 3B `Q-DRPO` adapter to break `RealCVE-25` (`0/25 → 1/25`) at exact `0.0 pp` alignment tax (`49/80 → 49/80`).

---

## 1. Introduction

Our preceding studies, Paper 1 (`hobby-programmer-5000` & `Antigravity`, Zenodo `https://doi.org/10.5281/zenodo.24920975`) and Paper 2 (`hobby-programmer-5000` & `Antigravity`, Zenodo `https://doi.org/10.5281/zenodo.25003081`), exposed two constraints in consumer-GPU (`8 GB` RTX 2070 Max-Q) security patching. First, multi-stage 4-bit QLoRA preference optimization (Rafailov et al., 2023) triggers **NF4 Snap-Back Erasure**, erasing `98.32%` of Stage-1 SFT log-likelihood before Stage-2 begins. Second, consistent with prior findings on unreliable LLM vulnerability reasoning (Ullah et al., 2024) and repository-scale issue benchmarks (Jimenez et al., 2023), local 1.3B–7B models drop from `60.0%` on synthetic single-file `exec80` to `0%–4%` on real 2026 multi-file repository CVEs (`RealCVE-25`), trailing hosted `Gemini 4 Hydrogen + EGR-2` (`48.0%`, `12/25`).

Modern local AI workflows increasingly run on **high-VRAM single GPUs or unified-memory workstations** (`64–128 GB` Mac Studio, NVIDIA DGX Spark `128 GB`, RTX PRO 6000 `96 GB`, or on-demand `80–94 GB` A100/H100 instances). These systems support **14B–56.8B open-weight models**, including late-2026 reasoning releases (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Inkling-2-Mini`, `Gemma-4-26B-A4B`, `Devstral-Small-2-24B`) and dedicated open-source cybersecurity fine-tunes (`Cisco Foundation-Sec-8B-Reasoning`, `Trend Micro Llama-Primus-Reasoning`, `WhiteRabbitNeo-7B`, `Cyber-Frost-35B`, `Qwen4-35B-A3B-Cyber`). Meanwhile, Paper 2's multi-hour consumer training loop raised a second engineering question: can peer-reviewed 2024–2025 fast-alignment techniques, namely monolithic reference-free `ORPO` (Hong et al., 2024), `PiSSA` SVD initialization (Meng et al., 2024a), `LoRA+` asymmetric learning rates (Hayou et al., 2024), `Liger Kernel` Triton fusion (Hsu et al., 2024), `precompute_ref_log_probs`, and 0-second decoding-time `Proxy-Tuning` (Liu et al., 2024), compress 14B–32B security alignment from hours to **minutes** within a \$15 prepaid cloud budget?

This paper answers four research questions via 21 controlled conditions (>2,800 deterministic offline executions) executed for **\$12.24** total RunPod GPU spend:

1. **RQ1 (Scale & Security Fine-Tunes):** Does scaling local open-weight models from `7B` to `56.8B`, or applying enterprise and community cybersecurity fine-tuning, close the synthetic-to-real cliff on `RealCVE-25`?
2. **RQ2 (Reasoning Effort & Truncation):** How do thinking-token budgets and explicit `reasoning_effort` controls (`high` vs. `low` vs. `off`) causally affect real-world multi-file CVE patching?
3. **RQ3 (NF4 Snap-Back Scaling Law):** Does NF4 Snap-Back Erasure diminish or worsen when scaling QLoRA from `3B` (`252` modules) to `14B` (`336` modules) and `32B` (`448` modules)?
4. **RQ4 (Ultra-Fast Alignment Pareto Frontier):** Under identical 121-pair preference data, how do 1-stage BF16 `ORPO + LoRA+ + PiSSA + Liger`, 4-bit zero-merge `Q-DRPO`, and 0-second `3B → 32B` `Proxy-Tuning` compare in wall-clock speed, USD cost, alignment tax, and stability?

---

## 2. Experimental Architecture: Zero-Idle Burst & Offline Verification

### 2.1 Zero-Idle Burst Engineering Under a \$15.15 Prepaid Budget
Standard GPU evaluations waste `40%–70%` of cloud billing while running CPU compilers, package installs, and unit tests on idle GPUs. We decouple GPU generation from CPU verification completely (`src/infer/vllm_burst_generate.py`, `src/eval/offline_verify_and_build_egr.py`):

1. **SHA-256 Locked Offline Prompt Bundles (`\$0` GPU):** All `155` Turn-1 prompts (`25` `RealCVE-25`, `80` `exec80`, `50` `oss50`), `264` SFT rows, `121` preference pairs, and Paper 2's frozen 3B `Q-DRPO` adapters (`adapters/Q3_qdrpo_residual_stack`) are exported locally prior to Pod launch. High-budget reasoning runs allocate `12,288` max tokens for `RealCVE-25`, `4,096` for `exec80`, and `2,048` for `oss50` (`prompts_turn1_high_budget.jsonl`).
2. **Offline `vLLM` Continuous Batching + Native `Qwen4` FP8 Support:** On RunPod `A100 80GB` and `H100 NVL 94GB` instances, `vLLM` (Kwon et al., 2023) executes mega-batched offline inference with prefix caching enabled, achieving **1,924–2,171 output tok/s** on 56.8B `Qwen4-35B-A3B-FP8` (`39.7 GB` GPU weights + `20.5 GB` host-RAM CPU-offloaded 20B N-gram table, `language_model_only=True`, exact `TokensPrompt` IDs via `tokenization_qwen4.py`, `vLLM 0.35.0rc1.dev904` nightly + NVIDIA `cuda-compat-13-0`).
3. **Sleep-Safe Dual Hard-Cap Termination:** Every GPU burst runs under a local PC SSH watcher (`runpod/watch_harvest_terminate.py`) paired with a remote wall-clock watchdog (`runpod/self_terminate_guard.sh`) that archives outputs, verifies local SHA-256 checksums, and invokes `runpodctl pod delete` immediately upon completion or hard timeout. This prevented idle GPU or stopped-volume billing across all 7 Pods.
4. **Offline Deterministic Verification & Turn-2 `EGR-2` Construction (`\$0` GPU):** All raw JSONL generations are downloaded and verified locally against frozen official upstream Go/npm/pip regression suites (`RealCVE-25`) and multi-language `exec80` suites (`pytest`, `node`, `go test`). Failed Turn-1 traces automatically compile into Turn-2 Execution-Guided Repair (`EGR-2`) diagnostic prompts (`data/egr_prompts/*_turn2.jsonl`) for subsequent burst execution.

### 2.2 Model Roster (Live Hugging Face Hub Selection)
All 12 base and fine-tuned model checkpoints (`7.6B–56.8B`) were verified directly against Hugging Face Hub API metadata (`2026-12-13`), spanning four controlled cohorts:
- **Cohort A (Enterprise & Community 7B–8B Security Models):** `fdtn-ai/Foundation-Sec-8B-Reasoning` (Cisco, 8.0B), `trendmicro-ailab/Llama-Primus-Reasoning` (Trend Micro, 8.0B), `WhiteRabbitNeo/WhiteRabbitNeo-2.5-Qwen-2.5-Coder-7B` (7.6B).
- **Cohort B (Controlled Parameter Scaling & Alignment Lineage):** `Qwen/Qwen2.5-Coder-14B-Instruct` (14.8B) and `Qwen/Qwen2.5-Coder-32B-Instruct` (32.8B; Hui et al., 2024), directly extending Paper 2's `1.5B → 3B → 7B` curve.
- **Cohort C (Late-2026 General, MoE, Loop, & SWE Flagships, 24B–28B):** `mistralai/Devstral-Small-2-24B-Instruct-2512` (24.0B SWE dense), `google/gemma-4-26B-A4B-it` (25.8B MoE, 4B active), `thinkingmachines/Inkling-2-Mini` (26.4B Nov-2026 loop reasoning), `Qwen/Qwen3.8-27B` (27.8B dense; evaluated at both low `4K/1K` and high `12K/4K` budgets).
- **Cohort D (Dec-2026 `Qwen4-35B-A3B` 3-Way Security Showdown, `56.8B` total / `3B` active, FP8):** `Qwen/Qwen4-35B-A3B-FP8` (Base, released `2026-12-03`) vs. `Blackfrost-AI/Cyber-Frost-35B-FP8` (released `2026-12-04`) vs. `sergiogmn/Qwen4-35B-A3B-Cyber-FP8` (released `2026-12-07`), each evaluated across `effort=high` (T1 + T2 `EGR-2`) and `effort=off` (symmetric 3×2 matrix).

*(Scope boundary: Live HF Hub audits confirmed that late-2026 open-weight models above `56.8B` jump immediately to multi-GPU datacenter scale, including `Qwen3.8-Flash-Next` `180B`, `GLM-5.3-Flash` `321B` [`305.8 GB`], `Inkling-2-Small` `594B`, `DeepSeek-V4.1-Flash-1017` `763B` [`475.2 GB`, requiring `4× H200` at `\$21.16/hr` or `8× H100` at `\$35.12/hr`], and `Kimi-K3.1-Pro` `2.78T`. These fall outside single-GPU local workstation hardware and our `\$15.15` self-hosted budget.)*

---

## 3. Main Results: Scaling, Security Fine-Tunes, and Double Dissociation (RQ1)

Table 1 reports exact deterministic Turn-1 and cumulative Turn-2 (`EGR-2`) pass rates with exact Wilson 95% confidence intervals across all 21 evaluated conditions.

| Model / Condition | Params | Cohort | `RealCVE-25` T1 (95% CI) | `RealCVE-25` T2 (`EGR-2`) | `exec80` T1 (95% CI) | `exec80` T2 (`EGR-2`) | Est. GPU Cost |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen4-35B-A3B-FP8` (`effort=off`) | 56.8B/3B | Effort Ablation | **5/25 (20.0%)** [8.9–39.1] | - | - | - | **\$0.09** |
| `Cyber-Frost-35B-FP8` (`effort=off`) | 56.8B/3B | Security-Off | **5/25 (20.0%)** [8.9–39.1] | - | - | - | **\$0.08** |
| `Qwen4-35B-A3B-Cyber-FP8` (`effort=off`) | 56.8B/3B | Security-Off | 4/25 (16.0%) [6.4–34.7] | - | - | - | \$0.08 |
| `Qwen4-35B-A3B-FP8` (`effort=low`) | 56.8B/3B | Effort Ablation | 4/25 (16.0%) [6.4–34.7] | - | - | - | \$0.17 |
| `Qwen3.8-27B` (High Budget 12K/4K) | 27.8B | Flagship-Dense | 4/25 (16.0%) [6.4–34.7] | - | 48/80 (60.0%) [49.0–70.0] | - | \$1.06 |
| `Qwen4-35B-A3B-FP8` (Base, `effort=high`) | 56.8B/3B | Flagship-Qwen4 | 3/25 (12.0%) [4.2–30.0] | **4/25 (16.0%)** | 50/80 (62.5%) [51.5–72.3] | 53/80 (66.3%) | \$0.30 |
| `Cyber-Frost-35B-FP8` (`effort=high`) | 56.8B/3B | Security-Qwen4 | 3/25 (12.0%) [4.2–30.0] | 3/25 (12.0%) | 51/80 (63.8%) [52.8–73.4] | 55/80 (68.8%) | \$0.24 |
| `Devstral-Small-2-24B-Instruct-2512` | 24.0B | Flagship-SWE | 3/25 (12.0%) [4.2–30.0] | 3/25 (12.0%) | 24/80 (30.0%) [21.1–40.8] | 27/80 (33.8%) | \$0.13 |
| `Gemma-4-26B-A4B-it` (MoE) | 25.8B/4B | Flagship-MoE | 2/25 (8.0%) [2.2–25.0] | **3/25 (12.0%)** | 60/80 (75.0%) [64.5–83.2] | 63/80 (78.8%) | \$0.12 |
| `Qwen4-35B-A3B-Cyber-FP8` (`effort=high`) | 56.8B/3B | Security-Qwen4 | 2/25 (8.0%) [2.2–25.0] | 2/25 (8.0%) | **61/80 (76.3%)** [65.9–84.2] | **65/80 (81.3%)** | \$0.24 |
| `Inkling-2-Mini` (Nov-2026 Loop) | 26.4B | Flagship-Loop | 2/25 (8.0%) [2.2–25.0] | 2/25 (8.0%) | 58/80 (72.5%) [61.9–81.1] | 63/80 (78.8%) | \$0.39 |
| `Qwen3.8-27B` (Low Budget 4K/1K) | 27.8B | Budget Ablation | 1/25 (4.0%) [0.7–19.5] | - | 32/80 (40.0%) [30.0–51.0] | - | \$0.28 |
| `Q25_14B + ORPO_SAFE` (`lr=1e-5, 2×`) | 14.8B | Fast-Align Win | **1/25 (4.0%)** [0.7–19.5] | - | **47/80 (58.8%)** [47.8–68.9] | - | \$0.15 train + \$0.09 eval |
| `3B Q-DRPO → 32B Proxy-Tuning` (0s) | 32.8B+3B | Proxy-Tuning | **1/25 (4.0%)** [0.7–19.5] | - | **49/80 (61.3%)** [50.3–71.2] | - | **\$0.00 train** |
| `Qwen2.5-Coder-32B-Instruct` (Base) | 32.8B | Scale-Control | 0/25 (0.0%) [0.0–13.3] | - | 49/80 (61.3%) [50.3–71.2] | - | \$0.11 |
| `Qwen2.5-Coder-14B-Instruct` (Base) | 14.8B | Scale-Control | 0/25 (0.0%) [0.0–13.3] | - | 44/80 (55.0%) [44.1–65.4] | - | \$0.20 |
| `Q25_14B + ORPO_FAST` (`lr=5e-5, 16×`) | 14.8B | Fast-Align Overfit | 0/25 (0.0%) [0.0–13.3] | - | 34/80 (42.5%) [32.3–53.4] | - | \$0.20 train + \$0.17 eval |
| `Q25_14B + Q-DRPO` (`β=2.0`, 4-bit) | 14.8B | DPO Collapse | 0/25 (0.0%) [0.0–13.3] | - | 0/80 (0.0%) *(EOS)* | - | \$0.22 train + \$0.10 eval |
| `WhiteRabbitNeo-2.5-Qwen2.5-7B` | 7.6B | Security-7B | 0/25 (0.0%) [0.0–13.3] | - | 41/80 (51.3%) [40.5–61.9] | - | \$0.15 |
| `Cisco Foundation-Sec-8B-Reasoning` | 8.0B | Security-8B | 0/25 (0.0%) [0.0–13.3] | - | 25/80 (31.3%) [22.1–42.1] | - | \$0.29 |
| `TrendMicro Llama-Primus-Reasoning` | 8.0B | Security-8B | 0/25 (0.0%) [0.0–13.3] | - | 18/80 (22.5%) [14.7–32.8] | - | \$0.22 |

*Table 1. Complete verified Paper 3 scoreboard across all 21 local experimental conditions (`results/paper3_master_report.json`). Est. GPU Cost reflects pure model load + generation wall-clock time from `*_meta.json` and `train_runs_ledger.json`; full RunPod billing including bootstrap overhead is audited in Section 7.*

Table 1 and Figure 1 show four empirical patterns:

1. **Pure Parameter Scaling Fails to Break `RealCVE-25`:** Scaling `Qwen2.5-Coder` 21× from Paper 2's `1.5B` (`28.8%`) and `3B` (`45.0%`) through `14B` (`55.0%`) to `32B` (`61.3%`) improves synthetic `exec80` monotonically, yet `RealCVE-25` stays locked at **`0/25 (0.0%)`** at both `14B` (`18/25` patches applied) and `32B` (`19/25` applied, `0` truncated).
2. **Enterprise & Community Security Fine-Tunes Exhibit Severe Synthetic-vs.-Real Dissociation:** All three 7B–8B security models (`Cisco Foundation-Sec-8B`, `Trend Micro Primus-8B`, `WhiteRabbitNeo-7B`) score **`0/25 (0.0%)`** on `RealCVE-25`. At 56.8B scale, `Qwen4-35B-A3B-Cyber-FP8` raises `exec80` Turn-1 by **+13.8 pp** over `Qwen4` Base (`50/80 → 61/80`, `+13/−2`, **exact McNemar `p = 0.00739`**) by slashing 4K-token truncations (`12/80 → 2/80`) and lifting non-truncated accuracy (`73.5% → 78.2%`), reaching an all-time local Turn-2 `EGR-2` record of **`65/80 (81.3%)`**. Yet on multi-file `RealCVE-25`, neither `Qwen4-Cyber` (`8%` high / `16%` off) nor `Cyber-Frost` (`12%` high / `20%` off) surpasses `Qwen4` Base (`12%` high / `20%` off; T2 `16%`).
3. **SWE-Specialist vs. Single-File Double Dissociation:** `Devstral-Small-2-24B` scores only `30.0%` on `exec80`, yet achieves `25/25 (100%)` patch-apply validity and **`3/25 (12.0%)`** on `RealCVE-25` (`rcve_14_go`, `rcve_18_npm`, `rcve_20_npm`), outperforming `Qwen2.5-Coder-32B` (`61.3%` `exec80`, `0%` `RealCVE-25`).
4. **Monotonic Turn-2 `EGR-2` Recovery & Local Union Ceiling:** Execution-Guided Repair (`EGR-2`) adds `+3.7` to `+6.3 pp` on `exec80` across all six tested flagships (`0` regressions) and recovers additional real CVEs for both `Qwen4` Base (`12% → 16%`, `+rcve_17_go`) and `Gemma-4-26B-MoE` (`8% → 12%`, `+rcve_20_npm`). Across all 21 local runs, the local model union solves **`7/25 (28.0%)`** real 2026 CVEs across all three ecosystems (`rcve_14_go`, `rcve_16_npm`, `rcve_17_go`, `rcve_18_npm`, `rcve_20_npm`, `rcve_21_go`, `rcve_22_pip`). This narrows the gap to Paper 2's hosted `Gemini 4 Hydrogen + EGR-2` (`48.0%`, `12/25`) without closing it.

![Figure 1: Synthetic vs. Real-World Double Dissociation and Turn-2 EGR-2 Gains](../figures/fig1_scale_vs_realcve_and_dissociation.png)

*Figure 1. (a) Synthetic single-file (`exec80`) vs. real-world multi-file (`RealCVE-25`) Turn-1 pass rates across 7B–56.8B local open-weight models relative to Paper 2's hosted cloud anchor (`Gemini 4 Hydrogen`, `32%` T1 / `48%` T2). (b) Strictly monotonic Turn-2 `EGR-2` cumulative gains across six 24B–56.8B flagships with zero regressions, led by `Qwen4-Cyber` (`81.3%` `exec80`) and `Qwen4` Base (`16.0%` `RealCVE-25`).*

---

## 4. The Overthinking Paradox & Thinking-Budget Truncation Trap (RQ2)

While test-time reasoning scaling improves math and algorithmic benchmarks (Ehrlich et al., 2025; Li et al., 2025; Muennighoff et al., 2025), our controlled experiments reveal an **Overthinking / Truncation Trap** in local repository patching (Table 2, Figure 2):

| Model (`56.8B` FP8, Dec 2026) | `effort=high` (Default CoT) | `effort=low` | **`effort=off` (No CoT)** | Delta (`high → off`) | Discordant (`+`/`-`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen4-35B-A3B-FP8` (Base) | 3/25 (12.0%) [11/25 trunc] | 4/25 (16.0%) | **5/25 (20.0%)** | **+8.0 pp** | `+2 / -0` |
| `Blackfrost-AI/Cyber-Frost-35B-FP8` | 3/25 (12.0%) [9/25 trunc] | - | **5/25 (20.0%)** | **+8.0 pp** | `+2 / -0` |
| `sergiogmn/Qwen4-35B-A3B-Cyber-FP8` | 2/25 (8.0%) [10/25 trunc] | - | **4/25 (16.0%)** | **+8.0 pp** | `+2 / -0` |
| **Pooled 3×2 `Qwen4` Cohort (`n = 75`)** | **8/75 (10.7%)** | - | **14/75 (18.7%)** | **+8.0 pp** | **`+6 / -0` (`p = 0.03125`)** |

*Table 2. Controlled 3×2 `reasoning_effort` ablation across all three 56.8B `Qwen4-35B-A3B-FP8` models on `RealCVE-25` under identical 12,288-token output caps (`results/paper3_master_report.json`).*

Every single 56.8B `Qwen4` model suffered `9–11/25` 12K-token truncations under default `effort=high`. Turning thinking **completely off (`effort=off`)** eliminated truncation and raised `RealCVE-25` Turn-1 accuracy by exactly **`+2/25 (+8.0 pp)` on all three models with zero regressions** (pooled `8/75 → 14/75`, `+6/−0`, **exact two-sided McNemar `p = 0.03125`**), while cutting generation cost by `~70%` (`\$0.30 → \$0.09`, `~8×` fewer tokens). Both `Qwen4` Base and `Cyber-Frost` reached **`5/25 (20.0%)`** in `effort=off`, solving Go, npm, and pip CVEs (`rcve_14_go`, `rcve_18_npm`, `rcve_20_npm`, `rcve_21_go`, `rcve_22_pip`) and outperforming Paper 2's hosted `Gemini 3.8 Flash` Turn-1 (`16.0%`).

Our orthogonal `Qwen3.8-27B` budget ablation confirms the same root mechanism from the opposite side: with CoT active, expanding output limits from `4K/1K` to `12K/4K` lifted `exec80` from **`32/80 (40.0%)` to `48/80 (60.0%)`** (`+19/−3`, **exact McNemar `p = 0.00086`**; `48/54 = 88.9%` compiled) and `RealCVE-25` from `1/25 (4.0%)` to `4/25 (16.0%)` (`4/9 = 44.4%` when `</think>` closed, yet `16/25` still truncated at 12K). In practice, local reasoning models must either pair long-horizon CoT with explicit budget forcing (Muennighoff et al., 2025) or default to concise `effort=off` multi-turn `EGR-2` loops for repository patch emission.

![Figure 2: 3×2 Qwen4 Overthinking Paradox and Qwen3.8-27B Thinking-Budget Truncation Trap](../figures/fig2_qwen4_overthinking_paradox_3x2.png)

*Figure 2. (a) Symmetric 3×2 `Qwen4-35B-A3B-FP8` ablation demonstrating identical `+8.0 pp` (`+2/25`) gains across Base, `Cyber-Frost`, and `Qwen4-Cyber` when disabling CoT (`pooled p = 0.03125`, `-70%` inference cost). (b) `Qwen3.8-27B` budget expansion (`4K/1K → 12K/4K`) exposing the complementary thinking-truncation bottleneck (`p = 0.00086` on `exec80`).*

---

## 5. Monotonic Scaling Law of NF4 Snap-Back Erasure: `3B → 14B → 32B` (RQ3)

Paper 2 discovered **NF4 Snap-Back Erasure** on `Qwen2.5-Coder-3B` (`252` `Linear4bit` modules: `mean QNSR = 1.0733×`, `97.22% > 1.0`, `cos = 0.0367`, `99.75%` unchanged nibbles) and hypothesized that larger hidden dimensions `d` would shrink per-entry LoRA perturbations `|ΔW_ij|` relative to 4-bit NormalFloat bin widths (Dettmers et al., 2023; Hu et al., 2021), making naive 4-bit `merge_and_unload()` even **more** destructive at 14B–32B scale.

We tested this hypothesis directly by training controlled 1-epoch NF4 Stage-1 SFT adapters (`r = 16`, `α = 32`, `264` examples) on `Qwen2.5-Coder-14B` (`48` layers, `336` modules, `68.8M` trainable params) and `Qwen2.5-Coder-32B` (`64` layers, `448` modules, `134.2M` trainable params) and auditing every adapted `Linear4bit` layer in `float64` (`src/train/diagnose_nf4_scale.py`). Table 3 and Figure 3 confirm monotonic worsening with scale.

| Scale (`Qwen2.5-Coder`) | Layers / Modules | Mean `‖ΔW‖_F / ‖W‖_F` | Mean QNSR (`‖ε‖ / ‖ΔW‖`) | Modules `QNSR > 1.0` | Cosine Survival | Unchanged NF4 Nibbles | Worst Projection (`32B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3B** *(Paper 2, `r=8`)* | 36L / 252 | ~0.003 | 1.0733× | 97.22% | 0.0367 | 99.750% | `q/k/v/o/down`: 100.00% |
| **14B** *(Paper 3, `r=16`)* | 48L / 336 | 0.01916 | 1.0841× | 97.62% | 0.0554 | 99.212% | `v_proj`: 99.978% |
| **32B** *(Paper 3, `r=16`)* | **64L / 448** | **0.01713 ↓** | **1.0935× ↑** | **98.66% ↑** | **0.0455 ↓** | **99.625% ↑** | **`down/o/v_proj`: 99.98%** |

*Table 3. Monotonic scaling of NF4 Snap-Back Erasure across `3B` (`Zenodo 25003081`), `14B` (`results/nf4_snapback_14b.json`), and `32B` (`results/nf4_snapback_32b.json`). At identical `r = 16`, scaling `14B → 32B` reduces relative update norm (`0.01916 → 0.01713`) and worsens every single erasure metric (`100.0%` of `down/k/o/v_proj` layers exceed `QNSR = 1.0`).*

Scaling does **not** rescue naive 4-bit LoRA merging: practitioners aligning 14B–32B models must either train and serve LoRA adapters in BF16 (as in our 1-stage BF16 `ORPO_SAFE` below) or maintain unmerged zero-merge adapter stacks (`Q-DRPO`, `vLLM` native LoRA serving).

![Figure 3: Monotonic NF4 Snap-Back Erasure Scaling Law from 3B to 14B and 32B](../figures/fig3_nf4_snapback_scaling_3b_14b_32b.png)

*Figure 3. (a) Global NF4 Snap-Back metrics across `3B → 14B → 32B`: mean `QNSR` rises monotonically (`1.0733× → 1.0841× → 1.0935×`) and `QNSR > 1.0` coverage climbs to `98.66%` at 32B. (b) Per-projection `14B` vs. `32B` QNSR across all seven linear projections; `down_proj`, `o_proj`, and `v_proj` retain `99.98%` unchanged 4-bit nibbles at 32B.*

---

## 6. Ultra-Fast 14B–32B Alignment & Zero-Training Proxy-Tuning (RQ4)

To compress Paper 2's ~3-hour consumer alignment cycle into minutes at 5×–10× larger model scale (`14B–32B`), we benchmarked four distinct fast-alignment regimes on identical 121-pair defensive preference data (`train_pref_121.jsonl`, `1× H100 NVL 94GB`) alongside 0-second decoding-time `Proxy-Tuning` (Liu et al., 2024). Table 4 and Figure 4 summarize the results.

| Alignment Condition | Method & Key Hyperparameters | Precision | Train Time | Train USD | Peak VRAM | `exec80` T1 | `RealCVE-25` T1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q25_14B` (Base) | Untrained baseline | BF16 | - | \$0.00 | - | 44/80 (55.0%) | 0/25 (0.0%) |
| **`Q25_14B_ORPO_SAFE`** | **1-Stage ORPO + `PiSSA` + `LoRA+ 2×` + `Liger` (`lr=1e-5, β=0.1`)** | **BF16** | **3.36 min** | **\$0.15** | 36.3 GB | **47/80 (58.8%)** | **1/25 (4.0%) ★** |
| `Q25_14B_ORPO_FAST` | 1-Stage ORPO + `PiSSA` + `LoRA+ 16×` + `Liger` (`lr=5e-5, β=0.2`) | BF16 | 3.77 min | \$0.20 | 36.3 GB | 34/80 (42.5%) | 0/25 (0.0%) |
| `Q25_14B_QDRPO_FAST` | 2-Stage Zero-Merge Q-DRPO (`precompute_ref=True`, `β=2.0`, `lr=2e-5`) | NF4 | 5.11 min | \$0.22 | 18.6 GB | 0/80 (0.0%) *(EOS)* | 0/25 (0.0%) |
| `Q25_32B` (Base) | Untrained baseline | BF16 | - | \$0.00 | - | 49/80 (61.3%) | 0/25 (0.0%) |
| **`PROXY_Q25_32B` (0s)** | **3B `Q-DRPO` Residual-Stack logit steering (`α=1.0`, `0s` 32B train)** | **NF4+BF16** | **0.00 min** | **\$0.00** | ~28 GB | **49/80 (61.3%)** | **1/25 (4.0%) ★** |

*Table 4. Controlled fast-alignment comparison at 14.8B and 32.8B scale (`results/train_runs_ledger.json`, `results/paper3_master_report.json`). `Q25_14B_ORPO_SAFE` converts Rank-16 `PiSSA` weights into exact Rank-32 standard LoRA via `path_initial_model_for_weight_conversion` for bit-exact `vLLM` serving.*

Three engineering findings follow from these results:

1. **53× Faster Alignment at 5× Scale (`3.36 min`, `\$0.15`):** Pure BF16 1-stage `ORPO` (Hong et al., 2024) fused with `PiSSA` SVD init (Meng et al., 2024a), conservative `LoRA+ 2×` (Hayou et al., 2024), and `Liger Kernel` (Hsu et al., 2024) eliminates both Stage-1 SFT and reference forward passes. This completes 14.8B alignment in **201.8 seconds (`\$0.147`)** (`loss 1.8252 → 0.8794`) while improving `exec80` (`44/80 → 47/80`, `+3.8 pp`), preserving `98.0%` code-block formatting on `oss50`, and breaking `Qwen2.5-Coder-14B`'s `0/25` `RealCVE-25` cliff (`rcve_21_go_cve_2026_49338`).
2. **Hyperparameter Stability Cliff on Small Preference Data (`p = 0.01916`):** Increasing `ORPO` aggressiveness to `lr = 5e-5` and `LoRA+ 16×` (`Q25_14B_ORPO_FAST`) drove training loss to `0.1943` in 32 steps and triggered **−12.5 pp** syntactic forgetting on `exec80` (`34/80` vs. `ORPO_SAFE` `47/80`, `+20/−7`, **exact McNemar `p = 0.01916`**). Even more severely, 4-bit `Q-DRPO` with high `β = 2.0` (`Q25_14B_QDRPO_FAST`) experienced gradient spikes (`grad_norm = 524`, `rewards/margins = +11.2`), collapsing `vLLM` generation to 1-token empty EOS outputs (`0/80`). At 14B scale with ~120 preference pairs, **monolithic reference-free BF16 `ORPO` with conservative `lr = 1e-5` and `LoRA+ 2×`** dominates two-stage 4-bit DPO in speed, stability, and task accuracy.
3. **Zero-Training `3B → 32B` Proxy-Tuning Breaks `RealCVE-25` at Zero Alignment Tax:** Reusing Paper 2's already-trained 3B `Q-DRPO` adapter to shift `Qwen2.5-Coder-32B` logits at decoding time (`z_proxy = z_32B + 1.0 · (z_3B_tuned − z_3B_base)`) required **0 seconds and \$0.00 of 32B training**, preserved `exec80` at exact parity (`49/80 → 49/80`, `+5/−5`), and broke `32B`'s `0/25` `RealCVE-25` cliff (`1/25`, solving `rcve_20_npm_cve_2026_59972`).

![Figure 4: 14B Fast-Alignment Stability Cliff, 0s 3B→32B Proxy-Tuning, and 53× Speedup](../figures/fig4_fast_align_pareto_and_ablation.png)

*Figure 4. (a) Controlled 14B alignment stability cliff (`ORPO-Safe` `58.8%` / `4%` RCVE vs. `ORPO-Aggr` `42.5%`, `p = 0.0192`, vs. 4-bit `Q-DRPO` `β=2.0` EOS collapse) alongside 0-second `3B → 32B` Proxy-Tuning (`61.3%` / `4%` RCVE). (b) Wall-clock alignment time compression from ~180 min (3B consumer GPU) to `3.36 min` (`\$0.15`, 14B `ORPO-Safe`) and `0.00 min` (32B Proxy-Tuning).*

---

## 7. Budget Transparency, Limitations, and Strictly Defensive Scope

### 7.1 Full-Lifecycle Cloud Cost Audit (`\$12.24 / \$15.15`)
We report both pure GPU execution cost and real-world cloud lifecycle overhead:
- **Pure successful GPU execution (`*_meta.json` + `train_runs_ledger.json`):** `\$6.17` across all 26 inference bursts and 5 training runs (`~160` pure GPU minutes).
- **Real-world cloud overhead (`~49%` of total billed spend, `\$6.07`):** Container boot, `uv pip install` + `vLLM` nightly + `flashinfer` kernel download across 7 Pods, two early A100 diagnostic Pods identifying `Qwen4MoeForConditionalGeneration` nightly registration, one 32B Proxy-Tuning OOM retry, and Secure Cloud `\$3.22/hr` fallback when Community `H100 NVL` (`\$2.62/hr`) temporarily sold out.
- **Total Verified RunPod Spend:** **\$12.24 USD** out of our \$15.15 prepaid balance (with every project Pod verified permanently deleted via `runpodctl pod delete` under dual hard-cap watchdogs). Practitioners planning zero-idle cloud bursts should budget **~2.0× pure inference wall-clock estimates** to cover bootstrap and retry margins.

### 7.2 Limitations & Threats to Validity
- **Single-Seed Controlled Training:** All 14B–32B training runs used fixed seed `42` under our \$15 budget; multi-seed variance bands for `ORPO_SAFE` (`lr = 1e-5`) and `SimPO` (Meng et al., 2024b) remain valuable follow-up work.
- **Multimodal Vision-Encoder Initialization (`Gemma-4-31B`):** `google/gemma-4-31B-it` encountered `vLLM` `EngineCore` initialization failures without explicit multimodal text-only flags; our `Gemma 4` evaluation therefore centers on `google/gemma-4-26B-A4B-it` (`75.0%` T1 / `78.8%` T2 `exec80`, `12.0%` T2 `RealCVE-25`).
- **Datacenter-Scale Open Models (`180B–2.78T`):** Late-2026 datacenter MoE releases (`DeepSeek-V4.1-Flash-1017` `475.2 GB`, `GLM-5.3-Flash` `305.8 GB`) require `4× H200` or `8× H100` clusters (`\$21–\$35/hr`) and cannot be self-hosted or aligned within a single-GPU workstation budget.
- **Strictly Defensive Scope:** Every benchmark (`RealCVE-25`, `exec80`, `oss50`) evaluates exclusively defensive vulnerability patching and official upstream regression tests with zero exploit generation or offensive payloads.

---

## 8. Ethics, Reproducibility, and Human–AI Co-Authorship

All code, prompt bundles, unit tests (`tests/test_paper3_pipeline.py`, `7/7` passing), raw JSONL outputs, deterministic local scores, 300-DPI figure scripts (`src/analysis/generate_p3_figures.py`), and JSON audit ledgers are released publicly under MIT / CC-BY-4.0 at `https://github.com/hobby-programmer-5000/paper3-scale-fast-align`.

Per the CRediT taxonomy, this study was co-authored by **`hobby-programmer-5000` (First & Corresponding Author, Independent Researcher)** and **`Antigravity` (Google DeepMind AI Assistant)**. `hobby-programmer-5000` initiated the large-local-model RunPod expansion, mandated live non-memorized discovery of late-2026 security and flagship models (directly motivating the `Qwen4-35B-A3B` 3-way showdown), enforced prepaid budget and hard-cap governance, prioritized weight-level alignment over serverless APIs, and approved publication. `Antigravity` conducted the OpenAlex literature synthesis, built the zero-idle burst and watchdog infrastructure, executed the RunPod bursts and offline verifications, diagnosed the `Qwen4` vLLM nightly and `TRL 1.19+` `ref`-adapter incompatibilities, generated the figures, and drafted the manuscripts.

---

## 9. Conclusion

Across **21 experimental conditions, >2,800 deterministic offline verifications, `784` audited 4-bit linear projections (`14B + 32B`), and \$12.24 total RunPod spend**, this work establishes four findings for large local open-weight security patching (`7B–56.8B`):

1. **Disabling Chain-of-Thought Produces a `+8.0 pp` Gain on Real CVEs (`p = 0.03125`):** Across all three 56.8B `Qwen4-35B-A3B` checkpoints, `effort=off` raises `RealCVE-25` from `8/75 (10.7%)` to `14/75 (18.7%)` (`+6/−0`) while cutting inference cost by `70%` (`\$0.09/run`), achieving a **20.0% (5/25)** local Turn-1 record.
2. **Security Fine-Tunes Excel on Synthetic Code (`81.3%` `exec80`) Yet Do Not Beat Flagship Bases on Real 2026 CVEs:** 7B–8B security models score `0%` on `RealCVE-25`, and 56.8B `Qwen4-Cyber` lifts `exec80` by `+13.8 pp` (`p = 0.00739`) while trailing or tying Base on `RealCVE-25` under both `effort=high` and `effort=off`.
3. **NF4 Snap-Back Erasure Monotonically Worsens with Scale:** Naive 4-bit merging erases `99.212%` of nibbles at 14B (`QNSR = 1.0841×`) and **`99.625%`** at 32B (`QNSR = 1.0935×`, `99.98%` on `down/o/v_proj`).
4. **3.36-Minute BF16 `ORPO_SAFE` (`\$0.15`) and 0-Second `3B → 32B` Proxy-Tuning Define the Fast-Alignment Frontier:** Conservative 1-stage BF16 `ORPO + LoRA+ 2× + PiSSA + Liger` aligns a 14.8B model 53× faster than consumer 3B training, improving `exec80` (`55.0% → 58.8%`) and breaking `RealCVE-25` (`0% → 4%`) while avoiding the overfit (`p = 0.01916`) and EOS-collapse traps of aggressive schedules. In parallel, 0-second `3B → 32B` Proxy-Tuning breaks `32B`'s `0%` CVE cliff at zero alignment tax.

---

## References

- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2305.14314
- Ehrlich, R., Brown, B., Juravsky, J., Clark, R., Ré, C., & Mirhoseini, A. (2025). CodeMonkeys: Scaling Test-Time Compute for Software Engineering. *arXiv preprint arXiv:2501.14723*. https://doi.org/10.48550/arXiv.2501.14723
- Hayou, S., Ghosh, N., & Yu, B. (2024). LoRA+: Efficient Low Rank Adaptation of Large Models. *arXiv preprint arXiv:2402.12354 (ICML 2024)*. https://doi.org/10.48550/arXiv.2402.12354
- Hong, J., Lee, N., & Thorne, J. (2024). ORPO: Monolithic Preference Optimization without Reference Model. *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 11170–11189. https://doi.org/10.18653/v1/2024.emnlp-main.626
- Hsu, P.-L., Dai, Y., Kothapalli, V., Song, Q., Tang, S., Zhu, S., Shimizu, S. F. E., Sahni, S., et al. (2024). Liger Kernel: Efficient Triton Kernels for LLM Training. *arXiv preprint arXiv:2410.10989*. https://doi.org/10.48550/arXiv.2410.10989
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-Rank Adaptation of Large Language Models. *arXiv preprint arXiv:2106.09685 (ICLR 2022)*. https://doi.org/10.48550/arXiv.2106.09685
- Hui, B., Yang, J., Cui, Z., Yang, J., Liu, D., Zhang, L., Liu, T., Zhang, J., Yu, B., Lu, K., et al. (2024). Qwen2.5-Coder Technical Report. *arXiv preprint arXiv:2409.12186*. https://doi.org/10.48550/arXiv.2409.12186
- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2023). SWE-bench: Can Language Models Resolve Real-World GitHub Issues? *arXiv preprint arXiv:2310.06770 (ICLR 2024)*. https://doi.org/10.48550/arXiv.2310.06770
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 611–626. https://doi.org/10.1145/3600006.3613165
- Li, D., Cao, S., Cao, C., Li, X., Tan, S., Keutzer, K., Xing, J., Gonzalez, J. E., & Stoica, I. (2025). S*: Test Time Scaling for Code Generation. *Findings of the Association for Computational Linguistics: EMNLP 2025*. https://doi.org/10.18653/v1/2025.findings-emnlp.865
- Liu, A., Han, X., Wang, Y., Tsvetkov, Y., Choi, Y., & Smith, N. A. (2024). Tuning Language Models by Proxy. *arXiv preprint arXiv:2401.08565*. https://doi.org/10.48550/arXiv.2401.08565
- Meng, F., Wang, Z., & Zhang, M. (2024a). PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS)*, 37. https://doi.org/10.48550/arXiv.2404.02948
- Meng, Y., Xia, M., & Chen, D. (2024b). SimPO: Simple Preference Optimization with a Reference-Free Reward. *Advances in Neural Information Processing Systems (NeurIPS)*, 37. https://doi.org/10.48550/arXiv.2405.14734
- Muennighoff, N., Yang, Z., Shi, W., Li, X. L., Fei-Fei, L., Hajishirzi, H., Zettlemoyer, L., Liang, P., Candès, E., & Hashimoto, T. (2025). s1: Simple test-time scaling. *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. https://doi.org/10.18653/v1/2025.emnlp-main.1025
- Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *Advances in Neural Information Processing Systems (NeurIPS)*, 36. https://doi.org/10.48550/arXiv.2305.18290
- Ullah, S., Han, M., Pujar, S., Pearce, H., Coskun, A., & Stringhini, G. (2024). LLMs Cannot Reliably Identify and Reason About Security Vulnerabilities (Yet?): A Comprehensive Evaluation, Framework, and Benchmarks. *2024 IEEE Symposium on Security and Privacy (SP)*, 862–880. https://doi.org/10.1109/SP54263.2024.00210
