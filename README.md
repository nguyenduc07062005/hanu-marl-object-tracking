# Application of Multi-Agent Reinforcement Learning to Moving-Object Tracking in Visual Sensor Networks

[![Thesis](https://img.shields.io/badge/Thesis-Undergraduate_(FIT--HANU)-1D4ED8?style=flat-square)](#overview)
[![Source Code](https://img.shields.io/badge/Source_Code-Temporarily_Private-D97706?style=flat-square)](#code-access)
[![PyTorch](https://img.shields.io/badge/PyTorch-MARL-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ray RLlib](https://img.shields.io/badge/Ray-RLlib-028CF0?style=flat-square)](https://docs.ray.io/en/latest/rllib/)
[![Tests](https://img.shields.io/badge/Pytest-142_Passed-16A34A?style=flat-square&logo=pytest&logoColor=white)](#experimental-results)
[![Evaluation](https://img.shields.io/badge/Frozen_Evaluation-2%2C420_Episodes-7C3AED?style=flat-square)](#experimental-results)

> [!NOTE]
> **Code Access:** Repository source code is temporarily private pending graduation thesis defense at **FIT–HANU**. A live code walkthrough, unit-test demonstration (`142` pytest checks), and raw evaluation logs are available upon request during technical interviews — please reach out via [nguyenduc07062005@gmail.com](mailto:nguyenduc07062005@gmail.com).

> **Undergraduate Thesis — B.Sc. in Software Engineering**  
> **Author:** Nguyen Minh Duc · Faculty of Information Technology (FIT), Hanoi University (HANU)  
> **Supervisor:** MSc. Do Thi Phuong Thao  
> **Vietnamese Title:** *Áp dụng giải thuật MARL theo dõi đối tượng di chuyển trong mạng cảm biến hình ảnh*

---

## Overview

Cooperative moving-object tracking in directional visual sensor networks requires distributed pan–tilt–zoom cameras to coordinate headings and fields of view (FOV) under partial observability, constant-area range–angle optical trade-offs, and line-of-sight obstacle occlusions. While off-policy value-based Multi-Agent Reinforcement Learning (MARL) offers strong sample efficiency on single-workstation budgets, standard learners suffer from **hypernetwork state-scale divergence**, **simultaneous-update non-stationarity**, **recurrent replay hidden-state drift**, and **soft-gate saturation**.

Building on the [MATE (`MATE-4v8-9`)](https://github.com/XuehaiPan/mate) benchmark (4 cameras, 8 moving targets, 9 static obstacles, 25 discrete pan–zoom actions per camera), this thesis conducts a systematic empirical and mechanistic study of off-policy value-based MARL (**QMIX**, **MA2QL**, **CoMIX–MATE `R00–R11`**) and proposes **Gated-Attention Multi-Agent Alternating Q-Learning (GA-MA2QL)**.

![MATE-4v8-9 Spatial Arena and Optical Pan-Zoom Sensing Model](docs/figures/fig3_1_mate_env_and_actions.png)

---

## Key Contributions

1. **Control-Interface Latency Decomposition & Multi-Milestone Benchmark (`RQ1`):**
   - A $2 \times 2$ factorial decomposition of the continuous Greedy ceiling (`61.63%` coverage) shows that 25-action spatial quantization incurs negligible loss (`-0.05 pp`, $p = 0.625$), whereas 5-step action persistence (`FrameSkip = 5`) accounts for the **`-6.00 pp`** latency penalty (`55.62%` interface-matched reference).
   - Four-milestone deterministic evaluations across `103.3k` physical steps reveal that simultaneous-update **QMIX** and **CoMIX–MATE** peak mid-training before degrading, whereas turn-based full-episode **MA2QL** improves monotonically to **`33.77%`** (`IQM 33.99%`, $p = 0.0071$) and generalizes best to unseen reserved scenes (`32.41%`).
2. **Decoupling Hypernetwork State Conditioning from Simultaneous-Update Drift in QMIX (`RQ2`):**
   - Diagnosed and eliminated a **`4.84 × 10⁵×` TD-loss explosion** in QMIX via configuration-derived global state normalization and episode-isolated replay batches, lifting `25.8k`-step coverage by **`+4.46 pp`** (`32.47%`, $p = 0.0017$).
   - Controlled `8`-episode vs. `128`-episode replay buffer experiments demonstrate that late-stage inter-seed policy variance persists under simultaneous updates regardless of replay capacity.
3. **Recurrent Replay Prefix Burn-In & Peer-Attention Causality (`RQ3`):**
   - Evaluated a $2 \times 2$ factorial design (`R00`, `R10`, `R01`, `R11`) separating online and target GRU prefix warm-starts in chunked-replay **CoMIX–MATE**, paired with closed-loop counterfactual attention-pooling interventions confirming that learned peer-attention weights causally steer camera tracking trajectories.
4. **Proposed Method — Gated-Attention MA2QL (`GA-MA2QL`, `RQ4`):**
   - Unites full-episode round-robin alternating updates with stop-gradient peer messaging, scaled dot-product query–key attention, zero-mean residual $\Delta Q$ heads, Double Q-learning targets, and TD-scaled target-sparsity gate regularization.
   - Eliminates upper soft-gate saturation (reducing decisions with $g_i > 0.95$ from **`86.6%` to `0.01%`**, mean gate `0.506`) and outperforms matched Double-Q MA2QL by **`+2.36 pp`** (`95% CI [+0.21, +4.48]`, $p = 0.0094$ vs. `0k`).

---

## Proposed Architecture: GA-MA2QL

![GA-MA2QL Architecture, Alternating Turn Schedule, and Replay Regimes](docs/figures/fig4_1_marl_architectures.png)

| Method | Training Paradigm | Update Schedule | Replay Granularity | Inter-Agent Comm. | Message Gating |
|---|---|---|---|---|---|
| **IQL** | Decentralized | Simultaneous | Complete episode | None | — |
| **QMIX** | CTDE (Value mixer) | Simultaneous | Episode batch | None | — |
| **CoMIX–MATE (`R00–R11`)** | CTDE (Mixer + Attn.) | Simultaneous | Chunk + Prefix burn-in | Query–Key attention | Ungated ($g_i \equiv 1$) |
| **MA2QL** | Decentralized | Alternating ($K$ turns) | Complete episode | None | — |
| **GA-MA2QL (Ours)** | **Decentralized** | **Alternating ($K$ turns)** | **Complete episode** | **Query–Key attention** | **TD-scaled gate $g_i \in (0, 1)$** |

---

## Experimental Results

All claims are grounded in **2,420 deterministic frozen-policy evaluation episodes**, **10,000 non-parametric bootstrap resamples** (RLiable Interquartile Mean `IQM`, `95% Bootstrap CI`, two-sided paired Wilcoxon tests), and **142 passing `pytest` unit tests** covering replay isolation, stop-gradient peer messaging, deterministic evaluation, and gate telemetry.

### 1. Multi-Milestone Benchmark (`0 → 103.3k` Physical Steps)

![Learning Curves and Multi-Milestone Frozen Evaluation](docs/figures/fig5_1_marl_learning_curves.png)

![RLiable Frozen Coverage Benchmark Across Development and Reserved Splits](docs/figures/fig5_2_frozen_evaluation_benchmark.png)

| Method | `0k` Coverage | `25.8k` | `51.6k` | `103.3k` (Dev `100–109`) | Dev IQM | Unseen Reserved (`200–219`) | Post-Peak Retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MA2QL (Alternating)** | 27.84% | 30.53% | 31.25% | **33.77%** | **33.99%** | **32.41%** | **+0.00 pp (Monotonic)** |
| **CoMIX–MATE (`R00`)** | 31.06% | 36.81% | 34.12% | 31.44% | 31.07% | 30.98% | −5.37 pp |
| **QMIX (Unscaled)** | 21.37% | 28.01% | 33.90% | 28.89% | 29.56% | 28.32% | −5.01 pp |
| **CoMIX–MATE (`R01`)** | 31.06% | 35.91% | 31.78% | 28.34% | 28.03% | 28.10% | −7.57 pp |

### 2. Corrected QMIX Conditioning & Replay Capacity (`E5`)

![Corrected QMIX State Normalization and Buffer Expansion](docs/figures/fig5_3_corrected_qmix_comparison.png)

- Normalizing unbounded global state step counters and enforcing episode-boundary isolation reduces QMIX TD loss by **`4.84 × 10⁵×`** and improves `25.8k` frozen coverage from `28.01%` to **`32.47%` (`+4.46 pp`, $p = 0.0017$)**.

### 3. GA-MA2QL Component Ablation & Gate Stabilization (`E3` & `E4`)

![GA-MA2QL Component Ablation and Continuous Gate Telemetry](docs/figures/fig5_7_ablation_and_gate_diagnostics.png)

| Configuration (Matched Bit-Exact `0k` Initialization = `26.18%`) | `50k` Mean Coverage | `50k` IQM | Gain vs. `0k` | Gate Saturation ($g_i > 0.95$) |
|---|---:|---:|---:|---:|
| **GA-MA2QL (Standard-Q + Fixed $L_1$)** *(200k pilot)* | 33.85% *(50k)* / 31.31% *(200k)* | — | — | 86.60% (saturates at `4.7k`) |
| **MA2QL Control (Double-Q)** | 30.00% ± 1.09% | 30.00% | +3.82 pp | — (No gate) |
| **GA-MA2QL (Double-Q + TD-Scaled Target Gate)** | **32.36% ± 1.55%** | **32.80%** | **+6.18 pp ($p = 0.0094$)** | **0.01% (`mean_gate = 0.506`)** |

### 4. Mechanistic Diagnostics: Replay Prefix Burn-In & Spatial Tracking

| Recurrent Replay Prefix Ablation (`R00–R11`) | Peer-Attention Pooling Intervention | Spatial FOV Tracking Reconstruction (`Scene 105`) |
|---|---|---|
| ![](docs/figures/fig5_4_replay_context_ablation.png) | ![](docs/figures/fig5_5_attention_and_intervention.png) | ![](docs/figures/fig5_6_scene105_spatial_tracking.png) |

---

## Code Access

> Source code (`GA-MA2QL`, `MA2QL`, `Corrected QMIX`, `CoMIX–MATE`, deterministic evaluation harness, and `142` Pytest unit tests) is held in a private repository until the undergraduate thesis defense at FIT–HANU is completed.
>
> **For recruiters & technical interviewers:** I am happy to provide a live screen-shared code walkthrough or temporary reviewer access upon request at **nguyenduc07062005@gmail.com**.

---

## Attribution

- Simulation environment built upon the [Multi-Agent Tracking Environment (MATE)](https://github.com/XuehaiPan/mate) by Xuehai Pan et al. (*NeurIPS 2022 Datasets and Benchmarks Track*, MIT License).
