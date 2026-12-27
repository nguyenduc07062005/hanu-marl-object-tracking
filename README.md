# Application of Multi-Agent Reinforcement Learning to Moving-Object Tracking in Visual Sensor Networks

[![Thesis](https://img.shields.io/badge/Thesis-B.Sc._Software_Engineering_(FIT--HANU)-1D4ED8?style=flat-square)](#overview)
[![Source Code](https://img.shields.io/badge/Source_Code-Private_Pending_Defense-D97706?style=flat-square)](#code-access)
[![PyTorch](https://img.shields.io/badge/PyTorch-MARL-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ray RLlib](https://img.shields.io/badge/Ray-RLlib-028CF0?style=flat-square)](https://docs.ray.io/en/latest/rllib/)
[![Tests](https://img.shields.io/badge/Pytest-142_Passed-16A34A?style=flat-square&logo=pytest&logoColor=white)](#engineering-highlights)

> [!NOTE]
> **Source code is temporarily private pending graduation thesis defense at FIT–HANU.**  
> A live code walkthrough, architecture deep dive, and pytest test demonstration are available upon request during technical interviews — contact **[nguyenduc07062005@gmail.com](mailto:nguyenduc07062005@gmail.com)**.

**Author:** Nguyen Minh Duc · Faculty of Information Technology (FIT), Hanoi University (HANU)  
**Supervisor:** MSc. Do Thi Phuong Thao  
**Vietnamese Title:** *Áp dụng giải thuật MARL theo dõi đối tượng di chuyển trong mạng cảm biến hình ảnh*

---

## Overview

This undergraduate thesis project investigates cooperative multi-camera target tracking in the [MATE (MATE-4v8-9)](https://github.com/XuehaiPan/mate) simulator, where 4 directional pan–zoom cameras coordinate under partial observability and obstacle occlusions to track 8 moving targets.

The codebase implements, diagnoses, and benchmarks several off-policy value-based MARL algorithms alongside a proposed gated peer-attention method (**GA-MA2QL**):

- **QMIX** — stabilized hypernetwork conditioning via configuration-derived global state normalization and episode-isolated replay.
- **CoMIX–MATE** — chunked-replay peer-attention baseline with controlled online/target GRU prefix warm-start ablations.
- **MA2QL** — full-episode round-robin alternating updates to mitigate simultaneous-update non-stationarity.
- **GA-MA2QL (Proposed)** — combines alternating updates with stop-gradient peer messaging, scaled dot-product attention, Double-Q targets, and TD-scaled gate regularization.

---

## Selected Visuals

### 1. Problem Environment & Discrete Pan–Zoom Control (MATE-4v8-9)
![MATE-4v8-9 Environment and Action Space](docs/figures/fig3_1_mate_env_and_actions.png)

### 2. Proposed Architecture (GA-MA2QL) & Update Regimes
![GA-MA2QL Architecture and Replay Regimes](docs/figures/fig4_1_marl_architectures.png)

### 3. Benchmark Summary (Frozen Deterministic Evaluation)
![Frozen Evaluation Benchmark](docs/figures/fig5_2_frozen_evaluation_benchmark.png)

---

## Engineering Highlights

- **Deterministic Evaluation Harness:** Fixed-seed frozen-policy (rgmax) evaluation pipeline separated from exploration noise, with non-parametric bootstrap (IQM, 95% CI) and paired statistical testing.
- **Reproducible Experiment Tracking:** End-to-end logging and figure generation directly from verified CSV/JSON experiment records.
- **Automated Verification:** 142 passing pytest unit tests covering replay boundary isolation, stop-gradient communication, state normalization, and evaluation determinism.

---

## Attribution

- Simulation environment built upon [MATE (Multi-Agent Tracking Environment)](https://github.com/XuehaiPan/mate) by Xuehai Pan et al. (*NeurIPS 2022*, MIT License).
