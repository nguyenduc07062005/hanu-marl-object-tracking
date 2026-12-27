# Application of Multi-Agent Reinforcement Learning to Moving-Object Tracking in Visual Sensor Networks

[![Thesis](https://img.shields.io/badge/Thesis-B.Sc._Software_Engineering_(FIT--HANU)-1D4ED8?style=flat-square)](#overview)
[![Access](https://img.shields.io/badge/Code_%26_Method_Details-Private_Pending_Defense-D97706?style=flat-square)](#code-access)
[![PyTorch](https://img.shields.io/badge/PyTorch-MARL-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ray RLlib](https://img.shields.io/badge/Ray-RLlib-028CF0?style=flat-square)](https://docs.ray.io/en/latest/rllib/)
[![Tests](https://img.shields.io/badge/Pytest-142_Passed-16A34A?style=flat-square&logo=pytest&logoColor=white)](#engineering-scope)

> [!NOTE]
> **Source code, proposed method details, and experimental results are temporarily private pending graduation thesis defense at FIT–HANU.**  
> A live walkthrough, architecture discussion, and test demonstration are available upon request during technical interviews — contact **[nguyenduc07062005@gmail.com](mailto:nguyenduc07062005@gmail.com)**.

**Author:** Nguyen Minh Duc · Faculty of Information Technology (FIT), Hanoi University (HANU)  
**Supervisor:** MSc. Do Thi Phuong Thao  
**Vietnamese Title:** *Áp dụng giải thuật MARL theo dõi đối tượng di chuyển trong mạng cảm biến hình ảnh*

---

## Overview

This undergraduate thesis investigates cooperative multi-camera target tracking in directional visual sensor networks using the [MATE (MATE-4v8-9)](https://github.com/XuehaiPan/mate) benchmark (4 pan–zoom cameras, 8 moving targets, and 9 static obstacles under partial observability).

![MATE-4v8-9 Environment and Action Space](docs/figures/fig3_1_mate_env_and_actions.png)

---

## Engineering Scope

- **MARL Training & Baselines:** Built and evaluated off-policy value-based MARL training pipelines (QMIX, MA2QL, CoMIX–MATE, and a proposed attention-based extension) in PyTorch and Ray RLlib.
- **Deterministic Evaluation Pipeline:** Implemented fixed-seed frozen-policy evaluation separated from exploration noise, with non-parametric bootstrap statistics (IQM, 95% CI) and paired significance tests.
- **Automated Verification:** 142 passing pytest unit tests covering replay isolation, evaluation determinism, state normalization, and training invariants.

---

## Attribution

- Simulation environment built upon [MATE (Multi-Agent Tracking Environment)](https://github.com/XuehaiPan/mate) by Xuehai Pan et al. (*NeurIPS 2022*, MIT License).
