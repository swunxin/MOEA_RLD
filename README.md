# MOEA-RLD

**Adaptive Dual-Space Reward-driven Learning Discriminator for Real-World Large-Scale Multi-Objective Optimization**

MOEA-RLD is a multi-objective evolutionary algorithm for large-scale multi-objective optimization problems (LSMOPs). It coordinates an objective-space selection strategy (Shift-based Density Estimation, SDE) and a decision-space selection strategy (Self-Organizing Map, SOM) through a lightweight, **non-parametric actor–critic reward-driven discriminator (RLD)** that adapts the selection policy online from population-improvement feedback, without any neural function approximator. The two branches are paired with complementary competitive-swarm generators and integrated through a cross-generational population pool.

This repository provides the reference MATLAB implementation of MOEA-RLD, built on top of the [PlatEMO](https://github.com/BIMK/PlatEMO) platform.

## Requirements

- MATLAB (R2018b or later recommended)
- [PlatEMO](https://github.com/BIMK/PlatEMO) (v4.x)

## Usage

1. Install PlatEMO and make sure it runs in MATLAB.
2. Copy the files of this repository into a subfolder of `PlatEMO/Algorithms/`, e.g. `PlatEMO/Algorithms/Multi-objective optimization/MOEA_RLD/`.
3. Run MOEA-RLD through the PlatEMO command-line interface, for example:

```matlab
% M: objectives, D: decision variables, N: population size,
% maxFE: maximum number of function evaluations (10000 * D in the paper)
platemo('algorithm', @MOEA_RLD, 'problem', @LSMOP1, 'M', 2, 'D', 100, 'N', 100, 'maxFE', 1000000);
```

## File Overview

| File | Description |
|------|-------------|
| `MOEA_RLD.m` | Main algorithm class (entry point) implementing the RLD main loop. |
| `EnvironmentalSelection.m` | Reference-vector environmental selection with angle-penalized distance (APD). |
| `Operator_cov.m` | Convergence-oriented generator (`generator_cov`). |
| `Operator_div.m` | Diversity-oriented generator (`generator_div`) with a damped peer-attraction term. |
| `Pop_Pool.m` | Cross-generational population pool that accumulates selection imprints over generations. |
| `ComparePop.m` | Net coverage ratio (NCR) reward between two populations. |
| `a_update_critic.m` | Non-parametric Critic update based on an exponential moving average (EMA). |
| `w_update_actor.m` | Actor weight update from the advantage signal. |
| `w_combine.m` | Converts the Actor weights into the branch activation probability. |

## Citation

If you use this code, please cite:

> Z. Xue, K. Cheng, X. Liu, Y. Li, and G. Xin, "Adaptive Dual-Space Discriminator for Real-World Large-Scale Multi-Objective Optimization," 2026.

The full bibliographic details (venue, volume, DOI) will be updated once the paper is published.

## Contact

For questions, please contact Gang Xin (`xin_gang@swun.edu.cn`).
