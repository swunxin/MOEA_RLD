# MOEA-RLD

MATLAB implementation of **MOEA-RLD: Adaptive Dual-Space Discriminator for Large-Scale Multi-Objective Optimization**.

MOEA-RLD coordinates two complete search paths during evolution:

- **SDE path:** objective-space selection coupled with a convergence-oriented competitive-swarm generator;
- **SOM path:** decision-space selection coupled with a diversity-oriented competitive-swarm generator.

A state-aware recurrent adaptive operator-selection policy maps direct population feedback to the probability of selecting the two paths. The LSTM uses eight state variables describing recent transition feedback, population quality, objective- and decision-space diversity, offspring survival, the preceding action probability, and search progress. The controller maintains independent, exponentially smoothed reward traces for the two actions and updates the policy from their relative credit. A bounded decision-space bank and fixed-size APD environmental selection are used in the population update.

## Requirements

- MATLAB with Deep Learning Toolbox;
- Statistics and Machine Learning Toolbox;
- [PlatEMO](https://github.com/BIMK/PlatEMO) v4.5 or a compatible release.

Copy this directory into `PlatEMO/Algorithms/Multi-objective optimization/` and add the PlatEMO root to the MATLAB path.

## Usage

```matlab
platemo('algorithm', @MOEA_RLD, ...
        'problem', @LSMOP1, ...
        'M', 2, 'D', 100, 'N', 100, ...
        'maxFE', 10000 * 100);
```

The implementation uses the paper settings: an LSTM with 16 hidden units, update window `K=5`, learning rate `eta=0.01`, reward-trace coefficient `beta=0.99`, temperature `T=0.7`, probability bounds `[0.1, 0.9]`, relative-credit scale `3`, decision-diversity reward coefficient `0.5*tau_t`, and decision-diversity second-moment decay `0.95`. The bank radius and capacity are `r_frac=0.1` and `K_max=30`, respectively.

## Files

- `MOEA_RLD.m` — main algorithm;
- `State.m` — population-state construction;
- `predictLSTMAction.m` and `updateLSTMActor.m` — policy inference and update;
- `ComparePop.m` — net dominance change;
- `Operator_cov.m` and `Operator_div.m` — convergence- and diversity-oriented generators;
- `EnvironmentalSelection.m` — fixed-size APD environmental selection.

## Reproducibility

The code exposes only the state-aware recurrent controller used by the revised method. Historical actor--critic and trace-only diagnostic paths are not included in this release.

## Citation

If you use this code, please cite:

> Z. Xue, K. Cheng, X. Liu, Y. Li, and G. Xin. Adaptive Dual-Space Discriminator for Large-Scale Multi-Objective Optimization.

The bibliographic details will be updated after publication.

## Contact

Gang Xin: xin_gang@swun.edu.cn
