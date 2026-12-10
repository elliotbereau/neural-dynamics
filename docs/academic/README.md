# Academic Project Files

This repository presents an individual S5 MTH applied mathematics project completed at École Centrale de Lyon during the 2025–26 academic year. It models neural activity with a continuous-time network of coupled nonlinear differential equations.

The repository's English overview and numerical study are available in the [main README](../../README.md) and [numerical study](../study.md). They describe the implemented model, experiments, selected results and reproduction steps.

The code and notebooks are organised by topic:

| Path | Contents |
| --- | --- |
| [`experiments/two_neurons.py`](../../experiments/two_neurons.py) | Two-neuron dynamics |
| [`experiments/network_connectivity.py`](../../experiments/network_connectivity.py) | Network connectivity experiments |
| [`src/neural_dynamics/`](../../src/neural_dynamics/) | Shared model and plotting functions |
| [`notebooks/connectivity_calibration.ipynb`](../../notebooks/connectivity_calibration.ipynb) | Connectivity calibration and optimisation experiments |
| [`notebooks/initial_state_uncertainty.ipynb`](../../notebooks/initial_state_uncertainty.ipynb) | Initial-condition uncertainty analysis |

Course-provided assignment sheets and initial teaching materials have been removed from the current branch because their redistribution rights were not established. Earlier Git commits may still contain those files; the repository history has been preserved.

A legacy detailed report in French is retained for historical context, but it contains links to course materials that are no longer distributed from this branch. For the maintained English account of the methods and results, use the [numerical study](../study.md).
