# Dynamics, Calibration and Uncertainty

**Numerical study accompanying the S5 applied mathematics project at École Centrale de Lyon (2025–2026).**

This note documents the model, numerical experiments and results available in this repository. It follows the project from two-neuron dynamics to 100-neuron connectivity patterns, inverse calibration, and uncertainty analysis. The descriptions refer to the implementation and parameter choices in the repository; numerical observations are not presented as general theoretical guarantees.

[Project overview](../README.md) · [Academic project report (French)](academic/RAPPORT.md)

## Model

For neurons i = 1,...,n, the activity vector S(t) follows

$$
\frac{d s_i}{dt}=-\lambda s_i(t)+\Phi\left(\sum_{j=1}^{n}w_{ij}s_j(t)+B_i\right).
$$

The coefficient w_ij describes the influence of neuron j on neuron i: positive values are excitatory and negative values inhibitory. B is a constant external input. The project compares the ReLU activation, Phi(x) = max(x, 0), with the logistic activation, Phi(x) = 1/(1 + exp(-beta x)), for beta > 0. Logistic activation is bounded between zero and one; ReLU is not bounded above.

Both activations are globally Lipschitz, so for fixed parameters the ODE has a unique global solution. The nonnegative orthant is invariant for nonnegative initial conditions. Under logistic activation, a coordinate satisfies

$$
0 \leq s_i(t) \leq s_i(0)e^{-\lambda t}+\frac{1-e^{-\lambda t}}{\lambda}.
$$

Global existence does not imply bounded trajectories for ReLU. Strong excitation can produce unbounded growth. Some two-neuron plots cap ReLU output at 1,000 to avoid numerical overflow; behaviour near that plotting safeguard is not an equilibrium of the uncapped model. Trajectories are computed with scipy.integrate.odeint.

## Two-neuron dynamics

The script experiments/two_neurons.py studies five configurations in the phase plane (s1, s2), over T = 200 with 5,000 time points. Cases cover reciprocal excitation with self-inhibition, stronger reciprocal excitation, self-excitation with reciprocal inhibition, stronger inhibition, and a balance of excitation, inhibition and external input.

In the first case, lambda = beta = 1, W = [[-2, 1], [1, -2]] and B = (1, 2). Positive trajectories approach a common stationary state under both activations. With W = [[-1, 3], [3, -1]] and B = (1, 1), reciprocal excitation dominates dissipation under ReLU, while logistic activation remains bounded near saturation.

With W = [[0.5, -1], [-1, 0.5]] and B = (1, 1), ReLU simulations show two stable asymmetric equilibria and an unstable symmetric equilibrium. The logistic simulation shown converges to a common state. Strengthening reciprocal inhibition to -3 gives a similar competition pattern. A separate logistic example (lambda = 1/15, beta = 1/4, W diagonal 1.6 and off-diagonal -1.9, B = (-11.4, -11.4)) yielded five stationary states in the reported search: three stable and two unstable. This is a qualitative model of competing activity, not a physiological model of action potentials or ion channels.

Stationary states are found numerically from -lambda S + Phi(WS + B) = 0 using a grid of initial guesses. A root found by this search, or an endpoint marked on a plot, is not by itself proof of stability.

## Connectivity in a 100-neuron network

The script experiments/network_connectivity.py compares seven connectivity constructions for n = 100 and lambda = 1. Simulations generally run to T = 10; the shifted-connectivity example runs to T = 50. The constructions include random sparse connections (k = 10 neighbours per row, weights in [-1/k, 1/k]), local kernels that decay with circular distance, sinusoidal and cosine patterns, and a shifted pattern that makes the matrix asymmetric.

The observed activity varies with both connectivity and input. Random connectivity transmits a centred Gaussian input with fluctuations. Local excitation preserves a localised input shape in the reported run. Local inhibition with constant input produces near-uniform activity from a Gaussian initial state. Other inhibitory patterns produce localised or multiple peaks. The shifted asymmetric construction displays a travelling activity pattern around the ring during the simulated interval. These figures illustrate finite simulations; they do not prove the existence or attraction of a periodic orbit. Some connectivity constructions are not normalised uniformly as n changes, so their comparisons are made at the fixed size n = 100.

## Inverse calibration

The calibration notebook fits a 10-by-10 connectivity matrix so that the model vector field matches a target field along a prescribed target trajectory. It does not differentiate the ODE solution with respect to W. Instead, it compares vector fields at 101 time points from 0 to T = 5, with Delta t = 0.05. The notebook uses half the assignment's squared-residual objective, which leaves its minimisers unchanged and simplifies the gradient.

The target trajectory solves y' = xi(y), where A is tridiagonal with diagonal -2 and adjacent diagonals 1, and

$$
\xi_i(y)=(Ay)_i+\left(R_i-\frac{1}{2}\sum_{j=1}^{n}y_j\right)y_i,
\qquad R_i=9-\frac{80}{n}-\frac{|i-n/2|}{n}.
$$

Initial values and external input are y_i(0) = (1/4)(1 - i/[2(n-1)]) and B_i = 1 + i/(n-1). With residual

$$
r_i(t;W)=-\lambda y_i(t)+\Phi((Wy(t)+B)_i)-\xi_i(y(t)),
$$

the gradient used by the notebook is

$$
\frac{\partial H}{\partial w_{ij}}=\int_0^T r_i(t;W)\,\Phi'((Wy(t)+B)_i)\,y_j(t)\,dt.
$$

For logistic activation, Phi'(x) = beta Phi(x)(1 - Phi(x)). The notebook applies fixed-step gradient descent, W_(k+1) = W_k - gamma grad H(W_k).

A known-field check uses W* = I_10, for which the objective is zero. Starting from W0 = 0, with gamma = 1 and nine updates, the reported objective is about 0.001096 and the discrete trajectory discrepancy is about 0.03962 in L2 norm. An existing finite-difference check compares the analytical gradient coefficient by coefficient.

For the separate target field, the run stores 20,000 matrices (19,999 updates) from W0 = 0 with gamma = 10. The reported objective falls from 11.9809328268 to 0.0008368913. This indicates a close fit for the selected target and trajectory. It does not establish a global minimum or identify a unique connectivity matrix.

## Initial-condition uncertainty

The notebook perturbs the initial condition as S(0) = S00 + sigma Z, with Z standard normal in two dimensions. It uses lambda = 2, W = [[1, -2], [-2, 1]], B = (1, 1), ReLU, T = 5 and 101 time points. The main estimate uses S00 = (0.5, 1); Gaussian draws are not truncated and can include negative initial coordinates.

For each draw, the notebook computes a discrete L2 distance D from the unperturbed reference trajectory. At threshold delta = 0.15, it estimates the exceedance probability with M = 1,000 draws and sigma = 0.1. In the fixed-seed run, p-hat = 0.124; the sample standard deviation of the indicators is 0.329746. The reported normal-approximation upper value is 0.148258 using u_0.99 = 2.326348. This quantifies sampling uncertainty under the selected model and discretisation; it is not an exact confidence bound for arbitrary sample sizes.

A root search over sigma in [0.01, 0.1] returns approximately 0.08775 for the criterion based on that upper value. The same normal draws are reused as sigma varies. Because the empirical exceedance function is built from indicators and is discontinuous, this is a threshold for the chosen sample and approximate bound, not a guarantee that the true exceedance probability is below 10%. Independent validation draws and a numerical error study would strengthen this estimate.

## Stochastic input

The calibration notebook also perturbs the external input as B^(k) = Bbar + 0.1 Z^(k), with independent standard-normal coordinates, and uses one sampled input in each stochastic-gradient update. The implementation retains 20,000 matrices and a constant step gamma = 10. Although the assignment discusses decreasing step sizes under additional convergence assumptions, this fixed-step experiment does not meet that condition and does not establish convergence to a minimiser of the expected objective. The displayed batch averages reuse the perturbations used during the run, so they are not out-of-sample validation.

## Code and reproduction

| Path | Role |
| --- | --- |
| experiments/two_neurons.py | Five two-neuron configurations |
| experiments/network_connectivity.py | Seven 100-neuron connectivity constructions |
| src/neural_dynamics/ | Shared activations, target field, norms and plotting functions |
| notebooks/connectivity_calibration.ipynb | Inverse calibration and stochastic-gradient experiments |
| notebooks/initial_state_uncertainty.ipynb | Monte Carlo estimates and threshold search |
| tests/test_numerics.py | Four numerical checks, including a gradient check |

Install the project and notebook dependencies as described in the [main README](../README.md). Run each notebook from top to bottom. The existing numerical checks can be run with:

```bash
python -m unittest discover -s tests -v
```

The reported figures and values depend on the implemented model, numerical time grid, initial conditions, random seed and finite Monte Carlo samples. The fixed-step choices are retained from the project runs; they have not been retuned here. Further experiments, such as comparing fixed and decreasing step sizes or validating uncertainty estimates on fresh draws, remain outside the completed S5 project.
