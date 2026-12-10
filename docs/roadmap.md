# Research Extensions Under Consideration

> This note is separate from the S5 MTH project completed at École Centrale de Lyon. It is an independently drafted set of preliminary ideas, not part of the original assignment or academic report. These directions have not been implemented or validated.

The current experiments simulate the network, calibrate its connectivity and examine sensitivity to selected perturbations. Further work could first test these findings more systematically, then move from fitting a known vector field to learning dynamics from observations.

The items below are proposed extensions. They are not results of the completed project.

## 1. Strengthen the uncertainty analysis

The current search for an admissible standard deviation relies on an approximate normal bound and a sample of 1,000 perturbations. The resulting threshold therefore depends on the random draws and the time discretisation.

A first step would be to compare several sample sizes and time steps, then validate the selected threshold on independent draws. A binomial confidence bound could also be compared with the normal approximation, particularly for rare events.

The goal would be to report an estimate of the threshold together with its variability, rather than a single value from a root search.

## 2. Compare calibration strategies

The existing stochastic-gradient procedure uses a constant step size. It could be compared with a decreasing step-size schedule, using the same initial conditions and perturbation batches for each method.

The comparison would track the objective function, trajectory error and computation time. Repeating the experiment from multiple initial connectivity matrices would help assess whether different matrices reproduce similar dynamics.

Calibration and evaluation trajectories should also be separated. A close fit to one trajectory alone does not establish that the model reproduces dynamics from other initial conditions.

## 3. Relate connectivity to stability

The experiments show equilibria, localized activity and travelling waves. Analysing the Jacobian around stationary states could connect these observations to the spectrum of the system.

For a differentiable activation function, the Jacobian is

$$
J(S)=-\lambda I+\operatorname{diag}\!\left(\Phi'(WS+B)\right)W.
$$

This expression could be used to study local stability. For a rectified-linear activation, the derivative is not defined at the threshold; the analysis would need to account for the piecewise-linear regions or use an appropriate one-sided treatment.
