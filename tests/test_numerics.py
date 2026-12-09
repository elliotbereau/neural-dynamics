"""Small numerical checks for the existing project functions and gradient."""

import ast
import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from neural_dynamics import logit, logitprime, normeL2, xi


class NumericalChecks(unittest.TestCase):
    def test_logistic_derivative_against_finite_differences(self):
        x = np.linspace(-4, 4, 17)
        step = 1e-6
        for beta in (0.25, 1.0, 4.0):
            numerical = (logit(x + step, beta) - logit(x - step, beta)) / (2 * step)
            assert_allclose(logitprime(x, beta), numerical, atol=1e-9)

    def test_target_field_batched_and_single_states_agree(self):
        states = np.random.default_rng(7).uniform(0, 1, (5, 10))
        assert_allclose(xi(states, 0), np.stack([xi(state, 0) for state in states]))
        assert_allclose(xi(np.zeros(10), 0), np.zeros(10))

    def test_l2_norm_for_a_constant_signal(self):
        # The existing helper uses a rectangular sum over every supplied point.
        signals = np.ones((2, 20, 3))
        assert_allclose(normeL2(signals, 0.1), np.full(2, np.sqrt(6)))

    def test_calibration_gradient_against_finite_differences(self):
        # Load the original notebook's function definitions without running its experiments.
        notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks/connectivity_calibration.ipynb').read_text())
        source = '\n'.join(''.join(cell['source']) for cell in notebook['cells']
                           if cell['cell_type'] == 'code')
        tree = ast.parse(source)
        definitions = [node for node in tree.body
                       if (isinstance(node, ast.FunctionDef) and node.name in ('H', 'D_wH'))
                       or (isinstance(node, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'TL' for t in node.targets))]
        scope = {'np': np, 'logit': logit, 'logitprime': logitprime,
                 'lam': 1.0, 'beta': 1.0, 'dt': 0.05}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<notebook definitions>', 'exec'), scope)
        rng = np.random.default_rng(9)
        weights = rng.normal(0, 0.3, (3, 3))
        bias = rng.normal(0, 0.2, 3)
        states = rng.uniform(0, 1, (11, 3))
        target = rng.normal(0, 0.1, (11, 3))
        analytic = scope['D_wH'](weights, bias, states, target)
        numerical = np.empty_like(weights)
        step = 1e-6
        for index in np.ndindex(weights.shape):
            delta = np.zeros_like(weights)
            delta[index] = step
            numerical[index] = (scope['H'](weights + delta, bias, states, target)
                                - scope['H'](weights - delta, bias, states, target)) / (2 * step)
        assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
