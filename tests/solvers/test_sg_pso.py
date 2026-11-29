"""StabilityGuidedPSO: per-particle and per-dimension sampling."""

import numpy as np
import pytest

from edaptive.core.config import SolverConfig
from edaptive.problems.ela_benchmark_suite import Rosenbrock
from edaptive.solvers.pso.sg_pso import StabilityGuidedPSO, check_stability

N_S, N_X = 8, 5


def make_solver(seed=0, **settings):
    return StabilityGuidedPSO(
        problem=Rosenbrock(dimensions=N_X),
        config=SolverConfig(fixed_CPs={"n_s": N_S}, adapter_params=settings),
        rnd_seed=seed,
    )


def assert_stable_and_in_bounds(CPs):
    w, c_1, c_2 = np.moveaxis(CPs, -1, 0)
    assert np.all(check_stability(w, c_1, c_2))
    assert np.all(CPs >= StabilityGuidedPSO.adapted_CP_lbs)
    assert np.all(CPs <= StabilityGuidedPSO.adapted_CP_ubs)


@pytest.mark.parametrize(
    "settings, shape",
    [
        ({}, (N_S, 3)),
        ({"per_dimension": False}, (N_S, 3)),
        ({"per_dimension": True}, (N_S, N_X, 3)),
    ],
)
def test_CP_shapes_and_stability(settings, shape):
    solver = make_solver(**settings)
    assert solver.optimizer.adaptable_CPs.shape == shape
    assert_stable_and_in_bounds(solver.optimizer.adaptable_CPs)
    for t in range(10):
        solver.optimizer.step(t)
        solver.adapt()
        assert solver.optimizer.adaptable_CPs.shape == shape
        assert_stable_and_in_bounds(solver.optimizer.adaptable_CPs)
    assert all(p == 1.0 for p in solver.optimizer.history["prop_stable"])


def test_per_dimension_CPs_differ_across_dimensions():
    CPs = make_solver(per_dimension=True).optimizer.adaptable_CPs
    assert not np.all(CPs == CPs[:, :1, :])


def test_default_matches_explicit_false():
    _, default = make_solver(seed=3).run(max_iterations=20)
    _, explicit = make_solver(seed=3, per_dimension=False).run(max_iterations=20)
    assert default["f_best"] == explicit["f_best"]


def test_original_mode_draws_are_unchanged():
    # Per-particle sampling: one uniform (N, 3) draw, then redraws of unstable rows.
    solver = make_solver(seed=5)
    rng = np.random.default_rng(5)
    expected = rng.uniform(low=(0, 0, 0), high=(1, 4, 4), size=(N_S, 3))
    stable = check_stability(*expected.T)
    while not np.all(stable):
        expected[~stable] = rng.uniform(
            low=(0, 0, 0), high=(1, 4, 4), size=(np.sum(~stable), 3)
        )
        stable = check_stability(*expected.T)
    np.testing.assert_array_equal(solver.optimizer.adaptable_CPs, expected)


@pytest.mark.parametrize(
    "settings, match",
    [
        ({"per_dimension": "yes"}, "must be a bool"),
        ({"per_dimension": 1}, "must be a bool"),
        ({"eta": 0.1}, "unexpected \\['eta'\\]"),
    ],
)
def test_bad_settings_raise(settings, match):
    with pytest.raises(ValueError, match=match):
        make_solver(**settings)
