"""The adapted CPs: the subset of an optimizer's adaptable CPs that the solver
names when it builds the optimizer."""

import numpy as np
import pytest

from edaptive.optimizers.pso import PSO
from edaptive.problems.ela_benchmark_suite import Rosenbrock


def make_pso(n_s=4, **kwargs):
    return PSO(
        problem=Rosenbrock(dimensions=2),
        rng=np.random.default_rng(0),
        n_s=n_s,
        w=np.full(n_s, 0.1),
        c_1=np.full(n_s, 1.0),
        c_2=np.full(n_s, 2.0),
        **kwargs,
    )


def test_pso_adaptable_CPs_layout():
    pso = make_pso()
    assert pso.adaptable_CP_names == ("w", "c_1", "c_2")
    np.testing.assert_array_equal(pso._adaptable_CPs, [[0.1, 1.0, 2.0]] * 4)
    assert pso.adapted_CP_names == ()


def test_adapted_CPs_follow_adapted_CP_names():
    pso = make_pso(adapted_CP_names=["c_2", "w"])
    assert pso.adapted_CP_names == ("c_2", "w")
    np.testing.assert_array_equal(pso.adapted_CPs, [[2.0, 0.1]] * 4)


def test_unknown_adapted_CP_name_is_rejected():
    with pytest.raises(ValueError):
        make_pso(adapted_CP_names=["n_s"])


def test_set_adapted_CPs_writes_only_adapted_columns():
    pso = make_pso(adapted_CP_names=["c_2", "w"])
    before = pso.adapted_CPs
    pso.set_adapted_CPs(np.column_stack([np.full(4, 3.5), np.zeros(4)]))
    np.testing.assert_array_equal(pso._adaptable_CPs, [[0.0, 1.0, 3.5]] * 4)
    # The previous array is not modified in place.
    np.testing.assert_array_equal(before, [[2.0, 0.1]] * 4)


def make_per_dimension_pso(n_s=4, n_x=2, **kwargs):
    return PSO(
        problem=Rosenbrock(dimensions=n_x),
        rng=np.random.default_rng(0),
        n_s=n_s,
        w=np.full((n_s, n_x), 0.1),
        c_1=1.0,
        c_2=np.full(n_s, 2.0),
        **kwargs,
    )


def test_pso_per_dimension_adaptable_CPs_layout():
    # One (n_s, n_x) CP makes all CPs per-dimension; scalars and length-n_s arrays
    # are broadcast over the dimensions.
    pso = make_per_dimension_pso()
    assert pso.per_dimension_CPs
    assert pso._adaptable_CPs.shape == (4, 2, 3)
    np.testing.assert_array_equal(pso._adaptable_CPs, [[[0.1, 1.0, 2.0]] * 2] * 4)
    assert not make_pso().per_dimension_CPs


def test_set_adapted_CPs_writes_adapted_columns_of_per_dimension_CPs():
    pso = make_per_dimension_pso(adapted_CP_names=["c_2", "w"])
    values = np.stack([np.full((4, 2), 3.5), np.zeros((4, 2))], axis=-1)
    pso.set_adapted_CPs(values)
    np.testing.assert_array_equal(pso._adaptable_CPs, [[[0.0, 1.0, 3.5]] * 2] * 4)
