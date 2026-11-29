import numpy as np

from edaptive.const import max_float
from edaptive.core.optimizer import BaseOptimizer
from edaptive.utils.timing import timed


class PSO(BaseOptimizer):
    """Global-best PSO with per-particle (optionally per-dimension) CPs.

    The initial positions are evaluated in ``initialize``. Each ``iterate`` then
    moves the swarm and evaluates the new positions, so after ``step(t)``, ``f_X``
    is the fitness of ``X`` and ``X`` was produced by the current
    ``adaptable_CPs``. A run of ``T`` steps evaluates ``(T + 1) * n_s`` positions.

    If ``V_max_fraction`` is given, each velocity component is clamped to
    ``[-V_max, V_max]`` with ``V_max = V_max_fraction * (upper - lower)`` per
    dimension; with ``None`` (the default) velocities are not clamped.

    ``w``, ``c_1``, ``c_2`` may be given per particle (``adaptable_CPs`` is
    ``(n_s, 3)``) or per particle and dimension (``(n_s, n_x)`` arrays;
    ``adaptable_CPs`` is ``(n_s, n_x, 3)`` and ``per_dimension_CPs`` is true). With
    per-dimension CPs, ``prop_stable`` is the proportion of stable
    (particle, dimension) pairs.
    """

    adaptable_CP_names = ("w", "c_1", "c_2")

    @timed
    def initialize(self, problem, rng, n_s, w, c_1, c_2, V_max_fraction=None):
        self.rng = rng

        self.problem = problem
        self.n_x = problem.dimensions
        self.problem_lb = problem.lower
        self.problem_ub = problem.upper

        if V_max_fraction is None:
            self.V_max = None
        else:
            if V_max_fraction <= 0:
                raise ValueError(f"V_max_fraction must be > 0, got {V_max_fraction}")
            self.V_max = V_max_fraction * (self.problem_ub - self.problem_lb)

        # Each CP may be a scalar (same for all particles), a length-n_s array (one
        # value per particle) or an (n_s, n_x) array (one value per particle and
        # dimension). If any CP is per-dimension, all are stored per-dimension:
        # adaptable_CPs is then (n_s, n_x, 3), otherwise (n_s, 3).
        CPs = [np.asarray(cp, dtype=float) for cp in (w, c_1, c_2)]
        self.per_dimension_CPs = any(cp.ndim == 2 for cp in CPs)
        if self.per_dimension_CPs:
            shape = (n_s, self.n_x)
            self._adaptable_CPs = np.stack(
                [
                    np.broadcast_to(cp if cp.ndim != 1 else cp[:, None], shape)
                    for cp in CPs
                ],
                axis=-1,
            )
        else:
            self._adaptable_CPs = np.column_stack(
                [np.broadcast_to(cp, n_s) for cp in CPs]
            )

        self.n_s = n_s

        self.X = self.rng.uniform(
            self.problem_lb, self.problem_ub, size=[self.n_s, self.n_x]
        )

        self.V = np.zeros(shape=[self.n_s, self.n_x])

        self.Y = self.X.copy()
        self.f_Y = np.full(self.n_s, np.inf)

        self.Y_hat = None
        self.f_Y_hat = np.inf

        # No step has been taken yet.
        self.t = None

        self.f_X = self.problem(self.X)
        self._update_bests()

    def init_history(self):
        self.history["f_best"].append(self.f_Y_hat)

        self.history["velocities"] = []
        self.history["velocities"].append(self.V.copy())

        self.history["diversity"] = []
        self.history["diversity"].append(swarm_diversity(self.X))

        self.history["prop_feasible"] = []
        self.history["prop_feasible"].append(1.0)

        self.history["prop_stable"] = []
        self.history["prop_stable"].append(
            stable_particle_proportion(
                w=self._adaptable_CPs[..., 0],
                c_1=self._adaptable_CPs[..., 1],
                c_2=self._adaptable_CPs[..., 2],
            )
        )

    def step(self, t):
        self.t = t
        self.iterate()
        self.update_history()

    def _update_bests(self):
        """Set ``feasible`` for ``X`` and update personal and global bests from
        ``X``/``f_X``. Only particles inside the problem bounds can become a best.

        ``feasible`` (bool, ``(n_s,)``) marks the particles of ``X`` inside the
        problem bounds (inclusive). It is a new array each time, never modified in
        place, so a reference to an earlier mask stays valid."""
        self.feasible = np.all(
            (self.X >= self.problem.lower) & (self.X <= self.problem.upper), axis=1
        )
        valid = self.feasible

        # Particles that improve their personal best
        improved = valid & (self.f_X < self.f_Y)

        self.Y[improved] = self.X[improved]
        self.f_Y[improved] = self.f_X[improved]

        # Particle that improves global best
        if np.any(valid):
            valid_indices = np.flatnonzero(valid)
            best_idx = valid_indices[np.argmin(self.f_X[valid])]

            if self.f_X[best_idx] < self.f_Y_hat:
                self.Y_hat = self.X[best_idx].copy()
                self.f_Y_hat = self.f_X[best_idx]

    @timed
    def iterate(self):
        # Generate random coefficients
        r_1 = self.rng.uniform(size=(self.n_s, self.n_x))
        r_2 = self.rng.uniform(size=(self.n_s, self.n_x))

        # Per-particle CPs (n_s,) broadcast over the dimensions; per-dimension CPs
        # (n_s, n_x) apply element-wise.
        if self.per_dimension_CPs:
            w = self._adaptable_CPs[..., 0]
            c_1 = self._adaptable_CPs[..., 1]
            c_2 = self._adaptable_CPs[..., 2]
        else:
            w = self._adaptable_CPs[:, 0, None]
            c_1 = self._adaptable_CPs[:, 1, None]
            c_2 = self._adaptable_CPs[:, 2, None]

        # Update velocities
        V = (
            w * self.V
            + c_1 * r_1 * (self.Y - self.X)
            + c_2 * r_2 * (self.Y_hat - self.X)
        )

        self.V = np.nan_to_num(V, posinf=max_float, neginf=-max_float)

        # Velocity clamping
        if self.V_max is not None:
            self.V = np.clip(self.V, -self.V_max, self.V_max)

        # Update positions
        self.X += self.V

        self.X = np.nan_to_num(self.X, posinf=max_float, neginf=-max_float)

        # Evaluate the new positions
        self.f_X = self.problem(self.X)
        self._update_bests()

    def update_history(self):
        self.history["f_best"].append(self.f_Y_hat)
        self.history["prop_feasible"].append(self.feasible.sum() / self.n_s)
        self.history["prop_stable"].append(
            stable_particle_proportion(
                w=self._adaptable_CPs[..., 0],
                c_1=self._adaptable_CPs[..., 1],
                c_2=self._adaptable_CPs[..., 2],
            )
        )


def swarm_diversity(positions: np.ndarray) -> float:
    center = np.mean(positions, axis=0)
    distances = np.linalg.norm(positions - center, axis=1)
    return np.mean(distances)


def stable_particle_proportion(
    w: np.ndarray,
    c_1: np.ndarray,
    c_2: np.ndarray,
) -> float:
    w = np.asarray(w)
    c_1 = np.asarray(c_1)
    c_2 = np.asarray(c_2)

    if not (np.all(-1 <= w) and np.all(w <= 1)):
        raise ValueError("All inertia weights must satisfy -1 <= w <= 1.")

    stability_limit = 24 * (1 - w**2) / (7 - 5 * w)

    stable = (c_1 + c_2) < stability_limit

    return np.mean(stable)
