import numpy as np

from edaptive.core.solver import BaseSolver
from edaptive.optimizers.pso import PSO
from edaptive.utils.timing import timed


# Poli's stability criterion
def check_stability(w, c1, c2):
    return (c1 + c2) < (24 * (1 - w**2) / (7 - 5 * w))


class StabilityGuidedPSO(BaseSolver):
    """Resamples w, c_1, c_2 uniformly after every step, rejecting particles that
    violate Poli's stability criterion until all of them satisfy it.

    Setting (``config.adapter_params``, optional): ``per_dimension`` (bool, default
    ``False``). With ``False`` each particle gets one (w, c_1, c_2) triple (the
    original algorithm). With ``True`` each particle gets one triple per dimension
    of the problem, each rejection-sampled until it is stable, so the CPs are
    ``(n_s, n_x)`` arrays and the velocity update is element-wise.
    """

    fixed_optimizer_type = PSO

    adapted_CP_names = ("w", "c_1", "c_2")
    adapted_CP_lbs = (0, 0, 0)
    adapted_CP_ubs = (1, 4, 4)
    n_adapted_CPs = len(adapted_CP_names)

    setting_names = ("per_dimension",)
    default_settings = {"per_dimension": False}

    def __init__(
        self, optimizer_type=None, adapter_type=None, *, problem, config, rnd_seed=0
    ):
        settings = self._validated_settings(config.adapter_params)
        self.per_dimension = settings["per_dimension"]

        super().__init__(
            optimizer_type,
            adapter_type,
            problem=problem,
            config=config,
            rnd_seed=rnd_seed,
        )

    @classmethod
    def _validated_settings(cls, adapter_params):
        unexpected = sorted(set(adapter_params) - set(cls.setting_names))
        if unexpected:
            raise ValueError(
                f"{cls.__name__} takes only the settings {list(cls.setting_names)} "
                f"in adapter_params; unexpected {unexpected}"
            )
        settings = cls.default_settings | dict(adapter_params)
        if not isinstance(settings["per_dimension"], (bool, np.bool_)):
            raise ValueError(
                f"per_dimension must be a bool, got {settings['per_dimension']!r}"
            )
        settings["per_dimension"] = bool(settings["per_dimension"])
        return settings

    def initial_adapted_CPs(self):
        initial_adapted_CPs = self.sample_adapted_CPs(N=self.n_s)
        return {
            name: initial_adapted_CPs[..., idx]
            for idx, name in enumerate(self.adapted_CP_names)
        }

    def adapt(self):
        new_adapted_CPs = self.sample_adapted_CPs(N=self.n_s)
        self._set_adapted_CPs(self.adapted_CP_names, new_adapted_CPs)

    def is_stable(self, adapted_CPs):
        # The last axis follows adapted_CP_names.
        w, c_1, c_2 = np.moveaxis(adapted_CPs, -1, 0)
        return check_stability(w, c_1, c_2)

    @timed
    def sample_adapted_CPs(self, N):
        """``(N, n_CPs)`` stable triples, or ``(N, n_x, n_CPs)`` with
        ``per_dimension``. Unstable triples (rows, or (particle, dimension) cells)
        are redrawn until all are stable."""
        if self.per_dimension:
            shape = (N, self.problem.dimensions)
        else:
            shape = (N,)

        adapted_CPs = self.rng.uniform(
            low=self.adapted_CP_lbs,
            high=self.adapted_CP_ubs,
            size=(*shape, self.n_adapted_CPs),
        )

        stable = self.is_stable(adapted_CPs)

        while not np.all(stable):
            adapted_CPs[~stable] = self.rng.uniform(
                low=self.adapted_CP_lbs,
                high=self.adapted_CP_ubs,
                size=(np.sum(~stable), self.n_adapted_CPs),
            )

            stable = self.is_stable(adapted_CPs)

        return adapted_CPs
