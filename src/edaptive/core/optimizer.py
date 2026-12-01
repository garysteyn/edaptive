from abc import ABC, abstractmethod


class BaseOptimizer(ABC):
    """Base class for population-based optimizers.

    Adaptable CPs are the per-individual control parameters that may change during
    a run (PSO: w, c_1, c_2). They are stored in ``_adaptable_CPs``, an array of
    shape ``(n_s, len(adaptable_CP_names))`` with one row per individual and one
    column per name in ``adaptable_CP_names``. An optimizer may also hold
    per-dimension CPs, shape ``(n_s, n_x, len(adaptable_CP_names))``; the CP axis is
    always the last one. Other CPs, such as the swarm size
    ``n_s``, are fixed when the optimizer is built.

    The solver passes ``adapted_CP_names``, the adaptable CPs it adapts (set by its
    config, ``"fixed"`` vs ``"adapted"``). ``adapted_CPs`` and ``set_adapted_CPs``
    read and write only those, with columns in ``adapted_CP_names`` order.

    After ``step(t)``, the fitness values belong to the current positions, and those
    positions were produced by the current adaptable CPs.
    """

    adaptable_CP_names: tuple[str, ...] = ()

    def __init__(self, adapted_CP_names=(), **kwargs):
        self._timings = {}
        self.history = {"f_best": []}

        self.adapted_CP_names = tuple(adapted_CP_names)
        self._adapted_columns = [
            self.adaptable_CP_names.index(name) for name in self.adapted_CP_names
        ]

        self.initialize(**kwargs)

        self.init_history()

    @property
    def adapted_CPs(self):
        """The adapted CPs, columns in ``adapted_CP_names`` order."""
        return self._adaptable_CPs[..., self._adapted_columns]

    def set_adapted_CPs(self, values):
        """Overwrite the adapted CPs with ``values``, columns in
        ``adapted_CP_names`` order: shape ``(n_s, len(adapted_CP_names))``, or
        ``(n_s, n_x, len(adapted_CP_names))`` for an optimizer with per-dimension
        CPs. The other CPs keep their values.
        """
        adaptable_CPs = self._adaptable_CPs.copy()
        adaptable_CPs[..., self._adapted_columns] = values
        self._adaptable_CPs = adaptable_CPs

    @abstractmethod
    def initialize(self, **kwargs):
        pass

    @abstractmethod
    def init_history(self):
        pass

    @abstractmethod
    def step(self):
        pass

    def get_required_data(self, names):
        return {name: getattr(self, name) for name in names}
