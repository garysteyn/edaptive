import numpy as np

from edaptive.utils.timing import timed


class BaseSolver:
    """Runs an optimizer and, optionally, adapts its CPs during the run.

    Every solver is built the same way::

        Solver(optimizer_type, adapter_type, problem=..., config=..., rnd_seed=...)

    One ``np.random.Generator`` is created from ``rnd_seed`` and shared by the
    adapter, the solver and the optimizer. Construction order (and so the RNG
    consumption order) is: build the adapter, sample the initial adapted CPs, build
    the optimizer.

    Subclasses describe which types they accept and override the hooks
    ``initial_adapted_CPs`` and ``adapt``:

    - ``fixed_optimizer_type`` / ``fixed_adapter_type``: the solver always uses this
      type; callers may pass ``None`` or the same type.
    - ``uses_adapter``: whether the solver builds an adapter at all.

    ``run`` returns the timings of the optimizer, the adapter and the solver itself
    (see ``edaptive.utils.timing``). Solvers exchange data with the optimizer
    through ``_get_required_data`` and ``_set_adapted_CPs`` so that this
    interaction is timed too. An adapter-free solver that reads optimizer state
    names the attributes in ``required_data_names``.
    """

    fixed_optimizer_type = None
    fixed_adapter_type = None
    uses_adapter = False

    # Optimizer attributes an adapter-free solver reads (with an adapter, the
    # adapter's required_data() is used instead).
    required_data_names = ()

    def __init__(
        self, optimizer_type=None, adapter_type=None, *, problem, config, rnd_seed=0
    ):
        self.optimizer_type = self._resolve_type(
            "optimizer", optimizer_type, self.fixed_optimizer_type
        )
        self.adapter_type = self._resolve_type(
            "adapter", adapter_type, self.fixed_adapter_type, self.uses_adapter
        )

        self.problem = problem
        self.config = config
        self.n_s = config.fixed_CPs["n_s"]
        self.rng = np.random.default_rng(rnd_seed)
        self._timings = {}

        # Construction (and RNG consumption) order: adapter, initial adapted CPs,
        # optimizer.
        self.adapter = None
        if self.adapter_type is not None:
            if config.adapted_CP_space is None:
                raise ValueError(
                    f"{type(self).__name__} needs an adapted CP space in its config"
                )
            self.adapter = self.adapter_type(
                CP_space=config.adapted_CP_space,
                **(config.adapter_params | {"rng": self.rng}),
            )

        initial_adapted_CPs = self.initial_adapted_CPs()

        # The adapted CPs are those initial_adapted_CPs sets, in its order.
        self.optimizer = self.optimizer_type(
            adapted_CP_names=tuple(initial_adapted_CPs),
            **(
                {"problem": problem, "rng": self.rng}
                | config.fixed_CPs
                | initial_adapted_CPs
            ),
        )

    @classmethod
    def _resolve_type(cls, kind, given_type, fixed_type, used=True):
        """The ``kind`` (optimizer or adapter) type this solver uses: ``None`` if it
        uses none, else ``fixed_type`` if set, else ``given_type``."""
        if not used:
            if given_type is not None:
                raise ValueError(
                    f"{cls.__name__} takes no {kind}, got {given_type.__name__}"
                )
            return None
        if fixed_type is not None:
            if given_type not in (None, fixed_type):
                raise ValueError(
                    f"{cls.__name__} always uses {fixed_type.__name__}, "
                    f"not {given_type.__name__}"
                )
            return fixed_type
        if given_type is None:
            raise ValueError(f"{cls.__name__} needs an {kind}_type")
        return given_type

    def initial_adapted_CPs(self):
        """Initial values of the adapted CPs, ``{name: array of length n_s}`` (or
        ``(n_s, n_x)`` arrays for per-dimension CPs). Its keys, in order, are the
        optimizer's ``adapted_CP_names``.

        By default the adapter samples them; without an adapter there are none.
        """
        if self.adapter is None:
            return {}
        samples = self.adapter.sample(N=self.n_s)
        return {name: samples[:, idx] for idx, name in enumerate(self.adapter.CP_names)}

    @timed
    def _get_required_data(self):
        """The optimizer attributes the adapter's ``required_data()`` names, or,
        without an adapter, those in ``required_data_names``."""
        if self.adapter is not None:
            names = self.adapter.required_data()
        else:
            names = self.required_data_names
        return self.optimizer.get_required_data(names)

    @timed
    def _set_adapted_CPs(self, values):
        """Write ``values`` into the optimizer's adapted CPs."""
        self.optimizer.set_adapted_CPs(values)

    def adapt(self):
        """Called after every ``optimizer.step(t)``. Does nothing by default.

        A solver that needs the step index reads the optimizer's ``t`` (the step
        just completed) through ``_get_required_data``."""

    def run(self, max_iterations=5000):
        optimizer = self.optimizer

        for t in range(max_iterations):
            optimizer.step(t)
            self.adapt()

        # Each component's timed methods, {method: {"wall": s, "cpu": s}}.
        optimizer.history["timings"] = {
            "optimizer": optimizer._timings,
            "adapter": self.adapter._timings if self.adapter is not None else {},
            "solver": self._timings,
        }
        return (np.min(optimizer.history["f_best"]), optimizer.history)
