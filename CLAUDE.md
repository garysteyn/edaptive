# CLAUDE.md — edaptive

Context for Claude Code sessions working on this repository.

## Project purpose

`edaptive` is PhD research code (author: Gary Steyn) for experimenting with **self-adaptive metaheuristics**.
The central research idea is to use **Estimation of Distribution Algorithms (EDAs) as generic, optimizer-agnostic
mechanisms for adapting the control parameters (CPs) of other metaheuristics** (currently PSO), and to benchmark them
against existing (self-)adaptive methods.

Results feed into a thesis/papers, so **reproducibility, correct seeding, and faithful experimental protocol matter
more than speed or code elegance**. Don't change algorithm behaviour silently: if a change alters
numerical results (RNG consumption order, update rules, defaults), say so explicitly.

## Maintaining this file

This file is the main source of project context for future sessions, so keep it accurate:

- If a change you make leaves anything here inaccurate, update the relevant section **as part of the same task**,
  not as a follow-up. That includes the repository layout, class interfaces or constructor signatures, the
  `SolverConfig` or JSON config schema, run or setup commands, output paths, conventions, and the calypso/COCO integration.
- When you fix an item listed under "Known issues", remove it. When you find a new issue but don't fix it, add it there.
- "Roadmap" holds planned improvements. Tick sub-tasks off as they're done. Once an item is finished, record the facts
  it established in the relevant sections and remove the item. New improvement ideas go into the Roadmap.
- Record facts about the code as it stands, not a history of changes (git keeps that). Keep it concise.
- When you finish a task, tell the user whether you updated this file and which sections changed.

## Repository layout

```
edaptive/
├── pyproject.toml            # package "edaptive" (setuptools, src layout), Python >= 3.10; `dev` extra; ruff config
├── requirements.txt          # pinned deps: edaptive + calypso (TensorFlow 2.9 / tf-agents 0.13 ⇒ Python 3.10, numpy<2)
├── src/edaptive/
│   ├── const.py              # max_float = np.finfo(float).max
│   ├── core/                 # abstract base classes + parameter-space types
│   │   ├── adapter.py        # BaseAdapter, EDAAdapter
│   │   ├── optimizer.py      # BaseOptimizer
│   │   ├── solver.py         # BaseSolver: shared construction + run loop
│   │   ├── config.py         # SolverConfig (frozen dataclass)
│   │   └── parameters.py     # ParameterType, Parameter, ParameterSpace
│   ├── adapters/             # generic (optimizer-agnostic) adapters
│   │   ├── beta_eda.py       # BetaEDA (beta marginals, optional Gaussian copula) + commented-out legacy variants
│   │   ├── elite_weighting.py # elite_weights(n, elite_weighting): rank weights shared by BetaEDA, RUMDA, RPBIL, EMNA
│   │   ├── emna.py           # MultivariateNormalEDA: shared truncated multivariate normal model of the EMNA adapters
│   │   ├── emna_adaptive.py  # EMNAAdaptive (Larrañaga 2002, §4.4.2)
│   │   ├── emna_global.py    # EMNAGlobal (Larrañaga 2002, §4.4.1)
│   │   ├── multi_valued_eda.py # MultiValuedEDA: shared model of the r-valued EDAs (grid, frequencies, borders)
│   │   ├── r_cga.py          # RcGA (Ben Jedidia, Doerr & Krejca 2023, Alg. 4)
│   │   ├── r_pbil.py         # RPBIL (Ben Jedidia, Doerr & Krejca 2023, Alg. 3)
│   │   ├── r_umda.py         # RUMDA (Ben Jedidia, Doerr & Krejca 2023, Alg. 2)
│   │   └── uniform_random.py # UniformRandomAdapter (EDAAdapter; uniform resampling baseline)
│   ├── optimizers/
│   │   └── pso.py            # PSO (gbest, per-particle CPs), swarm_diversity, stable_particle_proportion
│   ├── solvers/              # wrappers that run optimizer (+ adapter)
│   │   ├── basic_solver.py   # BasicSolver: static CPs, no adapter
│   │   ├── eda_solver.py     # EDASolver: optimizer + any EDAAdapter
│   │   ├── uniform_random_solver.py # UniformRandomSolver: optimizer + UniformRandomAdapter
│   │   └── pso/
│   │       ├── sg_pso.py     # StabilityGuidedPSO: PSO-specific adaptation implemented as a solver
│   │       │                 # (per-particle or, with per_dimension, per-particle-and-dimension CPs)
│   │       ├── tvac_pso.py   # TVACPSO: Ratnaweera et al. (2004) PSO-TVAC (linear w/c_1/c_2 schedules)
│   │       ├── sac_sapso.py  # SACSAPSO: trained SAC policy sets w/c_1/c_2 (numpy policy file format + forward pass)
│   │       └── bs_sapso.py   # BSSAPSO: von Eschwege & Engelbrecht (2024) belief-space SAPSO (calypso's BS-SAPSO)
│   ├── problems/
│   │   ├── benchmark_problem.py   # BenchmarkProblem ABC
│   │   ├── ela_benchmark_suite.py # ~24 hand-written functions + 4 BBOB wrappers; TRAINING_SET
│   │   ├── bbob.py                # BBOBProblem (COCO cocoex)
│   │   ├── cec.py                 # CECProblem (opfunu; loops over rows for batched input)
│   │   ├── custom_test_set.py     # evaluation set: BBOB_FIDx_IIDy and CEC_yyyy_FIDx classes; EVALUATION_SET
│   │   └── misc_problems.py       # empty
│   ├── tuning/
│   │   └── ifrace.py               # IFRace (elitist iterated F-race, MPI-parallel) + IFRaceSamplingModel
│   ├── integrations/calypso/       # subprocess wrappers around the external calypso repo
│   │   ├── bs_pso.py               # BS_PSO   → calypso `scripts.pso.execute` (belief-space SA-PSO)
│   │   └── sac_pso.py              # CalypsoWrapper.train() → calypso `scripts.rl.calypsoTrainSAC` (SAC SA-PSO)
│   ├── registry.py                 # CLI names → solver/optimizer/adapter classes (`resolve(kind, name)`)
│   └── utils/
│       ├── experiment_utils.py     # parse_config: JSON config → (SolverConfig, tuning ParameterSpace)
│       ├── seeding.py              # trial_seed(problem_name, n_x, trial, base): run seeds for execute.py
│       └── timing.py               # @timed (wall + CPU time per method), core_time(timings)
├── experiments/
│   ├── configs/*.json        # algorithm configs (see "Config schema")
│   ├── problem_selection/
│   │   ├── ela_features.csv  # ELA features of the BBOB/CEC instances (10-D), one row per feature run
│   │   └── select_evaluation_problems.py # ELA clustering that picks the evaluation set
│   └── scripts/
│       ├── tune.py           # run I/F-race for a solver/optimizer/adapter + config
│       ├── execute.py        # run final experiments (uses tuned config if present), MPI-parallel
│       └── train_sac.py      # SAC-SAPSO training in calypso (authors' settings, TRAINING_SET, B = 2000, seed 123)
├── scratch/                  # ad-hoc driver scripts (kept in git, excluded from ruff, not tests);
│                             # r_eda_demo.py runs PSO + a multi-valued EDA and plots its frequencies;
│                             # integrations_test.py: tiny SAC training smoke test via CalypsoWrapper;
│                             # sac_sapso_equivalence.py: calypso policy vs SACSAPSO (see "SACSAPSO");
│                             # pso_core_equivalence.py: CALYPSO vs PSO with fixed CPs (MWU per checkpoint);
│                             # sac_observation_equivalence.py: observations, expected actions and recovered
│                             # policy noise at every decision, calypso vs SACSAPSO;
│                             # sac_sapso_seed_bases.py: SACSAPSO's policy noise and mean actions per seed base
│                             # (old shared-seed scheme on purpose: reproduces the c_1/c_2-shift diagnosis);
│                             # sac_equivalent_solver_time.py: SAC training's solver time in edaptive's
│                             # cost model (see "SAC training time");
│                             # sac_replay_buffer_check.py, sac_trainer_comparison.py: original vs det SAC
│                             # trainer (see "Deterministic trainer")
│                             # bs_sapso_equivalence.py: CALYPSO vs BSSAPSO (see "BSSAPSO")
│                             # bs_sapso_bbob_trajectories.py, bs_sapso_bbob_seed_bases.py, bs_sapso_replay.py,
│                             # bs_sapso_generator_check.py: the BBOB_FID17_IID2 diagnostics (Known issue 17)
├── tests/                    # pytest (`testpaths` set in pyproject.toml); see "Tests"
│   ├── conftest.py           # forces the Agg matplotlib backend
│   ├── core/                 # unit tests: adaptable-CP mapping, SolverConfig/parse_config
│   ├── optimizers/           # unit tests: PSO evaluation order, histories, feasibility-gated bests
│   ├── adapters/             # unit tests: BetaEDA elite selection; multi-valued EDA model and updates; elite weights
│   ├── solvers/              # unit tests: subset / reordered "adapted" spaces, construction, timings, SACSAPSO,
│   │                         # BSSAPSO (schedule vs calypso's rule, selection, collapse off-by-one),
│   │                         # StabilityGuidedPSO (shapes, stability, original-mode draws, settings)
│   ├── fixtures/             # sac_sapso_policy.npz (small fixed random policy) + make_sac_sapso_policy.py
│   ├── utils/                # unit tests: @timed, core_time, trial_seed
│   ├── tuning/               # unit tests of IFRace pieces; mpirun -n 2 vs serial reference
│   └── characterisation/     # R8a: pinned seeded results of the current code
│       ├── cases.py          # case definitions (solver/tuner builds + what gets pinned)
│       ├── reference.json    # the pinned outputs
│       ├── make_reference.py # regenerates reference.json
│       └── test_characterisation.py
├── scripts/                  # environment setup + patches for third-party code
│   ├── setup_coco.sh                       # clone COCO into .coco/, pin commit, apply patches, build, pip install cocoex
│   ├── bbob_dimensions.patch               # BBOB suite dims → {2,3,5,10,20,30,40,50,60}
│   ├── bbob_support_high_dimensions.patch  # heap-allocate rotation buffers (removes fixed-size array asserts)
│   ├── update_bbob_dimensions.sh           # regenerate bbob_dimensions.patch for a new dim list
│   ├── setup_calypso.sh                    # clone calypso-clean into ./calypso, apply integration patch, pip install, patch tf_agents
│   ├── calypso-integration.patch           # makes calypso accept edaptive problem classes / CLI args / seeds
│   └── patch_tf_agents.py                  # tf_agents fixes: np.bool → np.bool_; float64 SAC (squash shift/scale
│                                           # and log_alpha take the action spec's dtype; reg. loss cast to the loss dtype)
├── calypso/   (gitignored; external clone, patched)
├── .coco/     (gitignored; external clone, patched + built)
└── venv/      (gitignored; machine-specific)
```

Gitignored and generated: `results/`, `data/`, `calypso/`, `.coco/`, `venv/`, `.vscode/`.

## Core architecture

Three roles, connected by keyword-argument dictionaries:

### Optimizer (`core/optimizer.py: BaseOptimizer`)
- `__init__(adapted_CP_names=(), **kwargs)` → sets `_timings`, `history = {"f_best": []}`, `adapted_CP_names` and
  their column indices (an unknown name raises `ValueError`), calls `initialize(**kwargs)`, then `init_history()`.
- Abstract: `initialize(**kwargs)`, `init_history()`, `step(t)`.
- **Adaptable CPs** are the per-individual control parameters that may change during a run (PSO: `w`, `c_1`,
  `c_2`). Other CPs, such as `n_s`, are fixed when the optimizer is built. Whether a solver actually adapts them is
  set by its config (`"fixed"` vs `"adapted"`).
- Class attribute `adaptable_CP_names` gives the column order of the private `_adaptable_CPs`, an
  `(n_s, len(adaptable_CP_names))` array with one row per individual.
- **The solver tells the optimizer which CPs are adapted**: it passes `adapted_CP_names` (the keys of its
  `initial_adapted_CPs()`, in order; `()` for `BasicSolver`). The optimizer maps them to columns once. Property
  `adapted_CPs` returns those columns, in `adapted_CP_names` order; `set_adapted_CPs(values)` writes them into a
  fresh copy of the array (never in place). So an `"adapted"` space may be any subset of the adaptable CPs, in any
  order, and adapters and solvers only ever see their own CPs, in their own order.
- The CP axis is always the **last** axis: an optimizer may hold per-dimension CPs, `(n_s, n_x, n_CPs)` (PSO with
  `(n_s, n_x)` CPs). `adapted_CPs`/`set_adapted_CPs` use `[..., columns]`, so `values` then has shape
  `(n_s, n_x, len(adapted_CP_names))`. Adapters (and `BSSAPSO`, `SACSAPSO`) assume the 2-D layout; only
  `StabilityGuidedPSO` with `per_dimension` produces the 3-D one.
- **Contract:** after `step(t)`, `f_X` is the fitness of `X`, and `X` was produced by the current adaptable CPs.
- `get_required_data(names)` returns `{name: getattr(self, name)}`. This is how adapters pull state from the optimizer
  generically, so attribute names on optimizers form an implicit interface (`t`, `feasible`, `f_X`,
  `adapted_CPs` for BetaEDA, the multi-valued EDAs and the EMNA adapters).

### PSO (`optimizers/pso.py`)
- `adaptable_CP_names = ("w", "c_1", "c_2")`. `initialize(problem, rng, n_s, w, c_1, c_2, V_max_fraction=None)`: each of
  `w`, `c_1`, `c_2` may be a scalar or a length-`n_s` array; each is broadcast to `n_s` and stacked into
  `_adaptable_CPs` `(n_s, 3)`. If any of them is an `(n_s, n_x)` array, `per_dimension_CPs` is true: all three are
  broadcast to `(n_s, n_x)` (a length-`n_s` array over the dimensions) and stacked into `(n_s, n_x, 3)`, and the
  velocity update is element-wise (`V = W⊙V + C_1⊙R_1⊙(Y−X) + C_2⊙R_2⊙(Ŷ−X)`). Per-particle arithmetic and RNG
  draws are unchanged. PSO's own code indexes the CPs by position on the last axis. `V_max_fraction` is a fixed
  (not adaptable) CP.
- Notation follows Engelbrecht: `X` positions, `V` velocities, `Y`/`f_Y` personal bests, `Y_hat`/`f_Y_hat`
  global best, `n_s` swarm size, `n_x` dimension, `r_1`, `r_2` uniform coefficients.
- `initialize` evaluates the initial swarm and sets pbest/gbest (`t` is `None` until the first step).
  `iterate()` order: **update V → clamp V → X += V → evaluate X → update pbest/gbest (feasible particles only)**
  (`_update_bests`). The position trajectory and RNG draws are the same as with Engelbrecht's
  evaluate-first order; only the bookkeeping moves. A run of `T` steps evaluates `(T + 1)·n_s` positions.
- `feasible` (bool, `(n_s,)`): which particles of the current `X` lie inside the problem bounds (inclusive).
  `_update_bests` sets it (so inside the timed `initialize`/`iterate`) and `update_history` reuses it for
  `prop_feasible`. It is a new array each time, never modified in place, so a reference to an earlier mask stays
  valid (SACSAPSO relies on this). It is the only feasibility computation: adapters and solvers read it instead
  of comparing `X` with the bounds. Code that sets `X` directly (tests) must set `feasible` too.
- Velocity clamping: with `V_max_fraction` set (must be > 0), each component of `V` is clipped to `±V_max`,
  `V_max = V_max_fraction·(upper − lower)` per dimension (computed once in `initialize`); `None` = no clamping.
  No position boundary handling. Infeasible particles are evaluated but can't become pbest/gbest.
  Inf/NaN in V and X are replaced with ±`max_float`.
- History: `f_best` (gbest of the initial swarm, then per iteration: `T + 1` entries), `prop_feasible`, `prop_stable` (Poli stability criterion
  `c1 + c2 < 24(1 - w²)/(7 - 5w)`; with per-dimension CPs, the proportion of stable (particle, dimension) pairs);
  `velocities` and `diversity` are currently only recorded at init.
  `stable_particle_proportion` raises if any `w ∉ [-1, 1]`.
- `@timed` on `initialize` and `iterate` (fitness evaluation is part of `iterate`). `update_history` (performance
  measures) is not timed.

### Adapter (`core/adapter.py`)
- `BaseAdapter.__init__(CP_space, **kwargs)`: `CP_space` is a `ParameterSpace` of the **adapted** CPs.
  Sets `CP_space`, `CP_lbs`, `CP_ubs`, `n_CPs` (= number of adapted CPs), `CP_names` (in `CP_space` order), then
  `initialize(**kwargs)`.
- The optimizer's `adapted_CPs` are this adapter's CPs, in `CP_space` order (the solver builds the optimizer with
  `adapted_CP_names` = the adapter's `CP_names`). Solvers write the adapter's samples back with
  `optimizer.set_adapted_CPs(samples)`.
- Generic contract (`BaseAdapter`, which assumes nothing about how the adapter updates, so e.g. scheduled or
  deterministic adapters fit): `required_data()` names the optimizer attributes it reads; `check_update` (called with those
  attributes as keyword arguments) holds the criteria for whether an update occurs in this iteration and returns the
  input for `update` if so, otherwise `None`; `update` (called with that input) changes its state.
  Defaults: `[]`, `check_update(self)` → `None`, `update(self)` no-op; subclasses that update override both with
  the arguments they need.
- `EDAAdapter` adds abstract `sample(N)` and a `start(**data)` hook (default no-op), which `EDASolver.__init__` calls once
  after construction with the `required_data()` attributes, so a model can record the initial population.
  `EDASolver` after each step:
  `data = optimizer.get_required_data(adapter.required_data())` → `elite_CPs = adapter.check_update(**data)` → if
  not `None`: `update(elite_CPs)`, then `sample(n_s)`. `BetaEDA` overrides all of them; `UniformRandomAdapter`
  only `sample`.
- **Adapters are meant to be optimizer-agnostic.** Adaptation schemes tailored to one optimizer
  (e.g. stability-guided PSO) are implemented directly as **solvers** instead.

### BetaEDA (`adapters/beta_eda.py`)
`initialize(eta, rho_min, n_elites, update_freq, copula, elite_weighting, elite_signal, rng)`
- Model: independent **Beta(a_j, b_j) marginals** on CPs scaled to [0,1]; optional **Gaussian copula**
  (`copula == "gaussian"`) with correlation matrix `R`. Any other value (e.g. `None` / `"None"`) means independent marginals.
- Init: `a = b = 1` (uniform), `R = I`. `n_elites < 2` and `rho_min ∉ (0, RHO_MAX)` raise `ValueError`.
- Numerical safeguards are class constants, not hyperparameters: `UNIT_MARGIN = 1e-6` (scaled elites kept in
  `[m, 1-m]`), `RHO_MAX = 1 - 1e-8` (keeps `kappa > 0`), `CHOLESKY_JITTER = 1e-10`, `COPULA_MARGIN = 1e-12`
  (copula uniforms kept in `[m, 1-m]` so `norm.ppf` is finite).
- `check_update`: only every `update_freq` iterations (`(t+1) % update_freq == 0`); filters to the PSO's
  `feasible` particles (inside the problem bounds); needs ≥ 2 feasible; reads its CPs from `adapted_CPs`;
  elites = CPs of the `n_elites` feasible particles with the lowest score. `elite_signal` (invalid values raise
  `ValueError`) sets the score:
  - `"fitness"`: `f_X`;
  - `"improvement"`: `f_X − f_X_window_start` (absolute difference, clipped to ±`max_float`). The window
    is the span in which the current CPs were in use: `start` stores the initial `f_X`, and the baseline is
    reset to the current `f_X` only when elites are returned (the solver resamples only then; a check skipped
    for `< 2` feasible particles extends the window).
- `update`: scale elites to [0,1], clip to `[UNIT_MARGIN, 1-UNIT_MARGIN]`; weighted mean/variance as plain weighted
  moments of the elite set (no Bessel correction, since elites are selected rather than sampled). Weights come
  from `adapters/elite_weighting.py: elite_weights(n, elite_weighting)` (best first, sum to 1): `"rank"` = linear,
  `"log-rank"` = log(n+1) - log(rank), anything else (`None`/`"None"`) = uniform 1/n.
  Method of moments through the normalised variance `rho = var/(mu(1-mu)) = 1/(kappa+1)`, clipped to
  `[rho_min, RHO_MAX]`, then `kappa = 1/rho - 1` (so `kappa ≤ 1/rho_min - 1`; identical elites, `var = 0`, give
  `rho = rho_min`).
  Then `a, b ← (1-eta)·old + eta·(mu·kappa, (1-mu)·kappa)` (exponential smoothing with learning rate `eta`).
  Copula: transform elites through the *updated* beta CDFs → `norm.ppf` → `corrcoef` → EMA into `R` with the same `eta`.
  `R` is left unchanged when a column of `Z` is constant (all elites agree on a CP; the correlation is undefined).
- `sample(N)`: copula path = Cholesky of `R + CHOLESKY_JITTER·I` (the jitter matrix is built once in `initialize`),
  correlated normals (`self.rng.standard_normal`) →
  `norm.cdf` → `beta.ppf`; otherwise `beta.rvs(..., random_state=self.rng)`. Output is rescaled to `[CP_lbs, CP_ubs]`.
- Older separate classes (`BetaMarginalsEDA`, rank/log-rank variants, `BetaMarginalsGaussianCopulaEDA`) remain
  commented out at the bottom of the file; `BetaEDA` replaces them.

### Multi-valued EDAs (`adapters/multi_valued_eda.py`, `r_umda.py`, `r_pbil.py`, `r_cga.py`)
Ben Jedidia, Doerr & Krejca (GECCO '23), "Estimation-of-Distribution Algorithms for Multi-Valued Decision
Variables" (a local copy may be at `../papers/eda_multivalued_decision_variables.pdf`). Implemented faithfully to
the paper; the only additions are the selection options shared with `BetaEDA`.
- `MultiValuedEDA(EDAAdapter)` (abstract): each adapted CP is one r-valued variable (`n = n_CPs`, `r = n_values`,
  common to all CPs, as in the paper). `values` `(n, r)`, by CP type: continuous = `np.linspace(lower, upper, r)`
  (bounds included); integer = every integer in `[lower, upper]`; categorical = its `classes`, in order. Integer and
  categorical CPs must have exactly `n_values` values (else `ValueError`). `values` is a float array, or an object
  array if a class is non-numeric (PSO's float CP array accepts only numeric classes, e.g. `w ∈ {0.4, 0.7298}`).
  Frequency matrix `p` `(n, r)` starts at `1/r`. After every update `p` is restricted with eq. (1) (`restrict`) to the
  paper's borders `lower_border = 1/((r−1)n)`, `upper_border = 1 − 1/n`; there is no border hyperparameter.
  `initialize_model(n_values, update_freq, elite_signal, rng)` raises for `r < 2`, `n < 2` (borders empty) and
  `n = r = 2` (borders collapse to 1/2).
- `sample(N)`: inverse CDF per CP on `rng.random((N, n))`, returns CP values. `encode(CPs)` maps CP values back to
  value indices (nearest value for continuous/integer CPs; the equal class for categorical ones, `ValueError` if none),
  so nothing about past samples is stored.
- `check_update`: as in `BetaEDA` (every `update_freq` iterations; feasible particles only; `elite_signal`
  `"fitness"`/`"improvement"` with the same window rule), then needs `min_feasible` feasible particles and returns
  `select(scores, encoded indices)`. `update(selected)` sets `p = restrict(updated_frequencies(selected))`.
  `best(scores, indices, k)` picks the `k` lowest scores with ties broken uniformly at random
  (`rng.permutation`, then stable argsort), best first.
- `elite_frequencies(elites)` (`RUMDA`, `RPBIL`): `Σ_k w_k·1{x_i^(k) = j}` with `elite_weights(len(elites),
  elite_weighting)`, as in `BetaEDA`. Uniform weighting returns `relative_frequencies` (`np.mean`, the paper's update).
  `RcGA` has no weighting (one winner, one loser).
- `RUMDA`: `initialize(n_values, mu, update_freq, elite_weighting, elite_signal, rng)`; selects the `mu` best feasible
  particles and sets `p` to their (weighted) value frequencies (Alg. 2). With fewer than `mu` feasible particles it selects all of
  them, as `BetaEDA` does, and updates if at least one is feasible (`min_feasible = 1`); see Known issue 14.
- `RPBIL`: `initialize(n_values, mu, rho, update_freq, elite_weighting, elite_signal, rng)` (`rho ∈ [0, 1]`, the
  scaling factor); same selection as `RUMDA` (including the fewer-than-`mu` rule), then
  `p ← (1 − rho)·p + rho·(weighted frequencies)` (Alg. 3). `rho = 1` is `RUMDA`.
- `RcGA`: `initialize(n_values, K, update_freq, elite_signal, rng)` (`K > 0`, the hypothetical population size;
  `min_feasible = 2`). The two samples are two distinct feasible particles drawn uniformly at random; the lower
  score wins (a tie is broken at random). `p` moves by `+1/K` at the winner's value and `−1/K` at the loser's, per CP
  (no change where they agree), then the restriction (Alg. 4). One pair per update, so it learns slowly.
- RNG consumption: one `rng.random((N, n))` per `sample`; one `rng.permutation(n_feasible)` per returned update
  (`RUMDA`, `RPBIL`); for `RcGA` one `rng.choice(n_feasible, 2, replace=False)` per returned update, plus one
  `rng.random()` only when the pair's scores tie.

### EMNA adapters (`adapters/emna.py`, `emna_global.py`, `emna_adaptive.py`)
Larrañaga (2002), "A Review on Estimation of Distribution Algorithms", §4.4 (a local copy may be at
`../papers/Larranaga_EDA_Review_3.pdf`). The paper's EMNA variants with these additions: bounded sampling,
learning rate `eta`, minimum standard deviation `sigma_min`, and rank-based elite weighting.
- `MultivariateNormalEDA(EDAAdapter)` (abstract): model N(`mu`, `Sigma`) over the adapted CPs rescaled to [0,1]
  by their bounds ("unit space"), so `sigma_min` is a fraction of each CP's range. Only continuous CPs are accepted.
  `initialize_model(eta, sigma_min, n_elites, update_freq, elite_weighting, elite_signal, rng)` raises
  `ValueError` for:
  - a non-continuous CP;
  - `eta ∉ (0, 1]`;
  - `sigma_min ∉ (0, 0.5]`;
  - `n_elites < 2`;
  - an unknown `elite_signal`.
- Init: `mu = 0.5`, `Sigma = I/12` (the moments of the uniform distribution), `fitted = False`. Until the first
  update, `sample` draws uniformly in the bounds (one `rng.random((N, n))`). After that it draws from N(mu, Sigma)
  truncated to the unit box by vectorised rejection sampling:
  - each round makes one `rng.standard_normal((remaining, n))` call, mapped through `A` (with `A Aᵀ = Sigma`);
  - `MAX_REJECTION_ROUNDS = 1000`, after which it raises `RuntimeError`. `mu` stays inside the box, so
    acceptance is high.
- `check_update`: works as in `BetaEDA`:
  - it runs every `update_freq` iterations and uses feasible particles only, needing at least 2;
  - `elite_signal` and the window rule are the same; `start` stores the window baseline and does not fit the
    model;
  - it returns `(scores, unit_CPs)` of the feasible particles, best first (stable argsort, no RNG).
- `update`: the subclass's `estimate(scores, unit_CPs)` → `(μ̂, Σ̂)` → `set_model`:
  - `mu, Sigma ← (1−eta)·old + eta·(μ̂, Σ̂)`;
  - the eigenvalues of `Sigma` are clipped to `≥ sigma_min²`, giving a standard deviation of at least
    `sigma_min` in every direction.
  - `weighted_moments` gives plain weighted moments (no Bessel correction, as in BetaEDA). With uniform weights
    they are the paper's ML estimates (eqs. 3.31–3.33).
- `EMNAGlobal`: `initialize(eta, sigma_min, n_elites, update_freq, elite_weighting, elite_signal, rng)`.
  `estimate` = weighted moments of the `n_elites` best feasible particles. With fewer feasible particles it uses
  all of them (≥ 2), as BetaEDA does. Weights come from `elite_weights`. With `eta = 1` and uniform weights the
  estimate is Fig. 3.16's; only `sigma_min` and the truncation differ.
- `EMNAAdaptive` (Fig. 3.17) has the same `initialize` signature. It keeps an archive (`archive_scores`,
  `archive_CPs` in unit space), the paper's population of `n_elites` individuals:
  - Each feasible particle replaces the worst entry if its score is strictly lower. The archive keeps the
    `n_elites` best of the archive plus the feasible particles; on a tie, the existing entry stays.
  - The first update fills the archive, and it grows until it holds `n_elites` entries.
  - `estimate` returns the archive's moments, weighted by rank on stored score. With uniform weights these are
    the moments that eqs. (3.34)–(3.35) maintain; a unit test checks this against the formulas as printed.
  - Stored scores are never re-evaluated. So entries are compared on scores from different iterations (with
    "improvement", from different windows), and an exceptionally good early score can stay in the archive
    indefinitely.
- RNG is consumed only in `sample`.

### Solvers (`core/solver.py: BaseSolver`)
- Every solver has the same constructor (used by IFRace, execute.py and the tests):
  `Solver(optimizer_type, adapter_type, problem=<instance>, config=<SolverConfig>, rnd_seed=<int>)`.
- Type validation via class attributes (checked by `_resolve_type`): `fixed_optimizer_type` / `fixed_adapter_type`
  (the solver always uses that type; callers may pass `None` or the same type) and `uses_adapter`. Mismatches raise
  `ValueError`:
  `BasicSolver` takes no adapter, `EDASolver` needs one, `UniformRandomSolver` fixes `UniformRandomAdapter`,
  `StabilityGuidedPSO`, `TVACPSO`, `SACSAPSO` and `BSSAPSO` fix `PSO` and take no adapter.
- Construction happens entirely in `BaseSolver.__init__`. Construction (and RNG consumption) order: **one**
  `rng = np.random.default_rng(rnd_seed)` shared by adapter, solver and optimizer → the adapter
  (`CP_space=config.adapted_CP_space`, `**config.adapter_params`, `rng`) → `initial_adapted_CPs()` (hook; default:
  `adapter.sample(n_s)` by name, `{}` without an adapter) → the optimizer
  (`adapted_CP_names = tuple(initial_adapted_CPs)`, `problem`, `rng`, `**(config.fixed_CPs | initial_adapted_CPs)`).
  The attribute `n_s` is set from `config.fixed_CPs["n_s"]`.
- `run(max_iterations=5000)`: `for t: optimizer.step(t); self.adapt()` (so `(max_iterations + 1)·n_s`
  evaluations including the initial swarm; keep this in mind when matching budgets with calypso), then stores the timings (see "Timing") in
  `history["timings"]` and returns `(min(history["f_best"]), history)`. `adapt()` is a no-op hook by default. It takes no step index: a solver
  that needs it reads the optimizer's `t` (the step just completed; `PSO.step` sets it before iterating) through
  `_get_required_data(("t",))`. Code that calls `adapt()` without `step` (tests) sets `optimizer.t` first.
- Solvers exchange data with the optimizer through the timed helpers `_get_required_data(names)` and
  `_set_adapted_CPs(values)`, so this interaction lands in the solver's own timings.
  `_get_required_data(names)` returns the optimizer attributes called `names`: `EDASolver` passes the adapter's
  `required_data()`; adapter-free solvers that read optimizer state pass their own names (`TVACPSO` `("t",)`,
  `SACSAPSO` and `BSSAPSO` their class constant `required_data_names`).
- `BasicSolver`: no overrides; all CPs come from `fixed_CPs` (which must include w, c_1, c_2).
- `EDASolver.__init__` then calls `adapter.start(**_get_required_data(adapter.required_data()))` (uses no RNG).
  `EDASolver.adapt`: `check_update` → if elites: `update`, resample the adapted CPs of **all** `n_s` particles
  (`set_adapted_CPs`). CPs not in `adapted_CP_space` come from `fixed_CPs` and never change.
- `UniformRandomSolver.adapt`: resamples the adapted CPs uniformly every iteration.
- `StabilityGuidedPSO`: class attributes `adapted_CP_names = ("w", "c_1", "c_2")`, `n_adapted_CPs` and
  bounds `adapted_CP_lbs/ubs` = `[0,1]×[0,4]×[0,4]`; overrides `initial_adapted_CPs` and `adapt` to resample them
  uniformly with rejection sampling (`sample_adapted_CPs`, timed) until every particle satisfies Poli's stability
  criterion. `is_stable` unpacks the last axis in `adapted_CP_names` order.
  Setting in `config.adapter_params` (optional; other keys raise `ValueError`): `per_dimension` (bool, default
  `False`; a non-bool raises). `False` is the original algorithm: one triple per particle, `(n_s, 3)`; RNG: one
  `rng.uniform(size=(n_s, 3))` per resample, then one `(n_unstable, 3)` draw per rejection round. `True` samples one
  triple per particle **and dimension** (`(n_s, n_x, 3)`, `n_x = problem.dimensions`), each (particle, dimension)
  cell redrawn until stable: one `(n_s, n_x, 3)` draw, then `(n_unstable_cells, 3)` per round. Configs:
  `sg_pso.json` (original), `sg_pso_per_dimension.json`.
- `TVACPSO` (Ratnaweera, Halgamuge & Watson 2004, PSO-TVAC): all particles share `w`, `c_1`, `c_2`, which move
  linearly from `initial_CPs = (0.9, 2.5, 0.5)` to `final_CPs = (0.4, 0.5, 2.5)` (class attributes, the paper's
  values) as `initial + (final - initial)·iter/MAXITR`. Step `t` uses `iter = t` (`MAXITR = max_iterations`, which
  `run` stores before the loop), so step 0 uses the initial values: after step `t`, `adapt` reads `t`
  (`_get_required_data(("t",))`) and sets the CPs for `iter = t + 1`. `_get_required_data` and `scheduled_CPs` are timed. No RNG use beyond the
  PSO's own. Clamping comes from the config: `tvac_pso.json` sets
  `V_max_fraction = 0.5`. The paper sets `V_max` to the upper bound of the search range (§IV-B, Table III; citing
  Eberhart & Shi 2000). On its symmetric benchmark domains `[−X_max, X_max]` that equals half the width, but on
  asymmetric ranges it keeps the literal upper bound (Table XI); 0.5 matches only the symmetric case (in the ELA
  suite, Brown, GeneralizedPaviani, Mishra01 and Ripple25 are asymmetric). Eberhart & Shi describe `X_max` as the
  distance across the space (full width) but use symmetric-domain upper bounds as its values. Early in a run the CPs lie
  outside Poli's stable region, so `prop_stable` < 1 there.

### SACSAPSO (`solvers/pso/sac_sapso.py`)
von Eschwege & Engelbrecht (2024), Mathematics 12:3481. A SAC policy trained in calypso (see "calypso integration")
sets `w`, `c_1`, `c_2`, shared by all particles, every `nt` iterations. A PSO-specific solver (its observation reads
PSO velocities and Poli's criterion), not an adapter.
- **Settings come from `config.adapter_params`**, because it builds no adapter: exactly `policy_path`, `nt`,
  `max_iterations` (else `ValueError` listing missing/unexpected keys). `nt`, `n_s`, `max_iterations` must equal the
  policy file's `j`, `N`, `max_iter_cal`, and `run(max_iterations)` must match. The problem dimension is not checked
  (the observation does not depend on it). `SolverConfig` and the config schema are unchanged; `to_dict`/`from_dict`
  round-trip these settings.
- Policy file `policy.npz` (numpy only; `save_policy`/`load_policy`): `hidden_kernel_k`/`hidden_bias_k` (ReLU),
  `projection_kernel`/`projection_bias` (outputs `[means, raw stds]`), `low`/`high`, `metadata` (JSON string:
  `policy_type`, `dtype`, `j`, `N`, `D`, `max_iter_cal`, training seed, step, budget, ...). Arrays are stored and read
  as float64; `load_policy` raises unless `metadata["dtype"]` is `"float64"` (a policy trained in float64, as the
  export records it); the forward pass is float64,
  `std = exp(raw)` (tf-agents `ActorDistributionNetwork` + `TanhNormalProjectionNetwork`).
- Action (`policy_action`): `"stochastic"` (what calypso validates and saves: `agent.policy` is an `ActorPolicy`
  that samples) draws one `rng.standard_normal(3)`, `z = mean + std·eps` (float64); `"greedy"` uses `z = mean`
  and no RNG. Then `action = (high+low)/2 + (high−low)/2·tanh(z)` (`SquashToSpecNormal`), clipped to
  `[0,1]×[0,4]×[0,4]` (`ActorPolicy` clips to the spec).
- Timeline (calypso's `calypsoEnv`/`CALYPSO.iter`): the first action comes from the reset observation
  `[1/max_iterations, 0, 0.5, 0, …, 0]` and is used from step 0. After step `t` with `(t+1) % nt == 0` and
  `t+1 < max_iterations` (never after the last iteration) the observation (float64, length `n_s + 3`) is
  `[(t+2)/max_iterations, infeasible proportion of the positions before step t's move (`mean(~feasible)` of the
  PSO's mask remembered, by reference, from the previous adapt call or the initial swarm; computed in
  `_observation`, so only at decisions), Poli-stable proportion of the action in force (0 or 1),
  tanh(mean_j |V_ij| / (ub_j − lb_j)) per particle with V after step t (NaN mean → 1)]`, and the new action is used
  from step `t+1`.
- RNG order: stochastic first action (in `initial_adapted_CPs`, before the PSO is built) → PSO init → after each
  decision step's PSO draws, one `standard_normal(3)`.
- `required_data_names` = `t`, `feasible`, `V`, `problem_lb`, `problem_ub` (the bounds normalise `V`).
- Timed: `_load_policy`, `_get_required_data` (every iteration), `_observation`, `_policy_action`, `_shared_CPs`
  (the action tiled to `(n_s, 3)`), `_set_adapted_CPs`. Results written before `_get_required_data` replaced it
  have the key `_swarm_data` instead (e.g. `results/experiment_results/sac_sapso_timing.pkl`).
- Config `experiments/configs/sac_sapso.json` (`nt` 50, `max_iterations` 5000, `n_s` 30, `V_max_fraction` 1.0 =
  calypso's `--vc`, `policy_path` `results/sac_training/vc_sac_j50/policy.npz`).
- `scratch/sac_sapso_equivalence.py --exp <exp> [--seeds 30]` runs calypso's env with the saved TF
  policy (the export's `saved_policy/` copy, else `calypso/data`; loaded once) and `SACSAPSO`
  (`V_max_fraction` 1.0; raises for a policy trained without `--vc`) on 5 training functions (one BBOB). Run `s`
  of a function uses `trial_seed(name, D, s, base=seed_base)` (`function_seeds`; `--seed-base`, default
  5 000 000) on both sides, so SACSAPSO's policy noise differs between functions. TF is seeded once, before the
  first calypso episode, and stays that way: the saved policy's sampling op has its seed fixed in the graph, so
  `tf.random.set_seed` only resets the stream (the value is ignored) and calypso's policy noise depends on the
  order of the episodes; the exported `distribution` function is a placeholder that raises. The float64 time
  steps go to the policy as they are.
  Two-sided Mann–Whitney U across seeds, with both medians, on the final gbest and, per action
  dimension, the run's mean and standard deviation of actions and the actions at decisions 1, 25, 50, 100;
  Holm-adjusted over all tests. Also the largest gap between seed-mean actions per dimension, raw and over the
  pooled standard error. Writes `results/sac_training/<exp>/equivalence.json` (with `seed_base`, and a `tf_noise`
  note on the TF seeding). No exact agreement
  is expected (calypso draws from numpy's global RNG).

### BSSAPSO (`solvers/pso/bs_sapso.py`)
BS-SAPSO, von Eschwege & Engelbrecht (2024), Swarm Intelligence 18:31–78 (a local copy may be at
`../papers/Eschwege_BS_PSO.pdf`). calypso's `scripts/pso/calypso.py` (`setTrigger`, `setBeliefSpace`,
`setControlParam`) is the reference and wins where it differs from the paper. A PSO baseline, so a solver like the
other literature PSOs, not an adapter. The CPs of `config.adapted_CP_space` (continuous only) are sampled per
particle, uniformly and independently, from a box (the belief space), refitted to the min/max of a selected group's CPs.
- **Settings come from `config.adapter_params`**: exactly `update_freq`, `selection`, `n_e`, `n_e_min`
  (else `ValueError` listing missing/unexpected keys). Also raise: `selection ∉ {"elitist", "improvement"}` (calypso's
  `random`, `rank`, `roulette`, `tournament`, `improveMag` aren't implemented), `update_freq < 1`,
  `n_e_min < 2`, `n_e < n_e_min`, non-integers among these, no adapted space, non-continuous CPs. Only
  calypso's `"fixed"` trigger exists (no `always`/`stagnate`). `EPSILON = 1e-9` is a class constant.
- **`update_freq = p + 1`, where `p` is the paper's / calypso's interval.** The box is updated after step `t` when
  `(t+1) % update_freq == 0`, so update `k` (1-based) comes after step `k·update_freq − 1`. calypso updates in iteration `i = t + 1` when `i − last_update > p` (`last_update`
  starts at 0), i.e. at `i = p+1, 2(p+1), …`; the two rules give the same steps (a unit test compares them). So the
  published `p = 200` is `update_freq = 201`, not 200.
- `selection`: `"elitist"` / `"improvement"` are the paper's elitist / improve. Elitist takes the `n_e` lowest
  masked fitnesses, then `n_e −= 1` down to `n_e_min`, so update `k` selects `max(n_e − (k − 1), n_e_min)`
  (at most `n_s`). Improvement takes the `n_e` lowest
  one-iteration changes `f_t − f_{t−1}` (`one_iteration_change`; NaN from inf − inf and −inf from infeasible →
  feasible become +inf; a feasible ±`max_float` change overflows to ±inf and −inf is reset to +inf too, as in
  calypso), and `n_e` stays fixed (the paper says it decreases; the code doesn't). This is **not** BetaEDA's
  window-based `elite_signal = "improvement"`.
- Timeline: the box starts at the CP bounds, and the initial CPs are sampled from it in `initial_adapted_CPs`
  (before the PSO is built). After every step `t` (calypso updates after the move, evaluation and pbest/gbest
  update of its iteration `t + 1`):
  1. once the belief space has collapsed, nothing happens for the rest of the run (no update, no resampling);
  2. masked fitness `masked_f_X` = `f_X` where the PSO's `feasible` is true (inside the problem bounds,
     inclusive), `+inf` elsewhere (calypso doesn't evaluate infeasible particles), kept as the next step's
     `previous_masked_f_X` (the initial swarm's at construction, via the timed `_initial_masked_fitness`);
  3. collapse: if the box's raw widths summed over the CPs are `< EPSILON`, the belief space has collapsed
     (private `_collapse_step = t`). That sum mixes CPs with different ranges (`w` in [0, 1], `c_1`/`c_2` in [0, 4]), as in
     calypso. It tests the belief space's bounds, not swarm convergence;
  4. if `(t+1) % update_freq == 0`: select from the CPs in use (those that produced `f_t`), set the box to their
     min/max, resample all particles' CPs; they are used from step `t + 1`.
  The update that collapses the box still resamples once, in the collapsed box; the collapse is detected after the
  next step (last update step + 1, = calypso's `bsConverged − 1`), and the CPs never change after that. A run
  that collapses records fewer updates than its schedule has (`max_iterations // update_freq`); with `n` recorded
  updates the collapse was detected after step `n·update_freq`.
- Ties: `kind="stable"` (lowest index first). calypso uses numpy's default unstable sort; particle indices are
  exchangeable, so the selected group's distribution is the same. Ties occur among infeasible particles (all
  `+inf`) and, on plateau functions (Step3, NeedleEye), among equal finite values.
- Selection (calypso's behaviour, kept on purpose; don't change it):
  - Mechanism: rank all particles, infeasible ones last (all tied at `+inf`), always take `n_e`.
  - Consequences: how far a particle lies outside the bounds plays no part. When fewer than `n_e` are
    feasible, elitist takes every feasible particle regardless of fitness and fills the rest with an arbitrary set of
    infeasible ones (numpy's tie order in calypso, lowest index here), so selection reflects feasibility, not
    quality. With `n_e = n_s` every particle is selected: improvement at `n_e = n_s` (the published
    `improve30`) never uses fitness (the box is just the range of the current samples, and with a shared seed it is
    identical on every problem), and elitist's first update is fitness-blind too. Elitist's `n_e` drops by one
    per update only: with `update_freq = 201` a 5000-step run has 24 updates and never selects fewer than 7.
  - Contrast (Known issue 14): BetaEDA, the multi-valued EDAs and the EMNA adapters rank feasible particles only
    and, when fewer than they want are feasible, select only those (strategy B). BSSAPSO uses a variant of strategy
    C (infeasible particles tied rather than ordered by score), so infeasible particles' CPs can enter the box; C
    was the worst strategy for r-UMDA and r-PBIL there.
- RNG order: the initial CPs' `rng.random((n_s, n_CPs))` → PSO init → after each update one
  `rng.random((n_s, n_CPs))`. Same draws as the earlier `EDASolver` + adapter implementation, whose
  characterisation outputs it reproduces bit for bit.
- No public state beyond the settings (`update_freq`, `selection`, `n_e_min`, `CP_names`, `n_CPs`). The run's record
  is `history["belief_space"]` (it reaches `execute.py`'s pickles): per update only `belief_lbs`, `belief_ubs`
  (rows in `adapted_CP_space` order) and `n_feasible`. It lives in `optimizer.history` from construction (lists,
  appended per update) and `run` turns it into arrays (`(n_updates, n_CPs)`, `(n_updates,)`). Everything else is
  derived: update `k` after step `k·update_freq − 1`; particles selected `max(n_e − (k − 1), n_e_min)` (elitist) or
  `n_e` (improvement); the box in force at step `t` is that of the last update `k ≤ t // update_freq` (the CP
  bounds before the first); the collapse from the update count. Recording it is not timed.
- `required_data_names` = `t`, `feasible`, `f_X`, `adapted_CPs` (there is no adapter).
- Timed: `_get_required_data`, `_initial_masked_fitness`, `_select` (masking, collapse check, schedule,
  selection), `_update_belief_space`, `_sample`, `_set_adapted_CPs`.
- Configs: `bs_sapso.json` (tuned: `update_freq ∈ [21, 501]` integer, log scale, i.e. `p ∈ [20, 500]`;
  `selection ∈ {elitist, improvement}`) and `bs_sapso_published.json` (the paper's `vc_fixed200_improve30`:
  `update_freq` 201, `improvement`, nothing tuned). Both fix `n_e` 30, `n_e_min` 2 (calypso's `execute.py`
  passes `Ne = (Ne, 2)`), `n_s` 30 and `V_max_fraction` 1.0 (calypso's `--vc` clips to `±(upper − lower)`), with no
  stability guiding. Each carries a top-level `"comment"` with the `p + 1` conversion (`parse_config` ignores it).
- `scratch/bs_sapso_equivalence.py` builds calypso's `CALYPSO` directly (not via `execute.py`/`BS_PSO`, which share
  one seed list across functions and delete calypso's output dirs). Its keyword arguments are evaluated from
  `execute.py`'s own AST (the side-effect-free top of the script run with the configuration's argv, then each keyword
  of its `CALYPSO(...)` call; only `savePath = False` and `seed` are set by the script) and asserted against
  hand-written values for `vc_fixed200_improve30`. 6 training functions (Rosenbrock, Qing, GeneralizedEggCrate,
  Brown, BBOB_FID17_IID2, Step3), 30 seeds each via `trial_seed(name, 30, s, base=--seed-base)` (default 6 000 000)
  on both sides, 30-D, 5000 steps; improvement and elitist at `update_freq` 201 and 21. Exact checks per seed (update
  steps, box-change steps, particles selected per update, up to the earlier collapse): calypso's observed values
  (its per-iteration box, and a wrapper around `setBeliefSpace`) against those derived from BSSAPSO's history as above; two-sided MWU with both
  medians on the final gbest, each CP's bounds at steps 250/1000/2500/4999 and the collapse step, Holm over all;
  share of raw p < 0.05 and a KS test of the raw p-values; for elitist the share of updates with
  `n_feasible < n_e`. Writes `results/bs_sapso_equivalence/equivalence.json`. Run with
  `nohup taskset -c 0,2,4,6 python scratch/bs_sapso_equivalence.py --workers 4 > results/bs_sapso_equivalence/run.log 2>&1 &`
  (≈ 540 MB per worker: calypso keeps every iteration's positions and velocities).
  Result (seed base 6 000 000): the exact checks matched in 720/720 runs; 606 MWU tests, none significant after
  Holm (smallest Holm p 0.14), 5.1% of raw p < 0.05, KS of raw p vs uniform p = 0.14. Every `update_freq = 21`
  elitist run collapsed on both sides, none of the others. Elitist updates had `n_feasible < n_e` in about
  27% of updates at `update_freq` 201 and 17–23% at 21, alike on both sides. BBOB_FID17_IID2's final gbest median
  was slightly higher (worse) for BSSAPSO in all four configurations (raw p 0.020–0.090); they share seeds, so
  this is about one weak signal, not four.
  A second run at seed base 7 000 000 (`results/bs_sapso_equivalence_seed7000000/`): exact checks 720/720, smallest
  Holm p 0.063, 4.0% raw p < 0.05; KS p 0.002, from p-values clumping in the middle (correlated tests), not from
  an excess of small ones. Exact replay: BSSAPSO driven by calypso's own draws (MT19937, same order, calypso's
  arithmetic for the initial positions; a stand-in generator, BSSAPSO unchanged) reproduces calypso's gbest at all
  5001 iterations and its final positions with improvement (Rosenbrock, BBOB_FID17_IID2, 3 seeds each). Elitist
  diverges first right after the 3rd–5th update, where fewer than `n_s` are selected and the tie order among
  infeasible particles differs (stable here, unstable in calypso), as documented. See Known issue 17.

### Timing (`utils/timing.py`)
- `@timed` accumulates `self._timings[method] = {"wall": s, "cpu": s}` per call (`perf_counter` and the
  process's `process_time`). `BaseOptimizer`, `BaseAdapter` and `BaseSolver` each own a `_timings` dict. Only
  leaf methods are timed, so nothing is counted twice. Each timed call adds about 0.5 µs of clock overhead.
- `history["timings"]` = `{"optimizer": {...}, "adapter": {...}, "solver": {...}}` (adapter `{}` without one).
  Timed: optimizer `initialize`/`iterate`; adapter `initialize`/`check_update`/`update`/`sample`, plus `start`
  for EDA adapters (where implemented); solver `_get_required_data` (solvers that read optimizer state) and
  `_set_adapted_CPs`, plus `sample_adapted_CPs` in
  `StabilityGuidedPSO`, `scheduled_CPs` in `TVACPSO`, `_load_policy`/`_observation`/`_policy_action`/`_shared_CPs` in
  `SACSAPSO`, `_initial_masked_fitness`/`_select`/`_update_belief_space`/`_sample` in `BSSAPSO`. Measured cost of the interaction helpers: about 3.5 µs per iteration, roughly 2% of
  core time (`n_s=n_x=30`, BetaEDA).
- `core_time(timings)` → `{"wall": total, "cpu": total}` over all components.
- Runs execute in parallel (MPI ranks) and per-run times are summed afterwards, so each process must be
  single-threaded: `execute.py`, `tune.py` and `train_sac.py` (and calypso's `calypsoTrainSAC`) set
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 and `CUDA_VISIBLE_DEVICES=""` (CPU only, so
  CPU time covers all compute) before numpy is imported; a shell value wins. `calypsoTrainSAC` sets TensorFlow's
  intra-/inter-op thread pools to 1 right after `import tensorflow`, before any op (setting a pool raises once an
  op has run). `scripts/tools/threads.py: threadSettings` records the TF pools, the OMP/OpenBLAS/MKL variables,
  the native pools threadpoolctl sees, the usable CPUs and whether TF sees a GPU (in `training_times.json` as
  `threads`), and logs a warning for every thread setting that isn't 1 and for a visible GPU. Use no
  more ranks than physical cores, or wall times include waiting; CPU time is robust to that.
- SAC training with `--trainer original` is not strictly serial even so: tf-agents' replay pipeline (reverb
  server, gRPC, `tf.data` prefetch) runs alongside collection, so its CPU time is about 1.25–1.4× its wall time.
  `--trainer det` (the default) samples synchronously and is serial: CPU/wall 0.998 for the whole process at full
  size (3 functions × 3 phases) and ≈ 1.00 in every bucket. The check is CPU/wall, not the thread
  count: `training_times.json` → `threads.cpu_per_thread` showed 29% of the CPU in threads other than the main
  one, because TensorFlow runs ops on its (single) inter-op thread while the main thread waits. Compare
  configuration costs by CPU time.
- **Pinning.** All timed runs on this machine are pinned to P-cores. The i7-12700's CPUs 0–15 are its 8 P-cores
  with 2 hyperthreads each (0/1, 2/3, …), and 16–19 are E-cores.
  - SAC training: `nohup taskset -c 2 python experiments/scripts/train_sac.py ...` (one P-core thread).
  - MPI runs (`tune.py`, `execute.py`), 8 ranks, one thread of each P-core:
    `taskset -c 0,2,4,6,8,10,12,14 mpirun -n 8 --bind-to none python ...`. The ranks are restricted to those
    CPUs but not bound individually; OpenMPI 5 here rejects `--bind-to core --cpu-set` with this list
    (not-enough-cpus).
  - The SAC-SAPSO timing data (`sac_sapso_timing`) was produced this way. The final I/F-race tunings must use
    the same line, so that their solver times are comparable.

### SolverConfig (`core/config.py`)
Frozen dataclass `SolverConfig(identifier, fixed_CPs, adapted_CP_space, adapter_params)`:
- `fixed_CPs`: optimizer kwargs fixed for a run (`n_s`; `w`/`c_1`/`c_2` when not adapted; optional
  `V_max_fraction`). `adapted_CP_space`: a
  `ParameterSpace` of the CPs the solver adapts (or `None`). `adapter_params`: e.g. `eta`, `rho_min`, `n_elites`,
  `update_freq`, `copula`, `elite_weighting`, `elite_signal`. A CP in both `fixed_CPs` and `adapted_CP_space` raises `ValueError`.
- Tuned entries hold `None` until `with_values({name: value})` returns a filled copy (names are looked up in
  `fixed_CPs` and `adapter_params`; unknown or ambiguous names raise `ValueError`).
- `to_dict()` / `from_dict()` convert to and from the plain dict stored in `best_configuration.pkl`:
```python
{
  "identifier": "name",
  "adapter":   {"eta": 0.01, "rho_min": 0.02, "n_elites": 10, "update_freq": 1,
                "copula": None, "elite_weighting": "log-rank", "elite_signal": "fitness"},   # omitted when there are no adapter params
  "optimizer": {
      "fixed":   {"n_s": 30},                 # or w/c_1/c_2 too for BasicSolver
      "adapted": ParameterSpace([...]),       # omitted when nothing is adapted
  },
}
```

### Parameters (`core/parameters.py`)
`Parameter` (frozen dataclass: `name`, `type` ∈ {continuous, integer, categorical}, `lower`, `upper`, `classes`,
`log_scale_tuning`) with validation (log-scale numerical parameters need `lower > 0`); `ParameterSpace(parameters)` with `dimension`, `lower_bounds`,
`upper_bounds`, `get(name)`, iteration. The same types describe both **adapted CP spaces** and **tuning spaces**.
Adapters currently assume all adapted CPs are continuous.

## Problems

- `BenchmarkProblem(dimensions)`: subclasses set `self.lower`, `self.upper` (arrays) and implement `_evaluate(x)`.
  `__call__` accepts **batched input `(N, D)` → `(N,)`** (and 1-D), suppresses FP warnings, and maps
  NaN/±inf to ±`max_float`. New problems must be vectorised along the last axis (`axis=-1`).
- Problems are passed around **as classes** and instantiated as `ProblemClass(dimensions=n_x)`.
  Seeds are supplied separately via `rnd_seed`.
- `ela_benchmark_suite.py`: hand-coded functions (Schwefel1, Ripple25, Exponential, NeedleEye, Step3,
  GeneralizedGiunta, GeneralizedPaviani, Brown, CosineMixture(_OG), Mishra01/07, GeneralizedPrice2,
  GeneralizedEggCrate, Rosenbrock, Pinter2(_OG), Qing, DropWave, BonyadiMichalewicz, Discus, Elliptic) plus
  `BBOB_FID{2,6,16,17}_IID*`, with optional `global_optimum` metadata. `plot_benchmark_3d` is a plotting helper.
  `TRAINING_SET` (tuple of 24 classes, the Lang & Engelbrecht set, non-`_OG` variants) is the one configuration set:
  `tune.py`'s I/F-race instances, SAC-SAPSO's training and validation functions (`experiments/scripts/train_sac.py`)
  and `execute.py --problem_set training`.
- `custom_test_set.py`: the **evaluation** set `EVALUATION_SET` (tuple of 21 classes; BBOB FID/IID combos + CEC
  2013/2014/2015/2017 functions via opfunu; `execute.py`'s default `--problem_set evaluation`): one problem per ELA cluster (closest to the cluster centroid, excluding `ela_benchmark_suite.py` problems).
  `experiments/problem_selection/select_evaluation_problems.py` makes the selection from `ela_features.csv` in the
  same folder, following
  Cenikj et al. (2022), SELECTOR (GECCO '22): median features over runs (`ic.eps.s` excluded), agglomerative
  clustering (cosine, complete linkage) into 12 clusters, the largest split into 10 (21 in total). The authors'
  code also hardcodes 12 and 10, picked by inspecting the cosine silhouette scores (which peak at 2). The
  `ela_benchmark_suite.py` problems are listed in the script, so update it if that suite's BBOB problems change.
- `BBOBProblem` uses `cocoex.Suite("bbob", "", "")` and loops over rows for batched input (slow but correct).
  `CECProblem` also loops over rows (opfunu's `evaluate` takes one solution).
  It works only for dimensions included in the patched suite: **2, 3, 5, 10, 20, 30, 40, 50, 60**.
  Changing that requires `scripts/update_bbob_dimensions.sh` + rerunning `setup_coco.sh`.

## Tuning: elitist I/F-race (`tuning/ifrace.py`)

Reference: López-Ibáñez et al. 2016, "The irace package", Operations Research Perspectives 3:43–58 (a local copy
may be at `../irace/irace.pdf` or `../papers/irace.pdf`). Docstrings cite its sections/equations. The irace R
package 4.5.1 source is at `../irace/irace_4.5.1.tar.gz` (the logic is in `R/irace.R`, `race.R`, `model.R`,
`generation.R`, `parameters.R`).

`IFRace(I, n_x, B, L=None, n_min=None, mu=None, n_iter_per_run=5000, friedman_alpha=0.05, conover_alpha=0.05,
T_first=5, T_each=1, T_new=1, T_max=2, digits=4, results_directory="results/tuning_results")`
→ `.tune(solver_type, optimizer_type, adapter_type, config_template, tuning_parameter_space, rnd_seed=0)` returns the
best configuration on every rank. `L` and `n_min` default to `floor(2 + log2(N_param))` and `mu` defaults to
`T_first`. These defaults are recomputed on each `tune()` call, and every call starts from a fresh state.

- An "instance" is a `(ProblemClass, seed)` pair. A configuration is a dict of tuned values plus a `'_config_id'`
  key (`CONFIG_ID`), which indexes its sampling state. Its cost on an instance is the best fitness from
  `solver.run(n_iter_per_run)`, and `B` counts solver runs.
- How the methods map onto the paper:
  - `_iterated_racing` (Alg. 1): race budget `B_l = (B-B_used)/(L-l+1)`. It stops when the budget is used up or
    `N_new <= 0`, and extends `L` while budget remains.
  - `_n_new_configurations`: `N_new = N_l − N_elite`, with `N_l` from eq. 5. `e` is the longest elite history.
  - `_sample_configurations`: race 1 calls `sample_initial`. Later races call `update`, then `sample`, then
    prepend the elites.
  - Instance stream (Appendix A1): `_unseen_problems` yields `(instance, seed)` pairs from blocks, each a fresh
    permutation of `I` with a fresh seed per entry, added as needed, so new instances never run out and a repeated
    class gets a new seed. `_mark_seen` advances the first unseen index as entries are raced.
  - `_instance_sequence` (§3.4) returns a generator the race consumes until it stops. Race 1: unseen stream entries
    in order. Later races: `T_new` unseen entries, then every entry in any elite's history (sorted by stream index,
    then shuffled), then further unseen entries. `e` is still the longest elite history.
  - `_race`: after the `T_new` new instances, elites reuse their cached results on `(instance, seed)` pairs they
    have already seen; `_split_cached` handles this. The race stops when:
    - the next instance doesn't fit in `B_l`;
    - `≤ n_min` configurations survive;
    - or `T_max` consecutive tests eliminate nothing. These tests are counted only once `k ≥ e + T_new`.
  - `_test_and_eliminate`: a Friedman test at `T_first`, then every `T_each` instances. If it is significant,
    Conover post-hoc tests compare each configuration with the best (lowest mean rank). Elite `j` is protected
    until `k ≥ e_j + T_new`.
  - `_select_elites`: the `min(N_surv, n_min)` survivors with the best mean rank become elites. Each keeps its
    merged `{(instance, seed): result}` history, and eq. 1 gives the weights.
- `IFRaceSamplingModel(space, rng, digits)`, created by `IFRace`. Each configuration carries its own
  sigmas and categorical probabilities, and children inherit their parent's.
  - `sample_initial`: an Owen-scrambled Sobol' sequence. Sigma starts at half the range (log range for log-scale
    parameters), and categorical probabilities start uniform.
  - `update(..., n_races)`: eq. 2 sigma shrink, eqs. 3–4 categorical update with `N_iter` = the current `L`
    (passed by `IFRace`, so the weight stays below 1 after `L` is extended), and the eq. 6 cap.
  - `sample`: eq. 1 parent choice, then a truncated normal. Integers are sampled on `[lb, ub+1)` centred on the
    elite's value `+0.5`, then floored; log-scale values (integers too) are sampled in log space. Reals (here and
    in `sample_initial`) go through `_round_real`: `digits` decimal places, or `digits` significant figures for
    log-scale ones, clipped to the bounds. If two candidates, or a candidate and an elite, are at distance 0
    (§3.3), it soft-restarts the parents of those candidates (not an elite a candidate matched) and resamples,
    at most once.
- Read-only state:
  - `IFRace`: `L`, `n_min`, `elites`, `elite_weights`, `best_configuration`, `race_history`, `sampling_model`,
    `tuning_times`.
  - Model: `sigmas(id)`, `categorical_probabilities(id)` (copies), `parent_indices`, `soft_restarted_elites`,
    `categorical_update_weight`.
- **MPI.** Rank 0 runs the whole algorithm and owns `rng`. `_evaluate(jobs)` is the only code that communicates:
  - It broadcasts the `(config, instance, seed)` jobs and runs `jobs[rank::size]` on each rank.
  - It gathers `(result, history["timings"])` back into job order.
  - The other ranks sit in `_worker_loop` until `_stop_workers` sends `None`. This happens in a `finally` block,
    so an exception on rank 0 doesn't deadlock the workers.
  - Cached elite results never go to the workers.
- **Tuning time** (`tuning_times`), wall and CPU per race and in total, each as `solver`, `configurator`, `setup`,
  `io` and `total` (the columns of SAC's `training_times.json`, which also has `framework` and
  `problem_construction`; see "SAC training time"):
  - `solver` = Σ `core_time` over the runs executed in the race, summed over all ranks (cached elite results add 0).
  - `configurator` = rank 0's elapsed race time minus its time inside `_evaluate` (solver runs and MPI) and inside
    logging. That leaves sampling, tests, elimination, elite selection and bookkeeping.
  - `io` = rank 0's logging (`_logging_time`): `self._log` is wrapped in `_TimedCalls`, which times every logger
    call, message formatting included; the logger's construction (log directory and files) is timed too.
  - `setup` = rank 0's time in `tune` before the first race, minus its logging: resetting the state, the `L` and
    `n_min` defaults, the RNG (well under 1 ms). It and that span's io are charged to race 1; later races have
    `setup` 0. Imports, MPI start-up and building the config are before `tune` and in no bucket.
  - `total` = `solver + configurator` (setup and io are reported but not in total). Lines go to `tuning.log`;
    everything to `tuning_times.json`. Serial and `mpirun -n 2` give the same `solver` sums (per-process times
    are summed, not elapsed).
  - In no bucket: inside `_evaluate`, everything but the runs' `core_time` (solver and problem construction, the
    run loop, MPI communication and waiting); the logging after each race's end snapshot (its time and summary
    lines); after the last race the final log lines, `best_configuration.pkl`, `tuning_times.json`, the plot,
    `_stop_workers` and the final broadcast.
  - Files written before the rename (`results/tuning_results/basic_test/tuning_times.json`, `tuning.log`) have
    `tuner` instead of `configurator` and no `setup`/`io`; they are left as they are.
- **Logging** lives entirely in `_TuningLogger`, with one method per event and nothing on ranks other than 0.
  - Each run gets uniquely named loggers, and their handlers are closed at the end.
  - Per-run solver results go to the module logger at DEBUG level.
  - `plot_race_history` draws the plot on a bare `matplotlib.figure.Figure` (no pyplot), so it works whatever
    the backend. TkAgg segfaults here: Pillow 9.2.0's `_imagingtk` vs the uv Python's Tk 9.0. The pickle is
    saved before the plot is drawn.
- `config_template` is a `SolverConfig`. `create_config(c)` = `config_template.with_values(c without '_config_id')`,
  so tuned parameter names must be unique across `fixed_CPs` and `adapter_params`.
- Outputs (relative to CWD): `results/tuning_results/<identifier>/logs/{tuning,evaluations,races,elites,sampling}.log`,
  `candidate_trajectory.png`, `best_configuration.pkl` (`SolverConfig.to_dict()` of the best configuration) and
  `tuning_times.json`.

**Fidelity.** Checked against the paper (§3.2–3.4, Appendix A) and the irace 4.5.1 source. The deviations,
differences and unsupported features are also summarised in `src/edaptive/tuning/README.md`; keep the two in sync.
- These match both the paper and irace 4.5.1:
  - the `L` and `N_min` defaults, `B_j`, and eq. 5's denominator, including `nm`;
  - eqs. 1–4 and 6, with `N_iter` in eq. 3 being the current `L`, in `updateModel`'s order (scale, add, cap,
    renormalise); children inherit their parent's model after the update and any soft restart;
  - linear reals rounded (not truncated) to `digits` decimal places (Appendix A);
  - integer sampling on `[lb, ub+1)` centred on `value + 0.5`, floored and capped at `ub`, at init too;
  - the truncated normal (same distribution as irace's `rtnorm`);
  - the soft-restart distance (numerical values within `10^-digits` count as equal), the categorical and sigma
    resets, and the at-most-once rule;
  - `mu = T_first` and the other defaults (`T_each = 1`, `T_new = 1`, `T_max` = `elitistLimit` = 2, alpha 0.05);
  - the test schedule; the Friedman test with tie correction; the Conover post-hoc: scikit-posthocs 0.17's
    `posthoc_conover_friedman` p-values equal irace's critical-difference rule (checked numerically), two-sided
    against the best;
  - new `(instance, seed)` pairs from an endless stream of shuffled `I` with fresh seeds (Appendix A1); later
    races put `T_new` new instances first, then the past ones shuffled, then new ones; elites reuse cached results
    after the `T_new` new instances.
- Deliberate deviations:
  - **Sobol' initialisation.** A deviation from the paper (uniform sampling), but irace 4.5.1 does the same
    (`sampleSobol`, scrambled). irace also drops duplicate initial configurations and tops the sample up; edaptive
    doesn't.
  - **Log-scale parameters.** The paper has none. irace 4.x supports `log` for reals and integers with the same
    mechanics (Sobol' and sampling in log space, initial sigma half the log range, integers on
    `[log lb, log(ub+1))` centred on `log(value + 0.5)`). Differences from irace:
    - log-scale reals are rounded to `digits` significant figures (irace: decimal places). A fixed `1e-4` step
      would leave `[1e-4, 1e-3]` with only 10 values (up to 33% relative error near `1e-4`);
    - the soft-restart distance uses the log range (irace: the linear range);
    - a log-scale integer's sigma and its soft-restart cap use `log ub − log lb` (irace: `log(ub+1) − log lb`).
- Documented, not changed:
  - **`L` is extended whenever `B_used < B`.** The paper extends only when the budget is "enough for a new race";
    the `N_new <= 0` stop makes this equivalent in effect. irace 4.5.1 also extends whenever budget remains, but
    only when `L` is automatic: with a user-set `L` it stops.
- Differences from irace 4.5.1 (not resolved; Known issue 18), most consequential first. Where the paper is
  explicit, edaptive follows the paper.
  1. **Elite ranking and the best configuration.** `_select_elites`/`_select_best` rank survivors by mean rank
     over the current race only. irace's `overall_ranks` ranks first by the number of instances a configuration
     has results on (its whole history, elites' past instances included), then by rank sum on the shared
     instances; this realises §3.4's "the best configuration should be the one evaluated in the largest number of
     instances". The two differ when a race stops before every past instance has been replayed. irace's
     `extractElites` also drops duplicate elites.
  2. **End of the budget.** edaptive stops when `N_new <= 0`, and any remaining budget is unused. irace:
     - when `N_l ≤ N_min`, retries with `T_new = 0` (kept for the rest of the run), then with `mu = 1`;
     - stops if `N_l ≤ N_min` (not just `≤ N_elite`), or if `(N_l − N_elite)·mu + N_elite·min(T_new, mu)`
       exceeds `B_l`;
     - caps `N_l` at 1024 and floors `B_l`;
     - by default (`postselection`) spends the leftover budget on a post-selection race of each iteration's
       elites (not in the paper).
  3. **Soft-restart scope.** edaptive checks new–new and new–elite pairs and restarts only the parents of the new
     configurations involved (the paper's wording). irace checks every pair of race configurations (elite–elite
     too) and restarts every elite involved, including an elite that a new configuration matched.
  4. **`T_max` counting.** irace counts only tests after the first (`current_task > firstTest`); edaptive counts
     the first test in race 1 (and wherever `e + T_new ≤ T_first`), so race 1 can stop one instance earlier
     (after 6 instances rather than 7 with the defaults).
  5. **`e` in eq. 5.** irace uses the number of instances seen so far; edaptive the longest elite history.
     Usually equal.
  6. **Elite protection and the replay set.** irace protects an elite until its last cached instance has been
     replayed, and replays every past instance. edaptive protects elite `j` until `k ≥ e_j + T_new` (the paper)
     and replays the union of the current elites' histories. Identical when all elites share one history (the
     usual case).
  7. **Budget checks within a race.** irace checks only at test points after the first test; edaptive before every
     instance. Equivalent after the first test with `T_each = 1`.
  8. **Two survivors.** irace switches to the paired Wilcoxon test. edaptive would call `friedmanchisquare` with
     two groups, which raises; reachable only with `n_min = 1`.

## Config schema (`experiments/configs/*.json`) and `utils/experiment_utils.parse_config`

```json
{
  "identifier": "my_alg",
  "adapter": {                                   // omit for adapter-free solvers
    "eta":     {"tuned": true,  "type": "continuous", "lower": 1e-4, "upper": 0.2, "log_scale_tuning": true},
    "n_elites": {"tuned": true, "type": "integer",    "lower": 2,    "upper": 30},
    "copula":  {"tuned": false, "type": "categorical", "value": "None"},
    "elite_signal": {"tuned": false, "type": "categorical", "value": "fitness"}
  },
  "optimizer": {
    "fixed":   {"n_s": {"tuned": false, "type": "integer", "value": 30},
                "w":   {"tuned": true,  "type": "continuous", "lower": 0, "upper": 1}},
    "adapted": {"w": {"type": "continuous", "lower": 0, "upper": 1}, ...}   // CP space for the adapter
  }
}
```
`parse_config` returns `(SolverConfig, tuning_parameter_space)`: tuned entries become `None` placeholders; untuned
entries take `value`; `optimizer.adapted` becomes `adapted_CP_space` (with or without an `adapter` section; each
CP via `Parameter.from_config`, so integer and categorical (`classes`) adapted CPs are read).
`tuning_parameter_space` is `None` when nothing is tuned. Current configs: `basic.json` (static PSO, tunes w/c_1/c_2), `test.json` (BetaEDA-PSO, `elite_signal` `"fitness"`),
`sg_pso.json`, `sg_pso_per_dimension.json` (`"adapter"` section with `per_dimension` true; see "Solvers"), `tvac_pso.json` (no tuning; `tvac_pso.json` sets `V_max_fraction` 0.5), `sac_sapso.json` (no tuning; its
`"adapter"` section holds `SACSAPSO`'s own settings, see "SACSAPSO"), `r_umda.json` (RUMDA,
`n_values` 10, `elite_weighting` `"None"`, tunes `mu ∈ [1, 30]`), `r_pbil.json` (RPBIL, same, also tunes `rho ∈ [1e-3, 1]` on a log scale),
`r_cga.json` (RcGA, tunes `K ∈ [1, 1000]` on a log scale instead of `mu`), `emna_global.json` and
`emna_adaptive.json` (EMNAGlobal / EMNAAdaptive, tune `eta ∈ [1e-3, 1]` and `sigma_min ∈ [1e-3, 0.1]` on log scales and
`n_elites ∈ [2, 30]`), `bs_sapso.json` and `bs_sapso_published.json` (`BSSAPSO`; settings in the
`"adapter"` section, `update_freq` = the paper's `p + 1`; see "BSSAPSO"). `test2.json` is stale (uses `kappa_max` and categorical `n_elites`, which `BetaEDA` doesn't accept).

## Running things

Run from the **repo root**, since result paths are relative to CWD. Solver/optimizer/adapter are given as class names
and looked up in `edaptive/registry.py` (unknown names raise an error listing the valid ones). Register new classes
there. The old name `stability_guided_PSO` is still accepted as an alias.

```bash
# Tuning (MPI optional). Timed runs are pinned to P-cores (see "Timing", Pinning).
taskset -c 0,2,4,6,8,10,12,14 mpirun -n 8 --bind-to none python experiments/scripts/tune.py \
    --solver EDASolver --optimizer PSO --adapter BetaEDA \
    --config experiments/configs/test.json
python experiments/scripts/tune.py --solver BasicSolver --optimizer PSO --config experiments/configs/basic.json

# Experiments: uses results/tuning_results/<identifier>/best_configuration.pkl if present, else --config (neither: error).
# --problem_set evaluation (default, EVALUATION_SET) or training (TRAINING_SET)
taskset -c 0,2,4,6,8,10,12,14 mpirun -n 8 --bind-to none python experiments/scripts/execute.py \
    --solver EDASolver --optimizer PSO --adapter BetaEDA \
    --identifier testname --n_x 30 --max_iter 5000 --n_trials 50
python experiments/scripts/execute.py --solver StabilityGuidedPSO --identifier sg_pso \
    --config experiments/configs/sg_pso.json

# SAC-SAPSO: train in calypso (deletes calypso/data and calypso/log first), export, run
nohup taskset -c 2 python experiments/scripts/train_sac.py > results/train_sac_det.log 2>&1 &
(cd calypso && python -m scripts.rl.exportPolicy --exp vc_sac_j50)   # → results/sac_training/vc_sac_j50/
taskset -c 0,2,4,6,8,10,12,14 mpirun -n 8 --bind-to none python experiments/scripts/execute.py \
    --solver SACSAPSO --identifier sac_sapso \
    --config experiments/configs/sac_sapso.json --n_x 30 --max_iter 5000 --n_trials 50

# Evaluation-set selection: prints silhouette scores, cluster contents and the selected problems, then a t-SNE plot
python experiments/problem_selection/select_evaluation_problems.py
```
`execute.py` writes `results/experiment_results/<identifier>.pkl` as `{problem_name: {trial: history_dict}}`
(`history_dict["timings"]` as in "Timing"; `history_dict["seed"]` is the run's seed). Trial `j` of a problem uses
`utils/seeding.py: trial_seed(problem_name, n_x, j, base=--seed_base)` (default base 0): SeedSequence entropy
`[base, crc32(problem_name), n_x, trial]`, returned as a uint32 (so calypso's legacy `np.random.seed` accepts it
too). It is the same for every algorithm (paired comparisons per problem and trial) and doesn't depend on the
order of the problem lists. Problems need distinct seeds: with one shared seed list, PSO's initial swarm and
`r_1`/`r_2` are the same draws (in unit-box terms) on every problem, and solvers whose draw counts don't depend on
the problem (SACSAPSO's policy noise, `UniformRandomSolver`, `StabilityGuidedPSO`, `BasicSolver`, `TVACPSO`)
repeat their whole random sequence, so problems are not independent replicates.

### Environment setup
- Python **3.10** (TensorFlow 2.9 for calypso), `numpy<2`. Install with `pip install -e '.[dev]'` (`dev` adds ruff and pytest).
  `requirements.txt` pins `joblib==1.5.2` for scikit-learn: joblib ≥ 1.6 needs `cloudpickle>=3`, but calypso pins 2.1.0.
- Two environments share this folder:
  - **Host**: `venv/` in the repo, which is machine-specific (`.vscode/settings.json` hardcodes
    `/home/gary/Desktop/edaptive`). Never recreate or modify `venv/` from inside the dev container.
  - **Dev container** (config in `../.devcontainer/`, outside this repo): Python 3.10 comes from the devcontainers
    Python feature. The venv is at `/home/vscode/.venvs/edaptive` on a Docker volume that persists across rebuilds,
    and `post-create.sh` creates it and runs `pip install -e`. `remoteEnv` puts it first on `PATH` and sets
    `VIRTUAL_ENV`/`VENV_DIR`. OpenMPI is apt-installed for mpi4py.
- COCO: `scripts/setup_coco.sh` (installs into `$VENV_DIR`, defaulting to `venv/`; the venv must exist first;
  pinned commit `0a7b447f…`). It resets and rebuilds the shared `.coco/` checkout.
- calypso: `scripts/setup_calypso.sh` (clones `git@github.com:garysteyn/calypso-clean.git` into `./calypso`, **deletes any
  existing `./calypso` first**, applies `calypso-integration.patch`, installs requirements, patches tf_agents).
- `scratch/` holds manual driver scripts, not tests.

### Tests
`python -m pytest` from the repo root (about 30 s). `tests/characterisation/` pins seeded outputs of the current code
(not their correctness). `tests/core/`, `tests/optimizers/`, `tests/adapters/`, `tests/solvers/`, `tests/utils/` and `tests/tuning/` hold unit tests (R8b
grows these). `tests/tuning/test_ifrace_mpi.py` runs both tuning cases under `mpirun -n 2`
(`tests/tuning/mpi_case.py`) and requires exactly the serial reference. It is skipped without `mpirun`.
- Every solver (`BasicSolver`, `UniformRandomSolver`, `StabilityGuidedPSO` (original and `per_dimension`), `TVACPSO`, `SACSAPSO` (`tests/fixtures/`
  policy, `nt=10`, `V_max_fraction=1.0`), `EDASolver`+`BetaEDA` with each
  elite weighting, with `update_freq=5`, with the Gaussian copula, and with `elite_signal="improvement"`
  and `update_freq=5`; `EDASolver`+`RUMDA` (`n_values=5`, `mu=3`): plain, with `update_freq=5` +
  `elite_signal="improvement"`, and with one CP of each type (`w` categorical, `c_1` continuous, `c_2` integer);
  `EDASolver`+`RPBIL` (`mu=3`, `rho=0.3`) and `EDASolver`+`RcGA` (`K=10`), each plain and with `update_freq=5` +
  `elite_signal="improvement"`; RUMDA with `"log-rank"` and RPBIL with `"rank"` elite weighting; `EDASolver`+`EMNAGlobal` (`eta=0.3`,
  `sigma_min=0.01`, `n_elites=5`): plain, with `"log-rank"` weighting, and with `update_freq=5` +
  `elite_signal="improvement"`; `EDASolver`+`EMNAAdaptive` (same parameters): plain, with `"rank"` weighting,
  and with `update_freq=5` + `elite_signal="improvement"`; `BSSAPSO` (`update_freq=6`, i.e. `p = 5`,
  `n_e=10`, `n_e_min=2`, `V_max_fraction=1.0`), elitist and improvement) on Rosenbrock and GeneralizedEggCrate
  (`n_x=5`, `n_s=10`, 100 iterations). Pins the `f_best`/`prop_feasible`/`prop_stable` histories, final `X` and
  the full CP array (`optimizer._adaptable_CPs`, key `adaptable_CPs`), BetaEDA's `a`/`b` (and `R`), the multi-valued EDAs' `p`, the EMNA adapters' `mu`/`Sigma` (and EMNAAdaptive's archive
  size), BSSAPSO's `history["belief_space"]` arrays, and SACSAPSO's last action.
- Same seed reproduces; different seeds differ; no solver touches numpy's global RNG (its state is unchanged,
  and reseeding it doesn't change results).
- Two small seeded `IFRace.tune` runs (BasicSolver tuning w/c_1/c_2; EDASolver+BetaEDA tuning eta/rho_min/n_elites
  and the categorical elite_weighting) on 6 cheap ELA instances at `n_x=2`, `B=300`, 30 iterations per run. Pins
  `L`, the race history and the best configuration.

Comparison is exact (bit-for-bit). The reference was generated in the dev container; another numpy/scipy/libm
build (e.g. the host venv) may not match even when nothing is wrong. A behaviour-preserving change must pass
unchanged. A change meant to alter results regenerates the reference with
`python -m tests.characterisation.make_reference` and explains the difference in the commit message. If a refactor
changes how solvers or tuners are built, update `cases.py`, not the reference.

## calypso integration (Eschwege & Engelbrecht)

`calypso/` contains research code for two self-adaptive PSOs used as **comparison baselines**:
belief-space-guided SA-PSO (`scripts/pso/calypso.py`, run via `scripts.pso.execute`) and Soft Actor-Critic SA-PSO
(`scripts/rl/calypsoTrainSAC.py`, `calypsoEnv.py`, `softActorCritic.py`). Trainers, chosen with
`calypsoTrainSAC --trainer {original,det}` (default `det`, also in `CalypsoWrapper` and `train_sac.py`; recorded as `sacParams['trainer']`, and by
`exportPolicy` as `metadata['trainer']`, `'original'` for experiments without it):
- `softActorCritic.py` (`original`): the authors' trainer (the version behind the paper) plus the training-protocol
  changes below. Reverb replay buffer, so not deterministic (see "Deterministic trainer").
- `softActorCritic_det.py` (`det`): a copy of it that differs only in the replay buffer and its sampling
  (`git diff --no-index` between the two shows only that).

The patch:
- makes paths in `const.py` relative to the calypso root and creates output dirs;
- adds CLI args `--problems/--train-problems/--eval-problems` (dotted import paths to **edaptive problem classes**),
  `--dimensions`, `--N`, `--max-iter-cal`, `--runs`, `--seed`;
- makes calypso call edaptive problems directly (`loss = problem`, `lim = (problem.lower, problem.upper)`), so
  calypso must run inside the same venv with `edaptive` installed;
- adds TF determinism (`set_random_seed`, `enable_op_determinism`) and seeds the SAC agent;
- forwards `--max-iter-cal` to the env (`envParams["max_iter_cal"]`; before, episodes always ran `MAXITER_CAL = 5000`).

**SAC training protocol** (`calypsoTrainSAC` + `softActorCritic.fit`, same in `_det`), the SAC-SAPSO
configuration procedure:
- Precision: float64 throughout, as in edaptive. `CALYPSO`'s `dtype` defaults to `np.float64` (so also
  `scripts.pso.execute`/`BS_PSO`); `calypsoEnv.dtype = np.float64` sets its PSO and all its specs (observation,
  action, reward, discount; it overrides `reward_spec`/`discount_spec`/`time_step_spec` and builds its `TimeStep`s
  itself, since tf-agents' `restart`/`transition`/`termination` and `time_step_spec` make float32 rewards and
  discounts). The trainer takes its time-step spec from the env (`spec_utils.get_tensor_specs` would make it
  float32), builds the actor with `dtype=tf.float64`, and `calypsoTrainSAC` sets
  `tf.keras.backend.set_floatx('float64')` (critic and projection layers), so networks, losses and the saved
  policy are float64. This relies on `scripts/patch_tf_agents.py`.
- Discount: a property of the authors' implementation, kept in both trainers. The env's MID time steps carry
  `discount = gamma` and the SAC agent multiplies by its own `gamma` again (`td_target = r + gamma·discount·Q'`),
  so with the configured `gamma = 0.99` the effective per-step discount is 0.99² ≈ 0.98 (LAST steps: 0).
- Replay items: the observer writes `[traj_t, traj_{t+1}]` pairs within one episode (Reverb
  `sequence_length = 2`, `stride = 1`; the cache is dropped after the boundary trajectory LAST → FIRST), so an
  episode of `T` transitions (`T = max_iter_cal/j`) gives `T` items, the last ending in its boundary trajectory,
  and no item spans two episodes. tf-agents 0.13's SAC loss does not mask any step type (`to_transition` takes
  reward/discount from the first trajectory and only the observation from the second), so a cross-episode
  window would be a made-up transition. Capacity `replay_buffer_capacity_steps = 50000` items, FIFO eviction,
  uniform sampling with replacement, batches `[n, 2, …]`.
- `--budget-runs B` (budget in PSO runs = episodes). With `F` functions, `ics` initial-collect passes and validation
  every `ei` passes, it trains `C = max{c : F·ics + F·c + F·ceil(c/ei) ≤ B}` collect passes (B = 2000, F = 24,
  ics = 5, ei = 10 → C = 70, 1968 runs). Initial collect runs `F·ics` episodes (`episodes_per_run`). Training stops
  once `F·C` collect episodes have completed; `--i` (SAC collect steps) is only a safety cap, and the log says which
  stopped it. `--resume` with `--budget-runs` raises.
- Runs are counted in the env (`startedRuns`): an episode counts at its first `_step`. Resets that only build the
  initial swarm (each `Actor` constructor resets its env; the driver ends an episode run on the reset after the
  last episode) are counted in `resets` only. The collect actor's constructor reset skips one run index, so the
  collect function order is rotated by one.
- Validation: `--eval-problems` must equal `--train-problems` and `--nef` must be 1. The eval env's seeds are
  `seed + --eval-seed-offset` (default 1 000 000) `+ r`; before every validation `envEval.run = -1` and
  `eval_actor.reset()`, so every validation replays the same `F` instances (function `r % F`). Validation runs every
  `F·ei` completed collect episodes and after the last one.
- At every validation: `PolicySaver(agent.policy)` → `model/policies/validated/step_<step>`, and one row per episode
  appended to `validation_results.csv` (`step,function,seed,f_final`, `f_final` = the episode's raw final gbest).
  No other save selects a policy (the `PolicySavedModelTrigger` checkpoints every `psi` passes remain).
- Selection (`scripts/rl/selectPolicy.py`, also a CLI: `python -m scripts.rl.selectPolicy --exp <exp>`): rank the
  checkpoints within each instance (`rankdata`, average ties, lower is better), lowest mean rank wins, exact ties go
  to the later checkpoint. GBN/`funcRanges` play no part.
- Outputs in `data/<exp>/`: `validation_results.csv`, `selected_policy.json` (`step, path, mean_rank, n_checkpoints,
  n_instances`), `budget.json` (`B, initial_collect_runs, collect_runs, validation_runs, total_runs, C,
  n_validations`, plus `completed_collect_episodes`, `stopped_by`; asserts `total_runs ≤ B`), `training_times.json`
  and `training_runs.csv` (see "SAC training time").
- `CalypsoWrapper(..., budget_runs=None, eval_seed_offset=None, trainer="det")` passes them through.
  `experiments/scripts/train_sac.py` holds the agreed settings (`TRAINING_SET`, `B = 2000`, seed 123, `det`;
  experiment name `vc_sac_j50`). It passes no `--dsoff`, so training uses tf-agents' distribution strategy.
- Measured on the dev container with `det`, single-threaded (Rosenbrock, Qing, BBOB_FID17_IID2, 30-D, 5000
  iterations, no `--dsoff`; all buckets): ≈ 1.0 s per initial-collect episode, ≈ 3.5 s per collect episode (100
  learner steps at `n = 256`, ≈ 24 ms each), ≈ 0.9 s per validation episode, so ≈ 1.7 h wall for the 1968 runs
  (120 + 1680 + 168 episodes), of which ≈ 1.6 h is total (solver + configurator). Those 3 functions are a third
  BBOB (the training set: 4 of 24), and the others' evaluation costs differ, so this is an estimate.
- **SAC training time** (`scripts/tools/timing.py`, the det trainer). Same rule as I/F-race's tuning time:
  `total` counts only the work a minimal standalone implementation of the method would do. One `BucketTimer`
  (`TIMER`) keeps a stack of buckets, so entering a bucket pauses the enclosing one and no time is counted twice;
  the base bucket is `setup` until the training loop starts and `configurator` after that. Buckets:
  - `solver`: `calypsoEnv.reset`/`step` (overridden, so automatic resets are covered: initial swarm,
    `calypso.iter`, observation, reward) and the policy's `action` calls (`timePolicyAction`);
  - `configurator`: learner steps (with the replay sample, drawn inside the learner's graph), `PairObserver`
    adds, validation and budget bookkeeping, `selectPolicy`, the training loop;
  - `setup`: from the import of `scripts.tools.timing` (top of `calypsoTrainSAC`) to the training loop, including
    TF/agent/actor/learner construction, but not the initial-collect episodes; also the first call of the collect
    policy, the eval policy and `Learner.run` (graph tracing; this moves one action each and one learner step);
  - `io`: `pl`, `wpkl`, `wjson` (timed in `scripts/tools/utils.py`), `calypso.save`, Actor summaries, learner
    triggers and the `PolicySavedModelTrigger` constructor (it saves the initial policies), `PolicySaver`,
    checkpoints, the CSV, plots, the `scripts/` copy and the `funcRanges` save (moved before the report);
  - `framework`: tf-agents driver glue (`Actor.run`/`reset` outside env and policy, step-type checks), the
    Actor's metric observers, `cumulative_gbn` and the pandas logging bookkeeping (GBN, `funcRanges`, `perf*`);
  - `problem_construction`: `funcClass(D)` in each reset (also reset_only ones).

  `total = solver + configurator`; setup, io, framework and problem_construction are reported but not in total.
  `training_times.json`: `intervals` (one per validation, ending with it, plus a last one for budget, selection
  and cleanup; each with wall/cpu of every bucket and `total`), `total` (same keys, whole run), `breakdown`
  (`{bucket: {part: times}}`), `process` (the process's own wall since its start (`/proc/self/stat`) and CPU
  (`getrusage`), `accounted` = setup + io + framework + problem_construction + total, and `gap`), `threads`
  (`threadSettings` plus `cpu_per_thread`), `trainer`, `instrumentation`. The gap is ≈ 15 ms (interpreter start
  before the timer and the final JSON write). `training_runs.csv`: one row per reset (`env, run, function, seed,
  phase, steps, solver_{wall,cpu}, problem_construction_{wall,cpu}`); phase is `initial_collect`, `collect`,
  `validation`, or `reset_only` for a reset that ran no PSO iteration (each Actor's constructor reset, the reset
  after an Actor's last episode, `eval_actor.reset()`). A run's solver time includes its policy actions, including
  the action on its LAST time step, whose step only resets. With `--trainer original` only the env, the policy
  and io are instrumented (everything else lands in configurator; `instrumentation` says so).
  Plumbing that can't be separated from the fundamental work, and where it lands:
  - configurator (learner): `MirroredStrategy` overhead, the distributed dataset and the in-graph learner
    summaries (every 1000 steps);
  - solver: numpy↔tensor conversion and nest handling in `PyTFEagerPolicy.action`, tf-agents'
    `PyEnvironment.step`/`reset` wrapper, calypso's run-loop overhead (history lists `P`/`V`/`L`, and
    `storeMetrics`, which computes the observation's infeasible/stable proportions together with logging-only
    metrics such as diversity), the `startedRuns` counter, reset_only swarms, and the LAST-step action;
  - configurator (replay add): the numpy stacking of trajectory pairs in `PairObserver`;
  - setup: one action per traced policy and one learner step (first calls).
  `scratch/sac_equivalent_solver_time.py --runs <training_runs.csv> --timings <execute.py pkl> [--times
  <training_times.json>]` (the exported copies in `results/sac_training/<exp>/`, since the wrapper deletes
  `calypso/data`; `--times` defaults to the file next to `--runs`) reports, per phase and function, calypso's raw
  solver time next to the edaptive equivalent: Σ over the non-reset_only training runs of edaptive's mean per-run
  `core_time` for that function without `_load_policy`, from `execute.py --solver SACSAPSO --problem_set training`
  (n_x 30, 5000 iterations, n_s 30). It also prints the training's cost per clock (calypso solver, equivalent
  solver, configurator, total as measured, total with the equivalent solver; setup, io, framework and
  problem_construction listed as excluded) and writes all tables to `results/sac_training/<exp>/equivalent_cost.json`.
  In the 9-run timing sample calypso's solver time was ≈ 1.18× the equivalent (≈ 1.4× on Rosenbrock/Qing, 0.93×
  on BBOB_FID17_IID2, where calypso skips infeasible particles' evaluations). For the det `vc_sac_j50` training
  (CPU): calypso solver 1502.9 s, equivalent 1083.1 s (1.39×; 1.14–1.53× per function), configurator 3929.0 s,
  total 5431.9 s measured and 5012.1 s with the equivalent solver.
  The equivalent figure is compared with I/F-race's solver time, so the `execute.py` timing run must use the same
  number of MPI ranks as the I/F-race tunings, on the same machine (per-run times depend on how many processes
  share the CPU). `tuning.log` records it ("Number of MPI processes"): 8 so far (`basic_test`, 2026-11-09). The dev
  container's CPU is an i7-12700 (8 P-cores with 2 threads each, 4 E-cores; 20 logical CPUs), so which cores the
  ranks get also affects per-run times; both runs are pinned to the same P-core threads (see "Timing", Pinning).
  The checks that the instrumentation leaves det results unchanged (smoke trainings, bit-identical validation
  results and validated policies) and the 9-run timing sample are in
  `results/sac_trainer_comparison/instrumentation_check/` (README there).
- **Deterministic trainer** (`--trainer det`). The original is non-deterministic: Reverb's `Uniform` selector
  uses its own unseeded RNG, and which items exist when a batch is drawn depends on thread timing (asynchronous
  item writes, Reverb in-flight samples, `.prefetch(50)`, and the `MirroredStrategy`'s per-replica prefetch
  buffer). `softActorCritic_det.py` instead:
  - stores the same pair items in a `TFUniformReplayBuffer` (`PairObserver`, same capacity in items, FIFO);
  - samples batch `k` (learner step `k`) with `tf.random.stateless_uniform(seed=[seed, k])` over the stored
    items, reading rows through `readItems` (private `_data_table`, asserts tf-agents 0.13.0);
  - samples synchronously: no `.prefetch`, deterministic `tf.data` options (no autotune, no default
    optimisations), and `Learner(experience_dataset_options=InputOptions(experimental_per_replica_buffer_size=0))`;
    with the default buffer the strategy prefetches 1–2 batches, timing-dependently;
  - leaves the buffer out of its checkpointers (the original's Reverb buffer holds no TF variables, so its
    checkpoints save nothing of it either).

  Fresher data: the original's learner may train on a batch drawn up to about 55 batches earlier (measured with
  one item added per step: Reverb `table_size` lag median 55), before the latest transitions were inserted, by a
  timing-dependent amount; det's learner step `k` samples from every transition collected before it, including
  the latest. That is the only intended difference in what the learner sees.
  Checks (`scratch/`): `sac_replay_buffer_check.py` (buffer level: same items as Reverb in the same order, with
  and without eviction; no stored or sampled item spans episodes, whereas a raw 2-step window over trajectories
  does at every boundary; same shapes; uniform sampling, homogeneous with Reverb; seeding; no prefetch under
  `MirroredStrategy`) and `sac_trainer_comparison.py` (`determinism`: two det smoke trainings with one seed give
  identical `validation_results.csv` and validated policies; `train`/`evaluate`: original vs det at reduced
  scale). Outputs in `results/sac_trainer_comparison/`. At reduced scale (6 training functions incl. one BBOB,
  30-D, 1000 iterations, B = 480, 5 training seeds per trainer) a repeated det seed reproduced every validation
  result and validated policy bit for bit (the original's repeat differed in all 42 validation rows), and no
  difference between the trainers was found (two-sided MWU, 5 vs 5: validation mean rank at each of the 7
  checkpoints p ≥ 0.17; selected policies on fresh seeds of the training functions, overall p = 0.84, per function
  Holm p = 1). With 5 vs 5 the smallest possible p is 0.0079, so this only rules out large differences.
- **Export** (`scripts/rl/exportPolicy.py --exp <exp> [--out <dir>] [--step <step>]`, default step from
  `selected_policy.json`, default `<dir>` = `../results/sac_training/<exp>/` in edaptive's gitignored `results/`):
  writes `policy.npz` (format in "SACSAPSO", `policy_type "stochastic"`, `dtype` from the saved actor's variables
  and the observation of its `action` signatures, which must agree), copies `selected_policy.json`,
  `budget.json`, `training_times.json`, `training_runs.csv`, `validation_results.csv` (those that exist) and the
  exported SavedModel (as `saved_policy/`),
  and writes `export_checks.json`. It fails loudly
  unless (1) the saved actor variables have the assumed names/shapes (2 hidden Dense + projection), (2) the numpy
  forward pass matches the rebuilt tf-agents network within 1e-5 on 1000 random observations, and (3) per-dimension
  two-sample KS tests of 5000 actions from the saved policy's `action` vs the numpy sampler, on 20 observations,
  all have `p ≥ 1e-3/60`. It imports edaptive's `sac_sapso` functions, so it checks the solver's own code.

The edaptive wrappers (`BS_PSO.run()`, `CalypsoWrapper.train()`) build the CLI, write a **placeholder**
`misc/pkl/funcRanges.pkl` (low=inf, high=-inf, delta=NaN, so calypso's normalised "GBN" printouts are meaningless),
**delete `calypso/data` and `calypso/log`**, then `subprocess.run(..., cwd=calypso_root)`. Results stay in calypso's
own output dirs, and runs aren't safe to execute concurrently. To change calypso behaviour, edit the patched clone and
regenerate `scripts/calypso-integration.patch`. New files must be marked intent-to-add first, the binary
`funcRanges.pkl` is left out (the wrappers overwrite it), and `-C` lets git store a new file that is similar
enough to a modified one as a copy (`git apply` handles it):
`git -C calypso add -N <new files> && git -C calypso diff -C -- . ':!misc/pkl/funcRanges.pkl' > scripts/calypso-integration.patch`.
Training also rewrites `misc/pkl/funcRanges.pkl` (and `funcRangesPrev.pkl`) on exit. The env reads it at start and
needs every function in its index; it affects only the GBN logging (rewards are `relativeReward`). Trainings with
distinct experiment names (`--text`) can run concurrently by calling `calypsoTrainSAC` directly (as
`scratch/sac_trainer_comparison.py` does), not through the wrappers.

## Conventions

- Notation/variable names follow PSO/EC literature: `CP` control parameter (adaptable CPs: see "Optimizer"), `n_s`,
  `n_x`, `X`, `V`, `Y`, `Y_hat`,
  `f_*` fitness, `w`, `c_1`, `c_2`, `eta`, `kappa`, `rho`, `I` instances, `B` budget, `L` races.
- Minimisation everywhere.
- Constructors take explicit keyword arguments that are spread from config dicts (`**(a | b | c)`), so
  **dict keys must exactly match `initialize()` parameter names**.
- All randomness should flow through the single `np.random.Generator` created by the solver from `rnd_seed`.
- Numpy-vectorised over the population; avoid per-particle Python loops.
- Formatting/linting: ruff, configured in `pyproject.toml` (line length 88, target py310). Run `ruff format .` and
  `ruff check .` from the repo root. Rules: `E, W, F, I, N, B`, with `N802/N803/N806/N815/N816` ignored so
  literature notation (`X`, `Y_hat`, `B`, `L`, `T_first`, …) stays. Per-file ignores: `N801` in `problems/`
  (class names such as `BBOB_FID2_IID1` are keys in result pickles and calypso's dotted paths) and `E741` in
  `ifrace.py` (the paper's race index `l`). `*.md` files, `scratch/`, `calypso/`, `.coco/` and `venv/` are excluded.
  `ruff format --check .` and `ruff check .` both pass; keep it that way. Otherwise snake_case, with some
  descriptive comments.
  Formatting-only commits are listed in `.git-blame-ignore-revs` (enable locally with
  `git config blame.ignoreRevsFile .git-blame-ignore-revs`). Add any future formatting-only commit there.
- The author plans substantial refactoring, so check intent with the user before large structural changes.

## Roadmap (planned improvements)

Agreed with the author. Implement each item as its own task and confirm the design before any structural change.
Decisions already made:
- **Naming:** use descriptive words. `n_x` means the problem dimension only.
- **Plurals:** a name is plural wherever it refers to more than one thing. That covers arrays of values (`CPs`,
  `elite_CPs`, `CP_lbs`) and counts (`n_CPs`, `n_elites`). A qualifier stays singular (`CP_space`,
  `adaptable_CP_names`). Exceptions are literature symbols: `n_s`, `n_x`, BS-SAPSO's `n_e`/`n_e_min`, and the irace paper's `N_param`,
  `N_elite`, `N_new`, `N_l`.
- **PEP 8:** enforce it with ruff, but keep literature notation (`X`, `Y_hat`, `B`, `L`, `T_first`, …) by exempting
  the naming rules.
- **I/F-race fidelity:** follow the original elitist irace (López-Ibáñez et al. 2016 / the irace R package).
  Deliberate deviations: Sobol' initialisation (from the paper; irace 4.5.1 does the same) and log-scale
  parameter handling (from the paper; irace 4.x has it too, but edaptive rounds to significant figures and
  measures soft-restart distance in log space). Conditional parameters, forbidden configurations, capping, recovery files and other irace extras
  are out of scope.

Suggested order (each step is checked against the R8a reference results):
1. R7a: ruff config, `dev` extra, one formatting-only commit. Later diffs then show only real changes.
2. R8a: characterisation tests (done; see "Tests"). They protect all later steps.
3. Known issue 1 (seeded copula RNG; done, copula runs are now pinned). This changed copula results.
4. R2 (done): `adaptable_CPs`, name-based CP mapping, plurals. Only `BasicSolver`'s pinned `adaptable_CPs` changed
   shape (`(1, 3)` → `(n_s, 3)`, same values).
5. R3 (done): `SolverConfig`, shared `BaseSolver` construction/run loop. Results unchanged.
6. R5a–d (done): per-component wall/CPU timings, see "Timing". Results unchanged.
7. R4 phase 1 (done): pure restructuring and the fidelity audit. Results unchanged.
8. R5e (done): tuning time (per-process times summed). Results unchanged.
9. R4 phase 2 (done): fidelity fixes from the audit, one behaviour change per commit, each with its difference
   from the reference explained.
10. R7b (done): the code passes `ruff check`.

R8b is not a separate step: add each component's unit tests in the step that touches it.

**SAC trainer**. `det` is the default trainer (reproducible, serial, and no difference from `original` was found;
see "Deterministic trainer").
- [ ] Retrain the deployed policy (`vc_sac_j50`, trained with `original`) with `det`, export it and rerun the
  equivalence check. The `original` run is backed up in `results/backups/vc_sac_j50_original_trainer/`
  (`calypso_data/`, `calypso_log/`, `calypso_misc_pkl/` and `results_sac_training/`).

**R8b Unit tests** (pytest, `tests/` mirroring `src/edaptive/`; R8a, the characterisation tests, is done).
- [ ] (b) Unit tests: `Parameter`/`ParameterSpace` validation; `parse_config`; `BenchmarkProblem` batching and
  NaN/inf mapping; PSO shapes, feasibility-gated pbest/gbest and the stability criterion; `BetaEDA` (uniform init,
  moment fit recovers a known Beta, `rho_min` floor, bounds, seeded copula);
  IFRace pieces (N_l/budget formulas, elite selection, sampling bounds including log scale, soft restart).
  Skip COCO/opfunu tests if they aren't installed. Add an optional `mpirun -n 2` test that must equal the serial run.

## Known issues / things to verify (found by reading the code, not yet confirmed or fixed)

6. `UniformRandomAdapter`/`BetaEDA` assume continuous CPs (the multi-valued EDAs support integer and categorical
   ones).
8. PSO history keys `velocities`/`diversity` are only populated at initialisation.
9. Empty placeholder: `problems/misc_problems.py`.
10. Git: branches `main` and `develop` (also on origin).
15. calypso skips evaluating infeasible particles (no effect on trajectories). Its solver time in
    `training_runs.csv` therefore reflects fewer evaluations than edaptive's; `sac_equivalent_solver_time.py` uses
    edaptive's cost model.
16. `BBOBProblem` builds a full `cocoex.Suite` per instance (≈ 0.61 s at 30-D, against µs for the hand-written
    problems). Neither method's configuration cost counts it (I/F-race constructs problems outside `core_time`;
    SAC training reports it as `problem_construction`), but it slows every BBOB run.
18. **I/F-race differs from irace 4.5.1** in elite ranking, end-of-budget handling (fallbacks, stricter stops,
    post-selection race) and soft-restart scope, plus minor points; see "Tuning: elitist I/F-race", Fidelity.
    Decide per item whether to follow irace or keep the paper's reading.
17. **BBOB_FID17_IID2 shift between BSSAPSO and calypso: treated as chance (investigation closed).** In the
    equivalence checks BSSAPSO's final gbest median was slightly above calypso's (improvement, `update_freq` 201;
    6 seed bases, 180 runs per side: 24.46 vs 24.01, p = 0.0003, biased by the two bases that raised it; the 4
    others alone: 24.38 vs 24.12, p = 0.047). Checks: the problem is built and evaluated identically on both sides;
    the PSO core with fixed CPs agrees (p = 0.62); with calypso's own draws BSSAPSO's improvement runs are
    bit-identical to calypso's. A generator check fixed in advance (`scratch/bs_sapso_generator_check.py`; seed bases
    12–15 million, 500 runs per arm; rule: generator effect if BSSAPSO-MT19937 vs BSSAPSO-PCG64 has p < 0.01)
    gave medians calypso 24.28, BSSAPSO-MT19937 24.27, BSSAPSO-PCG64 24.17; p = 0.74, 0.24 and 0.40 (deciding
    pair). No generator effect, and no shift in fresh seeds. Scripts: `scratch/bs_sapso_bbob_trajectories.py`,
    `bs_sapso_bbob_seed_bases.py`, `bs_sapso_replay.py`, `bs_sapso_generator_check.py`; outputs in
    `results/bs_sapso_equivalence_seed7000000/`.
14. **Revisit: what an adapter does when fewer particles are feasible than it wants elites.** PSO has no position
    boundary handling, so often only a few particles are inside the bounds (with `n_s = 30`, `n_x = 10`: about 3–5
    under r-UMDA, 14–26 under r-PBIL). The adapters only rank feasible particles (the `BSSAPSO` solver doesn't; see C).
    Three strategies:
    - **A, skip:** no update unless at least `mu` (`n_elites`) particles are feasible. Keeps the selection size
      fixed, as the EDA papers assume (it sets the update step and, for r-UMDA, the genetic-drift bound), but large
      `mu` switches the adapter off: with `mu ≥ 15` r-UMDA updated in about 0% of iterations.
    - **B, shrink (current: `BetaEDA`, `RUMDA`, `RPBIL`, the EMNA adapters; `RcGA` needs 2 anyway):** select all feasible particles
      when fewer than `mu` are feasible. `BetaEDA` updates when at least 2 are feasible (its variance and copula
      fits need 2); `RUMDA`/`RPBIL` when at least 1 is (their update is defined for one elite). Never stalls, but
      the effective selection size, and so the step size, varies between updates. Whenever `≤ mu` particles are
      feasible, selection uses feasibility only, not fitness.
    - **C, feasible first:** rank all particles, feasible ones first (each group by score), and always take `mu`
      (Deb's feasibility rule). Fixed `mu` and `λ = n_s`, but infeasible particles' CPs become elites.
      `BSSAPSO` is the exception: it uses a variant of C, with all infeasible particles tied at `+inf` (by
      index, not by score). That is calypso's behaviour, a property of the BS-SAPSO baseline rather than our
      choice, so it stays (see "BSSAPSO").

    A seeded comparison for r-UMDA and r-PBIL (B with at least `min(2, mu)` feasible; 26 ELA problems, `n_x = 10`, `n_s = 30`, 1000 iterations,
    `n_values = 10`, `rho = 0.1`, `mu ∈ {2, 5, 10, 20}`, 15 seeds, fitness signal, `update_freq = 1`):
    - C was worst or tied-worst almost everywhere. For r-UMDA it is a feedback loop: up to 92% of elites were
      infeasible, and feasible particles fell to about 1.6 of 30.
    - B was best for r-PBIL (the top three of all 24 configurations); A stalls there at `mu = 20`.
    - A was best for r-UMDA. This is probably confounded: `EDASolver` resamples the CPs only when the model updates,
      so a skipped update also keeps each particle's CPs longer, and r-UMDA's full refit from a few elites is noisy.
      r-UMDA with A at `mu = 20` (never updates; CPs sampled once) still beat CPs redrawn uniformly every iteration.
    - Every strategy at its best `mu` beat uniformly random CPs on 25–26 of the 26 problems.

    To do:
    - implement A, B and C as an option for both `BetaEDA` and the multi-valued EDAs, and compare them;
    - separate the strategy from the resampling frequency (e.g. B with `update_freq ∈ {5, 10}` for r-UMDA);
    - cover more dimensions, budgets and the `"improvement"` signal.
