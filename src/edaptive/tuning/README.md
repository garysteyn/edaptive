# Tuning: elitist I/F-race

`ifrace.py` implements the elitist iterated F-race of

> M. López-Ibáñez, J. Dubois-Lacoste, L. Pérez Cáceres, M. Birattari, T. Stützle,
> "The irace package: Iterated racing for automatic algorithm configuration",
> *Operations Research Perspectives* 3 (2016) 43–58.

Section and equation numbers in the code's docstrings refer to this paper. The implementation follows the paper
except for the deviations listed below. It has also been compared with the irace R package, version 4.5.1; the
differences from it are listed separately.

## Intentional deviations

1. **Sobol' initialisation.** The first race samples an Owen-scrambled Sobol' sequence instead of uniform random
   points, so the initial configurations cover the parameter space more evenly. This deviates from the paper, but
   irace 4.5.1 does the same. irace also drops duplicate initial configurations and tops the sample up; this
   implementation doesn't.

2. **Log-scale parameters.** Numerical parameters flagged `log_scale_tuning` are handled in log space throughout:
   - initial values are spread uniformly in log space;
   - the initial standard deviation is half the log range, and sampling uses a truncated normal in log space;
   - the soft-restart distance and the sigma reset use the log range;
   - log-scale integers are sampled on `[log lb, log(ub + 1))`, centred on `log(value + 0.5)`, and floored.
     This is the log-space form of the paper's endpoint-unbiased integer scheme (§3.2, footnote 2);
   - log-scale reals are rounded to `digits` **significant figures** instead of `digits` decimal places. A fixed
     step of `10^-digits` would leave a range such as `[1e-4, 1e-3]` with only 10 distinct values (up to 33%
     relative error near `1e-4`). Significant figures keep the same relative precision in every decade.

   A log-scale parameter must have a positive lower bound.

   The paper has no log-scale parameters. irace 4.x does (`log` for reals and integers), with the same sampling
   mechanics. It differs in three points: it rounds log-scale reals to decimal places; its soft-restart distance
   uses the linear range; and a log-scale integer's standard deviation (and its soft-restart cap) is based on
   `log(ub + 1) − log lb` rather than `log ub − log lb`.

3. **When the number of races is extended.** The paper adds a race only when the remaining budget is "enough for
   a new race". Here a race is added whenever budget remains. The next race stops at once if it can't sample a new
   configuration (`N_new <= 0`), so the two rules have the same effect. irace 4.5.1 also extends whenever budget
   remains, but only when the number of races is automatic; with a user-set number it stops.

Linear-scale reals are rounded to `digits` decimal places, as in the paper (Appendix A) and irace.

## Differences from irace 4.5.1

Not resolved yet. Where the paper is explicit, this implementation follows the paper. Most consequential first.
File and line references are to the `R/` directory of the irace 4.5.1 source package (`irace_4.5.1.tar.gz`).

1. **Elite ranking and the best configuration.** Survivors are ranked by mean rank over the current race only.
   irace ranks first by the number of instances a configuration has results on (its whole history), then by rank
   sum on the shared instances, and removes duplicate elites. The two differ when a race stops before every
   past instance has been replayed.
   (irace: `overall_ranks`, `race.R:566`, called at `race.R:1228`; duplicates removed in `extractElites`,
   `irace.R:429`.)
2. **End of the budget.** Tuning stops when `N_new <= 0`, leaving any remaining budget unused. irace first retries
   with `T_new = 0`, then with `mu = 1`; stops if `N_l <= N_min` or if it can't afford to take every
   configuration to its first test; caps `N_l` at 1024 and floors the race budget; and by default spends the
   leftover budget on a post-selection race of each iteration's elites.
   (irace: retries `irace.R:943–958`; stops `irace.R:990`, `irace.R:1006` and `irace.R:1018`; 1024 cap
   `irace.R:214`; floor `irace.R:208`; post-selection `irace.R:673`.)
3. **Soft-restart scope.** Only new–new and new–elite pairs are checked, and only the parents of the new
   configurations involved are restarted (the paper's wording). irace checks every pair (elite–elite too) and
   restarts every elite involved, including an elite that a new configuration matched.
   (irace: `similarConfigurations`, `irace.R:103`, called on elites plus new configurations at `irace.R:1104`;
   `restartModel`, `model.R:130`, which maps only new configurations to their parents at `model.R:140`.)
4. **`T_max` counting.** irace doesn't count the first test; here it is counted in the first race, which can
   therefore stop one instance earlier.
   (irace: `race.R:1188–1189`, `current_task > firstTest`.)
5. **`e` in eq. 5.** irace uses the number of instances seen so far; here the longest elite history. Usually equal.
   (irace: `nOldInstances = nrow(iraceResults$experiments)`, `irace.R:940`; used at `irace.R:221`.)
6. **Elite protection and the replay set.** irace protects an elite until its last cached instance has been
   replayed and replays every past instance; here elite `j` is protected until `k >= e_j + T_new` (the paper) and
   the union of the elites' histories is replayed. Identical when all elites share one history.
   (irace: protection counter `race.R:837`, decremented by `update_is_elite`, `race.R:593`, applied at
   `race.R:1134`; replay of all past instances `race_state.R:271`.)
7. **Budget checks within a race.** irace checks only at test points after the first test; here before every
   instance. Equivalent after the first test with `T_each = 1`.
   (irace: `race.R:910–911`.)
8. **Two survivors.** irace switches to the paired Wilcoxon test; here the Friedman test would raise. Reachable
   only with `n_min = 1`.
   (irace: `aux_friedman`, `race.R:183`; Friedman only with more than two survivors at `race.R:186`, Wilcoxon at
   `race.R:211`.)

## Not supported

- **Conditional parameters.** Every parameter is always active. There are no parameters that are enabled only
  for certain values of another parameter, so the distance and sampling rules for disabled parameters (§3.2–3.3)
  don't apply.
- Forbidden configurations, capping, and recovery files.
