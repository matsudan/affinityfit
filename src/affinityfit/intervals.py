"""Confidence-interval strategies: asymptotic, profile, and bootstrap.

Each strategy answers a different question about the same fitted problem.

`asymptotic`
    Reads the curvature of the sum-of-squares surface off the covariance matrix at
    the optimum. Cheap, but it assumes a symmetric interval and a surface that
    closes; when a parameter is not identifiable the standard error diverges.

`profile`
    Pins the parameter at a series of values, refits everything else at each of them,
    and looks for where the residual sum of squares rises significantly above its
    minimum (an F-test). This measures the surface instead of approximating it, so
    the interval may be asymmetric and one side may be reported as undetermined,
    which is how a one-sided limit such as "Kd > 1.6" arises.

`bootstrap`
    Resamples the data and refits, giving the distribution of the estimate without
    assuming a shape for it. This matches how errors are usually reported in this
    field, from repeated experiments. With replicate measurements the resampling is
    over replicates and the limits are percentiles of the refitted values; without
    them it falls back to resampling residuals, and each resample is studentised.

Every strategy operates on a `FittedProblem`, the structural interface a fitted
optimisation problem must offer; it names what these strategies read from that
problem without depending on the concrete class that builds it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from affinityfit.models import Model
from affinityfit.uncertainty import (
    _LOG_PARAMETER_LIMIT,
    MIN_BOOTSTRAP_SAMPLES,
    SEARCH_SPAN,
    Interval,
    Method,
)


class _FittedDataset(Protocol):
    """The parts of a dataset these strategies read."""

    @property
    def conc(self) -> NDArray[np.float64]: ...

    @property
    def replicates(self) -> NDArray[np.float64] | None: ...

    @property
    def observed(self) -> NDArray[np.float64]: ...


class FittedProblem(Protocol):
    """Structural interface a fitted optimisation problem must offer.

    Naming this separately from the class that implements it is what lets the
    interval strategies below depend on the shape of a solved problem rather than
    on the layout and solving mechanics that produce one.
    """

    @property
    def model(self) -> Model: ...

    @property
    def slot_param(self) -> list[str]: ...

    @property
    def n_slots(self) -> int: ...

    @property
    def n_points(self) -> int: ...

    @property
    def lower(self) -> NDArray[np.float64]: ...

    @property
    def upper(self) -> NDArray[np.float64]: ...

    @property
    def log_slots(self) -> list[bool]: ...

    @property
    def point_weights(self) -> list[NDArray[np.float64]]: ...

    @property
    def datasets(self) -> Sequence[_FittedDataset]: ...

    def unpack(self, x: NDArray[np.float64], index: int) -> tuple[float, ...]: ...

    def solve(
        self,
        x_start: NDArray[np.float64] | None = None,
        pinned: Mapping[int, float] | None = None,
        signals: Sequence[NDArray[np.float64]] | None = None,
    ) -> tuple[NDArray[np.float64], float, NDArray[np.float64] | None]: ...


def _jacobian_rank(jac: NDArray[np.float64]) -> int:
    """Numerical rank of the Jacobian, computed after normalising the columns.

    Without normalisation the rank test is dominated by whichever parameter happens
    to have the largest derivative, which for a logarithmically fitted concentration
    constant can be many orders of magnitude away from the others.
    """
    norms = np.linalg.norm(jac, axis=0)
    scaled = jac / np.where(norms > 0.0, norms, 1.0)
    return int(np.linalg.matrix_rank(scaled, tol=1e-8))


def _undetermined(x: NDArray[np.float64], method: Method) -> list[Interval]:
    return [Interval(point=float(v), lower=None, upper=None, method=method) for v in x]


def asymptotic_intervals(
    problem: FittedProblem,
    x: NDArray[np.float64],
    ssr: float,
    jac: NDArray[np.float64],
) -> list[Interval]:
    """Intervals from the curvature of the sum-of-squares surface at the optimum.

    The Jacobian is with respect to the optimiser's variables, so for a parameter
    fitted as a logarithm the interval is formed in the logarithm and then mapped
    back by exponentiation. That keeps the result multiplicative, which both matches
    how affinities are reported and guarantees a positive lower limit for a
    concentration constant.

    Two situations make the covariance meaningless, and both yield undetermined
    intervals rather than a number.

    - No degrees of freedom. With as many parameters as points the curve passes
      through every point by construction, leaving no residual variance to estimate a
      spread from.
    - A rank-deficient Jacobian. A pseudo-inverse discards the singular directions
      without complaint, so a parameter the data cannot pin down would come back with a
      tiny interval.

    The covariance is inverted from the Jacobian with its columns normalised. The
    column of a logarithmic parameter carries the unit of the signal while that of the
    amplitude does not, so inverting `J^T J` directly loses precision, and with it part
    of the variance, once the signal is many orders of magnitude away from 1.
    """
    dof = problem.n_points - problem.n_slots
    if dof < 1 or _jacobian_rank(jac) < problem.n_slots:
        return _undetermined(x, "asymptotic")

    try:
        norms = np.linalg.norm(jac, axis=0)
        norms = np.where(norms > 0.0, norms, 1.0)
        _, singular, vt = np.linalg.svd(jac / norms, full_matrices=False)
        covariance = (vt.T / singular**2) @ vt / np.outer(norms, norms)
        stderr = np.sqrt(np.clip(np.diag(covariance) * ssr / dof, 0.0, np.inf))
    except np.linalg.LinAlgError:  # pragma: no cover - numerically rare
        stderr = np.full(problem.n_slots, np.nan)
    half = float(stats.t.ppf(0.975, dof)) * stderr

    intervals: list[Interval] = []
    for j in range(problem.n_slots):
        value = float(x[j])
        # A half-width too large to represent as an exponent means the curvature is near 0, a sign that the parameter
        # is unidentifiable, and exponentiating it gives inf. An infinite limit is no limit, so return undetermined.
        if not np.isfinite(half[j]) or (problem.log_slots[j] and half[j] >= _LOG_PARAMETER_LIMIT):
            intervals.append(Interval(point=value, lower=None, upper=None, method="asymptotic"))
            continue
        if problem.log_slots[j]:
            lower, upper = value * 10.0 ** (-half[j]), value * 10.0 ** (+half[j])
        else:
            lower, upper = value - half[j], value + half[j]
        if not (np.isfinite(lower) and np.isfinite(upper)):
            intervals.append(Interval(point=value, lower=None, upper=None, method="asymptotic"))
            continue
        intervals.append(Interval(point=value, lower=float(lower), upper=float(upper), method="asymptotic"))
    return intervals


def profile_bounds(
    ssr_at: Callable[[float], float | None],
    best: float,
    ssr_min: float,
    threshold: float,
    search_lower: float,
    search_upper: float,
    log_scale: bool,
    step: float = 1.0,
    max_steps: int = 200,
    bisect_steps: int = 40,
    on_direction_start: Callable[[], None] | None = None,
) -> tuple[float | None, float | None]:
    """Find where the residual sum of squares crosses `threshold` on each side.

    The search is confined to `[search_lower, search_upper]`, which must be chosen
    from the scale of the data rather than from the point estimate. When a parameter
    is not identifiable the estimate itself wanders along a plateau and can stop at
    an arbitrary value, so a range defined relative to it would be meaningless. A
    Kd a thousand times beyond the highest measured concentration, for instance,
    cannot be distinguished from an infinite one by any amount of computation.

    Args:
        ssr_at: Refits everything else with the parameter pinned at the given value
            and returns the residual sum of squares, or None when that refit could
            not be carried out. Returning None rather than infinity matters: an
            infinite value is indistinguishable from "above the threshold" and would
            be read as a crossing, inventing a limit that was never established.
        best: The unconstrained estimate.
        ssr_min: Residual sum of squares at the optimum.
        threshold: The value of the sum of squares that marks the interval edge.
        search_lower: Lowest value to examine.
        search_upper: Highest value to examine.
        log_scale: Step multiplicatively rather than additively. Use for parameters
            that must stay positive and can span orders of magnitude.
        step: Initial additive step, used when `log_scale` is False. It also sets the
            resolution at which a crossing near zero counts as located, so it has to be
            in the unit of the parameter.
        max_steps: Give up expanding after this many steps.
        bisect_steps: Iterations used to refine the crossing.
        on_direction_start: Called before each direction is walked. A caller that
            warm-starts `ssr_at` from the previous solution uses this to put that
            state back to the unconstrained optimum, so that the upper limit does not
            depend on where the downward walk finished.

    Returns:
        `(lower, upper)`, with None on a side where the surface never rises enough
        within the search range, or where the search could not be started; either way
        that limit is undetermined. When an evaluation fails after the crossing has
        been bracketed, the outer end of the bracket is returned, erring towards a
        wider interval.
    """
    if not np.isfinite(threshold) or threshold <= ssr_min:
        return best, best

    def walk(direction: int) -> float | None:
        if on_direction_start is not None:
            on_direction_start()
        limit = search_upper if direction > 0 else search_lower
        if (direction > 0 and best >= limit) or (direction < 0 and best <= limit):
            return None  # The point estimate already lies outside the search range; that side is undetermined.

        inside = best
        factor = 1.6
        current_step = step
        for _ in range(max_steps):
            if log_scale and inside > 0:
                candidate = inside * (factor if direction > 0 else 1.0 / factor)
            else:
                candidate = inside + direction * current_step
                current_step *= factor
            reached_limit = (direction > 0 and candidate >= limit) or (direction < 0 and candidate <= limit)
            if reached_limit:
                candidate = limit

            value = ssr_at(candidate)
            if value is None:
                return None  # The evaluation failed. There is no basis for asserting a limit.
            if value > threshold:
                # inside is <= threshold, outside is > threshold. Bracket the two and converge on the crossing.
                inside_v, outside_v = inside, candidate
                for _ in range(bisect_steps):
                    if log_scale and inside_v > 0 and outside_v > 0:
                        mid = float(np.sqrt(inside_v * outside_v))
                    else:
                        mid = (inside_v + outside_v) / 2.0
                    mid_value = ssr_at(mid)
                    if mid_value is None:
                        # Refinement stalled. Returning the inner end would narrow the interval, so return the outer.
                        return outside_v
                    if mid_value > threshold:
                        outside_v = mid
                    else:
                        inside_v = mid
                    if log_scale and inside_v > 0 and outside_v > 0:
                        converged = abs(np.log(outside_v) - np.log(inside_v)) <= 1e-10
                    else:
                        converged = abs(outside_v - inside_v) <= 1e-10 * max(abs(inside_v), step)
                    if converged:
                        break
                return inside_v

            if reached_limit:
                return None  # The threshold is not exceeded out to the edge of the search range.
            inside = candidate
        return None

    return walk(-1), walk(+1)


def profile_intervals(problem: FittedProblem, x: NDArray[np.float64], ssr: float) -> list[Interval]:
    dof = problem.n_points - problem.n_slots
    if dof < 1:
        return _undetermined(x, "profile")
    threshold = ssr * (1.0 + float(stats.f.ppf(0.95, 1, dof)) / dof)

    all_conc = np.concatenate([d.conc for d in problem.datasets])
    positive_conc = all_conc[all_conc > 0]
    conc_max = float(positive_conc.max()) if positive_conc.size else 1.0
    conc_min = float(positive_conc.min()) if positive_conc.size else 1e-6
    signal_scale = float(np.abs(np.concatenate([d.observed for d in problem.datasets])).max()) or 1.0

    intervals: list[Interval] = []
    for j in range(problem.n_slots):
        param = problem.slot_param[j]
        lower_bound, upper_bound = float(problem.lower[j]), float(problem.upper[j])
        # The search range comes from the scale of the measured data, so a diverged point estimate does not affect it.
        # `unit` is a magnitude in the parameter's own unit, from which the smallest step is taken.
        if param == problem.model.location:
            search_lo, search_hi = conc_min / SEARCH_SPAN, conc_max * SEARCH_SPAN
            unit = conc_max
        elif param in (problem.model.amplitude, problem.model.baseline):
            # Amplitude and baseline carry a sign, so the negative side is searched too.
            search_lo, search_hi = -signal_scale * SEARCH_SPAN, signal_scale * SEARCH_SPAN
            unit = signal_scale
        else:
            search_lo, search_hi = lower_bound, upper_bound
            if param == problem.model.receptor:
                unit = conc_max
            elif np.isfinite(lower_bound) and np.isfinite(upper_bound):
                unit = upper_bound - lower_bound
            else:
                unit = 1.0
        # Clip at the model's own bounds, such as Vmax >= 0 for michaelis.
        search_lo = max(search_lo, lower_bound)
        search_hi = min(search_hi, upper_bound)

        # Each step outward restarts from the solution at the last value found inside the interval, because
        # re-solving from the optimum every time makes the inner optimisation more likely to fail. A value outside
        # the interval is not used as a start, since its refit may have settled in a different minimum that would
        # then carry over to every later evaluation. When the direction changes, reset to the optimum so that the
        # upper limit does not depend on the search that produced the lower one.
        state = {"x": x}

        def ssr_at(value: float, slot: int = j, state: dict = state) -> float | None:
            # When the inner refit does not converge, mark that direction as undetermined rather than failing the
            # whole fit. Substituting inf would be indistinguishable from exceeding the threshold.
            try:
                solved, ssr_value, _ = problem.solve(x_start=state["x"], pinned={slot: value})
            except (RuntimeError, ValueError):
                return None
            if not np.isfinite(ssr_value):
                return None
            if ssr_value <= threshold:
                state["x"] = solved
            return ssr_value

        def reset_warm_start(state: dict = state, start: NDArray[np.float64] = x) -> None:
            state["x"] = start

        lo, hi = profile_bounds(
            ssr_at,
            best=float(x[j]),
            ssr_min=ssr,
            threshold=threshold,
            search_lower=search_lo,
            search_upper=search_hi,
            # Use the value the problem holds rather than rebuilding the test from the bounds (defined in one place).
            log_scale=problem.log_slots[j],
            step=max(abs(float(x[j])) * 0.1, unit * 1e-3),
            on_direction_start=reset_warm_start,
        )
        intervals.append(Interval(point=float(x[j]), lower=lo, upper=hi, method="profile"))
    return intervals


def percentile_interval(samples: NDArray[np.float64], point: float) -> Interval:
    """Build a percentile interval from bootstrap samples."""
    finite = samples[np.isfinite(samples)]
    if finite.size < MIN_BOOTSTRAP_SAMPLES:
        return Interval(point=point, lower=None, upper=None, method="bootstrap")
    lo, hi = (float(v) for v in np.percentile(finite, [2.5, 97.5]))
    return Interval(point=point, lower=lo, upper=hi, method="bootstrap")


def _standard_errors(jac: NDArray[np.float64], ssr: float, dof: int) -> NDArray[np.float64] | None:
    """Asymptotic standard errors in the coordinates of `jac`, or None when it is rank-deficient.

    The columns are normalised before the inversion, so that parameters in very
    different units do not cost the smaller ones their precision.
    """
    if _jacobian_rank(jac) < jac.shape[1]:
        return None
    norms = np.linalg.norm(jac, axis=0)
    norms = np.where(norms > 0.0, norms, 1.0)
    _, singular, vt = np.linalg.svd(jac / norms, full_matrices=False)
    covariance = (vt.T / singular**2) @ vt / np.outer(norms, norms)
    return np.sqrt(np.clip(np.diag(covariance) * ssr / dof, 0.0, np.inf))


def _coordinates(problem: FittedProblem, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Parameter values in the coordinates of the Jacobian: the logarithm of a logarithmic slot."""
    return np.array([np.log10(v) if is_log else v for v, is_log in zip(x, problem.log_slots, strict=True)])


def _studentized_interval(
    problem: FittedProblem,
    slot: int,
    point: float,
    centre: float,
    stderr: float,
    pivots: NDArray[np.float64],
    refits: NDArray[np.float64],
) -> Interval:
    """Turn the bootstrap distribution of `(estimate - centre) / stderr` into limits on one slot.

    A studentised limit beyond one of the model's bounds means that the bound is within
    reach of the data. The distribution of the estimate then changes shape with its
    distance from the bound, so the studentised ratio no longer stands in for it, and
    the percentile interval of `refits`, which respects the bound, is returned instead.
    """
    t_low, t_high = (float(v) for v in np.percentile(pivots, [2.5, 97.5]))
    lower, upper = centre - t_high * stderr, centre - t_low * stderr
    if problem.log_slots[slot]:
        lower, upper = (10.0**v if v < _LOG_PARAMETER_LIMIT else np.inf for v in (lower, upper))
    if not (problem.lower[slot] <= lower <= upper <= problem.upper[slot] and np.isfinite(upper)):
        return percentile_interval(refits, point)
    return Interval(point=point, lower=float(lower), upper=float(upper), method="bootstrap")


def bootstrap_intervals(
    problem: FittedProblem,
    x: NDArray[np.float64],
    jac: NDArray[np.float64],
    n_boot: int,
    seed: int,
) -> tuple[list[Interval], int]:
    """Intervals from resampled data, plus the number of failed resamples.

    The resampling reproduces the error of the data that were fitted.

    - When every dataset has replicates, each resample perturbs the observed signal at
      every point by the mean of as many replicate deviations, drawn with replacement
      from that point, as there are replicates. The spread is therefore that of the mean
      that was fitted rather than that of a single replicate. The deviations are scaled
      by `sqrt(R / (R - 1))`, which removes the shrinkage of a resampled mean of `R`
      values, and the limits are the 2.5th and 97.5th percentiles of the refitted
      values.
    - Otherwise the standardised residuals of each dataset are centred, scaled by
      `sqrt(n / (n - p))` to remove their shrinkage by the fit, and resampled. The
      residual variance of a titration then rests on few degrees of freedom, and a
      percentile interval, which does not reflect the uncertainty of that variance,
      falls short of its nominal coverage. Each resample is therefore studentised by
      its own asymptotic standard error, in the coordinates of the optimiser (the
      logarithm for a concentration constant), and the limits are read from the
      distribution of that ratio. For a parameter whose studentised limits would cross
      one of the model's bounds, the percentile interval is used instead.

    Resamples on which the fit does not converge, or whose Jacobian is rank-deficient
    so that a resample cannot be studentised, are counted, not merely dropped. The
    resamples that succeed are the ones that were easy to fit, so discarding the rest
    biases the interval narrow.

    Each resample is refit from the point estimate `x`. Along a rank-deficient
    direction that point sits on a ridge of equally good fits, so every resample
    would converge back to nearly the same point regardless of which data were
    drawn, understating the true uncertainty. This case is therefore diagnosed as
    undetermined up front, the same as in `asymptotic_intervals`.
    """
    dof = problem.n_points - problem.n_slots
    if dof < 1:
        # With no degrees of freedom the residuals are identically 0, so every resample returns the same answer.
        return _undetermined(x, "bootstrap"), 0
    if _jacobian_rank(jac) < problem.n_slots:
        return _undetermined(x, "bootstrap"), 0

    rng = np.random.default_rng(seed)
    fitted = [problem.model(d.conc, *problem.unpack(x, i)) for i, d in enumerate(problem.datasets)]
    # Residuals are standardised by sigma before resampling and then multiplied by the per-point sigma again. Mixing
    # the raw residuals would lose the structure of the error varying in size from point to point.
    standardized = [(d.observed - fitted[i]) * problem.point_weights[i] for i, d in enumerate(problem.datasets)]
    ssr = float(sum(values @ values for values in standardized))
    if ssr == 0.0:
        # No residual scatter: every resample reproduces the estimate exactly.
        return [Interval(point=float(v), lower=float(v), upper=float(v), method="bootstrap") for v in x], 0

    inflation = np.sqrt(problem.n_points / dof)
    pools = [(values - values.mean()) * inflation for values in standardized]
    deviations = [None if d.replicates is None else d.replicates - d.replicates.mean(axis=0) for d in problem.datasets]
    studentize = any(d.replicates is None for d in problem.datasets)
    centre = _coordinates(problem, x)
    stderr = _standard_errors(jac, ssr, dof)
    if stderr is None:  # pragma: no cover - the rank was checked above
        return _undetermined(x, "bootstrap"), 0

    samples = np.full((n_boot, problem.n_slots), np.nan)
    pivots = np.full((n_boot, problem.n_slots), np.nan)
    failures = 0
    for b in range(n_boot):
        signals: list[NDArray[np.float64]] = []
        for i, d in enumerate(problem.datasets):
            spread = deviations[i]
            if spread is not None:
                count = spread.shape[0]
                pick = rng.integers(0, count, size=(count, d.conc.size))
                drawn = spread[pick, np.arange(d.conc.size)].mean(axis=0) * np.sqrt(count / (count - 1))
                signals.append(d.observed + drawn)
            else:
                drawn = rng.choice(pools[i], size=d.conc.size, replace=True)
                signals.append(fitted[i] + drawn / problem.point_weights[i])
        try:
            refit, refit_ssr, refit_jac = problem.solve(x_start=x, signals=signals)
        except (RuntimeError, ValueError):
            failures += 1
            continue
        if studentize:
            refit_stderr = None if refit_jac is None else _standard_errors(refit_jac, refit_ssr, dof)
            if refit_stderr is None or not np.all(refit_stderr > 0.0):
                failures += 1
                continue
            pivots[b] = (_coordinates(problem, refit) - centre) / refit_stderr
        samples[b] = refit

    successes = n_boot - failures
    if successes < MIN_BOOTSTRAP_SAMPLES:
        return _undetermined(x, "bootstrap"), failures
    if not studentize:
        return [percentile_interval(samples[:, j], float(x[j])) for j in range(problem.n_slots)], failures
    finished = np.all(np.isfinite(pivots), axis=1)
    return [
        _studentized_interval(
            problem, j, float(x[j]), float(centre[j]), float(stderr[j]), pivots[finished, j], samples[finished, j]
        )
        for j in range(problem.n_slots)
    ], failures
