"""Fitting: one dataset, or several at once with parameters shared or held constant.

Each parameter can be treated in one of three ways.

- **free** (default): estimated separately for every dataset
- **shared**: a single value estimated across all datasets
- **fixed**: held at a constant and not estimated

Sharing is decisive when the measured range of a dataset does not bracket its
half-saturation constant. Such a curve only determines the ratio of amplitude to
half-saturation constant, so neither value is identifiable on its own; sharing the
amplitude with a well-sampled curve breaks the degeneracy.

The same operation appears in the literature as global fitting, global analysis,
simultaneous analysis, or shared-parameter fitting. In Biacore terminology a shared
parameter is called "global" and a per-dataset one "local". This is unrelated to
global optimisation in the numerical sense of locating a global minimum.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from affinityfit.core import (
    Diagnostic,
    DiagnosticCode,
    FitResult,
    Statistic,
    _diagnose_coded,
    _diagnostic,
)
from affinityfit.intervals import (
    _jacobian_rank,
    asymptotic_intervals,
    bootstrap_intervals,
    profile_intervals,
)
from affinityfit.models import Model, langmuir
from affinityfit.results import GlobalFitResult
from affinityfit.uncertainty import _LOG_PARAMETER_LIMIT, MIN_BOOTSTRAP_SAMPLES, Interval, Method


def _positions(mask: NDArray[np.bool_], limit: int = 5) -> str:
    """Human-readable list of the offending indices, truncated."""
    indices = np.flatnonzero(mask).tolist()
    shown = ", ".join(str(i) for i in indices[:limit])
    return shown if len(indices) <= limit else f"{shown}, ... ({len(indices)} total)"


def _reject_non_finite(values: NDArray[np.float64], label: str, where: str) -> None:
    bad = ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"{where}: {label} contains NaN or infinity at index {_positions(bad)}")


@dataclass(frozen=True, eq=False)
class Dataset:
    """One titration dataset passed to a fit.

    Comparison is by identity. Value equality is not offered because it has no
    unambiguous meaning for float arrays, and the generated `__eq__` and `__hash__`
    would raise on ndarray fields.

    Args:
        name: Label used for display, for example "oxidized".
        conc: Ligand concentration.
        signal: Observed signal. May be omitted when `replicates` is given, in which
            case the mean over the replicates is used.
        receptor_conc: Concentration of the fixed partner, used for the
            ligand-depletion diagnostic.
        replicates: Optional array of shape `(n_replicates, n_points)` holding the
            individual repeat measurements. Enables bootstrap resampling over
            replicates rather than over residuals.
        sigma: Optional per-point standard deviations. Without them every point
            counts equally, which assumes the measurement error is the same size
            everywhere. That holds for a response in resonance units but not for
            fluorescence, luminescence or absorbance, where the error grows with the
            signal; on such data an unweighted fit is both less precise and prone to
            intervals that are too narrow. Only the relative sizes matter, since the
            overall scale is still estimated from the residuals. In a fit over several
            datasets, sigma must be given for all of them or for none.

    Raises:
        ValueError: If neither signal nor replicates is given, concentration, signal,
            or sigma is not one-dimensional, the arrays are inconsistent, fewer than
            2 points are given, a concentration or receptor concentration is negative,
            any value is NaN or infinite, or a sigma is not strictly positive.
    """

    name: str
    conc: NDArray[np.float64]
    signal: NDArray[np.float64] | None = None
    receptor_conc: float | None = None
    replicates: NDArray[np.float64] | None = None
    sigma: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        conc = np.asarray(self.conc, dtype=float)
        if conc.ndim != 1:
            raise ValueError(f"{self.name}: concentration must be one-dimensional, got shape {conc.shape}.")
        _reject_non_finite(conc, "concentration", self.name)
        if conc.size < 2:
            raise ValueError(f"{self.name}: only {conc.size} data point(s) found.")
        if np.any(conc < 0):
            raise ValueError(f"{self.name}: concentration contains negative values.")
        object.__setattr__(self, "conc", conc)

        # Validate replicates before signal, because signal is filled from their mean when it was omitted.
        if self.replicates is not None:
            reps = np.asarray(self.replicates, dtype=float)
            if reps.ndim != 2 or reps.shape[1] != conc.size:
                raise ValueError(
                    f"{self.name}: replicates must have shape (n_replicates, {conc.size}), got {reps.shape}"
                )
            if reps.shape[0] < 2:
                raise ValueError(f"{self.name}: replicates need at least 2 rows, got {reps.shape[0]}")
            _reject_non_finite(reps.ravel(), "replicates", self.name)
            object.__setattr__(self, "replicates", reps)

        if self.signal is None:
            if self.replicates is None:
                raise ValueError(f"{self.name}: give either signal or replicates.")
            object.__setattr__(self, "signal", np.asarray(self.replicates, dtype=float).mean(axis=0))
        else:
            signal = np.asarray(self.signal, dtype=float)
            if signal.ndim != 1:
                raise ValueError(f"{self.name}: signal must be one-dimensional, got shape {signal.shape}.")
            if signal.shape != conc.shape:
                raise ValueError(f"{self.name}: conc and signal have different lengths ({conc.size} vs {signal.size})")
            # Catch non-finite values here, before they reach scipy's internals and raise an error that hides the cause.
            _reject_non_finite(signal, "signal", self.name)
            object.__setattr__(self, "signal", signal)

        if self.receptor_conc is not None:
            try:
                receptor_conc = np.asarray(self.receptor_conc, dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{self.name}: receptor_conc must be a finite, non-negative number.") from exc
            if receptor_conc.ndim != 0:
                raise ValueError(f"{self.name}: receptor_conc must be a scalar, got shape {receptor_conc.shape}.")
            receptor_value = float(receptor_conc)
            if not math.isfinite(receptor_value):
                raise ValueError(f"{self.name}: receptor_conc is not finite.")
            if receptor_value < 0:
                raise ValueError(f"{self.name}: receptor_conc must be non-negative, got {receptor_value!r}.")
            object.__setattr__(self, "receptor_conc", receptor_value)

        if self.sigma is not None:
            sigma = np.asarray(self.sigma, dtype=float)
            if sigma.ndim != 1:
                raise ValueError(f"{self.name}: sigma must be one-dimensional, got shape {sigma.shape}.")
            if sigma.shape != conc.shape:
                raise ValueError(f"{self.name}: sigma must have the same shape as conc, got {sigma.shape}")
            _reject_non_finite(sigma, "sigma", self.name)
            if np.any(sigma <= 0):
                raise ValueError(f"{self.name}: sigma must be strictly positive at every point.")
            object.__setattr__(self, "sigma", sigma)

    @property
    def observed(self) -> NDArray[np.float64]:
        """The signal as an array.

        `signal` is optional at construction because it may be derived from the
        replicates, but validation always leaves one in place. This property is what
        the fitting code reads, so it does not have to carry the optionality.
        """
        signal = self.signal
        if signal is None:  # pragma: no cover - __post_init__ always fills it in
            raise ValueError(f"{self.name}: signal was not set.")
        return signal

    @property
    def weights(self) -> NDArray[np.float64]:
        """Reciprocal of `sigma`, or ones when no sigma was given."""
        if self.sigma is None:
            return np.ones_like(self.conc)
        return 1.0 / self.sigma


def _initial_guess(model: Model, dataset: Dataset) -> dict[str, float]:
    """Validate and normalise one dataset's model-supplied initial guess."""
    guess = model.initial(dataset.conc, dataset.observed)
    context = f"Model {model.name!r} initial guess for dataset {dataset.name!r}"
    if not isinstance(guess, Mapping):
        raise ValueError(f"{context} must be a mapping keyed by parameter name.")

    missing = [name for name in model.params if name not in guess]
    extra = [name for name in guess if name not in model.params]
    if missing or extra:
        raise ValueError(f"{context} must match model parameters exactly; missing={missing!r}, extra={extra!r}.")

    normalised: dict[str, float] = {}
    for name in model.params:
        raw = guess[name]
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{context} has a non-numeric value for parameter {name!r}: {raw!r}.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{context} has a non-finite value for parameter {name!r}: {raw!r}.")
        normalised[name] = value
    return normalised


def _finite_median(values: Sequence[float]) -> float:
    """Return the median of finite values without overflowing an even midpoint."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    lower, upper = ordered[middle - 1], ordered[middle]
    if lower <= 0.0 <= upper:
        return (lower + upper) / 2.0
    return lower + (upper - lower) / 2.0


def _power_of_two(magnitude: float) -> float:
    """The power of two nearest a positive magnitude, or 1 when there is none.

    Dividing by a power of two is exact in floating point, so a fit that reproduces
    the data exactly still does so after the change of variable.
    """
    if not (magnitude > 0.0 and math.isfinite(magnitude)):
        return 1.0
    return math.ldexp(1.0, round(math.log2(magnitude)))


def _signal_scale(datasets: Sequence[Dataset]) -> float:
    """A magnitude in the unit of the signal: its largest range within one dataset."""
    observed = [dataset.observed for dataset in datasets]
    spread = max(float(np.ptp(values)) for values in observed)
    if spread > 0.0:
        return _power_of_two(spread)
    return _power_of_two(max(float(np.abs(values).max()) for values in observed))


def _conc_scale(datasets: Sequence[Dataset]) -> float:
    """A magnitude in the unit of the concentration: the highest one measured."""
    return _power_of_two(max(float(dataset.conc.max()) for dataset in datasets))


class _ParameterLayout:
    """Parameter bookkeeping: free/shared/fixed slot assignment and the change of variable for the optimiser.

    The optimiser works with the base-10 logarithm of each logarithmic slot and with
    every other slot divided by its entry in `slot_scales`, a magnitude in the unit of
    that parameter taken from the data.

    A fixed parameter gets no slot, a shared one a single slot, and a free one one
    slot per dataset. Once built, this holds no reference to the datasets
    themselves; only what the layout needed from them (an initial guess, a weight
    per point, and the scales of the signal and the concentration) is kept.
    """

    def __init__(
        self,
        datasets: Sequence[Dataset],
        model: Model,
        shared: tuple[str, ...],
        fixed: Mapping[str, float],
    ) -> None:
        self.model = model
        self.fixed = dict(fixed)
        n_sets = len(datasets)

        self.slots: dict[str, list[int]] = {}
        self.slot_param: list[str] = []
        x0: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        guesses = [_initial_guess(model, dataset) for dataset in datasets]

        for name in model.params:
            if name in self.fixed:
                continue
            values = [g[name] for g in guesses]
            if name in shared:
                self.slots[name] = [len(x0)]
                x0.append(_finite_median(values))
                lower.append(model.lower(name))
                upper.append(model.upper(name))
                self.slot_param.append(name)
            else:
                self.slots[name] = list(range(len(x0), len(x0) + n_sets))
                x0.extend(float(v) for v in values)
                lower.extend([model.lower(name)] * n_sets)
                upper.extend([model.upper(name)] * n_sets)
                self.slot_param.extend([name] * n_sets)

        initial = np.asarray(x0, dtype=float)
        if not np.all(np.isfinite(initial)):
            raise ValueError(f"Model {model.name!r} produced a non-finite assembled initial guess.")
        self.x0 = np.clip(initial, lower, upper)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.n_slots = len(x0)
        self.n_points = int(sum(d.conc.size for d in datasets))
        # Which slots are handled on a logarithmic scale. `Model.is_log_scale` is the single definition, and both
        # the change of variable and the way the profile likelihood steps read it from here.
        self.log_slots = [model.is_log_scale(name) for name in self.slot_param]

        # Weights are relative, so they are normalised to a geometric mean of 1 taken over all datasets together.
        # Without that, multiplying sigma by a constant changes the absolute size of the residuals, and the answer
        # moves with it through the optimiser's convergence test. The relative weighting between datasets has to be
        # preserved, so the normalisation applies one factor to the whole problem rather than one per dataset.
        weights = [dataset.weights for dataset in datasets]
        raw = np.concatenate(weights)
        scale = float(np.exp(np.mean(np.log(raw))))
        self.point_weights = [values / scale for values in weights]

        # The optimiser stops on absolute tolerances for its gradient and its step, which carry the units of the
        # signal and of the parameters. The residuals are therefore divided by a scale of the measured signal, and
        # every linear parameter in the unit of the signal (the amplitude and the baseline) or of the concentration
        # (the receptor, and a location that is not logarithmic) by a scale of that unit, so that a fit solves the
        # same dimensionless problem whatever units the data were recorded in. A logarithmic parameter needs no
        # scale, since a change of unit only shifts it.
        self.signal_scale = _signal_scale(datasets)
        conc_scale = _conc_scale(datasets)
        unit_of = {model.amplitude: self.signal_scale, model.location: conc_scale}
        if model.baseline is not None:
            unit_of[model.baseline] = self.signal_scale
        if model.receptor is not None:
            unit_of[model.receptor] = conc_scale
        self.slot_scales = np.array(
            [
                1.0 if log_scale else unit_of.get(name, 1.0)
                for name, log_scale in zip(self.slot_param, self.log_slots, strict=True)
            ],
            dtype=float,
        )

    def slot_of(self, param: str, dataset_index: int) -> int:
        pos = self.slots[param]
        return pos[0] if len(pos) == 1 else pos[dataset_index]

    def unpack(self, x: NDArray[np.float64], index: int) -> tuple[float, ...]:
        out: list[float] = []
        for name in self.model.params:
            if name in self.fixed:
                out.append(float(self.fixed[name]))
            else:
                out.append(float(x[self.slot_of(name, index)]))
        return tuple(out)

    def to_internal(self, x: NDArray[np.float64], slots: Sequence[int]) -> NDArray[np.float64]:
        """Map original-space values of the given slots into optimiser space."""
        out = np.array([x[j] for j in slots], dtype=float)
        for position, j in enumerate(slots):
            if self.log_slots[j]:
                out[position] = np.log10(max(float(x[j]), float(self.lower[j])))
            else:
                out[position] = float(x[j]) / self.slot_scales[j]
        return out

    def from_internal(self, values: NDArray[np.float64], slots: Sequence[int]) -> NDArray[np.float64]:
        """Map optimiser-space values of the given slots back to original space."""
        out = np.array(values, dtype=float)
        for position, j in enumerate(slots):
            if self.log_slots[j]:
                out[position] = 10.0 ** float(np.clip(values[position], -_LOG_PARAMETER_LIMIT, _LOG_PARAMETER_LIMIT))
            else:
                out[position] = float(values[position]) * self.slot_scales[j]
        return out

    def internal_bounds(self, slots: Sequence[int]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        lower = np.array([self.lower[j] for j in slots], dtype=float)
        upper = np.array([self.upper[j] for j in slots], dtype=float)
        for position, j in enumerate(slots):
            if self.log_slots[j]:
                # An infinite upper bound overflows the moment it is exponentiated, so it is held down.
                lower[position] = max(np.log10(self.lower[j]), -_LOG_PARAMETER_LIMIT)
                bound = np.log10(self.upper[j]) if np.isfinite(self.upper[j]) else _LOG_PARAMETER_LIMIT
                upper[position] = min(bound, _LOG_PARAMETER_LIMIT)
            else:
                lower[position] /= self.slot_scales[j]
                upper[position] /= self.slot_scales[j]
        return lower, upper


class _Problem:
    """A fit's datasets together with its parameter layout: residuals, and re-solving.

    Holding this separately is what lets the profile-likelihood and bootstrap code
    re-solve the very same problem with one parameter pinned, or with resampled
    signals, without duplicating the layout logic.
    """

    def __init__(
        self,
        datasets: Sequence[Dataset],
        model: Model,
        shared: tuple[str, ...],
        fixed: Mapping[str, float],
    ) -> None:
        self.datasets = list(datasets)
        self.layout = _ParameterLayout(self.datasets, model, shared, fixed)

    @property
    def model(self) -> Model:
        return self.layout.model

    @property
    def fixed(self) -> dict[str, float]:
        return self.layout.fixed

    @property
    def x0(self) -> NDArray[np.float64]:
        return self.layout.x0

    @property
    def lower(self) -> NDArray[np.float64]:
        return self.layout.lower

    @property
    def upper(self) -> NDArray[np.float64]:
        return self.layout.upper

    @property
    def n_slots(self) -> int:
        return self.layout.n_slots

    @property
    def n_points(self) -> int:
        return self.layout.n_points

    @property
    def slot_param(self) -> list[str]:
        return self.layout.slot_param

    @property
    def log_slots(self) -> list[bool]:
        return self.layout.log_slots

    @property
    def point_weights(self) -> list[NDArray[np.float64]]:
        return self.layout.point_weights

    def slot_of(self, param: str, dataset_index: int) -> int:
        return self.layout.slot_of(param, dataset_index)

    def unpack(self, x: NDArray[np.float64], index: int) -> tuple[float, ...]:
        return self.layout.unpack(x, index)

    def _predict(self, x: NDArray[np.float64], index: int) -> NDArray[np.float64]:
        dataset = self.datasets[index]
        try:
            raw = self.model(dataset.conc, *self.unpack(x, index))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{dataset.name}: model {self.model.name!r} must return real numeric values.") from exc
        if np.iscomplexobj(raw):
            raise ValueError(f"{dataset.name}: model {self.model.name!r} must return real numeric values.")
        try:
            predicted = np.asarray(raw, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{dataset.name}: model {self.model.name!r} must return real numeric values.") from exc
        if predicted.shape != dataset.conc.shape:
            raise ValueError(
                f"{dataset.name}: model {self.model.name!r} returned shape {predicted.shape}; "
                f"expected {dataset.conc.shape}."
            )
        _reject_non_finite(predicted, f"model {self.model.name!r} output", dataset.name)
        return predicted

    def residual(
        self,
        x: NDArray[np.float64],
        signals: Sequence[NDArray[np.float64]] | None = None,
    ) -> NDArray[np.float64]:
        obs = signals if signals is not None else [d.observed for d in self.datasets]
        # With sigma given the residuals are weighted. Without it the weights are 1 and every point counts equally,
        # which assumes the measurement error is the same size everywhere.
        return np.concatenate(
            [(self._predict(x, i) - obs[i]) * self.point_weights[i] for i in range(len(self.datasets))]
        )

    def solve(
        self,
        x_start: NDArray[np.float64] | None = None,
        pinned: Mapping[int, float] | None = None,
        signals: Sequence[NDArray[np.float64]] | None = None,
    ) -> tuple[NDArray[np.float64], float, NDArray[np.float64] | None]:
        """Solve, optionally with some slots pinned and/or resampled signals.

        Values passed in and returned are always in original parameter space, and the
        residual sum of squares is in the unit of the signal; the change of variable
        described on `_ParameterLayout` is confined to this method. The Jacobian is
        that of the residuals with respect to the base-10 logarithm of each
        logarithmic slot and to the value of every other slot, which
        `intervals.asymptotic_intervals` accounts for.

        Returns:
            `(x, ssr, jac)` where `jac` is None when slots were pinned.
        """
        pinned = dict(pinned or {})
        start = self.x0 if x_start is None else np.asarray(x_start, dtype=float)
        free = [j for j in range(self.n_slots) if j not in pinned]

        if not free:
            x = np.array([pinned.get(j, start[j]) for j in range(self.n_slots)], dtype=float)
            res = self.residual(x, signals)
            return x, float(res @ res), None

        lower, upper = self.layout.internal_bounds(free)

        def build(values: NDArray[np.float64]) -> NDArray[np.float64]:
            x = np.empty(self.n_slots, dtype=float)
            x[free] = self.layout.from_internal(values, free)
            for j, v in pinned.items():
                x[j] = v
            return x

        initial_free = np.clip(self.layout.to_internal(start, free), lower, upper)
        if not np.all(np.isfinite(initial_free)):
            raise ValueError(f"Model {self.model.name!r} produced a non-finite optimiser start.")
        self.residual(build(initial_free), signals)

        scale = self.layout.signal_scale
        sol = least_squares(
            lambda values: self.residual(build(values), signals) / scale,
            x0=initial_free,
            bounds=(lower, upper),
            x_scale="jac",
            max_nfev=20000,
        )
        if not sol.success:
            raise RuntimeError(f"Optimization did not converge: {sol.message}")
        ssr = float(sol.fun @ sol.fun) * scale**2
        if pinned:
            return build(sol.x), ssr, None
        return build(sol.x), ssr, sol.jac * (scale / self.layout.slot_scales)


def _corrected_aic(aic: float, n_points: int, n_params: int) -> float:
    """AICc: the Akaike criterion with the small-sample correction.

    Plain AIC is only asymptotically unbiased, and titrations are nowhere near that
    limit. A typical fit here has 6 to 15 points and 3 to 6 fitted coefficients, so
    n/k lands between 2 and 5 once the residual-variance parameter below is counted,
    where AIC systematically favours the model with more parameters. The correction
    is recommended whenever n/k is below about 40.

    `n_params` is the number of fitted coefficients. Least squares also estimates the
    residual variance, so the parameter count entering the correction is `n_params + 1`,
    following the standard convention for nonlinear regression (Hurvich and Tsai, 1989).

    Returns infinity when the correction is undefined, which is when the sample is too
    small to support the parameter count at all.
    """
    if not np.isfinite(aic):
        return aic
    k = n_params + 1
    remaining = n_points - k - 1
    if remaining <= 0:
        return float("inf")
    return aic + 2.0 * k * (k + 1) / remaining


def _validate(
    datasets: Sequence[Dataset],
    model: Model,
    shared: Iterable[str],
    fixed: Mapping[str, float],
) -> tuple[tuple[str, ...], dict[str, float]]:
    if not datasets:
        raise ValueError("No datasets were given.")
    names = [d.name for d in datasets]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate dataset names: {names}")

    shared_t = tuple(dict.fromkeys(shared))
    fixed_d = dict(fixed)
    for group, label in ((shared_t, "shared"), (tuple(fixed_d), "fixed")):
        unknown = [p for p in group if p not in model.params]
        if unknown:
            raise ValueError(
                f"Unknown parameter name(s) in {label}: {unknown}. Model {model.name!r} has {list(model.params)}."
            )

    for name, value in fixed_d.items():
        try:
            fixed_value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Fixed value for parameter {name!r} must be a finite number, got {value!r}.") from exc
        if not math.isfinite(fixed_value):
            raise ValueError(f"Fixed value for parameter {name!r} must be finite, got {value!r}.")
        lower, upper = model.lower(name), model.upper(name)
        if fixed_value < lower or fixed_value > upper:
            raise ValueError(
                f"Fixed value for parameter {name!r}={fixed_value!r} is outside model {model.name!r} "
                f"bounds [{lower!r}, {upper!r}]."
            )
        fixed_d[name] = fixed_value

    both = [p for p in shared_t if p in fixed_d]
    if both:
        raise ValueError(f"A parameter cannot be both shared and fixed: {both}")
    if len(fixed_d) == len(model.params):
        raise ValueError("Fixing every parameter leaves nothing to estimate.")

    # Sigma given for only some of the datasets is not allowed. A dataset without sigma has its weights implicitly
    # fixed at 1, so the ratio of weights between the two is decided by the absolute scale of sigma. Changing the unit
    # alone would move the result, so the promise that only the relative sizes matter would not hold. Statistically
    # too, error information for only some of the datasets has no settled interpretation.
    with_sigma = [d.name for d in datasets if d.sigma is not None]
    without_sigma = [d.name for d in datasets if d.sigma is None]
    if with_sigma and without_sigma:
        raise ValueError(
            f"sigma must be given for every dataset or for none. With sigma: {with_sigma}. Without: {without_sigma}."
        )
    return shared_t, fixed_d


def _validate_ci(ci: str) -> Method:
    if ci == "asymptotic":
        return "asymptotic"
    if ci == "profile":
        return "profile"
    if ci == "bootstrap":
        return "bootstrap"
    raise ValueError(f"Unknown ci method: {ci!r}. Use 'asymptotic', 'profile' or 'bootstrap'.")


def _select_intervals(
    problem: _Problem,
    x: NDArray[np.float64],
    ssr: float,
    jac: NDArray[np.float64] | None,
    ci: Method,
    n_boot: int,
    seed: int,
    evaluations: Sequence[_DatasetEvaluation],
) -> tuple[list[Interval], int]:
    if _no_residual_scatter(problem, evaluations, jac):
        return [Interval(point=float(v), lower=float(v), upper=float(v), method=ci) for v in x], 0
    bootstrap_failures = 0
    if ci == "asymptotic":
        if jac is None:  # pragma: no cover - a solve without pinned slots always returns a Jacobian
            raise RuntimeError("Jacobian unavailable; asymptotic intervals cannot be computed.")
        slot_intervals = asymptotic_intervals(problem, x, ssr, jac)
    elif ci == "profile":
        slot_intervals = profile_intervals(problem, x, ssr)
    else:
        if jac is None:  # pragma: no cover - a solve without pinned slots always returns a Jacobian
            raise RuntimeError("Jacobian unavailable; bootstrap intervals cannot be computed.")
        slot_intervals, bootstrap_failures = bootstrap_intervals(problem, x, jac, n_boot, seed)
    return slot_intervals, bootstrap_failures


@dataclass(frozen=True)
class _DatasetEvaluation:
    """One validated post-solve model evaluation for a dataset."""

    dataset: Dataset
    params: dict[str, float]
    fitted: NDArray[np.float64]
    residuals: NDArray[np.float64]


def _evaluate_datasets(
    problem: _Problem,
    x: NDArray[np.float64],
) -> list[_DatasetEvaluation]:
    evaluations: list[_DatasetEvaluation] = []
    for i, dataset in enumerate(problem.datasets):
        values = problem.unpack(x, i)
        fitted = problem._predict(x, i)
        evaluations.append(
            _DatasetEvaluation(
                dataset=dataset,
                params=dict(zip(problem.model.params, values, strict=True)),
                fitted=fitted,
                residuals=dataset.observed - fitted,
            )
        )
    return evaluations


# Residuals below this fraction of the range of the signal are what the optimiser leaves on data that the model
# reproduces exactly, rather than a scatter from which a spread could be estimated.
_NO_SCATTER_RTOL = 1e-6


def _no_residual_scatter(
    problem: _Problem,
    evaluations: Sequence[_DatasetEvaluation],
    jac: NDArray[np.float64] | None,
) -> bool:
    """Whether the fit reproduces every dataset to the precision of the optimiser.

    An interval drawn from such residuals would only trace floating-point rounding, so
    every interval is reported with zero width instead. A fit without degrees of
    freedom or with a rank-deficient Jacobian is excluded, since its intervals are
    undetermined rather than collapsed.
    """
    if problem.n_points - problem.n_slots < 1 or jac is None or _jacobian_rank(jac) < problem.n_slots:
        return False
    for evaluation in evaluations:
        observed = evaluation.dataset.observed
        scale = max(float(np.ptp(observed)), float(np.ptp(evaluation.fitted))) or float(np.abs(observed).max())
        rms = float(np.sqrt(np.mean(evaluation.residuals**2)))
        if rms > _NO_SCATTER_RTOL * scale:
            return False
    return True


def _assemble_dataset_results(
    problem: _Problem,
    evaluations: Sequence[_DatasetEvaluation],
    slot_intervals: list[Interval],
    ci: Method,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, Interval]],
    dict[str, float],
    dict[str, int],
]:
    params: dict[str, dict[str, float]] = {}
    intervals: dict[str, dict[str, Interval]] = {}
    r_squared_per: dict[str, float] = {}
    n_points_per: dict[str, int] = {}
    for i, evaluation in enumerate(evaluations):
        dataset = evaluation.dataset
        params[dataset.name] = evaluation.params
        intervals[dataset.name] = {}
        for param in problem.model.params:
            if param in problem.fixed:
                held = float(problem.fixed[param])
                intervals[dataset.name][param] = Interval(point=held, lower=held, upper=held, method=ci)
            else:
                intervals[dataset.name][param] = slot_intervals[problem.slot_of(param, i)]
        centered = dataset.observed - dataset.observed.mean()
        denominator = float(centered @ centered)
        r_squared_per[dataset.name] = (
            1.0 - float(evaluation.residuals @ evaluation.residuals) / denominator if denominator > 0 else float("nan")
        )
        n_points_per[dataset.name] = int(dataset.conc.size)
    return params, intervals, r_squared_per, n_points_per


def _calculate_fit_metrics(
    problem: _Problem,
    evaluations: Sequence[_DatasetEvaluation],
    ssr: float,
) -> tuple[float, float, float]:
    # The coefficient of determination is descriptive, so it is left unweighted; ssr is weighted and cannot be reused.
    all_signal = np.concatenate([evaluation.dataset.observed for evaluation in evaluations])
    unweighted_ss_res = float(sum(float(evaluation.residuals @ evaluation.residuals) for evaluation in evaluations))
    centered_all = all_signal - all_signal.mean()
    ss_tot = float(centered_all @ centered_all)
    r_squared = 1.0 - unweighted_ss_res / ss_tot if ss_tot > 0 else float("nan")
    aic = problem.n_points * np.log(ssr / problem.n_points) + 2 * problem.n_slots if ssr > 0 else -np.inf
    aicc = _corrected_aic(float(aic), problem.n_points, problem.n_slots)
    return r_squared, float(aic), float(aicc)


def _collect_diagnostics(
    problem: _Problem,
    evaluations: Sequence[_DatasetEvaluation],
    intervals: dict[str, dict[str, Interval]],
    jac: NDArray[np.float64] | None,
    bootstrap_failures: int,
    n_boot: int,
    shared: tuple[str, ...],
    fixed: dict[str, float],
) -> tuple[
    tuple[Diagnostic, ...],
    dict[str, tuple[Diagnostic, ...]],
    dict[str, tuple[Statistic, ...]],
]:
    fit_diagnostics: list[Diagnostic] = []
    per_diagnostics: dict[str, list[Diagnostic]] = {dataset.name: [] for dataset in problem.datasets}
    per_statistics: dict[str, list[Statistic]] = {dataset.name: [] for dataset in problem.datasets}

    # Degree-of-freedom and rank problems do not depend on the interval method, so they belong to the fit as a whole.
    dof = problem.n_points - problem.n_slots
    if dof < 1:
        fit_diagnostics.append(_diagnostic(DiagnosticCode.NO_DEGREES_OF_FREEDOM, "warning"))
    elif jac is not None:
        rank = _jacobian_rank(jac)
        if rank < problem.n_slots:
            fit_diagnostics.append(_diagnostic(DiagnosticCode.RANK_DEFICIENT_JACOBIAN, "warning"))

    # The resamples that converge are the ones that were easy to fit, so the number of failures is reported.
    if bootstrap_failures:
        successes = n_boot - bootstrap_failures
        if successes < MIN_BOOTSTRAP_SAMPLES:
            fit_diagnostics.append(_diagnostic(DiagnosticCode.BOOTSTRAP_INSUFFICIENT_SAMPLES, "warning"))
        else:
            fit_diagnostics.append(_diagnostic(DiagnosticCode.BOOTSTRAP_FAILURES, "warning"))

    diagnosed_per: dict[str, tuple[DiagnosticCode, ...]] = {}
    for evaluation in evaluations:
        dataset = evaluation.dataset
        dataset_stats: list[Statistic] = []
        diagnosed_per[dataset.name] = _diagnose_coded(
            dataset.conc,
            dataset.observed,
            problem.model,
            evaluation.params,
            intervals[dataset.name],
            dataset.receptor_conc,
            tuple(fixed),
            dataset.sigma is not None,
            dataset_stats,
            evaluation.fitted,
            dataset.sigma,
        )
        per_statistics[dataset.name] = dataset_stats

    def broken(codes: Iterable[DiagnosticCode]) -> bool:
        return bool(set(codes) & {DiagnosticCode.NO_FIT, DiagnosticCode.AMPLITUDE_COLLAPSED})

    # A shared amplitude identifies the locations of unsaturated datasets only when some dataset sharing it reaches
    # its own half-saturation concentration, so that its curvature pins the plateau. Datasets that all stop short of
    # it constrain no more than the ratio of amplitude to location, together as well as apart.
    amplitude = problem.model.amplitude
    amplitude_fixed = amplitude in fixed
    anchored = amplitude in shared and any(
        float(evaluation.dataset.conc.max()) >= evaluation.params[problem.model.location]
        and not broken(diagnosed_per[evaluation.dataset.name])
        for evaluation in evaluations
    )

    # Suppress the remarks whose premise changes under sharing or fixing, so the advice does not contradict itself.
    suppressed: set[DiagnosticCode] = set()
    if anchored or amplitude_fixed:
        suppressed |= {DiagnosticCode.NOT_SATURATED, DiagnosticCode.WEAKLY_SATURATED}
    if problem.model.baseline is not None and problem.model.baseline in fixed:
        suppressed.add(DiagnosticCode.NO_LOW_CONC)

    for evaluation in evaluations:
        name = evaluation.dataset.name
        diagnosed = diagnosed_per[name]
        per_diagnostics[name].extend(_diagnostic(code, "warning") for code in diagnosed if code not in suppressed)

        unsaturated = DiagnosticCode.NOT_SATURATED in diagnosed
        # When the fit itself is broken, sharing cannot be credited with making the estimate possible; pairing that
        # with a warning that the location value is meaningless would be contradictory advice.
        if unsaturated and anchored and not broken(diagnosed):
            per_diagnostics[name].append(_diagnostic(DiagnosticCode.SHARED_AMPLITUDE_IDENTIFIES_LOCATION, "note"))
        elif unsaturated and amplitude not in shared and not amplitude_fixed and len(problem.datasets) > 1:
            per_diagnostics[name].append(_diagnostic(DiagnosticCode.UNSHARED_AMPLITUDE, "warning"))

    return (
        tuple(fit_diagnostics),
        {name: tuple(diagnostics) for name, diagnostics in per_diagnostics.items()},
        {name: tuple(values) for name, values in per_statistics.items()},
    )


def fit_global(
    datasets: Sequence[Dataset],
    model: Model = langmuir,
    shared: Iterable[str] = (),
    fixed: Mapping[str, float] | None = None,
    unit: str = "",
    ci: Method = "profile",
    n_boot: int = 1000,
    seed: int = 0,
) -> GlobalFitResult:
    """Fit several datasets simultaneously.

    Args:
        datasets: Sequence of `Dataset`. A single element gives an ordinary fit with
            some parameters held constant.
        model: The model to fit.
        shared: Parameter names to share across all datasets.
        fixed: Parameter names and the constants to hold them at. Applied to every
            dataset.
        unit: Name of the concentration unit, used for display only.
        ci: How to compute confidence intervals: "profile" (default), "asymptotic"
            or "bootstrap".
        n_boot: Number of bootstrap resamples, used when `ci="bootstrap"`. Must be at
            least `MIN_BOOTSTRAP_SAMPLES`.
        seed: Seed for the bootstrap resampling.

    Returns:
        GlobalFitResult

    Raises:
        ValueError: If the datasets, model initialisation or output, or shared/fixed
            specification is invalid, fewer total data points than estimated parameters
            are given, or `n_boot` is too small to form a bootstrap interval.
        RuntimeError: If the optimisation does not converge.

    Note:
        Residuals from the datasets are concatenated, so a dataset whose signal is
        larger dominates unless `Dataset.sigma` says otherwise. Give sigma, or
        normalise the signals onto a common scale, when they differ in magnitude.
    """
    ci = _validate_ci(ci)
    shared_t, fixed_d = _validate(datasets, model, shared, fixed or {})
    if ci == "bootstrap" and n_boot < MIN_BOOTSTRAP_SAMPLES:
        raise ValueError(
            f"n_boot={n_boot} is below the {MIN_BOOTSTRAP_SAMPLES} resamples a bootstrap "
            "interval needs; the fit would return no interval at all. Raise n_boot or use "
            "ci='profile'."
        )

    problem = _Problem(datasets, model, shared_t, fixed_d)
    if problem.n_points < problem.n_slots:
        raise ValueError(f"Only {problem.n_points} data point(s) for {problem.n_slots} estimated parameter(s).")
    x, ssr, jac = problem.solve()
    evaluations = _evaluate_datasets(problem, x)
    slot_intervals, bootstrap_failures = _select_intervals(problem, x, ssr, jac, ci, n_boot, seed, evaluations)
    params, intervals, r_squared_per, n_points_per = _assemble_dataset_results(problem, evaluations, slot_intervals, ci)
    r_squared, aic, aicc = _calculate_fit_metrics(problem, evaluations, ssr)
    fit_diagnostics, diagnostics_per, statistics_per = _collect_diagnostics(
        problem,
        evaluations,
        intervals,
        jac,
        bootstrap_failures,
        n_boot,
        shared_t,
        fixed_d,
    )

    return GlobalFitResult(
        model=model,
        params=params,
        intervals=intervals,
        shared=shared_t,
        fixed=fixed_d,
        method=ci,
        r_squared=r_squared,
        r_squared_per=r_squared_per,
        n_points=problem.n_points,
        n_points_per=n_points_per,
        n_free_params=problem.n_slots,
        aic=aic,
        aicc=aicc,
        unit=unit,
        fit_diagnostics=fit_diagnostics,
        diagnostics_per=diagnostics_per,
        statistics_per=statistics_per,
        receptor_conc_per={dataset.name: dataset.receptor_conc for dataset in problem.datasets},
    )


def fit(
    conc: NDArray[np.float64],
    signal: NDArray[np.float64],
    model: Model = langmuir,
    fixed: Mapping[str, float] | None = None,
    receptor_conc: float | None = None,
    unit: str = "",
    ci: Method = "profile",
    replicates: NDArray[np.float64] | None = None,
    sigma: NDArray[np.float64] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> FitResult:
    """Fit one dataset and return the parameters with 95% confidence intervals.

    Args:
        conc: Ligand concentration.
        signal: Observed signal, such as SPR response units, fluorescence
            intensity or luminescence.
        model: The model to fit.
        fixed: Parameter names and the constants to hold them at.
        receptor_conc: Concentration of the immobilised or fixed partner such as a
            receptor or lectin. Enables the ligand-depletion check when given.
        unit: Name of the concentration unit, used for display only.
        ci: How to compute confidence intervals: "profile" (default), "asymptotic"
            or "bootstrap".
        replicates: Array of shape `(n_replicates, n_points)` of repeat
            measurements, used when `ci="bootstrap"`.
        sigma: Per-point standard deviations. Give them when the measurement error
            is not the same size at every point, which is the case for fluorescence,
            luminescence and absorbance. Only the relative sizes matter.
        n_boot: Number of bootstrap resamples.
        seed: Seed for the bootstrap resampling.

    Returns:
        FitResult

    Raises:
        ValueError: If the data, model initialisation or output, or fixed specification
            is invalid, or fewer data points than estimated parameters are given.
        RuntimeError: If the optimisation does not converge.
    """
    name = "data"
    dataset = Dataset(name, conc, signal, receptor_conc, replicates, sigma)
    result = fit_global(
        [dataset],
        model=model,
        fixed=fixed,
        unit=unit,
        ci=ci,
        n_boot=n_boot,
        seed=seed,
    )
    # Leave the extraction to result_for, which keeps the passing on of diagnostics in one place.
    return result.result_for(name)
