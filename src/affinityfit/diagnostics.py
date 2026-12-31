"""Diagnostic records and coded fit-quality checks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from affinityfit.models import Model
from affinityfit.uncertainty import Interval

_RUNS_ALPHA = 0.025
# The verdict uses the conventional rounded z critical value; alpha records its nominal significance level.
_RUNS_Z_THRESHOLD = -1.96
_AUTOCORRELATION_THRESHOLD = 0.3
_MODEL_VS_CONSTANT_ALPHA = 0.01
_HETEROSCEDASTICITY_ALPHA = 0.01


@dataclass(frozen=True)
class Statistic:
    """A single statistical test result, for correcting across datasets yourself.

    The warnings are already thresholded at a fixed significance level, which is
    fine for an individual fit but not composable: reporting several fits in one
    paper means several tests, and deciding whether any of them is worth reporting
    then calls for a correction across them (Bonferroni, Benjamini-Hochberg, and so
    on) chosen for that specific comparison. Only the person running the study knows
    how many tests that is and what family they belong to, so the raw statistic and
    p-value are exposed here rather than baked into a threshold inside the library.

    Attributes:
        name: Which check this is.

            - "residual_runs": Wald-Wolfowitz runs test on the sign of the
              residuals. `statistic` is a z-score; `p_value` is the one-sided,
              lower-tail probability (small when there are too few runs).
            - "residual_sign_test": Used instead of the runs test when every
              residual shares one sign, which makes the runs count degenerate
              (always 1, with no variability to test). `statistic` is the number
              of residuals; `p_value` is the two-sided exact probability, under
              independent coin-flip signs, of every one of them agreeing.
            - "residual_autocorrelation": Lag-1 autocorrelation of the residuals,
              divided by sigma when the fit was weighted. `p_value` is None; this
              is judged against a fixed threshold (0.3) rather than a null
              distribution.
            - "heteroscedasticity": Spearman correlation between the fitted values
              and the absolute residuals. `statistic` is the correlation
              coefficient; `p_value` is one-sided for the residuals growing with
              the fitted value specifically (near 1 when they shrink instead). It
              is the share of 20000 coefficients, simulated with a fixed seed from
              homoscedastic Gaussian errors passed through the fit linearised at
              the estimate, that reach the observed one.
            - "model_vs_constant": F-test of the fitted model against a model with
              no free parameters beyond the mean, both weighted by sigma when the
              fit was. `statistic` is the F-statistic; `p_value` is the upper-tail
              probability (large when the model does not explain the data better
              than its own mean would).
        statistic: The test statistic, in the units described above.
        p_value: One or two-sided p-value as described above, or None when the
            check has no null distribution to draw one from.
        alpha: The significance level this library itself warns at, given for
            reference. Does not apply to "residual_sign_test", which is reported
            whenever it occurs regardless of `p_value`. Nor does it apply to
            "model_vs_constant" when the data has no variance at all (every value
            identical): the fit is then judged against that constant directly, with
            no p-value to compare. A stricter level, or a family-wise correction
            across several fits, can be applied instead by comparing `p_value`
            directly.
    """

    name: str
    statistic: float
    p_value: float | None
    alpha: float


class DiagnosticCode(StrEnum):
    """Every stable code a `Diagnostic` can carry.

    Members are plain strings (`DiagnosticCode.NOT_SATURATED == "not_saturated"`), so
    existing comparisons, set membership, and string methods on `Diagnostic.code`
    keep working. Import this enum to discover every code the library can emit,
    for example to branch exhaustively or to build a lookup table of your own:

    ```python
    from affinityfit import DiagnosticCode

    list(DiagnosticCode)  # every code this library can emit
    ```
    """

    AMPLITUDE_COLLAPSED = "amplitude_collapsed"
    NO_FIT = "no_fit"
    RESIDUAL_STRUCTURE = "residual_structure"
    HETEROSCEDASTIC = "heteroscedastic"
    PARAM_AT_BOUND = "param_at_bound"
    NOT_SATURATED = "not_saturated"
    WEAKLY_SATURATED = "weakly_saturated"
    FEW_POINTS = "few_points"
    NO_POINTS_NEAR_KD = "no_points_near_kd"
    KD_EXTRAPOLATED = "kd_extrapolated"
    NO_LOW_CONC = "no_low_conc"
    LIGAND_DEPLETION = "ligand_depletion"
    HILL_N_UNDETERMINED = "hill_n_undetermined"
    HILL_N_INCLUDES_ONE = "hill_n_includes_one"
    HILL_N_BELOW_ONE = "hill_n_below_one"
    HILL_N_ABOVE_ONE = "hill_n_above_one"
    LIMIT_UNDETERMINED = "limit_undetermined"
    NO_DEGREES_OF_FREEDOM = "no_degrees_of_freedom"
    RANK_DEFICIENT_JACOBIAN = "rank_deficient_jacobian"
    BOOTSTRAP_INSUFFICIENT_SAMPLES = "bootstrap_insufficient_samples"
    BOOTSTRAP_FAILURES = "bootstrap_failures"
    SHARED_AMPLITUDE_IDENTIFIES_LOCATION = "shared_amplitude_identifies_location"
    UNSHARED_AMPLITUDE = "unshared_amplitude"


@dataclass(frozen=True)
class Diagnostic:
    """A machine-readable finding about fit quality or experimental design.

    Attributes:
        code: Stable identifier for branching in calling programs. It is the API
            contract; do not branch on `message`. See `DiagnosticCode` for every
            value this can take.
        severity: ``"warning"`` for a problem or ``"note"`` for contextual
            information.
        message: Concise English explanation for humans. It may be refined without
            changing `code`.
    """

    code: DiagnosticCode
    severity: Literal["warning", "note"]
    message: str

    def __post_init__(self) -> None:
        if self.severity not in ("warning", "note"):
            raise ValueError(f"Unsupported diagnostic severity {self.severity!r}; expected 'warning' or 'note'.")


def _at_bound(value: float, bound: float, log_scale: bool, unit: float | None = None) -> bool:
    """Whether a value sits at one of its bounds, judged on the parameter's own scale.

    An absolute tolerance would call a dissociation constant of 1e-6 equal to a lower
    bound of 1e-30, so parameters fitted on a logarithmic scale are compared by their
    exponents and the rest relative to their own magnitude. A bound of 0 has no
    magnitude, and the optimiser keeps its iterates strictly inside the bounds, so a
    parameter driven onto 0 ends at a tiny positive value rather than at 0 itself.
    The tolerance there is taken relative to `unit`, a magnitude in the parameter's
    unit drawn from the data, when one is given.
    """
    if log_scale:
        if value <= 0 or bound <= 0:
            return value == bound
        exponent, bound_exponent = np.log10(value), np.log10(bound)
        return bool(abs(exponent - bound_exponent) <= 1e-6 * max(abs(bound_exponent), 1.0))
    scale = max(abs(bound), abs(value))
    if bound == 0.0 and unit is not None:
        scale = max(scale, abs(unit))
    if scale == 0.0:
        return True  # both the value and the bound are 0
    return bool(abs(value - bound) <= 1e-6 * scale)


def _residual_structure(
    conc: NDArray[np.float64],
    signal: NDArray[np.float64],
    model: Model,
    params: Mapping[str, float],
    stats_out: list[Statistic] | None = None,
    fitted: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
) -> list[DiagnosticCode]:
    """Test whether the residuals are systematically arranged along the curve.

    A model with the wrong shape leaves long stretches of same-signed residuals even
    when the coefficient of determination looks respectable. Two statistics are
    combined, both computed after ordering the points by concentration.

    - Wald-Wolfowitz runs test on the signs of the residuals. Too few runs means the
      deviation is systematic. When every residual shares one sign the runs count is
      degenerate (always 1), so an exact sign test is used in its place instead.
    - Lag-1 autocorrelation of the residuals, which is the more sensitive of the two.
      With `weights` (the reciprocal of sigma) the residuals are multiplied by them
      first, as in the fit. Otherwise the noisiest stretch of the curve, where
      neighbouring residuals are largest, would dominate the coefficient.

    Either one firing is enough, so that the sign pattern can be reported alongside a
    verdict that rests mainly on the autocorrelation.

    Returns an empty list when the test does not apply: fewer than 8 points, or
    residuals at the level of floating-point noise. When it does apply, the
    statistics behind the verdict are appended to `stats_out` if given, whether or
    not they end up warranting a message; this is what lets a caller apply its own
    significance level or multiple-comparison correction instead of the fixed one
    used here.
    """
    order = np.argsort(conc)
    predicted = model(conc[order], *model.ordered(params)) if fitted is None else fitted[order]
    residuals = signal[order] - predicted
    if residuals.size < 8:
        return []
    standardised = residuals if weights is None else residuals * weights[order]

    scale = max(
        float(signal.max() - signal.min()),
        float(np.abs(signal).max()),
        float(np.abs(predicted).max()),
    )
    rms = float(np.sqrt(np.mean(residuals**2)))
    if scale <= 0 or rms <= 1e-6 * scale:
        return []  # effectively an exact fit; the signs are decided by floating-point rounding.

    signs = np.sign(residuals)
    nonzero = signs[signs != 0]
    if nonzero.size < 8:
        return []
    n_pos = int(np.count_nonzero(nonzero > 0))
    n_neg = int(nonzero.size - n_pos)

    if n_pos == 0 or n_neg == 0:
        # The runs count is degenerate here (always 1), so there is no runs statistic to report. What
        # can be reported is the exact two-sided probability, under independent coin-flip signs, that
        # every one of them would land the same way: 2 * 0.5**n, the sum of the two matching tails.
        p_sign = min(1.0, 2.0 * 0.5**nonzero.size)
        if stats_out is not None:
            stats_out.append(
                Statistic(name="residual_sign_test", statistic=float(nonzero.size), p_value=p_sign, alpha=0.05)
            )
        return [DiagnosticCode.RESIDUAL_STRUCTURE]

    runs = 1 + int(np.count_nonzero(nonzero[1:] != nonzero[:-1]))
    total = n_pos + n_neg
    mean_runs = 2.0 * n_pos * n_neg / total + 1.0
    variance = (mean_runs - 1.0) * (mean_runs - 2.0) / (total - 1.0)
    z = (runs - mean_runs) / float(np.sqrt(variance)) if variance > 0 else 0.0
    # One-sided: only a deficit of runs (z very negative) is evidence of systematic structure.
    p_runs = float(stats.norm.cdf(z))

    centered = standardised - standardised.mean()
    denominator = float(centered @ centered)
    autocorr = float(centered[:-1] @ centered[1:]) / denominator if denominator > 0 else 0.0

    if stats_out is not None:
        stats_out.append(Statistic(name="residual_runs", statistic=z, p_value=p_runs, alpha=_RUNS_ALPHA))
        # No null distribution is used for the threshold itself, so there is no p-value; `alpha` here is
        # a bound on `statistic` (the correlation), not a probability.
        stats_out.append(
            Statistic(
                name="residual_autocorrelation",
                statistic=autocorr,
                p_value=None,
                alpha=_AUTOCORRELATION_THRESHOLD,
            )
        )

    if z >= _RUNS_Z_THRESHOLD and autocorr <= _AUTOCORRELATION_THRESHOLD:
        return []

    return [DiagnosticCode.RESIDUAL_STRUCTURE]


def _no_fit(
    conc: NDArray[np.float64],
    signal: NDArray[np.float64],
    model: Model,
    params: Mapping[str, float],
    n_estimated: int,
    stats_out: list[Statistic] | None = None,
    fitted: NDArray[np.float64] | None = None,
    weights: NDArray[np.float64] | None = None,
) -> list[DiagnosticCode]:
    """Test whether the fitted model explains the data better than its own mean would.

    A coefficient of determination cannot answer this for a nonlinear model: it
    depends on how far the measured concentrations happen to span, so the same
    mechanism can read anywhere from weak to strong depending on the range chosen,
    and a model that fits nothing at all can still land above any fixed cutoff. An
    F-test against a model with only an intercept (its own mean) asks the well-posed
    question instead: does the fitted shape explain the scatter significantly better
    than no shape at all, at the 1% level chosen to match `_heteroscedastic`.

    With `weights` (the reciprocal of sigma) both sums of squares are weighted as in
    the fit, and the constant model is the weighted mean. The F statistic assumes
    errors of equal size, which only the weighted residuals have.

    The statistic behind the verdict is appended to `stats_out` if given, whether or
    not it ends up warranting a message.
    """
    dof1 = n_estimated - 1
    dof2 = conc.size - n_estimated
    if dof1 < 1 or dof2 < 1:
        return []
    if fitted is None:
        fitted = model(conc, *model.ordered(params))
    squared_weights = np.ones_like(signal) if weights is None else weights**2
    centre = float(np.sum(squared_weights * signal) / np.sum(squared_weights))
    ss_res = float(np.sum(squared_weights * (signal - fitted) ** 2))
    ss_tot = float(np.sum(squared_weights * (signal - centre) ** 2))
    if ss_tot <= 0:
        # Every measurement is identical, so the constant model already explains all of it exactly. Anything
        # the fit adds on top is noise it invented, and there is no variance left to run an F-test against.
        return [] if ss_res <= 0 else [DiagnosticCode.NO_FIT]

    f_statistic = ((ss_tot - ss_res) / dof1) / (ss_res / dof2) if ss_res > 0 else float("inf")
    p_value = float(stats.f.sf(f_statistic, dof1, dof2)) if np.isfinite(f_statistic) else 0.0
    if stats_out is not None:
        stats_out.append(
            Statistic(
                name="model_vs_constant",
                statistic=f_statistic,
                p_value=p_value,
                alpha=_MODEL_VS_CONSTANT_ALPHA,
            )
        )
    if p_value < _MODEL_VS_CONSTANT_ALPHA:
        return []
    return [DiagnosticCode.NO_FIT]


def _spearman_against(values: NDArray[np.float64], samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Spearman coefficient between `values` and each row of `samples`, with ties given average ranks."""
    x = stats.rankdata(values)
    x = x - x.mean()
    y = stats.rankdata(samples, axis=1)
    y = y - y.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(y**2, axis=1) * float(x @ x))
    return np.divide(y @ x, norm, out=np.zeros(samples.shape[0]), where=norm > 0)


def _residual_projector(
    conc: NDArray[np.float64],
    model: Model,
    params: Mapping[str, float],
    fixed_names: tuple[str, ...],
    units: Mapping[str, float],
) -> NDArray[np.float64]:
    """The projection `I - H` that takes errors to residuals, for the fit linearised at `params`.

    `H` is the hat matrix of the Jacobian of the free parameters, taken by central
    differences: one-sided at a bound, relative for a logarithmic parameter, and
    otherwise scaled by the larger of the value and its entry in `units`.
    """
    columns = []
    for name in model.params:
        if name in fixed_names:
            continue
        value = float(params[name])
        if model.is_log_scale(name):
            low, high = value / (1.0 + 1e-6), value * (1.0 + 1e-6)
        else:
            step = 1e-6 * max(abs(value), abs(units.get(name, 0.0))) or 1e-6
            low, high = value - step, value + step
        low, high = max(low, model.lower(name)), min(high, model.upper(name))
        if high <= low:
            continue
        columns.append(
            (model(conc, *model.ordered({**params, name: high})) - model(conc, *model.ordered({**params, name: low})))
            / (high - low)
        )
    identity = np.eye(conc.size)
    if not columns:
        return identity
    jac = np.column_stack(columns)
    norms = np.linalg.norm(jac, axis=0)
    jac = jac[:, norms > 0] / norms[norms > 0]
    if jac.shape[1] == 0:
        return identity
    basis, singular, _ = np.linalg.svd(jac, full_matrices=False)
    basis = basis[:, singular > 1e-8]
    return identity - basis @ basis.T


# Draws from which the null distribution of the heteroscedasticity statistic is simulated. The seed is fixed so that
# a diagnosis can be reproduced; 20000 draws put the standard error of a p-value near 0.01 at 0.0007.
_HETEROSCEDASTICITY_DRAWS = 20_000
_HETEROSCEDASTICITY_SEED = 0


def _heteroscedastic(
    conc: NDArray[np.float64],
    signal: NDArray[np.float64],
    model: Model,
    params: Mapping[str, float],
    stats_out: list[Statistic] | None = None,
    fitted: NDArray[np.float64] | None = None,
    fixed_names: tuple[str, ...] = (),
    units: Mapping[str, float] | None = None,
) -> list[DiagnosticCode]:
    """Test whether the size of the residuals grows with the fitted value.

    Unweighted least squares assumes the measurement error is the same size at every
    point. Fluorescence, luminescence and absorbance do not work that way: the error
    scales with the signal, so the points near saturation are the noisiest. Fitting
    such data without weights costs precision and, when the half-saturation constant
    sits near the top of the measured range, produces intervals that are too narrow.

    The statistic is the Spearman correlation between the absolute residuals and the
    fitted values, tested one-sided at the 1% level. The residuals of a fit are not an
    independent sample: they are correlated, and those at points that pin a parameter
    are smaller than the rest. The reference distribution is therefore simulated, by
    passing homoscedastic Gaussian errors through the projection that the fit
    linearised at the estimate applies to them. Against the distribution for
    independent pairs, the test would fire on too many clean fits at the sizes of a
    titration.

    The statistic behind the verdict is appended to `stats_out` if given, whether or
    not it ends up warranting a message, so that a caller can apply its own
    significance level or multiple-comparison correction instead of the fixed one
    used here.
    """
    if conc.size < 8:
        return []
    if fitted is None:
        fitted = model(conc, *model.ordered(params))
    residuals = np.abs(signal - fitted)
    if np.allclose(residuals, 0.0) or np.ptp(fitted) == 0:
        return []

    rho = float(_spearman_against(fitted, residuals[None, :])[0])
    projector = _residual_projector(conc, model, params, fixed_names, units or {})
    rng = np.random.default_rng(_HETEROSCEDASTICITY_SEED)
    exceed = 0
    remaining = _HETEROSCEDASTICITY_DRAWS
    while remaining > 0:
        # Drawn in blocks so that the memory needed does not grow with the number of points times the draws.
        block = min(remaining, 2000)
        null = _spearman_against(fitted, np.abs(rng.standard_normal((block, conc.size)) @ projector))
        exceed += int(np.count_nonzero(null >= rho - 1e-12))
        remaining -= block
    # One-sided: only growing with the fitted value (rho > 0) is the failure mode weighting addresses.
    p_one_sided = (1 + exceed) / (1 + _HETEROSCEDASTICITY_DRAWS)
    if stats_out is not None:
        stats_out.append(
            Statistic(
                name="heteroscedasticity",
                statistic=float(rho),
                p_value=float(p_one_sided),
                alpha=_HETEROSCEDASTICITY_ALPHA,
            )
        )
    if rho <= 0 or p_one_sided >= _HETEROSCEDASTICITY_ALPHA:
        return []
    return [DiagnosticCode.HETEROSCEDASTIC]


def _diagnose_coded(
    conc: NDArray[np.float64],
    signal: NDArray[np.float64],
    model: Model,
    params: Mapping[str, float],
    intervals: Mapping[str, Interval] | None = None,
    receptor_conc: float | None = None,
    fixed_names: tuple[str, ...] = (),
    weighted: bool = False,
    stats_out: list[Statistic] | None = None,
    fitted: NDArray[np.float64] | None = None,
    sigma: NDArray[np.float64] | None = None,
) -> tuple[DiagnosticCode, ...]:
    """Return the diagnostic codes that apply.

    Callers filter on these codes. For example, when the amplitude is shared in a
    global fit, the remark that the half-saturation constant and the amplitude
    cannot be separated no longer applies and is therefore suppressed.

    Args:
        conc: Ligand concentration.
        signal: Observed signal.
        model: The model that was fitted.
        params: Fitted parameters.
        intervals: Confidence intervals, used for the Hill coefficient check
            and to flag parameters whose limits are undetermined.
        receptor_conc: Concentration of the fixed partner. Ignored when the model
            declares a `receptor` role, since such a model already solves the
            depletion this would warn about.
        fixed_names: Parameters that were held constant, exempt from the
            stuck-at-a-bound check.
        weighted: Whether per-point sigma was supplied. Suppresses the
            heteroscedasticity check, which only asks whether weights are needed.
        stats_out: When given, the statistics behind the model-vs-constant,
            residual-shape and heteroscedasticity checks are appended to it,
            whether or not they end up warranting a message. See `Statistic`.
        fitted: Precomputed model values at `conc`. The model is evaluated once when
            these values are omitted.
        sigma: Per-point standard deviations the fit was weighted by. The F-test
            against a constant and the lag-1 autocorrelation of the residuals are
            then computed on the residuals divided by sigma, and `weighted` is
            implied.
    """
    loc = float(params[model.location])
    weights = None if sigma is None else 1.0 / np.asarray(sigma, dtype=float)
    weighted = weighted or weights is not None

    msgs: list[DiagnosticCode] = []
    cmax = float(conc.max())
    # A blank sits at the baseline rather than on the saturated side, so the lowest titrated concentration is the
    # lowest nonzero one.
    titrated = conc[conc > 0]
    cmin = float(titrated.min()) if titrated.size else 0.0
    n_points = len(conc)
    # Fixed parameters are not counted (the same counting as the degrees of freedom in `fit_global`).
    # A shared parameter costs less than one parameter, but is counted as a whole one to stay on the safe side.
    n_estimated = len(model.params) - len(fixed_names or ())
    if fitted is None:
        fitted = model(conc, *model.ordered(params))

    # --- When the model and the data do not match at all, say so before anything else. A saturation curve
    # still fits as a horizontal line with the amplitude collapsed to 0.
    spread = float(signal.max() - signal.min())
    amplitude = float(params[model.amplitude])

    if spread > 0 and abs(amplitude) <= 0.01 * spread:
        msgs.append(DiagnosticCode.AMPLITUDE_COLLAPSED)

    # A magnitude in the unit of each parameter, taken from the data, for the checks that need one.
    signal_unit = float(np.ptp(signal)) or float(np.abs(signal).max())
    units = {model.amplitude: signal_unit, model.location: cmax}
    if model.baseline is not None:
        units[model.baseline] = signal_unit
    if model.receptor is not None:
        units[model.receptor] = cmax

    msgs.extend(_no_fit(conc, signal, model, params, n_estimated, stats_out, fitted, weights))

    # --- Whether the residuals have systematic structure. Even with a high coefficient of determination, a
    # biased sign pattern means the shape of the model does not match the mechanism.
    msgs.extend(_residual_structure(conc, signal, model, params, stats_out, fitted, weights))

    # --- If the size of the error differs from point to point, say that weights should be supplied.
    if not weighted:
        msgs.extend(_heteroscedastic(conc, signal, model, params, stats_out, fitted, tuple(fixed_names or ()), units))

    # --- A value stuck at a bound is a product of the constraint, not an estimate, so it cannot be reported.
    already = set(msgs)
    signal_unit = float(np.ptp(signal)) or float(np.abs(signal).max())
    units = {model.amplitude: signal_unit, model.location: cmax}
    if model.baseline is not None:
        units[model.baseline] = signal_unit
    if model.receptor is not None:
        units[model.receptor] = cmax
    for name in model.params:
        if name in (fixed_names or ()):
            continue
        if name == model.amplitude and DiagnosticCode.AMPLITUDE_COLLAPSED in already:
            continue
        value = float(params[name])
        for bound in (model.lower(name), model.upper(name)):
            if not np.isfinite(bound) or not _at_bound(value, bound, model.is_log_scale(name), units.get(name)):
                continue
            msgs.append(DiagnosticCode.PARAM_AT_BOUND)
            break

    # The placement checks are thresholds on fractional occupancy, written as multiples of the location for a slope
    # of 1: 3 times the location is 75% occupancy, 10 times is 91%, and a tenth is 9%. A curve of slope n reaches the
    # same occupancy at the multiple raised to the power 1/n.
    slope = abs(float(params[model.exponent])) if model.exponent is not None else 1.0
    if not (np.isfinite(slope) and slope > 0):
        slope = 1.0

    def multiple(factor: float) -> float:
        with np.errstate(over="ignore"):
            return float(np.power(factor, 1.0 / slope))

    if cmax < multiple(3.0) * loc:
        msgs.append(DiagnosticCode.NOT_SATURATED)
    elif cmax < multiple(10.0) * loc:
        msgs.append(DiagnosticCode.WEAKLY_SATURATED)

    if n_points < 2 * n_estimated:
        msgs.append(DiagnosticCode.FEW_POINTS)

    near = int(np.count_nonzero((conc > loc / multiple(3.0)) & (conc < loc * multiple(3.0))))
    if near < 2:
        msgs.append(DiagnosticCode.NO_POINTS_NEAR_KD)

    if cmin > loc:
        msgs.append(DiagnosticCode.KD_EXTRAPOLATED)

    if model.baseline is not None and not np.any(conc <= loc / multiple(10.0)):
        msgs.append(DiagnosticCode.NO_LOW_CONC)

    # A model that declares a receptor role already solves the depletion, so recommending one would be
    # pointing at the model in use.
    if model.receptor is None and receptor_conc is not None and receptor_conc > loc / 10:
        msgs.append(DiagnosticCode.LIGAND_DEPLETION)

    # Whether the exponent differs significantly from 1 is decided by whether its interval contains 1.
    # Only an exponent the model calls cooperative is interpreted this way; a dose-response slope is a
    # description of the curve, and a slope near 1 there is the ordinary case rather than a finding.
    coop = model.exponent if model.cooperative else None
    if coop is not None and intervals is not None and coop in intervals:
        n_interval = intervals[coop]
        # A zero-width interval means the residuals left nothing to estimate a spread from, which is an
        # absence of information rather than perfect knowledge. Reading a direction off one would turn
        # the last bit of floating-point rounding into a claim about a mechanism, so it is refused for
        # the same reason an unbounded interval is.
        if not n_interval.bounded or n_interval.zero_width:
            msgs.append(DiagnosticCode.HILL_N_UNDETERMINED)
        elif n_interval.contains(1.0):
            msgs.append(DiagnosticCode.HILL_N_INCLUDES_ONE)
        elif n_interval.upper is not None and n_interval.upper < 1.0:
            msgs.append(DiagnosticCode.HILL_N_BELOW_ONE)
        else:
            # The direction people set out to claim, and the one an artefact reproduces most easily.
            msgs.append(DiagnosticCode.HILL_N_ABOVE_ONE)

    # A parameter with one undetermined limit must not be reported with significant figures. The
    # cooperative exponent is excluded: HILL_N_UNDETERMINED already covers it above, by role rather
    # than by the literal name `hill` happens to use.
    if intervals is not None:
        undetermined = any(name in intervals and not intervals[name].bounded and name != coop for name in model.params)
        if undetermined:
            msgs.append(DiagnosticCode.LIMIT_UNDETERMINED)

    return tuple(msgs)
