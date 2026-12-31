"""Whether known parameters are recovered, and whether the diagnostics fire as intended."""

from __future__ import annotations

import numpy as np
import pytest

from affinityfit import diagnose, fit, hill, langmuir


def make_data(kd=10.0, bmax=1.0, baseline=0.02, cmax_factor=30.0, n=12, noise=0.0, seed=0):
    """Synthesise titration data from known parameters."""
    conc = np.concatenate([[0.0], np.logspace(np.log10(kd / 30), np.log10(kd * cmax_factor), n - 1)])
    signal = langmuir(conc, kd, bmax, baseline)
    if noise:
        signal = signal + np.random.default_rng(seed).normal(0.0, noise * bmax, size=signal.shape)
    return conc, signal


def test_recovers_known_kd_without_noise():
    conc, signal = make_data(kd=10.0, bmax=1.0, baseline=0.02)
    res = fit(conc, signal)
    assert res.params["kd"] == pytest.approx(10.0, rel=1e-6)
    assert res.params["bmax"] == pytest.approx(1.0, rel=1e-6)
    assert res.params["baseline"] == pytest.approx(0.02, rel=1e-6)
    assert res.r_squared > 0.9999
    assert res.warnings == ()


def test_recovers_known_kd_with_noise():
    conc, signal = make_data(kd=47.0, bmax=250.0, baseline=5.0, n=12, noise=0.02, seed=42)
    res = fit(conc, signal)
    assert res.params["kd"] == pytest.approx(47.0, rel=0.15)
    assert res.params["kd"] - res.ci95["kd"] < 47.0 < res.params["kd"] + res.ci95["kd"]


def test_recovers_nanomolar_kd():
    """Whether the fit stays numerically stable at a nanomolar Kd expressed in molar units."""
    conc, signal = make_data(kd=4.7e-8, bmax=1.0, baseline=0.0, n=10)
    res = fit(conc, signal)
    assert res.params["kd"] == pytest.approx(4.7e-8, rel=1e-5)


def test_confidence_interval_widens_with_noise():
    conc, clean = make_data(kd=10.0, n=12, noise=0.0)
    _, noisy = make_data(kd=10.0, n=12, noise=0.05, seed=1)
    ci_clean = fit(conc, clean).ci95["kd"]
    ci_noisy = fit(conc, noisy).ci95["kd"]
    assert ci_noisy > ci_clean


def test_location_property_follows_the_model():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    assert res.location == res.params["kd"]


def test_fixed_parameter_is_reported_and_held():
    conc, signal = make_data(kd=10.0, baseline=0.0)
    res = fit(conc, signal, fixed={"baseline": 0.0})
    assert res.params["baseline"] == 0.0
    assert res.ci95["baseline"] == 0.0
    assert res.fixed == {"baseline": 0.0}
    assert "(fixed)" in res.report()
    assert res.params["kd"] == pytest.approx(10.0, rel=1e-4)


def test_rejects_more_parameters_than_points():
    conc = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="data point"):
        fit(conc, np.array([0.1, 0.2]))


# --------------------------------------------------------------------- diagnostics


def test_warns_when_saturation_not_reached():
    conc, signal = make_data(kd=100.0, cmax_factor=2.0, n=8)
    assert "not_saturated" in {diagnostic.code for diagnostic in fit(conc, signal).warnings}


def test_warns_when_max_conc_below_10x_kd():
    conc, signal = make_data(kd=100.0, cmax_factor=5.0, n=8)
    assert "weakly_saturated" in {diagnostic.code for diagnostic in fit(conc, signal).warnings}


def test_warns_on_too_few_points():
    conc, signal = make_data(kd=10.0, n=5)
    assert "few_points" in {diagnostic.code for diagnostic in fit(conc, signal).warnings}


def test_warns_when_no_points_near_kd():
    conc = np.array([0.0, 0.05, 0.1, 0.2, 0.5, 100.0, 300.0, 1000.0])
    signal = langmuir(conc, 10.0, 1.0, 0.0)
    assert "no_points_near_kd" in {diagnostic.code for diagnostic in fit(conc, signal).warnings}


def test_warns_when_no_points_below_kd():
    conc = np.array([0.12, 0.25, 0.5, 1.0, 2.0])
    signal = langmuir(conc, 0.047, 1.0, 0.0)
    res = fit(conc, signal)
    assert conc.min() > res.location
    assert "kd_extrapolated" in {diagnostic.code for diagnostic in res.warnings}


def test_no_extrapolation_warning_when_low_points_exist():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    assert conc.min() == 0.0
    assert "kd_extrapolated" not in {diagnostic.code for diagnostic in res.warnings}


def test_a_blank_does_not_hide_extrapolation():
    """The blank sits at the baseline, so it is not a titrated point below Kd."""
    conc = np.array([0.0, 30, 60, 100, 200, 400, 800, 1600, 3200])
    signal = langmuir(conc, 10.0, 1.0, 0.0) + np.random.default_rng(0).normal(0, 0.01, conc.size)
    res = fit(conc, signal)
    assert conc[conc > 0].min() > res.location
    assert "kd_extrapolated" in {diagnostic.code for diagnostic in res.warnings}


def hill_codes(conc, n):
    params = {"kd": 10.0, "bmax": 1.0, "baseline": 0.0, "n": n}
    return {diagnostic.code for diagnostic in diagnose(conc, hill(conc, *hill.ordered(params)), hill, params)}


@pytest.mark.parametrize(
    ("top", "n", "expected"),
    [
        (50.0, 0.5, "not_saturated"),  # 69% occupancy at the highest concentration
        (150.0, 0.5, "weakly_saturated"),  # 79%
        (25.0, 3.0, None),  # 94%
        (25.0, 1.0, "not_saturated"),  # 71%, the hyperbola as before
    ],
)
def test_saturation_is_judged_by_occupancy_at_the_fitted_slope(top, n, expected):
    conc = np.concatenate([[0.0], np.logspace(-1, np.log10(top), 11)])
    codes = hill_codes(conc, n) & {"not_saturated", "weakly_saturated"}
    assert codes == ({expected} if expected else set())


def test_points_near_the_midpoint_are_counted_at_the_fitted_slope():
    """A steep curve rises from 25% to 75% occupancy over a narrower range than Kd/3 to 3 Kd."""
    conc = np.array([0.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0])
    assert "no_points_near_kd" not in hill_codes(conc, 1.0)
    assert "no_points_near_kd" in hill_codes(conc, 4.0)


def test_a_shallow_curve_needs_lower_concentrations_for_the_baseline():
    """At a slope of 0.5, Kd/20 is still at 18% occupancy rather than below 9%."""
    conc = np.logspace(np.log10(0.5), 3, 12)
    assert "no_low_conc" not in hill_codes(conc, 1.0)
    assert "no_low_conc" in hill_codes(conc, 0.5)


def test_warns_on_ligand_depletion():
    conc, signal = make_data(kd=10.0)
    assert "ligand_depletion" in {diagnostic.code for diagnostic in fit(conc, signal, receptor_conc=5.0).warnings}


def test_no_depletion_warning_when_receptor_is_dilute():
    conc, signal = make_data(kd=10.0)
    assert "ligand_depletion" not in {diagnostic.code for diagnostic in fit(conc, signal, receptor_conc=0.1).warnings}


def test_diagnose_returns_structured_english_diagnostics():
    from affinityfit import michaelis

    conc = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    diagnostics = diagnose(conc, np.zeros_like(conc), michaelis, {"km": 1.6, "vmax": 1.0, "baseline": 0.0})
    assert all(diagnostic.message.isascii() for diagnostic in diagnostics)
    assert "weakly_saturated" in {diagnostic.code for diagnostic in diagnostics}


# ----------------------------------------------------------- plotting data and report


def test_report_contains_labels_and_unit():
    conc, signal = make_data(kd=10.0)
    text = fit(conc, signal, unit="nM").report()
    assert "Kd" in text and "nM" in text and "R^2" in text and "langmuir" in text


def test_predict_matches_model():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    assert res.predict(res.location) == pytest.approx(res.params["baseline"] + res.params["bmax"] / 2, rel=1e-9)
    np.testing.assert_allclose(res.predict(conc), langmuir(conc, *res.values))


def test_residuals_are_small_for_clean_data():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    assert np.abs(res.residuals(conc, signal)).max() < 1e-6


def test_curve_is_log_spaced_and_covers_kd():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    x, y = res.curve()
    assert len(x) == len(y) == 300
    assert x[0] == pytest.approx(res.location / 100)
    assert x[-1] == pytest.approx(res.location * 100)
    ratios = x[1:] / x[:-1]
    assert ratios.std() / ratios.mean() < 1e-9
    assert np.all(np.diff(y) > 0)


def test_curve_respects_explicit_range():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    x, _ = res.curve(0.5, 50.0, n=17)
    assert len(x) == 17
    assert x[0] == pytest.approx(0.5)
    assert x[-1] == pytest.approx(50.0)


def test_curve_rejects_nonpositive_and_inverted_range():
    conc, signal = make_data(kd=10.0)
    res = fit(conc, signal)
    with pytest.raises(ValueError, match="must be positive"):
        res.curve(0.0, 10.0)
    with pytest.raises(ValueError, match="greater than conc_min"):
        res.curve(10.0, 1.0)


def test_matplotlib_is_not_required_to_import_affinityfit():
    """The library itself never touches matplotlib.

    Plotting is the job of the sample examples/plot_fit.py, which is not part of the distribution.
    """
    import subprocess
    import sys as _sys

    code = (
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "import affinityfit\n"
        "import numpy as np\n"
        "c = np.array([0.0, 1, 3, 10, 30, 100, 300])\n"
        "s = affinityfit.langmuir(c, 10.0, 1.0, 0.0)\n"
        "r = affinityfit.fit(c, s)\n"
        "x, y = r.curve()\n"
        "assert abs(r.params['kd'] - 10.0) < 1e-6 and len(x) == 300\n"
        "assert 'matplotlib.pyplot' not in sys.modules\n"
        "print('ok')\n"
    )
    out = subprocess.run([_sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "ok" in out.stdout
