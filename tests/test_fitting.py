"""Tests for the global fit (sharing and fixing parameters).

The main subject is a two-state binding assay of the kind reported for a redox-sensitive
ligand: two forms of a receptor (here "oxidized" and "reduced") are titrated with the same
ligand, sharing one amplitude, and the measured range for one form falls well short of its
Kd (0.2-1.6 mM against Kd = 9.0 mM, or 0.18 times Kd), which is what makes sharing decisive.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from affinityfit import Dataset, diagnose, fit, fit_global, langmuir

# Measured range for a two-state titration where one form saturates and the other does not.
L_TWO_STATE = np.array([0.2, 0.32, 0.5, 0.8, 1.1, 1.6])
KD_OX, KD_RED, IMAX = 1.1, 9.0, 1.0
PROTEIN_MM = 8.4e-3  # 8.4 uM


def _assert_read_only[K, V](mapping: Mapping[K, V], key: K, value: V) -> None:
    with pytest.raises(TypeError):
        cast(MutableMapping[K, V], mapping)[key] = value


def iqr(values):
    """Interquartile range. Used to compare spread because it is robust to outliers."""
    return np.percentile(values, 75) - np.percentile(values, 25)


def sat(conc, kd, imax):
    """Saturation curve without a baseline."""
    return langmuir(conc, kd, imax, 0.0)


def two_state_datasets(noise=0.0, seed=0, conc=L_TWO_STATE):
    rng = np.random.default_rng(seed)
    out = []
    for name, kd in (("oxidized", KD_OX), ("reduced", KD_RED)):
        y = sat(conc, kd, IMAX)
        if noise:
            y = y + rng.normal(0, noise * IMAX, conc.size)
        out.append(Dataset(name, conc, y, receptor_conc=PROTEIN_MM))
    return out


# --------------------------------------------------------------- Basic behaviour


def test_shared_parameter_has_identical_value_across_datasets():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    assert res.params["oxidized"]["bmax"] == res.params["reduced"]["bmax"]


def test_fixed_parameter_stays_exactly_at_given_value():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    for name in res.names:
        assert res.params[name]["baseline"] == 0.0
        assert res.intervals[name]["baseline"].half_width == 0.0
    assert res.fixed == {"baseline": 0.0}


def test_number_of_free_parameters():
    ds = two_state_datasets()
    # kd free x2 + bmax shared x1 + baseline fixed = 3
    assert fit_global(ds, shared=["bmax"], fixed={"baseline": 0.0}).n_free_params == 3
    # kd free x2 + bmax free x2 + baseline fixed = 4
    assert fit_global(ds, fixed={"baseline": 0.0}).n_free_params == 4
    # everything free = 6
    assert fit_global(ds).n_free_params == 6
    # kd shared as well = 1 + 1 = 2
    assert fit_global(ds, shared=["kd", "bmax"], fixed={"baseline": 0.0}).n_free_params == 2


def test_recovers_both_kd_values_without_noise():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    assert res.params["oxidized"]["kd"] == pytest.approx(KD_OX, rel=1e-4)
    assert res.params["reduced"]["kd"] == pytest.approx(KD_RED, rel=1e-4)
    assert res.params["oxidized"]["bmax"] == pytest.approx(IMAX, rel=1e-4)
    assert res.r_squared > 0.9999


def test_single_dataset_with_fixed_parameter_is_allowed():
    """One dataset plus a fixed parameter: an ordinary fit with one amplitude held constant."""
    conc = np.array([0.2, 0.5, 1.0, 2.0, 5.0])
    y = sat(conc, 1.0, 0.85)
    res = fit_global([Dataset("only", conc, y)], fixed={"bmax": 0.85, "baseline": 0.0})
    assert res.n_free_params == 1
    assert res.params["only"]["bmax"] == 0.85
    assert res.params["only"]["kd"] == pytest.approx(1.0, rel=1e-4)


# ------------------------------------------- Sharing rescues identifiability


def test_sharing_bmax_rescues_unidentifiable_dataset_and_is_selected_by_aicc():
    """For the reduced state the highest concentration is only 0.18 times Kd, so on its own it is undetermined.

    Check that the spread with sharing is smaller by an order of magnitude than without it, and
    that AICc selects the shared amplitude. With n = 12 and k = 3 when shared or 4 when not, n/k
    is only 3 to 4, so the uncorrected AIC leans towards the side with more parameters. AICc
    selected the shared amplitude in 59 of these 60 noise realisations, and the threshold is set
    at 90%.
    """
    assert L_TWO_STATE.max() / KD_RED < 0.2  # confirm the premise

    kd_shared, kd_free, aicc_prefers_sharing = [], [], 0
    for seed in range(60):
        ds = two_state_datasets(noise=0.05, seed=seed)
        shared = fit_global(ds, shared=["bmax"], fixed={"baseline": 0.0}, ci="asymptotic")
        free = fit_global(ds, fixed={"baseline": 0.0}, ci="asymptotic")
        kd_shared.append(shared.params["reduced"]["kd"])
        kd_free.append(free.params["reduced"]["kd"])
        aicc_prefers_sharing += shared.aicc < free.aicc
    kd_shared, kd_free = np.array(kd_shared), np.array(kd_free)

    assert np.median(kd_shared) == pytest.approx(KD_RED, rel=0.25)
    assert iqr(kd_shared) < iqr(kd_free) / 10
    # without sharing the estimate falls far from the true value
    assert abs(np.median(kd_free) - KD_RED) > abs(np.median(kd_shared) - KD_RED)
    assert aicc_prefers_sharing >= 54, aicc_prefers_sharing


def test_note_explains_that_sharing_enables_the_estimate():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    assert "shared_amplitude_identifies_location" in {diagnostic.code for diagnostic in res.notes}


def test_sharing_suppresses_the_contradictory_saturation_warning():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    assert "not_saturated" not in {diagnostic.code for diagnostic in res.warnings}
    free = fit_global(two_state_datasets(), fixed={"baseline": 0.0})
    assert "not_saturated" in {diagnostic.code for diagnostic in free.warnings}


def test_fixed_baseline_suppresses_the_baseline_warning():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    assert "no_low_conc" not in {diagnostic.code for diagnostic in res.warnings}
    free = fit_global(two_state_datasets(), shared=["bmax"])
    assert "no_low_conc" in {diagnostic.code for diagnostic in free.warnings}


def test_actionable_advice_survives_suppression():
    res = fit_global(two_state_datasets(), shared=["bmax"], fixed={"baseline": 0.0})
    assert "no_points_near_kd" in {diagnostic.code for diagnostic in res.warnings}


def test_warns_and_suggests_sharing_when_bmax_is_free():
    res = fit_global(two_state_datasets(), fixed={"baseline": 0.0})
    assert "unshared_amplitude" in {diagnostic.code for diagnostic in res.warnings}


def far_short_of_saturation(noise=0.002, seed=0):
    """Two titrations that stop at a tenth of Kd or less, so that neither reaches half saturation."""
    conc = np.array([0.0, 0.1, 0.2, 0.5, 1, 2, 3, 5])
    rng = np.random.default_rng(seed)
    return [
        Dataset(name, conc, sat(conc, kd, IMAX) + rng.normal(0, noise, conc.size))
        for name, kd in (("a", 50.0), ("b", 80.0))
    ]


def test_sharing_between_unsaturated_datasets_identifies_nothing():
    """Curves that all stop short of half saturation fix only the ratio of amplitude to location, shared or not."""
    res = fit_global(far_short_of_saturation(), shared=["bmax"])
    for name in res.names:
        codes = {diagnostic.code for diagnostic in res.diagnostics_per[name]}
        assert "not_saturated" in codes
        assert "shared_amplitude_identifies_location" not in codes
        assert not res.intervals[name]["kd"].bounded


def test_a_fixed_amplitude_identifies_an_unsaturated_location():
    """With the amplitude held at a known value, a curve that never saturates still determines its location."""
    datasets = far_short_of_saturation()
    res = fit_global(datasets, fixed={"bmax": IMAX})
    single = fit(datasets[0].conc, datasets[0].observed, fixed={"bmax": IMAX})
    for codes, interval in [
        *(({d.code for d in res.diagnostics_per[name]}, res.intervals[name]["kd"]) for name in res.names),
        ({d.code for d in single.diagnostics}, single.intervals["kd"]),
    ]:
        assert not codes & {"not_saturated", "weakly_saturated", "unshared_amplitude"}
        assert interval.bounded


def test_aicc_is_stricter_than_aic_on_the_same_fit():
    """The correction term is always positive, so AICc is at least as large as AIC."""
    ds = two_state_datasets(noise=0.05, seed=0)
    results = [
        fit_global(ds, fixed={"baseline": 0.0}, ci="asymptotic"),
        fit_global(ds, shared=["bmax"], fixed={"baseline": 0.0}, ci="asymptotic"),
    ]
    for res in results:
        assert res.aicc > res.aic


def test_aicc_correction_shrinks_as_the_sample_grows():
    """AICc is only meaningfully stricter than AIC at small n/k; the gap should vanish for a large sample.

    This is checked without recomputing `_corrected_aic`'s own formula, so a bug in that formula (say, a
    wrong exponent) would not be mirrored into the expectation here.
    """
    small = two_state_datasets(noise=0.05, seed=0, conc=L_TWO_STATE)
    large_conc = np.concatenate([[0.0], np.logspace(-1, 3, 200)])
    large = two_state_datasets(noise=0.05, seed=0, conc=large_conc)

    small_res = fit_global(small, fixed={"baseline": 0.0}, ci="asymptotic")
    large_res = fit_global(large, fixed={"baseline": 0.0}, ci="asymptotic")

    small_gap = small_res.aicc - small_res.aic
    large_gap = large_res.aicc - large_res.aic
    assert small_gap > 0
    assert large_gap > 0
    assert large_gap < small_gap / 10


def test_aicc_is_infinite_when_the_sample_cannot_support_the_parameters():
    conc = np.array([1.0, 10.0, 100.0])
    res = fit_global([Dataset("d", conc, langmuir(conc, 10.0, 1.0, 0.0))], ci="asymptotic")
    assert res.n_points - res.n_free_params - 1 <= 0
    assert res.aicc == np.inf


def test_aicc_reaches_the_per_dataset_result():
    ds = two_state_datasets(noise=0.05, seed=0)
    res = fit_global(ds, shared=["bmax"], fixed={"baseline": 0.0}, ci="asymptotic")
    sub = res.result_for("reduced")
    assert sub.aicc == res.aicc
    assert sub.aic == res.aic


# --------------------------------------------------------------- API and validation


def test_fit_result_mappings_are_copied_read_only_and_refrozen_by_replace():
    base = fit_global(
        two_state_datasets(noise=0.02, seed=5),
        shared=["bmax"],
        fixed={"baseline": 0.0},
        ci="asymptotic",
    ).result_for("oxidized")
    params = dict(base.params)
    intervals = dict(base.intervals)
    fixed = dict(base.fixed)
    expected_params = dict(params)
    expected_intervals = dict(intervals)
    expected_fixed = dict(fixed)

    result = replace(base, params=params, intervals=intervals, fixed=fixed)
    params.clear()
    intervals.clear()
    fixed.clear()

    assert result.params == expected_params
    assert result.intervals == expected_intervals
    assert result.fixed == expected_fixed
    _assert_read_only(result.params, "kd", result.params["kd"])
    _assert_read_only(result.intervals, "kd", result.intervals["kd"])
    _assert_read_only(result.fixed, "baseline", result.fixed["baseline"])

    replaced = replace(result)
    assert replaced.params is not result.params
    assert replaced.intervals is not result.intervals
    assert replaced.fixed is not result.fixed
    _assert_read_only(replaced.params, "kd", replaced.params["kd"])
    _assert_read_only(replaced.intervals, "kd", replaced.intervals["kd"])
    _assert_read_only(replaced.fixed, "baseline", replaced.fixed["baseline"])


def test_global_result_copies_and_freezes_every_mapping():
    base = fit_global(
        two_state_datasets(noise=0.02, seed=5),
        shared=["bmax"],
        fixed={"baseline": 0.0},
        ci="asymptotic",
    )
    order = tuple(reversed(base.names))
    params = {name: dict(base.params[name]) for name in order}
    intervals = {name: dict(base.intervals[name]) for name in order}
    fixed = dict(base.fixed)
    r_squared_per = {name: base.r_squared_per[name] for name in order}
    n_points_per = {name: base.n_points_per[name] for name in order}
    diagnostics_per = {name: base.diagnostics_per[name] for name in order}
    statistics_per = {name: base.statistics_per[name] for name in order}
    receptor_conc_per = {name: base.receptor_conc_per[name] for name in order}
    expected_params = {name: dict(values) for name, values in params.items()}
    expected_intervals = {name: dict(values) for name, values in intervals.items()}
    expected_fixed = dict(fixed)
    expected_r_squared_per = dict(r_squared_per)
    expected_n_points_per = dict(n_points_per)
    expected_diagnostics_per = dict(diagnostics_per)
    expected_statistics_per = dict(statistics_per)
    expected_receptor_conc_per = dict(receptor_conc_per)

    result = replace(
        base,
        params=params,
        intervals=intervals,
        fixed=fixed,
        r_squared_per=r_squared_per,
        n_points_per=n_points_per,
        diagnostics_per=diagnostics_per,
        statistics_per=statistics_per,
        receptor_conc_per=receptor_conc_per,
    )
    params[order[0]]["kd"] = -1.0
    intervals[order[0]]["kd"] = intervals[order[0]]["bmax"]
    for source in (
        params,
        intervals,
        fixed,
        r_squared_per,
        n_points_per,
        diagnostics_per,
        statistics_per,
        receptor_conc_per,
    ):
        source.clear()

    assert result.params == expected_params
    assert expected_params == result.params
    assert result.intervals == expected_intervals
    assert result.fixed == expected_fixed
    assert result.r_squared_per == expected_r_squared_per
    assert result.n_points_per == expected_n_points_per
    assert result.diagnostics_per == expected_diagnostics_per
    assert result.statistics_per == expected_statistics_per
    assert result.receptor_conc_per == expected_receptor_conc_per
    assert result.names == order
    assert result.intervals["oxidized"]["bmax"] is result.intervals["reduced"]["bmax"]

    name = order[0]
    _assert_read_only(result.params, name, result.params[name])
    _assert_read_only(result.params[name], "kd", result.params[name]["kd"])
    _assert_read_only(result.intervals, name, result.intervals[name])
    _assert_read_only(result.intervals[name], "kd", result.intervals[name]["kd"])
    _assert_read_only(result.fixed, "baseline", result.fixed["baseline"])
    _assert_read_only(result.r_squared_per, name, result.r_squared_per[name])
    _assert_read_only(result.n_points_per, name, result.n_points_per[name])
    _assert_read_only(result.diagnostics_per, name, result.diagnostics_per[name])
    _assert_read_only(result.statistics_per, name, result.statistics_per[name])
    _assert_read_only(result.receptor_conc_per, name, result.receptor_conc_per[name])

    replaced = replace(result)
    for field_name in (
        "params",
        "intervals",
        "fixed",
        "r_squared_per",
        "n_points_per",
        "diagnostics_per",
        "statistics_per",
        "receptor_conc_per",
    ):
        assert getattr(replaced, field_name) is not getattr(result, field_name)
    assert replaced.params[name] is not result.params[name]
    assert replaced.intervals[name] is not result.intervals[name]
    _assert_read_only(replaced.params[name], "kd", replaced.params[name]["kd"])
    _assert_read_only(replaced.r_squared_per, name, replaced.r_squared_per[name])


def test_result_mappings_compose_with_public_diagnose():
    dataset = two_state_datasets(noise=0.02, seed=5)[0]
    result = fit_global([dataset], fixed={"baseline": 0.0}, ci="asymptotic").result_for(dataset.name)

    diagnostics = diagnose(
        dataset.conc,
        dataset.observed,
        result.model,
        result.params,
        result.intervals,
        dataset.receptor_conc,
        tuple(result.fixed),
    )

    assert isinstance(diagnostics, tuple)


def test_result_for_mappings_are_read_only_and_independent():
    result = fit_global(
        two_state_datasets(noise=0.02, seed=5),
        shared=["bmax"],
        fixed={"baseline": 0.0},
        ci="asymptotic",
    )
    sub = result.result_for("oxidized")

    assert sub.params == result.params["oxidized"]
    assert sub.intervals == result.intervals["oxidized"]
    assert sub.fixed == result.fixed
    assert sub.params is not result.params["oxidized"]
    assert sub.intervals is not result.intervals["oxidized"]
    assert sub.fixed is not result.fixed
    _assert_read_only(sub.params, "kd", sub.params["kd"])
    _assert_read_only(sub.intervals, "kd", sub.intervals["kd"])
    _assert_read_only(sub.fixed, "baseline", sub.fixed["baseline"])


def test_detached_result_mapping_snapshots_remain_editable():
    result = fit_global(
        two_state_datasets(noise=0.02, seed=5),
        shared=["bmax"],
        fixed={"baseline": 0.0},
        ci="asymptotic",
    )
    sub = result.result_for("oxidized")
    ci95 = sub.ci95
    expected_ci95 = dict(ci95)
    warnings_per = result.warnings_per
    expected_warnings_per = dict(warnings_per)
    notes_per = result.notes_per
    expected_notes_per = dict(notes_per)

    ci95.clear()
    warnings_per.clear()
    notes_per.clear()

    assert sub.ci95 == expected_ci95
    assert result.warnings_per == expected_warnings_per
    assert result.notes_per == expected_notes_per


def test_result_for_returns_usable_fitresult():
    res = fit_global(two_state_datasets(noise=0.02, seed=5), shared=["bmax"], fixed={"baseline": 0.0})
    sub = res.result_for("oxidized")
    assert sub.params["kd"] == res.params["oxidized"]["kd"]
    assert sub.n_points == len(L_TWO_STATE)
    x, y = sub.curve()
    assert len(x) == len(y) == 300
    assert sub.predict(sub.location) == pytest.approx(sub.params["bmax"] / 2, rel=1e-9)


def test_report_contains_dataset_names_and_markers():
    res = fit_global(two_state_datasets(noise=0.02, seed=2), shared=["bmax"], fixed={"baseline": 0.0}, unit="mM")
    text = res.report()
    assert "oxidized" in text and "reduced" in text
    assert "fixed" in text and "shared: bmax" in text and "AIC" in text


def test_rejects_unknown_parameter_name():
    """Names are checked against the fitted model, so a parameter of another model is rejected as well."""
    with pytest.raises(ValueError, match="Unknown parameter name"):
        fit_global(two_state_datasets(), shared=["imax"])
    # `n` is a parameter of hill but not of langmuir, the model fitted here.
    with pytest.raises(ValueError, match="Unknown parameter name"):
        fit_global(two_state_datasets(), shared=["n"])


def test_rejects_shared_and_fixed_overlap():
    with pytest.raises(ValueError, match="both shared and fixed"):
        fit_global(two_state_datasets(), shared=["bmax"], fixed={"bmax": 1.0})


def test_rejects_all_parameters_fixed():
    with pytest.raises(ValueError, match="nothing to estimate"):
        fit_global(two_state_datasets(), fixed={"kd": 1.0, "bmax": 1.0, "baseline": 0.0})


def test_rejects_duplicate_dataset_names():
    ds = two_state_datasets()
    dup = [ds[0], Dataset("oxidized", ds[1].conc, ds[1].signal)]
    with pytest.raises(ValueError, match="Duplicate dataset names"):
        fit_global(dup)


def test_rejects_empty_dataset_list():
    with pytest.raises(ValueError, match="No datasets were given"):
        fit_global([])


def test_dataset_validates_shape_and_values():
    with pytest.raises(ValueError, match="negative values"):
        Dataset("a", np.array([-1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="data point"):
        Dataset("a", np.array([1.0]), np.array([1.0]))


def test_three_datasets_with_shared_bmax():
    conc = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
    ds = [Dataset(f"cond{i}", conc, sat(conc, kd, 2.0)) for i, kd in enumerate((0.5, 2.0, 8.0))]
    res = fit_global(ds, shared=["bmax"], fixed={"baseline": 0.0})
    assert res.n_free_params == 4  # kd x3 + bmax x1
    for name, kd in zip(res.names, (0.5, 2.0, 8.0)):
        assert res.params[name]["kd"] == pytest.approx(kd, rel=1e-3)
