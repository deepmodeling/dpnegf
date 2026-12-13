"""Regression tests for the five-point effective-mass strategy."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dpnegf.band.bandgap_cache import (
    BandGapCacheInspection,
    BandGapEvaluationSession,
    _save_cached_spectrum,
    _spectrum_identity,
    five_point_spectrum_identity,
)
from dpnegf.band.effective_mass import EffectiveMassCalculator, _MASS_CONSTANT_EV_A2
from dpnegf.band.effective_mass_five_point import (
    _COORDINATE_SCALE,
    compute_five_point_edge,
    evaluate_five_point_template,
)
from dpnegf.runner.band import BandGapCalculator
from dpnegf.utils.argcheck import normalize_run


ROOT = Path(__file__).resolve().parents[2]
HBN_CHECKPOINT = ROOT / "examples/hBN/train/train_out/checkpoint/nnsk.ep3000.pth"
HBN_STRUCTURE = ROOT / "examples/hBN/train/data/POSCAR"


def _result(vbm=0.2, cbm=0.4, cell=None):
    return {
        "structure_mode": "periodic",
        "gap_status": "positive_gap",
        "converged": True,
        "periodic_axis": 2,
        "cell_angstrom": (cell if cell is not None else np.diag([10.0, 10.0, 2.0 * np.pi])).tolist(),
        "pbc": [False, False, True],
        "occupied_bands": 2,
        "n_orbitals": 4,
        "band_indices": [1, 2, 3, 4],
        "vbm_eV": 0.0,
        "vbm_k_fractional": [0.0, 0.0, vbm],
        "cbm_eV": 1.0,
        "cbm_k_fractional": [0.0, 0.0, cbm],
        "signed_gap_eV": 1.0,
        "cache": {"hs_fingerprint": "analytic"},
        "k_convergence": [{"nk": 9}],
    }


def _evaluator(
    vbm=0.2,
    cbm=0.4,
    electron_curvature=4.0,
    hole_curvature=-2.0,
    reciprocal_norm=1.0,
    quartic=0.0,
    allowance=0.0,
    missing_rank=None,
    degenerate_electron=False,
    calls=None,
):
    evaluations = {}

    def evaluate(coordinate, source="effective_mass_five_point"):
        coordinate = float(coordinate)
        assert -1e-12 <= coordinate <= 0.5 + 1e-12
        key = round(coordinate, 12)
        if calls is not None:
            calls.append(key)
        if key not in evaluations:
            qv = reciprocal_norm * (key - vbm)
            qc = reciprocal_norm * (key - cbm)
            spectrum = {
                1: (-1.0 + 0.1 * qv ** 2, allowance),
                2: (0.5 * hole_curvature * qv ** 2, allowance),
                3: (1.0 + 0.5 * electron_curvature * qc ** 2 + quartic * qc ** 4, allowance),
                4: (3.0 + 0.1 * qc ** 2, allowance),
            }
            if missing_rank is not None:
                spectrum.pop(missing_rank)
            if degenerate_electron:
                spectrum[4] = spectrum[3]
            evaluations[key] = {"spectrum": spectrum, "allowance": allowance}
        return evaluations[key]

    return evaluate


def _compute(evaluate, result=None, half_width=0.05, **options):
    return EffectiveMassCalculator(
        result or _result(), evaluate,
        options={"initial_half_width": half_width, "sampling_strategy": "five_point", **options},
    ).compute()


def test_five_point_quadratic_uses_two_templates_and_seven_spectrum_keys():
    calls = []
    result = _compute(_evaluator(calls=calls))

    assert result["status"] == "converged"
    assert result["options"]["sampling_strategy"] == "five_point"
    assert len(set(calls)) == 14
    assert len(calls) == 14
    for label, expected in (("electron", 4.0), ("hole", 2.0)):
        edge = result[label]
        assert edge["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / expected, rel=1e-10)
        assert [item["window_index"] for item in edge["history"]] == [0, 1]
        assert all(item["density_level"] == 0 and item["n_points"] == 5 for item in edge["history"])
        assert len({sample["coordinate_tick"] for item in edge["history"] for sample in item["samples"]}) == 7
        assert edge["step_fractional"] == pytest.approx(0.025)
        assert edge["step_inv_angstrom"] == pytest.approx(0.025)
        assert len(edge["mass_interval_over_m0"]) == 2
        assert edge["min_band_separation_eV"] > 0.0


def test_five_point_extrapolation_removes_quartic_curvature_error():
    exact = _MASS_CONSTANT_EV_A2 / 4.0
    result = _compute(_evaluator(quartic=20.0))

    electron = result["electron"]
    assert electron["status"] == "converged"
    assert electron["mass_over_m0"] == pytest.approx(exact, rel=1e-10)
    assert electron["curvature_eV_A2"] == pytest.approx(4.0, rel=1e-10)
    assert electron["history"][-1]["curvature_discretization_eV_A2"] > 0.0


@pytest.mark.parametrize("energy_offset", [0.0, 1.0e6])
def test_five_point_template_matches_independent_polynomial_derivatives(energy_offset):
    center = 300_000_000_000
    step = 20_000_000_000
    reciprocal_norm = 1.7
    coefficients = [0.7 + energy_offset, -1.2, 2.3, 3.1, -4.2]
    offsets = (-step, -step // 2, 0, step // 2, step)
    records = {}
    for offset in offsets:
        q = offset / _COORDINATE_SCALE * reciprocal_norm
        energy = sum(value * q ** power for power, value in enumerate(coefficients))
        records[center + offset] = {
            "spectrum": {1: (energy, 0.0), 2: (energy + 10.0, 0.0)},
        }

    fit = evaluate_five_point_template(
        records, offsets, center, 1, 1.0, reciprocal_norm,
        {"absolute_tol": 1e-5, "relative_tol": 0.01, "position_tol": 1e-5},
        n_orbitals=2,
    )
    curvature_error = abs(fit["curvature_eV_A2"] - 2.0 * coefficients[2])
    gradient_error = abs(fit["gradient_eV_A"] - coefficients[1])
    assert curvature_error <= max(1e-8, fit["curvature_spectral_allowance_eV_A2"])
    assert gradient_error <= max(1e-8, fit["gradient_spectral_allowance_eV_A"])


def test_five_point_nonorthogonal_cell_uses_reciprocal_vector_norm():
    cell = np.asarray([[2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.2, 0.3, 4.0]])
    reciprocal_norm = np.pi / 2.0
    result = _compute(_evaluator(reciprocal_norm=reciprocal_norm), result=_result(cell=cell))

    assert result["reciprocal_vector_inv_angstrom"] == pytest.approx([0.0, 0.0, reciprocal_norm])
    assert result["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0, rel=1e-10)
    assert result["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0, rel=1e-10)


def test_five_point_gamma_and_zone_boundary_need_four_spectrum_keys():
    calls = []
    result = _compute(
        _evaluator(vbm=0.0, cbm=0.5, calls=calls),
        result=_result(vbm=0.0, cbm=0.5),
    )

    assert result["converged"] is True
    assert len(set(calls)) == 8
    for label in ("electron", "hole"):
        edge = result[label]
        assert len({sample["coordinate_tick"] for item in edge["history"] for sample in item["samples"]}) == 4
        assert all(item["gradient_eV_A"] == 0.0 for item in edge["history"])
        assert edge["position_error_fractional"] == 0.0


def test_five_point_relocates_offset_seed_without_mutating_bandgap_result():
    bandgap = _result()
    frozen = json.dumps(bandgap, sort_keys=True)
    result = _compute(
        _evaluator(vbm=0.199, cbm=0.401),
        result=bandgap,
        half_width=0.02,
        position_tol=1e-6,
    )

    assert result["converged"] is True
    assert result["electron"]["k_fractional"][2] == pytest.approx(0.401)
    assert result["hole"]["k_fractional"][2] == pytest.approx(0.199)
    assert result["electron"]["seed_k_fractional"][2] == pytest.approx(0.4)
    assert result["hole"]["seed_k_fractional"][2] == pytest.approx(0.2)
    assert result["electron"]["n_center_shifts"] == 1
    assert result["hole"]["n_center_shifts"] == 1
    assert json.dumps(bandgap, sort_keys=True) == frozen


@pytest.mark.parametrize(
    "kwargs, electron_status, hole_status",
    [
        ({"electron_curvature": 0.0, "hole_curvature": 0.0}, "unresolved_curvature", "unresolved_curvature"),
        ({"electron_curvature": -4.0}, "wrong_curvature_sign", "converged"),
        ({"missing_rank": 4}, "insufficient_band_window", "converged"),
        ({"degenerate_electron": True}, "degenerate_edge", "converged"),
        ({"allowance": 0.001}, "spectral_resolution_limited", "spectral_resolution_limited"),
    ],
)
def test_five_point_failures_are_diagnostic(kwargs, electron_status, hole_status):
    result = _compute(_evaluator(**kwargs), half_width=0.02)

    assert result["electron"]["status"] == electron_status
    assert result["hole"]["status"] == hole_status
    for label, status in (("electron", electron_status), ("hole", hole_status)):
        if status != "converged":
            assert result[label]["mass_over_m0"] is None


def test_five_point_reports_unresolved_position_after_two_center_shifts():
    result = _compute(
        _evaluator(vbm=0.19, cbm=0.41),
        result=_result(),
        half_width=0.01,
        position_tol=1e-8,
    )

    for label in ("electron", "hole"):
        assert result[label]["status"] == "edge_position_unresolved"
        assert result[label]["n_center_shifts"] == 2
        assert result[label]["mass_over_m0"] is None


def test_five_point_reports_unavailable_stencil_near_half_zone_edge():
    result = _compute(
        _evaluator(vbm=1e-12, cbm=0.5 - 1e-12),
        result=_result(vbm=1e-12, cbm=0.5 - 1e-12),
    )

    assert result["electron"]["status"] == "stencil_unavailable"
    assert result["hole"]["status"] == "stencil_unavailable"
    assert result["electron"]["history"] == []


def test_five_point_peripheral_degeneracy_shrinks_and_requires_two_valid_templates():
    base = _evaluator()

    def evaluate(coordinate, source="effective_mass_five_point"):
        item = base(coordinate, source)
        if round(float(coordinate), 12) in (0.38, 0.42):
            item = {"spectrum": dict(item["spectrum"]), "allowance": item["allowance"]}
            item["spectrum"][4] = item["spectrum"][3]
        return item

    result = _compute(evaluate, half_width=0.02)

    assert result["electron"]["status"] == "converged"
    assert [item["window_index"] for item in result["electron"]["history"]] == [0, 1, 2]
    assert result["electron"]["history"][0]["reason"] == "degenerate_neighbor"
    assert result["electron"]["history"][0]["peripheral_degeneracy"] is True


def test_five_point_resume_starts_at_next_committed_template(tmp_path):
    calls = []
    base = _evaluator(calls=calls)

    def interrupted(coordinate, source="effective_mass_five_point"):
        if len(calls) == 5:
            raise RuntimeError("interrupted")
        return base(coordinate, source)

    failing = EffectiveMassCalculator(
        _result(), interrupted,
        options={"initial_half_width": 0.05, "sampling_strategy": "five_point"},
        results_path=tmp_path,
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        failing.compute()
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["edges"]["electron"]["next_level"] == 1
    assert state["edges"]["electron"]["next_step_ticks"] == 25_000_000_000
    assert len(state["edges"]["electron"]["history"]) == 1

    resumed = EffectiveMassCalculator(
        _result(), _evaluator(),
        options={"initial_half_width": 0.05, "sampling_strategy": "five_point"},
        results_path=tmp_path,
        spectrum_source=failing.spectrum_source,
    ).compute()
    assert resumed["converged"] is True
    assert [item["window_index"] for item in resumed["electron"]["history"]] == [0, 1]
    assert resumed["electron"]["step_fractional"] == pytest.approx(0.025)
    assert (tmp_path / "effective_mass.json").is_file()
    assert (tmp_path / "history.csv").is_file()
    assert (tmp_path / "local_samples.npz").is_file()


def test_five_point_resume_after_accepted_center_shift(tmp_path):
    calls = []
    base = _evaluator(vbm=0.199, cbm=0.401, calls=calls)

    def interrupted(coordinate, source="effective_mass_five_point"):
        if len(calls) == 6:
            raise RuntimeError("interrupted after center shift")
        return base(coordinate, source)

    options = {
        "initial_half_width": 0.02,
        "position_tol": 1e-6,
        "sampling_strategy": "five_point",
    }
    failing = EffectiveMassCalculator(
        _result(), interrupted, options=options, results_path=tmp_path,
    )
    with pytest.raises(RuntimeError, match="after center shift"):
        failing.compute()
    state = json.loads((tmp_path / "state.json").read_text())
    saved = state["edges"]["electron"]
    assert saved["next_center_tick"] == 401_000_000_000
    assert saved["next_level"] == 0
    assert saved["n_center_shifts"] == 1
    assert saved["next_step_ticks"] == 17_100_000_000
    assert saved["center_energy"] == pytest.approx(1.0)

    resumed = EffectiveMassCalculator(
        _result(), _evaluator(vbm=0.199, cbm=0.401), options=options,
        results_path=tmp_path, spectrum_source=failing.spectrum_source,
    ).compute()
    assert resumed["electron"]["status"] == "converged"
    assert resumed["electron"]["k_fractional"][2] == pytest.approx(0.401)
    assert resumed["electron"]["edge_energy_eV"] == pytest.approx(1.0)
    assert [item["window_index"] for item in resumed["electron"]["history"]] == [0, 0, 1]


def test_five_point_terminal_state_keeps_final_center_energy_consistent():
    result = compute_five_point_edge(
        rank=3,
        seed_center=0.4,
        curvature_sign=1.0,
        reciprocal_norm=1.0,
        options={"absolute_tol": 0.01, "relative_tol": 0.05, "position_tol": 1e-5, "max_refinements": 4},
        evaluate=lambda *args, **kwargs: pytest.fail("terminal state must not request spectra"),
        n_orbitals=4,
        initial_half_width=0.02,
        axis=2,
        seed_k_fractional=[0.0, 0.0, 0.4],
        seed_edge_energy=1.1,
        state={
            "next_center_tick": 401_000_000_000,
            "next_level": 0,
            "next_step_ticks": None,
            "n_center_shifts": 1,
            "center_energy": 1.0,
            "history": [],
        },
    )
    assert result["status"] == "stencil_unavailable"
    assert result["k_fractional"][2] == pytest.approx(0.401)
    assert result["edge_energy_eV"] == pytest.approx(1.0)
    assert result["seed_edge_energy_eV"] == pytest.approx(1.1)


def test_five_point_resume_requires_a_stable_spectrum_source(tmp_path):
    options = {"initial_half_width": 0.05, "sampling_strategy": "five_point"}
    first = EffectiveMassCalculator(_result(), _evaluator(), options=options, results_path=tmp_path)
    assert first.compute()["converged"] is True

    calls = []
    second = EffectiveMassCalculator(_result(), _evaluator(calls=calls), options=options, results_path=tmp_path)
    assert second.compute()["converged"] is True
    assert calls

    calls.clear()
    stable = EffectiveMassCalculator(
        _result(), _evaluator(calls=calls), options=options, results_path=tmp_path,
        spectrum_source=second.spectrum_source,
    )
    assert stable.compute()["converged"] is True
    assert not calls


def test_five_point_custom_evaluator_with_inspection_still_requires_stable_source(tmp_path):
    bandgap = _result()
    inspection = BandGapCacheInspection(
        stage="bandgap_converged", ready=True,
        output_dir=tmp_path.parent, results_dir=tmp_path,
        bandgap_result=bandgap,
    )
    options = {"initial_half_width": 0.05, "sampling_strategy": "five_point"}
    first = EffectiveMassCalculator(
        bandgap, _evaluator(), options=options,
        inspection=inspection, results_path=tmp_path,
    )
    assert first.compute()["converged"] is True

    calls = []
    second = EffectiveMassCalculator(
        bandgap, _evaluator(calls=calls), options=options,
        inspection=inspection, results_path=tmp_path,
    )
    assert second.compute()["converged"] is True
    assert calls


def test_five_point_outputs_are_serializable_and_plotable(tmp_path):
    pytest.importorskip("matplotlib")
    result = EffectiveMassCalculator(
        _result(), _evaluator(),
        options={"initial_half_width": 0.05, "sampling_strategy": "five_point"},
        results_path=tmp_path,
        plot=True,
    ).compute()

    json.dumps(result, allow_nan=False)
    assert (tmp_path / "fit.png").stat().st_size > 0
    saved = json.loads((tmp_path / "effective_mass.json").read_text())
    assert saved["electron"]["status"] == "converged"


def test_five_point_schema_and_cli_band_edge_dispatch():
    normalized = normalize_run({
        "structure": "structure.xyz",
        "task_options": {
            "task": "cal_bandgap",
            "effective_mass_options": {"sampling_strategy": "five_point"},
        },
    })
    assert normalized["task_options"]["effective_mass_options"]["sampling_strategy"] == "five_point"

    calculator = BandGapCalculator.__new__(BandGapCalculator)
    calculator.k_options = {"initial_nk": 3, "min_nk": 3, "max_nk": 3, "gap_tol": 0.01, "local_refine": False}
    calculator.output_options = {"effective_mass": True}
    calculator.effective_mass_options = {"sampling_strategy": "five_point", "position_tol": 1e-5}
    calculator._evaluations = {}

    def evaluate(coordinate, source="bandgap"):
        key = round(float(coordinate), 12)
        calculator._evaluations[key] = {
            "spectrum": {2: (-(key - 0.2) ** 2, 0.0), 3: (1.0 + (key - 0.4) ** 2, 0.0)},
            "allowance": 0.0,
        }
        return calculator._evaluations[key]

    original_quadratic = calculator._refine_extrema_quadratic

    def checked_refinement(evaluations, evaluator, occupied, xatol):
        assert evaluations is calculator._evaluations
        return original_quadratic(evaluations, evaluator, occupied, xatol)

    calculator._refine_extrema_quadratic = checked_refinement
    calculator._run_periodic(evaluate, occupied=2, axis=2)
    assert any(abs(key - 0.2) < 1e-5 for key in calculator._evaluations)
    assert any(abs(key - 0.4) < 1e-5 for key in calculator._evaluations)


def test_hbn_five_point_resume_preserves_frozen_bandgap(tmp_path):
    pytest.importorskip("dptb")
    results = tmp_path / "results"
    options = {"initial_half_width": 0.05, "sampling_strategy": "five_point"}
    result = BandGapCalculator(
        structure=str(HBN_STRUCTURE),
        checkpoint=str(HBN_CHECKPOINT),
        pbc=[False, False, True],
        results_path=str(results),
        task_options={
            "structure_options": {
                "mode": "periodic", "pbc": [False, False, True],
                "periodic_length": 4.0,
            },
            "occupation_options": {"nel_atom": {"B": 3, "N": 5}},
            "solver_options": {"method": "dense"},
            "k_options": {"initial_nk": 3, "min_nk": 3, "max_nk": 5},
            "output_options": {"plot": False, "effective_mass": True},
            "effective_mass_options": options,
        },
    ).compute()
    assert result["converged"] is True
    assert result["effective_mass"]["status"] == "converged"
    for carrier in ("electron", "hole"):
        assert result["effective_mass"][carrier]["status"] == "converged"
        assert np.isfinite(result["effective_mass"][carrier]["mass_over_m0"])
    original_gap = (results / "gap.json").read_bytes()

    resumed_options = dict(options, relative_tol=0.06)
    with patch("dptb.nn.build.build_model", side_effect=AssertionError("model must not be rebuilt")):
        resumed = EffectiveMassCalculator.from_bandgap_cache(
            results, options=resumed_options,
        ).compute()
    assert resumed["status"] == "converged"
    for carrier in ("electron", "hole"):
        assert resumed[carrier]["status"] == "converged"
        np.testing.assert_allclose(
            resumed[carrier]["mass_over_m0"],
            result["effective_mass"][carrier]["mass_over_m0"],
            rtol=1e-9, atol=1e-10,
        )
    assert resumed["spectrum_cache"]["misses"] == 0
    assert resumed["spectrum_cache"]["hits"] > 0
    assert (results / "gap.json").read_bytes() == original_gap


def test_isolated_five_point_cache_skips_legacy_and_migrated_spectra(tmp_path):
    current_key = "current-hs-key"
    legacy_key = "legacy-hs-key"
    cache_path = tmp_path / "hs_blocks.npz"
    h_blocks = {
        "0_0_0_0_0": np.asarray([[-0.5]], dtype=float),
        "1_1_0_0_0": np.asarray([[0.5]], dtype=float),
    }
    s_blocks = {
        "0_0_0_0_0": np.asarray([[1.0]]),
        "1_1_0_0_0": np.asarray([[1.0]]),
    }
    BandGapCalculator._write_cached_blocks(
        cache_path, current_key, h_blocks, s_blocks, [1, 1], {}, legacy_keys=[legacy_key],
    )
    result = {
        "periodic_axis": 2,
        "occupied_bands": 1,
        "band_indices": [1, 2],
        "cache": {
            "hs_fingerprint": current_key,
            "legacy_hs_fingerprints": [legacy_key],
            "content_hit": True,
        },
    }
    task_options = {
        "solver_options": {"method": "dense"},
        "cache_options": {"use_saved": True, "save": True},
    }
    session = BandGapEvaluationSession(result, task_options, cache_path, tmp_path / "hs_blocks_spectra")
    kpoint = np.asarray([0.0, 0.0, 0.1])
    bogus = {1: (-9.0, 0.0), 2: (9.0, 0.0)}
    for hs_key in (current_key, legacy_key):
        identity = _spectrum_identity(
            kpoint, [1, 2], 1, hs_key, session.solver_options,
            matrix_identity=session.matrix_identity,
        )
        _save_cached_spectrum(
            session.spectrum_cache_dir / f"{identity}.npz",
            identity, bogus, [1, 2], 0.0, "dense", 0,
            matrix_identity=session.matrix_identity,
        )

    item = session.evaluate(0.1, source="effective_mass_five_point")
    assert item["spectrum"][1][0] == pytest.approx(-0.5)
    assert item["spectrum"][2][0] == pytest.approx(0.5)
    assert session.cache_counts == {"hits": 0, "misses": 1, "migrations": 0}
    local_identity = five_point_spectrum_identity(
        kpoint, [1, 2], 1, session.hs_content_fingerprint, session.solver_options,
        matrix_identity=session.matrix_identity,
    )
    assert (session.spectrum_cache_dir / f"{local_identity}.npz").is_file()

    restored = BandGapEvaluationSession(result, task_options, cache_path, session.spectrum_cache_dir)
    assert restored.spectrum_source == session.spectrum_source
    cached = restored.evaluate(0.1, source="effective_mass_five_point")
    assert cached["spectrum"][1][0] == pytest.approx(-0.5)
    assert restored.cache_counts == {"hits": 1, "misses": 0, "migrations": 0}

    changed_task_options = {
        "solver_options": dict(task_options["solver_options"], edge_tol=1e-6),
        "cache_options": dict(task_options["cache_options"]),
    }
    changed = BandGapEvaluationSession(result, changed_task_options, cache_path, session.spectrum_cache_dir)
    assert changed.spectrum_source != session.spectrum_source
    recomputed = changed.evaluate(0.1, source="effective_mass_five_point")
    assert recomputed["spectrum"][1][0] == pytest.approx(-0.5)
    assert changed.cache_counts == {"hits": 0, "misses": 1, "migrations": 0}
