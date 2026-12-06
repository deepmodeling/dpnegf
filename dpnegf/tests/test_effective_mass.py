"""Tests for independent effective-mass calculations and cache recovery."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dpnegf.band.bandgap_cache import (
    BandGapCacheInspector,
    BandGapEvaluationSession,
    _save_cached_spectrum,
    _spectrum_identity,
)
from dpnegf.band.effective_mass import (
    BandGapNotConvergedError,
    EffectiveMassCalculator,
    _MASS_CONSTANT_EV_A2,
)
from dpnegf.runner.band import BandGapCalculator


ROOT = Path(__file__).resolve().parents[2]
HBN_CHECKPOINT = ROOT / "examples/hBN/train/train_out/checkpoint/nnsk.ep3000.pth"
HBN_STRUCTURE = ROOT / "examples/hBN/train/data/POSCAR"


def _result(vbm=0.2, cbm=0.4, cell=None, ranks=None):
    return {
        "structure_mode": "periodic",
        "gap_status": "positive_gap",
        "converged": True,
        "periodic_axis": 2,
        "cell_angstrom": (cell if cell is not None else np.diag([10.0, 10.0, 2.0 * np.pi])).tolist(),
        "pbc": [False, False, True],
        "occupied_bands": 1,
        "band_indices": ranks or [1, 2],
        "vbm_eV": 0.0,
        "vbm_k_fractional": [0.0, 0.0, vbm],
        "cbm_eV": 1.0,
        "cbm_k_fractional": [0.0, 0.0, cbm],
        "signed_gap_eV": 1.0,
        "cache": {"hs_fingerprint": "analytic"},
        "k_convergence": [{"nk": 9}],
    }


def _quadratic_evaluator(vbm=0.2, cbm=0.4, electron_curvature=4.0,
                         hole_curvature=-2.0, reciprocal_norm=1.0,
                         quartic=0.0):
    evaluations = {}

    def evaluate(coordinate, source="effective_mass"):
        coordinate = float(coordinate)
        assert -1e-12 <= coordinate <= 0.5 + 1e-12
        key = round(coordinate, 12)
        if key not in evaluations:
            qv = reciprocal_norm * (key - vbm)
            qc = reciprocal_norm * (key - cbm)
            evaluations[key] = {
                "spectrum": {
                    1: (0.5 * hole_curvature * qv ** 2, 0.0),
                    2: (1.0 + 0.5 * electron_curvature * qc ** 2 + quartic * qc ** 4, 0.0),
                },
                "allowance": 0.0,
            }
        return evaluations[key]

    return evaluate


def test_quadratic_bands_recover_electron_and_hole_masses():
    result = EffectiveMassCalculator(
        _result(),
        _quadratic_evaluator(),
        options={"initial_half_width": 0.05},
    ).compute()

    assert result["status"] == "converged"
    assert result["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)
    assert result["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0)
    assert result["electron"]["fit_half_width_fractional"] == pytest.approx(0.025)
    assert [item["density_level"] for item in result["electron"]["history"]] == [0, 1, 2, 0, 1, 2]


def test_gamma_and_zone_boundary_use_symmetry_without_leaving_half_bz():
    evaluate = _quadratic_evaluator(vbm=0.0, cbm=0.5)
    result = EffectiveMassCalculator(
        _result(vbm=0.0, cbm=0.5), evaluate,
        options={"initial_half_width": 0.05},
    ).compute()

    assert result["converged"] is True
    assert result["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)
    assert result["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0)


def test_nonorthogonal_cell_converts_fractional_offsets_to_inverse_angstrom():
    cell = np.asarray([[2.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.2, 0.3, 4.0]])
    reciprocal_norm = np.pi / 2.0
    result = EffectiveMassCalculator(
        _result(cell=cell),
        _quadratic_evaluator(reciprocal_norm=reciprocal_norm),
        options={"initial_half_width": 0.05},
    ).compute()

    assert result["reciprocal_vector_inv_angstrom"] == pytest.approx([0.0, 0.0, reciprocal_norm])
    assert result["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)
    assert result["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0)


def test_window_refinement_improves_nonparabolic_curvature():
    exact_mass = _MASS_CONSTANT_EV_A2 / 4.0
    result = EffectiveMassCalculator(
        _result(),
        _quadratic_evaluator(quartic=20.0),
        options={
            "initial_half_width": 0.05,
            "relative_tol": 0.1,
            "absolute_tol": 0.02,
        },
    ).compute()

    history = result["electron"]["history"]
    first_estimate = history[0]["mass_over_m0"]
    final_estimate = result["electron"]["mass_over_m0"]
    assert result["electron"]["fit_half_width_fractional"] < 0.05
    assert abs(final_estimate - exact_mass) < abs(first_estimate - exact_mass)
    assert result["electron"]["fit_window_index"] >= 1


def test_flat_bands_stop_as_unresolved_instead_of_infinite_refinement():
    result = EffectiveMassCalculator(
        _result(),
        _quadratic_evaluator(electron_curvature=0.0, hole_curvature=0.0),
        options={"initial_half_width": 0.05},
    ).compute()

    assert result["status"] == "not_converged"
    assert result["electron"]["status"] == "unresolved_curvature"
    assert result["hole"]["status"] == "unresolved_curvature"
    assert result["electron"]["mass_over_m0"] is None


def test_effective_mass_state_resumes_at_next_committed_density_level(tmp_path):
    evaluate = _quadratic_evaluator()
    failing_calls = {"count": 0}

    def interrupted(coordinate, source="effective_mass"):
        failing_calls["count"] += 1
        if failing_calls["count"] == 8:
            raise RuntimeError("interrupted")
        return evaluate(coordinate, source)

    with pytest.raises(RuntimeError, match="interrupted"):
        EffectiveMassCalculator(
            _result(), interrupted,
            options={"initial_half_width": 0.05},
            results_path=tmp_path,
        ).compute()
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["edges"]["electron"]["checkpoint"]["next_density_level"] == 1
    assert len(state["edges"]["electron"]["history"]) == 1

    result = EffectiveMassCalculator(
        _result(), evaluate,
        options={"initial_half_width": 0.05},
        results_path=tmp_path,
    ).compute()
    assert result["converged"] is True
    assert [item["density_level"] for item in result["electron"]["history"][:3]] == [0, 1, 2]
    assert (tmp_path / "effective_mass.json").is_file()
    assert (tmp_path / "history.csv").is_file()
    assert (tmp_path / "local_samples.npz").is_file()


def test_converged_edge_is_not_recomputed_when_other_edge_resumes(tmp_path):
    first = EffectiveMassCalculator(
        _result(), _quadratic_evaluator(),
        options={"initial_half_width": 0.05}, results_path=tmp_path,
    ).compute()
    assert first["converged"] is True
    state = json.loads((tmp_path / "state.json").read_text())
    del state["edges"]["hole"]
    (tmp_path / "state.json").write_text(json.dumps(state))

    coordinates = []

    def recording(coordinate, source="effective_mass"):
        coordinates.append(float(coordinate))
        return _quadratic_evaluator()(coordinate, source)

    second = EffectiveMassCalculator(
        _result(), recording,
        options={"initial_half_width": 0.05}, results_path=tmp_path,
    ).compute()
    assert second["converged"] is True
    assert coordinates
    assert all(abs(coordinate - 0.2) <= 0.051 for coordinate in coordinates)


def test_cache_inspection_rejects_unconverged_bandgap(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "gap.json").write_text(json.dumps({"converged": False}))
    inspection = BandGapCacheInspector(tmp_path).inspect()
    assert inspection.stage == "bandgap_not_converged"
    assert inspection.ready is False
    calculator = EffectiveMassCalculator.from_bandgap_cache(tmp_path)
    with pytest.raises(BandGapNotConvergedError):
        calculator.compute()


def test_cache_inspection_distinguishes_hs_and_partial_spectra(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "hs_blocks.npz").write_bytes(b"placeholder")
    assert BandGapCacheInspector(results).inspect().stage == "hs_ready"
    spectra = results / "hs_blocks_spectra"
    spectra.mkdir()
    (spectra / "one.npz").write_bytes(b"placeholder")
    assert BandGapCacheInspector(results).inspect().stage == "bandgap_incomplete"


def test_finite_structure_returns_not_applicable_without_evaluator(tmp_path):
    result = _result()
    result["structure_mode"] = "finite"
    result["periodic_axis"] = None
    output = EffectiveMassCalculator(result, results_path=tmp_path).compute()
    assert output["status"] == "not_applicable"
    assert (tmp_path / "effective_mass.json").is_file()


def test_periodic_mass_and_standalone_cache_resume_without_model(tmp_path):
    pytest.importorskip("dptb")
    results = tmp_path / "results"
    options = {"initial_half_width": 0.05, "max_refinements": 2}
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
    assert result["effective_mass"]["converged"] is True
    assert (results / "bandgap_state.json").is_file()
    assert (results / "effective_mass" / "state.json").is_file()
    original_gap = (results / "gap.json").read_bytes()

    inspection = BandGapCacheInspector(results).inspect()
    assert inspection.stage == "bandgap_converged"
    assert inspection.ready is True
    assert inspection.legacy is False
    resumed_options = dict(options, relative_tol=0.06)
    with patch("dptb.nn.build.build_model", side_effect=AssertionError("model must not be rebuilt")):
        resumed = EffectiveMassCalculator.from_bandgap_cache(
            results, options=resumed_options,
        ).compute()
    assert resumed["converged"] is True
    assert resumed["spectrum_cache"]["misses"] == 0
    assert resumed["spectrum_cache"]["hits"] > 0
    assert (results / "gap.json").read_bytes() == original_gap


def test_cache_inspection_rejects_mismatched_hs_fingerprint(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    result = _result()
    result["cache"]["path"] = str(results / "hs_blocks.npz")
    (results / "gap.json").write_text(json.dumps(result))
    (tmp_path / "run_config.json").write_text(json.dumps({
        "task_options": {"task": "cal_bandgap", "solver_options": {"method": "dense"}},
    }))
    metadata = {
        "cache_version": 2,
        "cache_key": "a-different-hs-fingerprint",
    }
    np.savez_compressed(
        results / "hs_blocks.npz",
        metadata=np.asarray(json.dumps(metadata)),
    )
    inspection = BandGapCacheInspector(tmp_path).inspect()
    assert inspection.stage == "cache_invalid"
    assert inspection.ready is False


def test_restored_session_migrates_legacy_spectrum_identity(tmp_path):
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
        cache_path, current_key, h_blocks, s_blocks, [1, 1], {},
        legacy_keys=[legacy_key],
    )
    result = {
        "periodic_axis": 2,
        "occupied_bands": 1,
        "band_indices": [1, 2],
        "cache": {
            "hs_fingerprint": current_key,
            "legacy_hs_fingerprints": [legacy_key],
        },
    }
    task_options = {
        "solver_options": {"method": "dense"},
        "cache_options": {"use_saved": True, "save": True},
    }
    session = BandGapEvaluationSession(
        result, task_options, cache_path, tmp_path / "hs_blocks_spectra",
    )
    kpoint = np.asarray([0.0, 0.0, 0.1])
    old_identity = _spectrum_identity(
        kpoint, [1, 2], 1, legacy_key, session.solver_options,
    )
    old_path = session.spectrum_cache_dir / f"{old_identity}.npz"
    old_spectrum = {1: (-0.5, 0.0), 2: (0.5, 0.0)}
    _save_cached_spectrum(
        old_path, old_identity, old_spectrum, [1, 2], 0.0, "dense", 0,
    )

    item = session.evaluate(0.1)
    assert item["spectrum"][1][0] == pytest.approx(-0.5)
    assert item["spectrum"][2][0] == pytest.approx(0.5)
    assert session.cache_counts == {"hits": 1, "misses": 0, "migrations": 1}
    current_path, _ = session._cache_path(kpoint)
    assert current_path.is_file()
