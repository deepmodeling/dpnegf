"""Tests for independent effective-mass calculations and cache recovery."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from dpnegf.band.bandgap_cache import (
    BandGapCacheInspection,
    BandGapCacheInspector,
    BandGapEvaluationSession,
    bandgap_result_identity,
    write_bandgap_state,
    _save_cached_spectrum,
    _spectrum_identity,
    _json_fingerprint,
)
from dpnegf.band.effective_mass import (
    BandGapNotConvergedError,
    EffectiveMassCalculator,
    _ALGORITHM_VERSION,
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
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
    ).compute()

    assert result["status"] == "converged"
    assert result["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)
    assert result["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0)
    assert result["electron"]["fit_half_width_fractional"] == pytest.approx(0.025)
    assert [item["density_level"] for item in result["electron"]["history"]] == [0, 1, 2, 0, 1, 2]


def test_adaptive_quadratic_uses_fewer_local_samples():
    base = _quadratic_evaluator()
    coordinates = []

    def evaluate(coordinate, source="effective_mass"):
        coordinates.append(round(float(coordinate), 12))
        return base(coordinate, source)

    result = EffectiveMassCalculator(
        _result(), evaluate,
        options={"initial_half_width": 0.05},
    ).compute()

    assert result["status"] == "converged"
    for label, center in (("electron", 0.4), ("hole", 0.2)):
        item = result[label]
        unique = {x for x in coordinates if abs(x - center) <= 0.050000000001}
        assert len(unique) == 7
        assert [entry["window_index"] for entry in item["history"]] == [0, 1]
        assert all(entry["n_points"] == 5 for entry in item["history"])
    assert result["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)
    assert result["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0)


def test_adaptive_reuses_nonuniform_bandgap_sample_pool():
    result = _result()
    base = _quadratic_evaluator()
    coordinates = set()
    spectra = []
    for center in (0.2, 0.4):
        for offset in (-0.05, -0.025, -0.0125, 0.0, 0.0125, 0.025, 0.05):
            shifted = offset + (0.0004 if offset > 0 else -0.0004 if offset < 0 else 0.0)
            coordinate = round(center + shifted, 12)
            coordinates.add(coordinate)
    for coordinate in sorted(coordinates):
        spectrum = base(coordinate)["spectrum"]
        spectra.append({
            "k_fractional": [0.0, 0.0, coordinate],
            "band_indices": [1, 2],
            "eigenvalues_eV": [spectrum[1][0], spectrum[2][0]],
            "band_allowances_eV": [0.0, 0.0],
        })
    result["k_spectra"] = spectra
    calls = []

    def evaluate(coordinate, source="effective_mass"):
        calls.append(round(float(coordinate), 12))
        return base(coordinate, source)

    mass = EffectiveMassCalculator(
        result, evaluate,
        options={"initial_half_width": 0.05, "sampling_strategy": "adaptive"},
    ).compute()

    assert mass["status"] == "converged"
    assert set(calls).issubset(coordinates)
    assert mass["electron"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)
    assert mass["hole"]["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 2.0)


def test_adaptive_nonparabolic_window_refinement_improves_mass():
    exact_mass = _MASS_CONSTANT_EV_A2 / 4.0
    result = EffectiveMassCalculator(
        _result(), _quadratic_evaluator(quartic=20.0),
        options={"initial_half_width": 0.05, "sampling_strategy": "adaptive"},
    ).compute()

    history = result["electron"]["history"]
    assert result["electron"]["status"] == "converged"
    assert result["electron"]["fit_window_index"] >= 1
    assert abs(result["electron"]["mass_over_m0"] - exact_mass) < abs(history[0]["mass_over_m0"] - exact_mass)


def test_cached_nested_fit_reuses_nearby_adaptive_samples():
    base = _quadratic_evaluator()
    calls = []

    def evaluate(coordinate, source="effective_mass"):
        calls.append(round(float(coordinate), 12))
        return base(coordinate, source)

    calculator = EffectiveMassCalculator(
        _result(), evaluate,
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
    )
    edge = calculator._edge_definition("electron")
    pool = {}
    calculator._sample_at_offset(edge, pool, 0.051)
    calls.clear()

    fit = calculator._fit_level(edge, 0.05, 0, 0, pool=pool)

    assert fit["sampling_strategy"] == "nested-cached"
    assert 0.45 not in calls
    assert any(item["offset_fractional"] == pytest.approx(0.051) for item in fit["samples"])
    assert fit["mass_over_m0"] == pytest.approx(_MASS_CONSTANT_EV_A2 / 4.0)


def test_adaptive_flat_bands_fall_back_to_nested_diagnosis(tmp_path):
    result = EffectiveMassCalculator(
        _result(),
        _quadratic_evaluator(electron_curvature=0.0, hole_curvature=0.0),
        options={"initial_half_width": 0.05, "sampling_strategy": "adaptive"},
        results_path=tmp_path, spectrum_source="analytic-flat-v1",
    ).compute()

    assert result["electron"]["status"] == "unresolved_curvature"
    assert result["hole"]["status"] == "unresolved_curvature"
    assert result["electron"]["history"][0]["sampling_strategy"] == "nested-cached"
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["edges"]["electron"]["fallback_to_nested"] is True
    assert state["edges"]["electron"]["adaptive_pool"]

    resumed = EffectiveMassCalculator(
        _result(),
        _quadratic_evaluator(electron_curvature=0.0, hole_curvature=0.0),
        options={"initial_half_width": 0.05, "sampling_strategy": "adaptive"},
        results_path=tmp_path, spectrum_source="analytic-flat-v1",
    )
    with patch.object(resumed, "_compute_edge_adaptive", side_effect=AssertionError("must stay nested")):
        repeated = resumed.compute()
    assert repeated["electron"]["status"] == "unresolved_curvature"
    assert repeated["hole"]["status"] == "unresolved_curvature"


def test_gamma_and_zone_boundary_use_symmetry_without_leaving_half_bz():
    evaluate = _quadratic_evaluator(vbm=0.0, cbm=0.5)
    result = EffectiveMassCalculator(
        _result(vbm=0.0, cbm=0.5), evaluate,
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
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
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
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
            "sampling_strategy": "nested",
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
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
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
            options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
            results_path=tmp_path, spectrum_source="analytic-quadratic-v1",
        ).compute()
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["edges"]["electron"]["checkpoint"]["next_density_level"] == 1
    assert len(state["edges"]["electron"]["history"]) == 1

    result = EffectiveMassCalculator(
        _result(), evaluate,
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"},
        results_path=tmp_path, spectrum_source="analytic-quadratic-v1",
    ).compute()
    assert result["converged"] is True
    assert [item["density_level"] for item in result["electron"]["history"][:3]] == [0, 1, 2]
    assert (tmp_path / "effective_mass.json").is_file()
    assert (tmp_path / "history.csv").is_file()
    assert (tmp_path / "local_samples.npz").is_file()


def test_converged_edge_is_not_recomputed_when_other_edge_resumes(tmp_path):
    first = EffectiveMassCalculator(
        _result(), _quadratic_evaluator(),
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"}, results_path=tmp_path,
        spectrum_source="analytic-quadratic-v1",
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
        options={"initial_half_width": 0.05, "sampling_strategy": "nested"}, results_path=tmp_path,
        spectrum_source="analytic-quadratic-v1",
    ).compute()
    assert second["converged"] is True
    assert coordinates
    assert all(abs(coordinate - 0.2) <= 0.051 for coordinate in coordinates)


def test_adaptive_bands_pool_requires_result_identity(tmp_path):
    result = _result()
    inspection = BandGapCacheInspection(
        stage="bandgap_converged", ready=True,
        output_dir=tmp_path.parent, results_dir=tmp_path,
        bandgap_result=result,
    )
    path = tmp_path / "bands.npz"

    def write(identity):
        np.savez_compressed(
            path,
            kpoints_fractional=np.asarray([[0.0, 0.0, 0.2]]),
            band_indices=np.asarray([1, 2]),
            eigenvalues_eV=np.asarray([[0.0, 1.0]]),
            eigenvalue_allowances_eV=np.zeros((1, 2)),
            metadata=np.asarray(json.dumps({"bandgap_result_identity": identity})),
        )

    write(bandgap_result_identity(result))
    calculator = EffectiveMassCalculator(
        result, evaluate=_quadratic_evaluator(), inspection=inspection,
        spectrum_source="analytic-seed-test",
    )
    assert len(calculator._seeded_spectrum_records()) == 1

    write("stale-result")
    calculator = EffectiveMassCalculator(
        result, evaluate=_quadratic_evaluator(), inspection=inspection,
        spectrum_source="analytic-seed-test",
    )
    assert calculator._seeded_spectrum_records() == []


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
    options = {"initial_half_width": 0.05, "max_refinements": 2, "sampling_strategy": "nested"}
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


def test_dense_mass_is_consistent_across_cold_warm_and_partial_caches(tmp_path):
    pytest.importorskip("dptb")
    mass_options = {"sampling_strategy": "five_point", "position_tol": 0.01}

    def calculate(results, effective_mass):
        return BandGapCalculator(
            structure=str(HBN_STRUCTURE), checkpoint=str(HBN_CHECKPOINT),
            pbc=[False, False, True], results_path=str(results),
            task_options={
                "structure_options": {
                    "mode": "periodic", "pbc": [False, False, True],
                    "periodic_length": 4.0,
                },
                "occupation_options": {"nel_atom": {"B": 3, "N": 5}},
                "solver_options": {"method": "dense"},
                "k_options": {"initial_nk": 3, "min_nk": 3, "max_nk": 5},
                "output_options": {"plot": False, "effective_mass": effective_mass},
                "effective_mass_options": mass_options,
            },
        ).compute()

    normal_path = tmp_path / "normal"
    normal = calculate(normal_path, True)
    assert normal["converged"]
    reference = normal["effective_mass"]

    warm_calculator = EffectiveMassCalculator.from_bandgap_cache(
        normal_path, options=mass_options,
    )
    warm = warm_calculator.compute()
    assert warm["spectrum_cache"]["misses"] == 0

    partial_path = tmp_path / "partial"
    partial_path.mkdir()
    shutil.copy2(normal_path / "hs_blocks.npz", partial_path / "hs_blocks.npz")
    partial_gap = calculate(partial_path, False)
    assert partial_gap["spectrum_source"] == normal["spectrum_source"]
    partial_calculator = EffectiveMassCalculator.from_bandgap_cache(
        partial_path, options=mass_options,
    )
    partial = partial_calculator.compute()
    assert partial["spectrum_cache"]["hits"] > 0
    assert partial["spectrum_cache"]["misses"] > 0

    cold_path = tmp_path / "cold"
    cold_path.mkdir()
    for name in ("hs_blocks.npz", "bands.npz"):
        shutil.copy2(partial_path / name, cold_path / name)
    cold_gap = json.loads((partial_path / "gap.json").read_text())
    cold_state = json.loads((partial_path / "bandgap_state.json").read_text())
    cold_gap["cache"]["path"] = str(cold_path / "hs_blocks.npz")
    (cold_path / "gap.json").write_text(json.dumps(cold_gap))
    write_bandgap_state(cold_path, cold_gap, cold_state["task_options"])
    cold_calculator = EffectiveMassCalculator.from_bandgap_cache(
        cold_path, options=mass_options,
    )
    cold = cold_calculator.compute()
    assert cold["spectrum_cache"]["hits"] == 0
    assert cold["spectrum_cache"]["misses"] > 0

    for calculator, restored in (
        (warm_calculator, warm),
        (partial_calculator, partial),
        (cold_calculator, cold),
    ):
        assert calculator.spectrum_source == normal["spectrum_source"]
        assert restored["status"] == reference["status"]
        for carrier in ("electron", "hole"):
            assert restored[carrier]["status"] == reference[carrier]["status"]
            expected = reference[carrier]["mass_over_m0"]
            actual = restored[carrier]["mass_over_m0"]
            if expected is None:
                assert actual is None
            else:
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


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
        matrix_identity=session.matrix_identity,
    )
    old_path = session.spectrum_cache_dir / f"{old_identity}.npz"
    old_spectrum = {1: (-0.5, 0.0), 2: (0.5, 0.0)}
    _save_cached_spectrum(
        old_path, old_identity, old_spectrum, [1, 2], 0.0, "dense", 0,
        matrix_identity=session.matrix_identity,
        solver_options=session.solver_options, resolved_method=session.method,
        selected_backend=session._backend_plan.selected,
    )

    item = session.evaluate(0.1)
    assert item["spectrum"][1][0] == pytest.approx(-0.5)
    assert item["spectrum"][2][0] == pytest.approx(0.5)
    assert session.cache_counts == {"hits": 1, "misses": 0, "migrations": 1}
    current_path, _ = session._cache_path(kpoint)
    assert current_path.is_file()
