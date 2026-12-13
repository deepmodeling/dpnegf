import json

import numpy as np
import pytest

import dpnegf.band.spectrum as spectrum_module
from dpnegf.band.bandgap_cache import (
    _json_fingerprint,
    _spectrum_identity,
    bandgap_result_identity,
    build_matrix_identity,
    hs_blocks_content_fingerprint,
    load_hs_blocks,
    write_bandgap_state,
)
from dpnegf.band.effective_mass import BandGapNotConvergedError, EffectiveMassCalculator
from dpnegf.band.solver_utils import normalize_solver_options
from dpnegf.runner.band import BandGapCalculator


def _update_matrix_identity(path, gap):
    h_blocks, s_blocks, atom_norbs, _ = load_hs_blocks(path / "hs_blocks.npz")
    content = hs_blocks_content_fingerprint(h_blocks, s_blocks)
    gap["matrix_identity"] = build_matrix_identity(content, atom_norbs)
    return gap


@pytest.mark.parametrize("strategy", ["adaptive", "nested", "five_point"])
@pytest.mark.parametrize("change", ["backend", "tolerance", "both"])
def test_resume_source(tmp_path, strategy, change):
    path = tmp_path / "results"
    path.mkdir()
    h = {
        "0_0_0_0_0": np.diag([-4.0, -1.5, 1.5, 4.0]),
        "0_0_0_0_1": np.diag([0.0, 0.25, -0.25, 0.0]),
    }
    s = {"0_0_0_0_0": np.eye(4)}
    BandGapCalculator._write_cached_blocks(
        path / "hs_blocks.npz", "toy", h, s, [4], {},
    )
    gap = {
        "structure_mode": "periodic",
        "gap_status": "positive_gap",
        "periodic_axis": 2,
        "cell_angstrom": np.diag([10.0, 10.0, 3.0]).tolist(),
        "pbc": [False, False, True],
        "converged": True,
        "occupied_bands": 2,
        "n_orbitals": 4,
        "band_indices": [1, 2, 3, 4],
        "signed_gap_eV": 2.0,
        "vbm_eV": -1.0,
        "cbm_eV": 1.0,
        "vbm_k_fractional": [0.0, 0.0, 0.0],
        "cbm_k_fractional": [0.0, 0.0, 0.0],
        "cache": {"hs_fingerprint": "toy"},
        "k_convergence": [{"nk": 17}],
    }
    _update_matrix_identity(path, gap)
    (path / "gap.json").write_text(json.dumps(gap))

    def run(backend, tolerance, name):
        options = {
            "method": "inertia",
            "backend": backend,
            "edge_tol": tolerance,
            "energy_bounds": [-5.0, 5.0],
        }
        write_bandgap_state(path, gap, {"solver_options": options})
        calculator = EffectiveMassCalculator.from_bandgap_cache(
            path,
            options={"sampling_strategy": strategy, "position_tol": 0.01},
            results_path=path / name,
        )
        result = calculator.compute()
        assert result["converged"]
        return calculator._options_identity, [
            result[key]["mass_over_m0"] for key in ("electron", "hole")
        ]

    old_identity, _ = run("superlu", 1e-5, "same")
    backend = "superlu" if change == "tolerance" else "zhetrf"
    tolerance = 1e-5 if change == "backend" else 1e-8
    new_identity, masses = run(backend, tolerance, "same")
    fresh_identity, reference = run(backend, tolerance, "fresh")
    assert new_identity == fresh_identity
    assert new_identity != old_identity
    np.testing.assert_allclose(masses, reference, rtol=1e-10, atol=1e-12)


def _production_case(tmp_path, h_offset=0.0):
    path = tmp_path / "results"
    path.mkdir(exist_ok=True)
    h = {
        "0_0_0_0_0": np.diag([-4.0, -1.5, 1.5, 4.0]) + h_offset,
        "0_0_0_0_1": np.diag([0.0, 0.25, -0.25, 0.0]),
    }
    BandGapCalculator._write_cached_blocks(
        path / "hs_blocks.npz", "toy", h, {"0_0_0_0_0": np.eye(4)}, [4], {},
    )
    gap = {
        "structure_mode": "periodic", "gap_status": "positive_gap",
        "periodic_axis": 2, "cell_angstrom": np.diag([10.0, 10.0, 3.0]).tolist(),
        "pbc": [False, False, True], "converged": True,
        "occupied_bands": 2, "n_orbitals": 4, "band_indices": [1, 2, 3, 4],
        "signed_gap_eV": 2.0, "vbm_eV": -1.0, "cbm_eV": 1.0,
        "vbm_k_fractional": [0.0, 0.0, 0.0],
        "cbm_k_fractional": [0.0, 0.0, 0.0],
        "cache": {"hs_fingerprint": "toy"}, "k_convergence": [{"nk": 17}],
    }
    _update_matrix_identity(path, gap)
    (path / "gap.json").write_text(json.dumps(gap))
    options = {
        "method": "inertia", "backend": "superlu", "edge_tol": 1e-5,
        "energy_bounds": [-5.0, 5.0],
    }
    write_bandgap_state(path, gap, {"solver_options": options})
    return path, gap


def _production_calculator(path, name="effective_mass", **option_updates):
    options = {"sampling_strategy": "adaptive", "position_tol": 0.01}
    options.update(option_updates)
    return EffectiveMassCalculator.from_bandgap_cache(
        path, options=options, results_path=path / name,
    )


def _legacy_spectrum_identity(method):
    options = normalize_solver_options({"method": method})
    selected_backend = None if method == "dense" else options["backend"]
    return _json_fingerprint({
        "spectrum_cache_version": 4,
        "algorithm_version": "realspace-blocks-v3",
        "hs_cache_key": "toy",
        "matrix_identity": "matrix",
        "kpoint_fractional": [0.0, 0.0, 0.0],
        "occupied_bands": 1,
        "band_indices": [1, 2],
        "solver_options": options,
        "resolved_method": method,
        "selected_inertia_backend": selected_backend,
    })


@pytest.mark.parametrize("method", ["dense", "shift-invert"])
def test_dense_assembly_version_invalidates_only_dense_spectra(method):
    options = normalize_solver_options({"method": method})
    selected_backend = None if method == "dense" else options["backend"]
    identity = _spectrum_identity(
        [0.0, 0.0, 0.0], [1, 2], 1, "toy", options,
        matrix_identity="matrix", resolved_method=method,
        selected_backend=selected_backend,
    )
    if method == "dense":
        assert identity != _legacy_spectrum_identity(method)
    else:
        assert identity == _legacy_spectrum_identity(method)


def test_matching_converged_state_adds_no_solver_calls(tmp_path, monkeypatch):
    path, _ = _production_case(tmp_path)
    assert _production_calculator(path).compute()["converged"]
    resumed = _production_calculator(path)
    resumed._ensure_evaluator()

    def forbidden(*args, **kwargs):
        raise AssertionError("A converged matching state must not solve new k points.")

    monkeypatch.setattr(resumed._session, "_solve", forbidden)
    result = resumed.compute()
    assert result["converged"]
    assert result["solver_statistics"]["inertia_attempts"] == 0
    assert result["spectrum_cache"]["misses"] == 0
    assert resumed._session._matrix_pair.h_assembler is None
    assert resumed._session._matrix_pair.s_assembler is None


def test_relative_tolerance_reuses_spectra_but_rechecks_mass(tmp_path):
    path, _ = _production_case(tmp_path)
    first = _production_calculator(path)
    first.compute()
    resumed = _production_calculator(path, relative_tol=0.06)
    result = resumed.compute()
    assert result["converged"]
    assert resumed._options_identity != first._options_identity
    assert result["spectrum_cache"]["misses"] == 0
    assert result["spectrum_cache"]["hits"] > 0
    assert result["solver_statistics"]["actual_inertia_backend"] is None
    assert result["solver_statistics"]["cached_inertia_backends"] == ["superlu"]
    assert result["solver_statistics"]["inertia_attempts"] == 0
    assert result["solver_statistics"]["hs_load_seconds"] > 0.0


def test_changed_hs_content_invalidates_mass_with_same_band_edges(tmp_path):
    path, gap = _production_case(tmp_path)
    first = _production_calculator(path)
    first.compute()
    old_source = first.spectrum_source
    h = {
        "0_0_0_0_0": np.diag([-3.99, -1.49, 1.51, 4.01]),
        "0_0_0_0_1": np.diag([0.0, 0.25, -0.25, 0.0]),
    }
    BandGapCalculator._write_cached_blocks(
        path / "hs_blocks.npz", "toy", h, {"0_0_0_0_0": np.eye(4)}, [4], {},
    )
    _update_matrix_identity(path, gap)
    (path / "gap.json").write_text(json.dumps(gap))
    write_bandgap_state(
        path, gap,
        {"solver_options": {
            "method": "inertia", "backend": "superlu", "edge_tol": 1e-5,
            "energy_bounds": [-5.0, 5.0],
        }},
    )
    resumed = _production_calculator(path)
    result = resumed.compute()
    assert result["converged"]
    assert resumed.spectrum_source != old_source
    assert resumed._options_identity != first._options_identity

    clean_root = tmp_path / "clean"
    clean_root.mkdir()
    clean_path, clean_gap = _production_case(clean_root)
    BandGapCalculator._write_cached_blocks(
        clean_path / "hs_blocks.npz", "toy", h, {"0_0_0_0_0": np.eye(4)}, [4], {},
    )
    _update_matrix_identity(clean_path, clean_gap)
    (clean_path / "gap.json").write_text(json.dumps(clean_gap))
    write_bandgap_state(
        clean_path, clean_gap,
        {"solver_options": {
            "method": "inertia", "backend": "superlu", "edge_tol": 1e-5,
            "energy_bounds": [-5.0, 5.0],
        }},
    )
    reference = _production_calculator(clean_path).compute()
    for carrier in ("electron", "hole"):
        np.testing.assert_allclose(
            result[carrier]["mass_over_m0"],
            reference[carrier]["mass_over_m0"],
            rtol=1e-10, atol=1e-12,
        )


def test_mismatched_bands_pool_is_ignored(tmp_path):
    path, gap = _production_case(tmp_path)
    metadata = {
        "schema_version": 2,
        "bandgap_result_identity": bandgap_result_identity(gap),
        "spectrum_source": "wrong-source",
        "spectrum_reusable": True,
    }
    np.savez_compressed(
        path / "bands.npz", kpoints_fractional=np.zeros((1, 3)),
        band_indices=np.asarray([1, 2, 3, 4]),
        eigenvalues_eV=np.asarray([[-4.0, -1.0, 1.0, 4.0]]),
        eigenvalue_allowances_eV=np.zeros((1, 4)),
        metadata=np.asarray(json.dumps(metadata)),
    )
    calculator = _production_calculator(path)
    calculator._ensure_evaluator()
    assert calculator._seeded_spectrum_records() == []


def test_disk_restore_rejects_legacy_gap_without_matrix_identity(tmp_path):
    path, gap = _production_case(tmp_path)
    changed_h = {
        "0_0_0_0_0": np.diag([-4.0, -1.0, 2.0, 4.0]),
        "0_0_0_0_1": np.diag([0.0, 0.5, -0.5, 0.0]),
    }
    BandGapCalculator._write_cached_blocks(
        path / "hs_blocks.npz", "toy", changed_h,
        {"0_0_0_0_0": np.eye(4)}, [4], {},
    )
    gap.pop("matrix_identity")
    (path / "gap.json").write_text(json.dumps(gap))
    write_bandgap_state(path, gap, {"solver_options": {
        "method": "inertia", "backend": "superlu", "edge_tol": 1e-5,
        "energy_bounds": [-5.0, 5.0],
    }})
    calculator = _production_calculator(path)
    inspection = calculator.inspect_cache()
    assert inspection.stage == "cache_invalid"
    assert inspection.ready is False
    assert any("matrix identity" in message for message in inspection.messages)
    with pytest.raises(BandGapNotConvergedError, match="matrix identity"):
        calculator.compute()


def test_legacy_production_state_cannot_bypass_source_check(tmp_path):
    path, _ = _production_case(tmp_path)
    _production_calculator(path).compute()
    state_path = path / "effective_mass" / "state.json"
    state = json.loads(state_path.read_text())
    state["schema_version"] = 1
    state.pop("spectrum_source")
    state.pop("spectrum_reusable")
    state_path.write_text(json.dumps(state))
    resumed = _production_calculator(path)
    resumed._ensure_evaluator()
    resumed._load_resume_state()
    assert resumed._edge_states == {}


def test_stable_in_process_evaluator_rejects_nonreusable_state(tmp_path):
    path, gap = _production_case(tmp_path)
    first = _production_calculator(path)
    first.compute()
    state_path = path / "effective_mass" / "state.json"
    state = json.loads(state_path.read_text())
    state["spectrum_reusable"] = False
    state_path.write_text(json.dumps(state))
    resumed = EffectiveMassCalculator(
        gap,
        evaluate=lambda *args, **kwargs: pytest.fail("state validation must precede solving"),
        options={"sampling_strategy": "adaptive", "position_tol": 0.01},
        results_path=path / "effective_mass",
        spectrum_source=first.spectrum_source,
    )
    resumed._update_mass_identity()
    resumed._load_resume_state()
    assert resumed._edge_states == {}


def test_runtime_fallback_results_are_not_cached_as_normal_zhetrf(tmp_path, monkeypatch):
    path, gap = _production_case(tmp_path)
    write_bandgap_state(path, gap, {"solver_options": {
        "method": "inertia", "backend": "zhetrf", "edge_tol": 1e-5,
        "energy_bounds": [-5.0, 5.0],
    }})
    monkeypatch.setattr(
        spectrum_module, "_zhetrf_negative_count",
        lambda matrix, **kwargs: (_ for _ in ()).throw(MemoryError("allocation")),
    )
    calculator = EffectiveMassCalculator.from_bandgap_cache(
        path,
        options={"sampling_strategy": "adaptive", "position_tol": 0.01},
        results_path=path / "runtime_fallback",
    )
    result = calculator.compute()
    assert result["converged"]
    assert result["solver_statistics"]["actual_inertia_backend"] == "mixed"
    assert result["solver_statistics"]["runtime_fallbacks"] == 1
    assert result["spectrum_reusable"] is False
    assert not list((path / "hs_blocks_spectra").glob("*.npz"))
    state = json.loads((path / "runtime_fallback/state.json").read_text())
    assert state["spectrum_reusable"] is False
