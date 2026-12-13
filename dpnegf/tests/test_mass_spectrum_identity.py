import json
import logging
import shutil

import numpy as np
import pytest
from ase import Atoms

import dpnegf.band.spectrum as spectrum_module
from dpnegf.band.bandgap_cache import (
    BandGapEvaluationSession,
    _json_fingerprint,
    _spectrum_identity,
    bandgap_result_identity,
    build_matrix_identity,
    hs_blocks_content_fingerprint,
    load_hs_blocks,
    write_bandgap_state,
    _load_cached_spectrum,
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
        "spectrum_cache_version": 5,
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


def _legacy_cache_case(root, hopping=0.25):
    results = root / "results"
    results.mkdir(parents=True)
    h = {
        "0_0_0_0_0": np.diag([-4.0, -1.5, 1.5, 4.0]),
        "0_0_0_0_1": np.diag([0.0, hopping, -hopping, 0.0]),
    }
    s = {"0_0_0_0_0": np.eye(4)}
    BandGapCalculator._write_cached_blocks(results / "hs_blocks.npz", "toy", h, s, [4], {})
    kpoints = np.asarray([[0.0, 0.0, value] for value in (0.0, 0.03125, 0.0625, 0.5)])
    ranks = np.asarray([1, 2, 3, 4])
    energies = []
    for kpoint in kpoints:
        phase = np.cos(2.0 * np.pi * kpoint[2])
        energies.append([
            -4.0, -1.0 - 2 * hopping + 2 * hopping * phase,
            1.0 + 2 * hopping - 2 * hopping * phase, 4.0,
        ])
    energies = np.asarray(energies)
    allowances = np.full(energies.shape, 5e-7)
    gap = {
        "algorithm_version": "realspace-blocks-v3",
        "structure_mode": "periodic", "gap_type": "periodic_band_gap",
        "gap_status": "positive_gap", "converged": True,
        "periodic_axis": 2, "formula": "C", "n_atoms": 1,
        "n_orbitals": 4, "n_electrons": 4.0, "occupied_bands": 2,
        "band_indices": ranks.tolist(), "cell_angstrom": np.diag([10.0, 10.0, 3.0]).tolist(),
        "pbc": [False, False, True], "vbm_eV": -1.0, "cbm_eV": 1.0,
        "vbm_k_fractional": [0.0, 0.0, 0.0],
        "cbm_k_fractional": [0.0, 0.0, 0.0],
        "signed_gap_eV": 2.0, "band_gap_eV": 2.0,
        "minimum_direct_gap_eV": 2.0, "numerical_allowance_eV": 5e-7,
        "numerical_allowance_type": ["bisection_half_width"],
        "requested_resolution_eV": 0.01, "below_requested_resolution": False,
        "k_convergence": [{"nk": 17}],
        "kpoints_fractional": kpoints.tolist(), "solver": ["inertia"],
        "overlap_included": True, "warnings": [],
        "cache": {
            "hs_fingerprint": "toy", "path": str(results / "hs_blocks.npz"),
            "source_fingerprint": "checkpoint:legacy",
        },
    }
    (results / "gap.json").write_text(json.dumps(gap))
    np.savez_compressed(
        results / "bands.npz", kpoints_fractional=kpoints, band_indices=ranks,
        eigenvalues_eV=energies, eigenvalue_allowances_eV=allowances,
    )
    options = {
        "method": "inertia", "backend": "superlu", "dense_limit": 1000,
        "edge_tol": 1e-6, "energy_bounds": [-5.0, 5.0], "energy_shift": None,
    }
    from dpnegf.band.legacy_cache import legacy_spectrum_identity

    spectra = results / "hs_blocks_spectra"
    spectra.mkdir()
    for kpoint, values, errors in zip(kpoints, energies, allowances):
        identity = legacy_spectrum_identity(kpoint, ranks, 2, "toy", options)
        np.savez_compressed(
            spectra / f"{identity}.npz",
            metadata=np.asarray(json.dumps({
                "identity": identity, "allowance_eV": 5e-7,
                "solver": "inertia", "inertia_probes": 1,
            })),
            band_indices=ranks, eigenvalues_eV=values, band_allowances_eV=errors,
        )
    return results


def _legacy_calculator(legacy_path, results_path):
    return BandGapCalculator(
        structure=Atoms("C", cell=[10, 10, 3], pbc=[0, 0, 1]),
        checkpoint=__file__, results_path=results_path,
        task_options={
            "structure_options": {"mode": "periodic", "pbc": [False, False, True]},
            "occupation_options": {"nel_atom": {"C": 4.0}},
            "solver_options": {
                "method": "inertia", "backend": "superlu",
                "edge_tol": 1e-6, "energy_bounds": [-5.0, 5.0],
            },
            "output_options": {"effective_mass": True, "plot": False},
            "effective_mass_options": {
                "sampling_strategy": "five_point", "initial_half_width": 0.03125,
                "position_tol": 0.01,
            },
            "cache_options": {
                "legacy_path": str(legacy_path), "mode": "effective_mass_only",
                "reuse_spectra": True, "verify_band_edges": True,
            },
        },
    )


def test_unverified_legacy_uses_local_recompute(tmp_path):
    legacy = _legacy_cache_case(tmp_path / "legacy")
    output = tmp_path / "migrated"
    first = _legacy_calculator(legacy, output).compute()
    migration = first["cache"]["legacy_migration"]
    assert first["bandgap_search_performed"] is False
    assert first["cache"]["inference_performed"] is False
    assert first["cache"]["spectrum_migrations"] == 0
    assert migration["strategy"] == "local_recompute"
    assert migration["source_matrix_verified"] is False
    assert first["band_edge_verification"]["kpoints_checked"] == 1
    assert first["effective_mass"]["spectrum_cache"]["misses"] > 0
    assert (output / "effective_mass/state.json").is_file()
    assert "matrix_identity" not in json.loads((legacy / "gap.json").read_text())

    second = _legacy_calculator(legacy, output).compute()
    assert second["effective_mass"]["spectrum_cache"]["misses"] == 0
    assert second["effective_mass"]["solver_statistics"]["inertia_attempts"] == 0
    state = json.loads((output / "bandgap_state.json").read_text())
    assert state["hs_cache_file"] == str(output / "hs_blocks.npz")
    assert state["spectrum_cache_dir"] == str(output / "hs_blocks_spectra")


def test_legacy_effective_mass_only_rejects_overwritten_hs(tmp_path):
    legacy = _legacy_cache_case(tmp_path / "legacy")
    h = {
        "0_0_0_0_0": np.diag([-4.0, -2.0, 2.5, 4.0]),
        "0_0_0_0_1": np.diag([0.0, 0.5, -0.5, 0.0]),
    }
    BandGapCalculator._write_cached_blocks(
        legacy / "hs_blocks.npz", "toy", h,
        {"0_0_0_0_0": np.eye(4)}, [4], {},
    )
    with pytest.raises(ValueError, match="Legacy band-edge verification failed"):
        _legacy_calculator(legacy, tmp_path / "migrated").compute()


def test_legacy_missing_files_log_resolved_paths(tmp_path, caplog):
    legacy = tmp_path / "missing" / "results"
    legacy.mkdir(parents=True)
    with caplog.at_level(logging.ERROR, logger="dpnegf.band.legacy_cache"):
        with pytest.raises(ValueError) as error:
            _legacy_calculator(legacy, tmp_path / "migrated").compute()
    message = str(error.value)
    assert str(legacy) in message
    for name in ("gap.json", "hs_blocks.npz"):
        assert str(legacy / name) in message
    assert "Legacy cache directory" in caplog.text
    assert str(legacy / "gap.json") in caplog.text


def test_legacy_missing_spectrum_directory_recomputes_locally(tmp_path, caplog):
    legacy = _legacy_cache_case(tmp_path / "legacy")
    spectra = legacy / "hs_blocks_spectra"
    shutil.rmtree(spectra)
    with caplog.at_level(logging.WARNING, logger="dpnegf.band.legacy_cache"):
        result = _legacy_calculator(legacy, tmp_path / "migrated").compute()
    assert result["cache"]["legacy_migration"]["strategy"] == "local_recompute"
    assert result["cache"]["spectrum_migrations"] == 0
    assert str(spectra) in caplog.text


def test_reject_v4_unverified_spectrum(tmp_path):
    path, gap = _production_case(tmp_path)
    options = {"method": "dense"}
    session = BandGapEvaluationSession(
        gap, {"solver_options": options}, path / "hs_blocks.npz", path / "spectra",
    )
    session.evaluate(0.25)
    current_path, = (path / "spectra").glob("*.npz")
    with np.load(current_path, allow_pickle=False) as archive:
        data = dict(archive)
    metadata = json.loads(data["metadata"].item())
    old_identity = _json_fingerprint({
        "spectrum_cache_version": 4,
        "algorithm_version": "realspace-blocks-v3",
        "hs_cache_key": "toy",
        "matrix_identity": session.matrix_identity,
        "kpoint_fractional": [0.0, 0.0, 0.25],
        "occupied_bands": 2,
        "band_indices": [1, 2, 3, 4],
        "solver_options": normalize_solver_options(options),
        "resolved_method": "dense",
        "selected_inertia_backend": None,
        "assembly_version": "bloch-matrix-pair-v1",
    })
    old_path = path / "spectra" / f"{old_identity}.npz"
    metadata["identity"] = old_identity
    metadata["spectrum_cache_version"] = 4
    data["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(old_path, **data)
    assert _load_cached_spectrum(
        old_path, old_identity, gap["band_indices"],
        matrix_identity=session.matrix_identity,
    ) is None
    metadata["spectrum_cache_version"] = 5
    data["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(old_path, **data)
    assert _load_cached_spectrum(
        old_path, current_path.stem, gap["band_indices"],
        matrix_identity=session.matrix_identity, solver_options=options,
        resolved_method="dense", selected_backend=None,
    ) is None
    current_path.unlink()
    restored = BandGapEvaluationSession(
        gap, {"solver_options": options}, path / "hs_blocks.npz", path / "spectra",
    )
    restored.evaluate(0.25)
    assert restored.cache_counts["misses"] == 1
