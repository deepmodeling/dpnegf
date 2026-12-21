import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import dpnegf.band.spectrum as spectrum_module
from dpnegf.band.inertia_backend import InertiaStats
from dpnegf.band.solver_utils import normalize_solver_options
from dpnegf.band.spectrum import _solve_dense, _solve_shift_invert
from dpnegf.runner.band import BandGapCalculator
from dpnegf.utils.argcheck import normalize_run


ROOT = Path(__file__).resolve().parents[2]
HBN_CHECKPOINT = ROOT / "examples/hBN/train/train_out/checkpoint/nnsk.ep3000.pth"
HBN_STRUCTURE = ROOT / "examples/hBN/train/data/POSCAR"


def _shift_options(**updates):
    options = {
        "method": "shift-invert", "backend": "zhetrf", "dense_limit": 1,
        "edge_tol": 1e-6, "energy_bounds": [-5.0, 5.0], "energy_shift": None,
    }
    options.update(updates)
    return options


def test_secondary_shift_recovers_and_preserves_global_ranks(monkeypatch):
    diagonal = np.linspace(-3.0, 3.0, 48)
    hamiltonian = sparse.diags(diagonal, dtype=np.complex128, format="csr")
    overlap = sparse.eye(48, dtype=np.complex128, format="csr")
    ranks = [22, 23, 24, 25, 26]
    expected, _ = _solve_dense(hamiltonian, overlap, ranks)
    original = spectrum_module.eigsh
    shifts = []

    def fail_primary(*args, **kwargs):
        shifts.append(kwargs["sigma"])
        if kwargs["sigma"] == pytest.approx(0.4):
            raise RuntimeError("forced primary factorization failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(spectrum_module, "eigsh", fail_primary)
    stats = InertiaStats()
    actual, _, _, solver = _solve_shift_invert(
        hamiltonian, overlap, ranks, _shift_options(), shift_hint=0.4,
        secondary_shift_hint=-0.2, stats=stats,
    )
    assert solver == "shift-invert"
    assert shifts[0] == pytest.approx(0.4)
    assert -0.2 in shifts
    assert stats.eigsh_calls >= 2
    assert stats.zhetrf_calls > 0
    assert stats.superlu_calls == 0
    for rank in ranks:
        assert actual[rank][0] == pytest.approx(expected[rank][0], abs=1e-8)


def test_explicit_energy_shift_seeds_first_k(monkeypatch):
    diagonal = np.linspace(-2.0, 2.0, 16)
    hamiltonian = sparse.diags(diagonal, format="csr")
    overlap = sparse.eye(16, format="csr")
    original = spectrum_module.eigsh
    shifts = []

    def recording(*args, **kwargs):
        shifts.append(kwargs["sigma"])
        return original(*args, **kwargs)

    monkeypatch.setattr(spectrum_module, "eigsh", recording)
    values, _, _, solver = _solve_shift_invert(
        hamiltonian, overlap, [8, 9], _shift_options(energy_shift=0.1),
    )
    assert solver == "shift-invert"
    assert shifts[0] == pytest.approx(0.1)
    assert values[8][0] == pytest.approx(diagonal[7], abs=1e-8)
    assert values[9][0] == pytest.approx(diagonal[8], abs=1e-8)


def test_shift_at_eigenvalue_recovers_with_global_ranks():
    diagonal = np.linspace(-2.0, 2.0, 16)
    hamiltonian = sparse.diags(diagonal, format="csr")
    overlap = sparse.eye(16, format="csr")
    ranks = [7, 8, 9, 10]
    expected, _ = _solve_dense(hamiltonian, overlap, ranks)
    actual, _, _, solver = _solve_shift_invert(
        hamiltonian, overlap, ranks, _shift_options(), shift_hint=diagonal[8],
    )
    assert solver == "shift-invert"
    for rank in ranks:
        assert actual[rank][0] == pytest.approx(expected[rank][0], abs=1e-8)


def _hbn_calculator(results_path, optimized):
    solver = {
        "method": "shift-invert", "backend": "zhetrf", "edge_tol": 1e-5,
        "energy_bounds": [-30.0, 10.0],
    }
    if optimized:
        solver.update({"shift_hint_policy": "gap_window", "bloch_assembly": "grouped"})
    return BandGapCalculator(
        structure=str(HBN_STRUCTURE), checkpoint=str(HBN_CHECKPOINT),
        pbc=[False, False, True], results_path=str(results_path),
        task_options={
            "structure_options": {
                "mode": "periodic", "pbc": [False, False, True], "periodic_length": 4.0,
            },
            "occupation_options": {"nel_atom": {"B": 3, "N": 5}},
            "solver_options": solver,
            "k_options": {"initial_nk": 3, "min_nk": 5, "max_nk": 5},
            "output_options": {"bands_per_side": 2, "plot": False},
            "cache_options": {"use_saved": False, "save": False},
        },
    )


def test_real_zhetrf_optimized_matches_baseline(tmp_path):
    pytest.importorskip("dptb")
    from dpnegf.entrypoints.run import run

    baseline = _hbn_calculator(tmp_path / "baseline", False).compute()
    template = _hbn_calculator(tmp_path / "unused", True)
    config_path = tmp_path / "optimized_input.json"
    config_path.write_text(json.dumps({
        "pbc": [False, False, True], "task_options": template.task_options,
    }))
    optimized = run(
        INPUT=str(config_path), init_model=str(HBN_CHECKPOINT),
        structure=str(HBN_STRUCTURE), output=str(tmp_path / "optimized"),
        log_path=None, log_level=40,
    )
    assert optimized["converged"]
    assert optimized["signed_gap_eV"] == pytest.approx(baseline["signed_gap_eV"], abs=1e-8)
    assert optimized["vbm_eV"] == pytest.approx(baseline["vbm_eV"], abs=1e-8)
    assert optimized["cbm_eV"] == pytest.approx(baseline["cbm_eV"], abs=1e-8)
    for old, new in zip(baseline["k_spectra"], optimized["k_spectra"]):
        assert old["band_indices"] == new["band_indices"]
        np.testing.assert_allclose(
            new["eigenvalues_eV"], old["eigenvalues_eV"], rtol=0.0, atol=1e-8,
        )
    stats = optimized["solver_statistics"]
    assert stats["zhetrf_calls"] > 0
    assert stats["superlu_calls"] == 0
    assert stats["actual_inertia_backend"] == "zhetrf"
    assert stats["runtime_degraded"] is False
    assert stats["assembly_initialization_seconds"] > 0.0
    saved = json.loads((tmp_path / "optimized/results/gap.json").read_text())
    assert saved["solver_statistics"]["actual_inertia_backend"] == "zhetrf"
    assert saved["solver_statistics"]["zhetrf_calls"] > 0


def test_optimized_configuration_and_defaults():
    defaults = normalize_solver_options()
    assert defaults["shift_hint_policy"] == "midgap"
    assert defaults["bloch_assembly"] == "direct"
    config = json.loads(
        (ROOT / "examples/CNT_bandgap/input_bandgap.json").read_text()
    )
    normalized = normalize_run(config)
    optimized = normalized["task_options"]["solver_options"]
    assert optimized["backend"] == "zhetrf"
    assert optimized["shift_hint_policy"] == "gap_window"
    assert optimized["bloch_assembly"] == "grouped"
    assert optimized["zhetrf_max_n"] == 4096
    assert optimized["zhetrf_max_workspace_mib"] == 1024
