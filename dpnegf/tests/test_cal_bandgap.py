"""Tests for the standalone finite/periodic band-gap task."""

from __future__ import annotations

import json
from pathlib import Path
import runpy
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

import dpnegf.band.spectrum as spectrum_module
import dpnegf.runner.band as band_module
from dpnegf.band.bandgap_cache import hs_blocks_within_tolerance
from dpnegf.runner.band import (
    BandGapCalculator,
    _checked_superlu_negative_count,
    _solve_shift_invert,
)
from dpnegf.utils.argcheck import normalize_run


ROOT = Path(__file__).resolve().parents[2]
HBN_CHECKPOINT = ROOT / "examples/hBN/train/train_out/checkpoint/nnsk.ep3000.pth"
HBN_STRUCTURE = ROOT / "examples/hBN/train/data/POSCAR"


def _finite_options(method="dense"):
    return {
        "structure_options": {"mode": "finite"},
        "occupation_options": {"nel_atom": {"B": 3, "N": 5}},
        "solver_options": {"method": method, "edge_tol": 1e-6,
                           "energy_bounds": [-30.0, 10.0]},
        "output_options": {"plot": False},
    }


def test_bandgap_schema_defaults_and_rejects_invalid_periodicity():
    normalized = normalize_run({
        "structure": "structure.xyz",
        "task_options": {"task": "cal_bandgap"},
    })
    options = normalized["task_options"]
    assert options["solver_options"]["method"] == "auto"
    assert options["structure_options"]["pbc"] is None
    assert options["k_options"]["initial_nk"] == 9
    assert options["k_options"]["min_nk"] == 17
    assert options["k_options"]["max_nk"] == 65
    assert options["k_options"]["gap_tol"] == pytest.approx(0.01)
    assert options["cache_options"]["use_saved"] is True
    assert options["output_options"]["effective_mass"] is False
    assert options["effective_mass_options"]["max_refinements"] == 4
    assert options["effective_mass_options"]["sampling_strategy"] == "adaptive"

    with pytest.raises(ValueError, match="sampling_strategy"):
        normalize_run({
            "structure": "structure.xyz",
            "task_options": {"task": "cal_bandgap",
                             "effective_mass_options": {"sampling_strategy": "unknown"}},
        })
    with pytest.raises(ValueError, match="future release"):
        normalize_run({
            "structure": "structure.xyz", "pbc": [True, True, False],
            "task_options": {"task": "cal_bandgap"},
        })
    with pytest.raises(ValueError, match="future release"):
        normalize_run({
            "structure": "structure.xyz",
            "task_options": {"task": "cal_bandgap",
                             "structure_options": {"pbc": [True, True, False]}},
        })
    with pytest.raises(ValueError, match="conflicts"):
        normalize_run({
            "structure": "structure.xyz", "pbc": [False, False, True],
            "task_options": {"task": "cal_bandgap",
                             "structure_options": {"mode": "finite"}},
        })
    with pytest.raises(ValueError, match="conflicts"):
        normalize_run({
            "structure": "structure.xyz",
            "task_options": {"task": "cal_bandgap",
                             "structure_options": {"mode": "finite",
                                                   "pbc": [False, False, True]}},
        })
    with pytest.raises(ValueError, match="same axis"):
        normalize_run({
            "structure": "structure.xyz", "pbc": [False, True, False],
            "task_options": {"task": "cal_bandgap",
                             "structure_options": {"mode": "periodic",
                                                   "pbc": [False, False, True]}},
        })
    with pytest.raises(ValueError, match="min_nk must be at least initial_nk"):
        normalize_run({
            "structure": "structure.xyz",
            "task_options": {"task": "cal_bandgap",
                             "k_options": {"initial_nk": 9, "min_nk": 5, "max_nk": 65}},
        })
    with pytest.raises(ValueError, match="max_nk must be at least min_nk"):
        normalize_run({
            "structure": "structure.xyz",
            "task_options": {"task": "cal_bandgap",
                             "k_options": {"initial_nk": 3, "min_nk": 17, "max_nk": 9}},
        })


def test_zhetrf_backend_schema_and_python_api():
    default = normalize_run({
        "structure": "structure.xyz",
        "task_options": {"task": "cal_bandgap"},
    })
    assert default["task_options"]["solver_options"]["backend"] == "superlu"

    for method in ("auto", "dense", "inertia", "shift-invert"):
        normalized = normalize_run({
            "structure": "structure.xyz",
            "task_options": {
                "task": "cal_bandgap",
                "solver_options": {"method": method, "backend": "zhetrf"},
            },
        })
        assert normalized["task_options"]["solver_options"]["backend"] == "zhetrf"

    calculator = BandGapCalculator(
        structure="unused.xyz",
        checkpoint=str(HBN_CHECKPOINT),
        task_options={"solver_options": {"method": "inertia", "backend": "zhetrf"}},
    )
    assert calculator.solver_options["backend"] == "zhetrf"

    with pytest.raises(ValueError, match="superlu.*zhetrf"):
        normalize_run({
            "structure": "structure.xyz",
            "task_options": {
                "task": "cal_bandgap",
                "solver_options": {"backend": "unknown"},
            },
        })


def test_cnt_bandgap_accepts_superlu_backend():
    config = json.loads((ROOT / "examples/CNT_bandgap/input_bandgap.json").read_text())
    config["task_options"]["solver_options"]["backend"] = "superlu"
    options = normalize_run(config)["task_options"]
    assert options["solver_options"]["backend"] == "superlu"
    assert options["effective_mass_options"]["sampling_strategy"] == "five_point"


@pytest.mark.parametrize("source, recovery", [
    ("bandgap", "effective_mass_only"),
    ("wavefunction", "wavefunction_only"),
])
def test_cnt_example_recovery_uses_matching_output(source, recovery, monkeypatch):
    run_example = runpy.run_path(str(ROOT / "examples/CNT_bandgap/run_api.py"))["run_example"]
    monkeypatch.setattr(BandGapCalculator, "compute", lambda self: self)
    original, source_results = run_example(source)
    restored, destination = run_example(recovery)
    assert original.cache_options["mode"] == "normal"
    assert restored.cache_options["mode"] == recovery
    assert Path(restored.cache_options["legacy_path"]) == source_results
    assert destination != source_results
    if recovery == "effective_mass_only":
        assert restored.solver_options == original.solver_options
        assert restored.effective_mass_options == original.effective_mass_options
        assert restored.structure == original.structure


def test_structure_options_pbc_selects_the_periodic_axis():
    pytest.importorskip("ase")
    from ase import Atoms

    atoms = Atoms("C2", positions=[[0.0, 0.0, 0.1], [0.0, 0.0, 1.2]],
                  cell=[10.0, 10.0, 3.0], pbc=False)
    calculator = BandGapCalculator(
        structure=atoms,
        checkpoint=str(HBN_CHECKPOINT),
        task_options={"structure_options": {"mode": "periodic",
                                            "pbc": [False, False, True]}},
    )
    out_atoms, mode, axis = calculator._read_structure()
    assert mode == "periodic"
    assert axis == 2
    assert list(out_atoms.pbc) == [False, False, True]

    # The structure's own PBC drives mode="auto"; a conflicting task pbc fails.
    atoms_auto = atoms.copy()
    atoms_auto.set_pbc([False, True, False])
    calculator = BandGapCalculator(
        structure=atoms_auto,
        checkpoint=str(HBN_CHECKPOINT),
        task_options={"structure_options": {"pbc": [False, False, True]}},
    )
    with pytest.raises(ValueError, match="conflicts"):
        calculator._read_structure()

    # Periodic mode without any pbc source is rejected.
    calculator = BandGapCalculator(
        structure=atoms,
        checkpoint=str(HBN_CHECKPOINT),
        task_options={"structure_options": {"mode": "periodic"}},
    )
    with pytest.raises(ValueError, match="needs structure_options.pbc"):
        calculator._read_structure()


def test_checked_superlu_inertia_real_complex_and_unsafe_pivot():
    assert _checked_superlu_negative_count(sparse.diags([-2.0, 1.0, 3.0])) == 1
    hermitian = sparse.csr_matrix(np.array([[2.0, 1j], [-1j, -3.0]]))
    assert _checked_superlu_negative_count(hermitian) == 1
    with pytest.raises(RuntimeError, match="permutations"):
        _checked_superlu_negative_count(sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]]))


def test_checked_shift_invert_recovers_global_band_indices():
    expected = np.linspace(-5.0, 5.0, 64)
    hamiltonian = sparse.diags(expected, dtype=np.complex128, format="csr")
    overlap = sparse.eye(64, dtype=np.complex128, format="csr")
    ranks = list(range(30, 36))
    spectrum, allowance, probes, solver = _solve_shift_invert(
        hamiltonian, overlap, ranks,
        {"energy_bounds": [-10.0, 10.0], "edge_tol": 1e-6,
         "energy_shift": None, "dense_limit": 20},
    )
    assert solver == "shift-invert"
    assert probes > 0
    assert allowance <= 1e-7
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-8)


def test_shift_invert_uses_window_probes_not_full_bisection(monkeypatch):
    """Sigma seeding and index verification must not bisect every band."""
    calls = {"n": 0}
    original = spectrum_module._inertia_count_below

    def counting(hamiltonian, overlap, energy):
        calls["n"] += 1
        return original(hamiltonian, overlap, energy)

    monkeypatch.setattr(spectrum_module, "_inertia_count_below", counting)
    expected = np.linspace(-5.0, 5.0, 64)
    hamiltonian = sparse.diags(expected, dtype=np.complex128, format="csr")
    overlap = sparse.eye(64, dtype=np.complex128, format="csr")
    ranks = list(range(30, 36))
    options = {"energy_bounds": [-10.0, 10.0], "edge_tol": 1e-6,
               "energy_shift": None, "dense_limit": 20}
    spectrum, _, _, solver = _solve_shift_invert(hamiltonian, overlap, ranks, options)
    assert solver == "shift-invert"
    # A full inertia bisection to 1e-6 would need more than 100 factorizations.
    assert calls["n"] < 40
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-8)


def test_shift_invert_warm_start_hint_skips_coarse_location(monkeypatch):
    calls = {"n": 0}
    original = spectrum_module._inertia_count_below

    def counting(hamiltonian, overlap, energy):
        calls["n"] += 1
        return original(hamiltonian, overlap, energy)

    monkeypatch.setattr(spectrum_module, "_inertia_count_below", counting)
    expected = np.linspace(-5.0, 5.0, 64)
    hamiltonian = sparse.diags(expected, dtype=np.complex128, format="csr")
    overlap = sparse.eye(64, dtype=np.complex128, format="csr")
    ranks = list(range(30, 36))
    hint = 0.5 * (expected[31] + expected[32])
    spectrum, _, _, solver = _solve_shift_invert(
        hamiltonian, overlap, ranks,
        {"energy_bounds": [-10.0, 10.0], "edge_tol": 1e-6,
         "energy_shift": None, "dense_limit": 20},
        shift_hint=hint,
    )
    assert solver == "shift-invert"
    # Only the window verification probes are needed with a good warm start.
    assert calls["n"] <= 6
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-8)


def test_shift_invert_repositions_complete_but_misaligned_window(monkeypatch):
    """A complete window at wrong band indices moves sigma instead of growing."""
    eigsh_calls = []
    real_eigsh = spectrum_module.eigsh

    def spy(hamiltonian, k, M, sigma, **kwargs):
        eigsh_calls.append({"k": k, "sigma": sigma})
        return real_eigsh(hamiltonian, k=k, M=M, sigma=sigma, **kwargs)

    monkeypatch.setattr(spectrum_module, "eigsh", spy)
    expected = np.linspace(-5.0, 5.0, 64)
    hamiltonian = sparse.diags(expected, dtype=np.complex128, format="csr")
    overlap = sparse.eye(64, dtype=np.complex128, format="csr")
    ranks = list(range(30, 36))
    spectrum, _, _, solver = _solve_shift_invert(
        hamiltonian, overlap, ranks,
        {"energy_bounds": [-10.0, 10.0], "edge_tol": 1e-6,
         "energy_shift": float(expected[51]), "dense_limit": 20},  # far above the targets
    )
    assert solver == "shift-invert"
    assert eigsh_calls, "expected at least one ARPACK call"
    initial_k = eigsh_calls[0]["k"]
    assert all(call["k"] == initial_k for call in eigsh_calls)
    assert any(abs(call["sigma"] - expected[51]) > 0.1 for call in eigsh_calls[1:])
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-8)


def test_float64_dtype_is_rejected():
    with pytest.raises(ValueError, match="float32 inference only"):
        BandGapCalculator(
            structure="unused.xyz",
            checkpoint=str(HBN_CHECKPOINT),
            dtype="float64",
            task_options={"task": "cal_bandgap"},
        )
    with pytest.raises(ValueError, match="float32 inference only"):
        normalize_run({
            "structure": "structure.xyz",
            "dtype": "float64",
            "task_options": {"task": "cal_bandgap"},
        })


def test_load_model_casts_all_weights_to_float32(monkeypatch):
    """build_model may leave submodule weights in the checkpoint precision."""
    pytest.importorskip("dptb")
    import torch

    class MixedPrecision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w64 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
            self.w32 = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
            self.register_buffer("b64", torch.zeros(2, dtype=torch.float64))

    fake = MixedPrecision()
    fake.dtype = torch.float32
    monkeypatch.setattr("dptb.nn.build.build_model", lambda **kwargs: fake)
    calculator = BandGapCalculator(
        structure="unused.xyz",
        checkpoint=str(HBN_CHECKPOINT),
        task_options={"task": "cal_bandgap"},
    )
    model = calculator._load_model()
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(buffer.dtype == torch.float32 for buffer in model.buffers())


def test_load_model_rejects_float64_checkpoint(monkeypatch):
    pytest.importorskip("dptb")
    import torch

    fake = torch.nn.Linear(2, 2)
    fake.dtype = torch.float64
    monkeypatch.setattr("dptb.nn.build.build_model", lambda **kwargs: fake)
    calculator = BandGapCalculator(
        structure="unused.xyz",
        checkpoint=str(HBN_CHECKPOINT),
        task_options={"task": "cal_bandgap"},
    )
    with pytest.raises(ValueError, match="float32 checkpoints only"):
        calculator._load_model()


def test_shift_invert_falls_back_to_inertia_on_exact_degeneracy():
    """One Arnoldi run cannot resolve both copies of an exactly degenerate level."""
    values = np.linspace(-1.0, 1.0, 33)
    values[16] = values[17] = 0.0  # exact mid-gap degeneracy between ranks 17 and 18
    hamiltonian = sparse.diags(values, dtype=np.complex128, format="csr")
    overlap = sparse.eye(33, dtype=np.complex128, format="csr")
    ranks = [15, 16, 17, 18, 19, 20]
    spectrum, allowance, probes, solver = _solve_shift_invert(
        hamiltonian, overlap, ranks,
        {"energy_bounds": [-10.0, 10.0], "edge_tol": 1e-6,
         "energy_shift": None, "dense_limit": 20},
    )
    assert solver == "inertia-fallback"
    assert probes > 0
    assert allowance <= 5e-7
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(values[rank - 1], abs=1e-6)


def test_hbn_finite_gap_and_model_free_hs_cache_reuse(tmp_path):
    cache = tmp_path / "validated-hs.npz"
    common = {
        "structure": str(HBN_STRUCTURE),
        "checkpoint": str(HBN_CHECKPOINT),
        "pbc": [False, False, False],
        "results_path": None,
    }
    first = BandGapCalculator(
        **common,
        task_options={**_finite_options("dense"), "cache_options": {"path": str(cache)}},
    ).compute()
    assert first["gap_type"] == "finite_homo_lumo_gap"
    assert first["gap_status"] == "positive_gap"
    assert first["converged"] is True
    assert first["n_atoms"] == 2
    assert first["n_orbitals"] == 18
    assert first["overlap_included"] is True
    assert first["cache"]["hit"] is False
    assert len(first["k_spectra"]) == 1
    assert len(first["k_spectra"][0]["eigenvalues_eV"]) == len(first["band_indices"])
    assert cache.is_file()

    # The cached real-space blocks are self-contained; do not construct a model
    # for the second call, even though no result-output directory was supplied.
    with patch("dptb.nn.build.build_model", side_effect=AssertionError("cache miss")):
        second = BandGapCalculator(
            **common,
            task_options={**_finite_options("inertia"), "cache_options": {"path": str(cache)}},
        ).compute()
    assert second["cache"]["hit"] is True
    assert second["solver"] == ["inertia"]
    assert second["vbm_eV"] == pytest.approx(first["vbm_eV"], abs=2e-5)
    assert second["cbm_eV"] == pytest.approx(first["cbm_eV"], abs=2e-5)
    with patch("dptb.nn.build.build_model", side_effect=AssertionError("cache miss")):
        third = BandGapCalculator(
            **common,
            task_options={**_finite_options("inertia"), "cache_options": {"path": str(cache)}},
        ).compute()
    assert third["cache"]["spectrum_hits"] == 1
    assert third["cache"]["spectrum_misses"] == 0


def test_realspace_blocks_match_native_hr2hk_for_complex_kpoints():
    pytest.importorskip("dptb")
    import torch
    from ase.io import read
    from dptb.data import AtomicData, AtomicDataDict
    from dptb.data.interfaces.ham_to_feature import feature_to_block
    from dptb.nn.build import build_model
    from dptb.nn.hr2hk import HR2HK
    from dptb.utils.argcheck import get_cutoffs_from_model_options

    # Run the native DeePTB calls under the same default-dtype guard used by
    # the calculator: the process default dtype may be polluted by other tests.
    with band_module._torch_default_dtype(torch.float32):
        model = build_model(checkpoint=str(HBN_CHECKPOINT), common_options={"device": "cpu"})
    atoms = read(str(HBN_STRUCTURE))
    cell = np.asarray(atoms.cell).copy()
    cell[2] = [0.0, 0.0, 4.0]
    atoms.set_cell(cell, scale_atoms=False)
    atoms.set_pbc([False, False, True])
    cutoffs = dict(zip(("r_max", "er_max", "oer_max"),
                       get_cutoffs_from_model_options(model.model_options)))
    with band_module._torch_default_dtype(model.dtype):
        data = AtomicData.to_AtomicDataDict(AtomicData.from_ase(atoms, **cutoffs).to("cpu"))
        data = model.idp(data)
        kpoints = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, 0.0, 0.5]])
        data[AtomicDataDict.KPOINT_KEY] = torch.nested.as_nested_tensor(
            [torch.as_tensor(kpoints, dtype=model.dtype, device="cpu")]
        )
        with torch.no_grad():
            predicted = model(data)

    h_blocks = feature_to_block(predicted, model.idp)
    s_blocks = feature_to_block(predicted, model.idp, overlap=True)
    h_native = HR2HK(idp=model.idp, dtype=model.dtype)(predicted)[
        AtomicDataDict.HAMILTONIAN_KEY
    ].detach().cpu().numpy()
    s_native = HR2HK(
        idp=model.idp, edge_field=AtomicDataDict.EDGE_OVERLAP_KEY,
        node_field=AtomicDataDict.NODE_OVERLAP_KEY,
        out_field=AtomicDataDict.OVERLAP_KEY, overlap=True,
        dtype=model.dtype,
    )(predicted)[AtomicDataDict.OVERLAP_KEY].detach().cpu().numpy()
    atom_norbs = [
        int(model.idp.atom_norb[model.idp.chemical_symbol_to_type[symbol]])
        for symbol in atoms.get_chemical_symbols()
    ]
    calculator = BandGapCalculator(
        structure=atoms,
        checkpoint=str(HBN_CHECKPOINT),
        pbc=[False, False, True],
        task_options={"task": "cal_bandgap"},
    )
    calculator._atoms = atoms
    model_metadata = {
        "basis": model.idp.basis,
        "idp_method": model.idp.method,
        "AtomicData_options": cutoffs,
        "dtype": str(model.dtype).split(".")[-1],
    }
    assert calculator._prepare_hr2hk(h_blocks, s_blocks, model_metadata)

    for index, kpoint in enumerate(kpoints):
        h_built = calculator._hr2hk_fourier(kpoint).toarray()
        s_built = calculator._hr2hk_fourier(kpoint, overlap=True).toarray()
        np.testing.assert_allclose(h_built, h_native[index], rtol=1e-6, atol=2e-6)
        np.testing.assert_allclose(s_built, s_native[index], rtol=1e-6, atol=2e-6)
        h_sparse = BandGapCalculator._assemble_sparse_blocks(h_blocks, atom_norbs, kpoint).toarray()
        s_sparse = BandGapCalculator._assemble_sparse_blocks(s_blocks, atom_norbs, kpoint).toarray()
        np.testing.assert_allclose(h_sparse, h_native[index], rtol=1e-6, atol=2e-6)
        np.testing.assert_allclose(s_sparse, s_native[index], rtol=1e-6, atol=2e-6)
        # The sparse assembly must hermitianize the raw onsite block the same
        # way HR2HK completes its triangular storage convention.
        scale = max(1.0, float(np.abs(h_sparse).max()))
        assert np.abs(h_sparse - h_sparse.conj().T).max() <= 1e-9 * scale
        assert np.abs(s_sparse - s_sparse.conj().T).max() <= 1e-9 * max(1.0, float(np.abs(s_sparse).max()))


def test_bandgap_cli_task_writes_reviewable_outputs(tmp_path):
    pytest.importorskip("dptb")
    from dpnegf.entrypoints.run import run

    config_path = tmp_path / "gap.json"
    config_path.write_text(json.dumps({
        "pbc": [False, False, False],
        "task_options": {
            "task": "cal_bandgap",
            "structure_options": {"mode": "finite"},
            "occupation_options": {"nel_atom": {"B": 3, "N": 5}},
            "solver_options": {"method": "dense", "backend": "zhetrf"},
            "output_options": {"plot": True},
        }
    }))
    result = run(
        INPUT=str(config_path), init_model=str(HBN_CHECKPOINT),
        structure=str(HBN_STRUCTURE), output=str(tmp_path / "run"),
        log_path=None, log_level=40,
    )
    result_dir = tmp_path / "run" / "results"
    assert result["gap_type"] == "finite_homo_lumo_gap"
    assert (result_dir / "gap.json").is_file()
    assert (result_dir / "bands.npz").is_file()
    assert (result_dir / "bands.csv").is_file()
    assert (result_dir / "bands.png").is_file()
    assert (result_dir / "gap.png").is_file()
    assert (result_dir / "bandgap_state.json").is_file()
    assert json.loads((result_dir / "gap.json").read_text())["signed_gap_eV"] == pytest.approx(result["signed_gap_eV"])


def test_run_import_defers_transport_runners():
    code = (
        "import builtins; original=builtins.__import__; "
        "guard=lambda name,*a,**k: (_ for _ in ()).throw(AssertionError(name)) "
        "if name in ('dpnegf.runner.NEGF','dpnegf.runner.tbtrans_init') "
        "else original(name,*a,**k); builtins.__import__=guard; "
        "import dpnegf.entrypoints.run"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_shift_invert_warm_start_seeded_from_nearest_k(monkeypatch):
    pytest.importorskip("dptb")
    hints = []
    original = band_module._solve_shift_invert

    def recording(hamiltonian, overlap, ranks, solver_options, shift_hint=None, **kwargs):
        hints.append(shift_hint)
        return original(
            hamiltonian, overlap, ranks, solver_options,
            shift_hint=shift_hint, **kwargs,
        )

    monkeypatch.setattr(band_module, "_solve_shift_invert", recording)
    calculator = BandGapCalculator(
        structure=str(HBN_STRUCTURE),
        checkpoint=str(HBN_CHECKPOINT),
        pbc=[False, False, True],
        task_options={
            "structure_options": {"mode": "periodic", "pbc": [False, False, True], "periodic_length": 4.0},
            "occupation_options": {"nel_atom": {"B": 3, "N": 5}},
            "solver_options": {"method": "shift-invert", "edge_tol": 1e-5},
            "k_options": {"initial_nk": 3, "min_nk": 3, "max_nk": 3},
            "output_options": {"plot": False},
            "cache_options": {"use_saved": False, "save": False},
        },
    )
    result = calculator.compute()
    assert len(hints) == len(result["k_spectra"]) >= 2
    assert hints[0] is None
    assert all(hint is not None and np.isfinite(hint) for hint in hints[1:])


def test_compute_works_without_threadpoolctl(monkeypatch):
    pytest.importorskip("dptb")
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    result = BandGapCalculator(
        structure=str(HBN_STRUCTURE),
        checkpoint=str(HBN_CHECKPOINT),
        pbc=[False, False, False],
        task_options={
            **_finite_options("dense"),
            "cache_options": {"use_saved": False, "save": False},
        },
    ).compute()
    assert result["gap_status"] == "positive_gap"


def test_compute_robust_to_polluted_torch_default_dtype():
    """A leaked global default dtype must not break inference, and the
    caller's value must be restored afterwards."""
    pytest.importorskip("dptb")
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # leaks in from other code
    try:
        result = BandGapCalculator(
            structure=str(HBN_STRUCTURE),
            checkpoint=str(HBN_CHECKPOINT),
            pbc=[False, False, False],
            task_options={
                **_finite_options("dense"),
                "cache_options": {"use_saved": False, "save": False},
            },
        ).compute()
        assert result["gap_status"] == "positive_gap"
        assert torch.get_default_dtype() is torch.float64
    finally:
        torch.set_default_dtype(previous)


def test_min_nk_forces_refinement_past_premature_stability():
    """Coarse-grid accidental stability must not stop refinement below min_nk."""
    constant_edges = {
        "vbm_eV": -0.5, "vbm_k_fractional": [0.0],
        "cbm_eV": 0.5, "cbm_k_fractional": [0.0],
        "signed_gap_eV": 1.0, "band_gap_eV": 1.0,
        "minimum_direct_gap_eV": 1.0, "numerical_allowance_eV": 0.0,
    }

    def run_with(k_options):
        calculator = BandGapCalculator.__new__(BandGapCalculator)
        calculator.k_options = dict(k_options)
        calculator._evaluations = {}
        calculator._band_edges = lambda evaluations, occupied: dict(constant_edges)
        visited = []

        def fake_evaluate(coordinate):
            visited.append(coordinate)
            key = float(round(coordinate, 12))
            calculator._evaluations.setdefault(key, {})
            return calculator._evaluations[key]

        converged, convergence = calculator._run_periodic(fake_evaluate, occupied=2, axis=2)
        return converged, convergence, sorted(set(visited))

    converged, convergence, visited = run_with(
        {"initial_nk": 3, "min_nk": 9, "max_nk": 9, "gap_tol": 0.01, "local_refine": False}
    )
    assert [item["nk"] for item in convergence] == [3, 5, 9]
    assert convergence[0]["converged"] is False
    assert convergence[1]["converged"] is False  # stable at 5 but below min_nk
    assert convergence[2]["converged"] is True
    assert converged is True
    assert visited == pytest.approx(list(np.linspace(0.0, 0.5, 9)), abs=1e-12)

    converged, convergence, visited = run_with(
        {"initial_nk": 3, "min_nk": 5, "max_nk": 9, "gap_tol": 0.01, "local_refine": False}
    )
    assert [item["nk"] for item in convergence] == [3, 5]
    assert convergence[1]["converged"] is True
    assert converged is True


def test_local_refine_targets_only_candidate_bands(monkeypatch):
    refine_calls = []
    real_minimize = band_module.minimize_scalar

    def spy(fun, **kwargs):
        refine_calls.append(fun)
        return real_minimize(fun, **kwargs)

    monkeypatch.setattr(band_module, "minimize_scalar", spy)

    evaluations = {}

    def spectrum_at(x):
        # Valence maximum at k=0.3, conduction minimum at k=0.45.
        return {2: (-((x - 0.3) ** 2), 0.0), 3: (1.0 + (x - 0.45) ** 2, 0.0)}

    def evaluate(x):
        key = float(round(x, 12))
        if key not in evaluations:
            evaluations[key] = {"spectrum": spectrum_at(key), "allowance": 0.0}
        return evaluations[key]

    for point in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        evaluate(point)

    calculator = BandGapCalculator.__new__(BandGapCalculator)
    calculator._refine_extrema(evaluations, evaluate, occupied=2)

    # Two intervals per band: (0.2, 0.3)/(0.3, 0.4) for the valence maximum
    # and (0.3, 0.4)/(0.4, 0.5) for the conduction minimum.
    assert len(refine_calls) == 4
    valence = max(item["spectrum"][2][0] for item in evaluations.values())
    conduction = min(item["spectrum"][3][0] for item in evaluations.values())
    assert valence == pytest.approx(0.0, abs=1e-8)
    assert conduction == pytest.approx(1.0, abs=1e-8)


def test_quadratic_band_edge_refinement_uses_single_vertex_per_band():
    evaluations = {}

    def evaluate(x, source="adaptive"):
        key = float(round(x, 12))
        if key not in evaluations:
            evaluations[key] = {"spectrum": {
                2: (-40.0 * (key - 0.0766) ** 2, 0.0),
                3: (0.5 + 50.0 * (key - 0.1732) ** 2, 0.0),
            }}
        return evaluations[key]

    for point in np.linspace(0.0, 0.5, 17):
        evaluate(point, source="grid")
    before = len(evaluations)
    calculator = BandGapCalculator.__new__(BandGapCalculator)
    refined = calculator._refine_extrema_quadratic(
        evaluations, evaluate, occupied=2, xatol=1e-5,
    )

    assert refined is True
    assert len(evaluations) - before == 2
    assert max(evaluations, key=lambda x: evaluations[x]["spectrum"][2][0]) == pytest.approx(0.0766)
    assert min(evaluations, key=lambda x: evaluations[x]["spectrum"][3][0]) == pytest.approx(0.1732)


def test_hs_comparison_uses_five_e_minus_five_absolute_tolerance():
    key = "0_0_0_0_0"
    h = {key: np.zeros((1, 1), dtype=np.float64)}
    s = {key: np.zeros((1, 1), dtype=np.float64)}
    assert hs_blocks_within_tolerance(h, s, h.copy(), s.copy())
    assert not hs_blocks_within_tolerance(h, None, h.copy(), s.copy())
    assert hs_blocks_within_tolerance(h, s, {key: np.asarray([[4.9e-5]])}, s)
    assert not hs_blocks_within_tolerance(h, s, {key: np.asarray([[5e-5]])}, s)
    assert not hs_blocks_within_tolerance(h, s, {key: np.asarray([[5.1e-5]])}, s)
    assert hs_blocks_within_tolerance(h, s, h, {key: np.asarray([[4.9e-5]])})
    assert not hs_blocks_within_tolerance(h, s, h, {key: np.asarray([[5.1e-5]])})
    assert not hs_blocks_within_tolerance(h, s, {key: np.zeros((2, 1))}, s)
    assert not hs_blocks_within_tolerance(h, s, {key: np.zeros((1, 1), dtype=np.float32)}, s)


def test_exact_matrix_different_provenance_allows_migration(tmp_path):
    pytest.importorskip("dptb")
    results = tmp_path / "results"

    def calculate():
        return BandGapCalculator(
            structure=str(HBN_STRUCTURE), checkpoint=str(HBN_CHECKPOINT),
            pbc=[False, False, False], results_path=str(results),
            task_options=_finite_options("dense"),
        ).compute()

    first = calculate()
    old_key = first["cache"]["hs_fingerprint"]
    assert first["cache"]["status"] == "miss"
    assert first["cache"]["spectrum_misses"] == 1
    cache_path = results / "hs_blocks.npz"
    original_version = band_module._package_version

    def changed_version(name):
        return "test-new-provenance" if name == "dpnegf" else original_version(name)

    with patch("dpnegf.runner.band._package_version", side_effect=changed_version):
        second = calculate()
        assert second["cache"]["status"] == "content_verified"
        assert second["cache"]["content_hit"] is True
        assert second["cache"]["inference_performed"] is True
        assert second["cache"]["hs_fingerprint"] != old_key
        assert second["cache"]["migrated_from_hs_fingerprint"] == old_key
        assert second["cache"]["spectrum_hits"] == 1
        assert second["cache"]["spectrum_misses"] == 0
        assert second["cache"]["spectrum_migrations"] == 1
        assert second["signed_gap_eV"] == pytest.approx(first["signed_gap_eV"], abs=1e-12)
        with np.load(cache_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
        assert metadata["cache_key"] == second["cache"]["hs_fingerprint"]
        assert old_key in metadata["legacy_cache_keys"]

        with patch("dptb.nn.build.build_model", side_effect=AssertionError("model must not be rebuilt")):
            third = calculate()
        assert third["cache"]["status"] == "hit"
        assert third["cache"]["inference_performed"] is False
        assert third["cache"]["spectrum_hits"] == 1
        assert third["cache"]["spectrum_misses"] == 0
        assert third["cache"]["spectrum_migrations"] == 0


def test_near_matrix_different_content_rejects_migration(tmp_path):
    pytest.importorskip("dptb")
    results = tmp_path / "results"

    def calculate():
        return BandGapCalculator(
            structure=str(HBN_STRUCTURE), checkpoint=str(HBN_CHECKPOINT),
            pbc=[False, False, False], results_path=str(results),
            task_options=_finite_options("dense"),
        ).compute()

    first = calculate()
    original_version = band_module._package_version
    original_predict = BandGapCalculator._predict_blocks

    def changed_version(name):
        return "test-new-provenance" if name == "dpnegf" else original_version(name)

    def changed_predict(calculator, atoms):
        h_blocks, s_blocks, atom_norbs, metadata = original_predict(calculator, atoms)
        h_blocks = {key: np.array(value, copy=True) for key, value in h_blocks.items()}
        first_key = next(iter(h_blocks))
        h_blocks[first_key][0, 0] += 4e-5
        return h_blocks, s_blocks, atom_norbs, metadata

    with (
        patch("dpnegf.runner.band._package_version", side_effect=changed_version),
        patch.object(BandGapCalculator, "_predict_blocks", changed_predict),
    ):
        second = calculate()

    assert second["cache"]["status"] == "content_verified"
    assert second["cache"]["content_hit"] is True
    assert second["cache"]["hs_fingerprint"] != first["cache"]["hs_fingerprint"]
    assert second["cache"]["spectrum_hits"] == 0
    assert second["cache"]["spectrum_misses"] == 1
    assert second["cache"]["spectrum_migrations"] == 0
    assert second["matrix_identity"] != first["matrix_identity"]


def test_provenance_mismatch_with_changed_hs_rejects_old_spectra(tmp_path):
    pytest.importorskip("dptb")
    results = tmp_path / "results"

    def calculate():
        return BandGapCalculator(
            structure=str(HBN_STRUCTURE), checkpoint=str(HBN_CHECKPOINT),
            pbc=[False, False, False], results_path=str(results),
            task_options=_finite_options("dense"),
        ).compute()

    first = calculate()
    cache_path = results / "hs_blocks.npz"
    with np.load(cache_path, allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key], copy=True) for key in archive.files}
    arrays["h_0"][0, 0] += 1e-3
    with cache_path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)

    original_version = band_module._package_version

    def changed_version(name):
        return "test-new-provenance" if name == "dpnegf" else original_version(name)

    with patch("dpnegf.runner.band._package_version", side_effect=changed_version):
        second = calculate()
    assert second["cache"]["status"] == "miss"
    assert second["cache"]["content_hit"] is False
    assert second["cache"]["spectrum_hits"] == 0
    assert second["cache"]["spectrum_misses"] == 1
    assert second["cache"]["spectrum_migrations"] == 0
    assert second["cache"]["hs_fingerprint"] != first["cache"]["hs_fingerprint"]
