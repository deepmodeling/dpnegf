"""Selected states, projection conventions and integration with the gap search."""

import json

import numpy as np
import pytest
from ase import Atoms
from scipy import linalg, sparse

from dpnegf.band import spectrum
from dpnegf.band.solver_utils import normalize_solver_options
from dpnegf.band.wavefunction import (
    _solve_groups, project_states, resolve_bands, resolve_kpoints,
)
from dpnegf.band.wavefunction_plot import axial_weights
from dpnegf.runner.band import BandGapCalculator
from dpnegf.utils.argcheck import normalize_run


def _options(**kwargs):
    task = {"task": "cal_bandgap", "wavefunction_options": kwargs}
    return normalize_run({"task_options": task})["task_options"]["wavefunction_options"]


@pytest.mark.parametrize("kwargs", [
    {"bands": []}, {"bands": [True]}, {"bands": ["CB-1"]}, {"bands": [0]},
    {"kpoints": [[0, 0]]}, {"kpoints": [[0, 0, float("nan")]]}, {"kpoints": ["M"]},
    {"degeneracy_tol": -1}, {"solver": "inertia"}, {"plot_types": ["orbital"]},
    {"projection": "bad"},
])
def test_reject_invalid_options(kwargs):
    with pytest.raises(ValueError):
        _options(**kwargs)


def test_selectors():
    assert resolve_bands(["VB-1", "VB", "CB", 4, "CB+1"], 2, 5) == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="outside"):
        resolve_bands(["VB-2"], 2, 5)
    edges = {"vbm_k_fractional": [0, 0, 0], "cbm_k_fractional": [0, 0.5, 0]}
    assert resolve_kpoints(["VBM", "GAMMA", "CBM", "ZONE_BOUNDARY"], 1, edges) == [
        [0, 0, 0], [0, 0.5, 0],
    ]
    with pytest.raises(ValueError, match="nonperiodic"):
        resolve_kpoints([[0, 0, 0.2]], None, {})
    with pytest.raises(ValueError, match="nonperiodic"):
        resolve_kpoints([[0, 0, 0.2]], 0, {})


@pytest.mark.parametrize("method", ["dense", "shift-invert"])
def test_complex_generalized_eigenstates(method):
    n = 36
    h = sparse.diags([np.full(n - 1, -0.2j), np.linspace(-5, 5, n),
                      np.full(n - 1, 0.2j)], [-1, 0, 1], format="csr")
    s = sparse.diags([np.full(n - 1, 0.1), np.ones(n), np.full(n - 1, 0.1)],
                     [-1, 0, 1], format="csr", dtype=complex)
    ref, _ = linalg.eigh(h.toarray(), s.toarray())
    options = normalize_solver_options({"dense_limit": 4})
    ranks, values, c, used, groups = _solve_groups(
        h, s, [16, 18, 19], _options(solver=method), options, 0.01,
    )
    assert used == method
    assert not groups
    assert ranks.tolist() == [16, 18, 19]
    np.testing.assert_allclose(values, ref[ranks - 1], atol=1e-10)
    np.testing.assert_allclose(h @ c, (s @ c) * values, atol=1e-10)
    np.testing.assert_allclose(c.conj().T @ (s @ c), np.eye(3), atol=1e-10)
    w, residuals, orth = project_states(h, s, values, c, [17, 19])
    np.testing.assert_allclose(w[0], np.sum((c.conj() * (s @ c))[:17], axis=0).real)
    np.testing.assert_allclose(w.sum(axis=0), 1)
    assert max(residuals) < 1e-8 and orth < 1e-7


def test_failed_ritz_cannot_fall_back_to_inertia(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("forced eigsh failure")

    monkeypatch.setattr(spectrum, "eigsh", fail)
    h = sparse.diags(np.arange(12, dtype=float))
    s = sparse.eye(12)
    options = normalize_solver_options({"dense_limit": 4})
    with pytest.raises(RuntimeError, match="Inertia cannot"):
        spectrum._solve_shift_invert(h, s, [5], options, shift_hint=4.5, return_vectors=True)
    options["dense_limit"] = 12
    values, c, solver = spectrum._solve_shift_invert(
        h, s, [5], options, shift_hint=4.5, return_vectors=True,
    )
    assert solver == "dense-fallback"
    np.testing.assert_allclose(values, [4])
    np.testing.assert_allclose(abs(c[:, 0]), np.eye(12)[:, 4])


def test_complete_degenerate_group_is_rotation_invariant():
    h = sparse.diags([-3., 1., 1., 1., 1., 1., 3., 4.], dtype=complex)
    s = sparse.eye(8, dtype=complex)
    ranks, values, c, _, groups = _solve_groups(
        h, s, [4], _options(), normalize_solver_options(), None,
    )
    assert ranks.tolist() == [2, 3, 4, 5, 6]
    assert groups == [ranks.tolist()]
    rng = np.random.default_rng(1)
    unitary, _ = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))
    for vectors in (c, c @ unitary):
        weights, _, _ = project_states(h, s, values, vectors, [2, 2, 4])
        np.testing.assert_allclose(weights.sum(axis=1), [1, 2, 2])


def test_signed_mulliken_weights_and_axial_grouping():
    s = sparse.csr_matrix([[1, 0.8], [0.8, 1]])
    c = np.array([[1.0], [-0.5]]) / np.sqrt(0.45)
    weights, _, _ = project_states(s, s, np.ones(1), c, [1, 1])
    np.testing.assert_allclose(weights[:, 0], [4 / 3, -1 / 3])
    positions = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 0], [0, 0, 5]])
    z, layers = axial_weights(positions, np.array([2, 2, 0]), np.arange(4)[:, None])
    np.testing.assert_allclose(z, [0, np.sqrt(2)])
    np.testing.assert_allclose(layers[:, 0], [5, 1])


def test_wavefunctions_keep_gap_and_cache_unchanged(tmp_path, monkeypatch):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]], cell=[4, 4, 2], pbc=[0, 0, 1])
    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"synthetic")
    h = {"0_0_0_0_0": np.array([[-1.]]), "1_1_0_0_0": np.array([[1.]]),
         "0_1_0_0_1": np.array([[0.6]])}
    calls = []

    def predict(self, atoms):
        calls.append(1)
        return h, None, [1, 1], {"basis": {"H": ["1s"]}}

    monkeypatch.setattr(BandGapCalculator, "_predict_blocks", predict)
    options = {"output_options": {"plot": False}, "occupation_options": {"nel_atom": {"H": 1}},
               "k_options": {"initial_nk": 3, "min_nk": 5, "max_nk": 5}}
    kwargs = dict(structure=atoms, checkpoint=checkpoint, results_path=tmp_path, task_options=options)
    original = BandGapCalculator(**kwargs).compute()
    assert "wavefunction" not in original and not (tmp_path / "wavefunctions").exists()
    options["output_options"]["wavefunction"] = True
    options["wavefunction_options"] = {"kpoints": [[0, 0, 0.17], "GAMMA", [0, 0, 0]]}
    actual = BandGapCalculator(**kwargs).compute()
    assert calls == [1] and actual["cache"]["hit"]
    assert actual["cache"]["spectrum_misses"] == 0
    for key in ("kpoints_fractional", "signed_gap_eV", "vbm_k_fractional", "cbm_k_fractional"):
        assert actual[key] == original[key]
    directory = tmp_path / "wavefunctions"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest == actual["wavefunction"]
    assert len(manifest["points"]) == 2
    point = directory / "k000"
    for name in ("atomic.png", "axial.png", "atomic_weights.csv"):
        assert (point / name).stat().st_size > 0
    with np.load(point / "eigenstates.npz", allow_pickle=False) as data:
        c = data["coefficients"]
        assert c.dtype == np.complex128 and np.max(abs(c.imag)) > 0.01
        phase = np.exp(-2j * np.pi * 0.17)
        hk = np.array([[-1, 0.6 * phase], [0.6 * phase.conjugate(), 1]])
        np.testing.assert_allclose(hk @ c, c * data["eigenvalues_eV"], atol=1e-12)
        np.testing.assert_allclose(data["atomic_weights"], abs(c)**2)
        assert json.loads(str(data["metadata"]))["matrix_identity"] == actual["matrix_identity"]

    options["wavefunction_options"] = {"kpoints": ["GAMMA"], "plot": False}
    updated = BandGapCalculator(**kwargs).compute()
    assert json.loads((directory / "manifest.json").read_text()) == updated["wavefunction"]
    assert sorted(p.name for p in directory.iterdir()) == ["k000", "manifest.json"]
    assert sorted(p.name for p in point.iterdir()) == ["atomic_weights.csv", "eigenstates.npz"]
    with np.load(point / "eigenstates.npz") as data:
        np.testing.assert_array_equal(data["kpoint_fractional"], [0, 0, 0])

    atoms.pbc = False
    options["wavefunction_options"] = {"save_coefficients": False}
    kwargs["results_path"] = tmp_path / "finite"
    result = BandGapCalculator(**kwargs).compute()
    assert len(result["wavefunction"]["points"]) == 1
    finite = kwargs["results_path"] / "wavefunctions/k000"
    assert (finite / "atomic.png").exists() and not (finite / "axial.png").exists()
    with np.load(finite / "eigenstates.npz") as data:
        assert "coefficients" not in data
    kwargs["results_path"] = None
    calc = BandGapCalculator(**kwargs)
    json.dumps(calc.compute())
    assert calc.wavefunction_states[0]["coefficients"].shape == (2, 2)
