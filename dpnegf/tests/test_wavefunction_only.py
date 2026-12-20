"""Read-only recovery from a previous bandgap calculation."""

import json
import shutil

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from dpnegf.band.bandgap_cache import write_bandgap_state
from dpnegf.runner.band import BandGapCalculator
from dpnegf.utils.argcheck import normalize_run


def _inputs(tmp_path, monkeypatch, periodic=True):
    source = tmp_path / "original" / "results"
    checkpoint = tmp_path / "model"
    checkpoint.write_bytes(b"test checkpoint")
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]], cell=[5, 5, 3], pbc=[0, 0, periodic])
    structure = tmp_path / "atoms.xyz"
    write(structure, atoms)
    h = {"0_0_0_0_0": np.diag([-1., 3.]), "1_1_0_0_0": np.array([[1.]]),
         "0_1_0_0_0": np.array([[0.3], [0.]])}
    if periodic:
        h["0_1_0_0_1"] = np.array([[0.2], [0.]])
    s = {"0_0_0_0_0": np.eye(2), "1_1_0_0_0": np.ones((1, 1)),
         "0_1_0_0_0": np.array([[0.1], [0.]])}
    monkeypatch.setattr(BandGapCalculator, "_predict_blocks", lambda self, atoms: (h, s, [2, 1], {}))
    original = BandGapCalculator(
        structure, checkpoint, results_path=source,
        task_options={"occupation_options": {"nel_atom": {"H": 1}},
                      "output_options": {"plot": False, "bands_per_side": 1},
                      "k_options": {"initial_nk": 3, "min_nk": 5, "max_nk": 5}},
    )
    result = original.compute()
    assert result["converged"] and "wavefunction" not in result
    assert result["band_indices"] == [1, 2]

    def forbidden(*args, **kwargs):
        pytest.fail("Recovery must not run inference, search the gap or touch spectrum caches")

    for name in ("_load_model", "_predict_blocks", "_run_periodic", "_make_solver",
                 "_save_outputs", "_load_cached_spectrum", "_save_cached_spectrum"):
        monkeypatch.setattr(BandGapCalculator, name, forbidden)
    return source, structure, checkpoint


def _options(source, **options):
    return {"cache_options": {"mode": "wavefunction_only", "legacy_path": str(source)},
            "wavefunction_options": {"plot": False, **options}}


def _snapshot(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("previous", [False, True])
def test_failed_point_never_publishes_partial_results(tmp_path, monkeypatch, previous):
    from dpnegf.band import wavefunction

    source, _, _ = _inputs(tmp_path, monkeypatch)
    output = tmp_path / "out"
    if previous:
        BandGapCalculator(results_path=output, task_options=_options(source, kpoints=["GAMMA"])).compute()
    published = output / "wavefunctions"
    before = _snapshot(published)
    save = wavefunction._save_point

    def fail_second(path, *args):
        save(path, *args)
        assert _snapshot(published) == before
        if path.name == "k001":
            raise OSError("second point failed")

    monkeypatch.setattr(wavefunction, "_save_point", fail_second)
    with pytest.raises(OSError, match="second point"):
        BandGapCalculator(results_path=output, task_options=_options(
            source, kpoints=["ZONE_BOUNDARY", "GAMMA"],
        )).compute()
    assert _snapshot(published) == before
    assert published.exists() == previous
    assert not list(output.glob(".wavefunctions-*"))


def test_preserve_unrelated_output_files(tmp_path, monkeypatch):
    source, _, _ = _inputs(tmp_path, monkeypatch)
    output = tmp_path / "out"
    destination = output / "wavefunctions/k000"
    destination.mkdir(parents=True)
    (destination / "notes.txt").write_text("keep")
    before = _snapshot(output)
    with pytest.raises(ValueError, match="unrelated files"):
        BandGapCalculator(results_path=output, task_options=_options(source)).compute()
    assert _snapshot(output) == before
    assert not list(output.glob(".wavefunctions-*"))


def test_portable_publication_rolls_back(tmp_path, monkeypatch):
    from pathlib import Path
    from dpnegf.band import wavefunction_output

    source, _, _ = _inputs(tmp_path, monkeypatch)
    output = tmp_path / "out"
    BandGapCalculator(results_path=output, task_options=_options(source, kpoints=["GAMMA"])).compute()
    before = _snapshot(output)
    monkeypatch.setattr(wavefunction_output, "_exchange", lambda *args: False)
    rename = Path.rename

    def fail_publication(path, target):
        if target == output / "wavefunctions" and not path.name.endswith(".previous"):
            raise OSError("cannot publish")
        return rename(path, target)

    options = _options(source, kpoints=["ZONE_BOUNDARY"])
    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_publication)
        with pytest.raises(OSError, match="cannot publish"):
            BandGapCalculator(results_path=output, task_options=options).compute()
    assert _snapshot(output) == before
    BandGapCalculator(results_path=output, task_options=options).compute()
    assert _snapshot(output) != before
    assert not list(output.glob(".wavefunctions-*"))


@pytest.mark.parametrize("missing", ["state", "fingerprint"])
def test_embedded_coordinates_require_verified_state(tmp_path, monkeypatch, missing):
    source, structure, _ = _inputs(tmp_path, monkeypatch)
    state = source / "bandgap_state.json"
    gap_path = source / "gap.json"
    gap = json.loads(gap_path.read_text())
    gap["positions_angstrom"].reverse()
    gap_path.write_text(json.dumps(gap))
    if missing == "state":
        state.unlink()
    else:
        payload = json.loads(state.read_text())
        del payload["result_fingerprint"]
        state.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="bandgap_state.json"):
        BandGapCalculator(task_options=_options(source)).compute()


@pytest.mark.parametrize("field,value,match", [
    ("occupied_bands", 2, "occupation"),
    ("n_electrons", 3, "occupation"),
    ("n_electrons", float("nan"), "occupation"),
    ("band_indices", [1, 3], "occupation"),
    ("periodic_axis", True, "periodic axis"),
    ("pbc", [0, 0, 1], "PBC"),
    ("cell_angstrom", [1, 1, 1], "cell"),
    ("atomic_numbers", [1.5, 1], "atomic numbers"),
    ("positions_angstrom", [[0, 0, 0]], "positions"),
    ("vbm_k_fractional", [0, 0], "band edge"),
    ("cbm_k_fractional", [0, 0, float("inf")], "band edge"),
    ("cbm_k_fractional", [0, 0, 0.8], "band edge"),
    ("vbm_k_fractional", [0.1, 0, 0], "band edge"),
    ("vbm_k_fractional", [0, 0, 0.173], "band edge"),
])
def test_semantically_invalid_cache_with_matching_hash(tmp_path, monkeypatch, field, value, match):
    source, structure, _ = _inputs(tmp_path, monkeypatch)
    gap_path = source / "gap.json"
    gap = json.loads(gap_path.read_text())
    gap[field] = value
    gap_path.write_text(json.dumps(gap))
    write_bandgap_state(source, gap, {}, structure=structure)
    with pytest.raises(ValueError, match=match):
        BandGapCalculator(task_options=_options(source)).compute()


def test_legacy_without_state_requires_structure_and_band_identity(tmp_path, monkeypatch):
    source, structure, _ = _inputs(tmp_path, monkeypatch)
    gap_path = source / "gap.json"
    gap = json.loads(gap_path.read_text())
    del gap["atomic_numbers"], gap["positions_angstrom"]
    gap_path.write_text(json.dumps(gap))
    (source / "bandgap_state.json").unlink()
    options = _options(source)
    BandGapCalculator(structure=structure, task_options=options).compute()
    with pytest.raises(ValueError, match="original structure"):
        BandGapCalculator(task_options=options).compute()
    swapped = Atoms("H2", positions=[[0, 0, 1], [0, 0, 0]])
    with pytest.raises(ValueError, match="verify the original structure"):
        BandGapCalculator(structure=swapped, task_options=options).compute()
    gap["vbm_k_fractional"] = [0, 0, 0.25]
    gap_path.write_text(json.dumps(gap))
    with pytest.raises(ValueError, match="bands.npz"):
        BandGapCalculator(structure=structure, task_options=options).compute()
    (source / "bands.npz").unlink()
    with pytest.raises(ValueError, match="bands.npz"):
        BandGapCalculator(structure=structure, task_options=options).compute()


@pytest.mark.parametrize("periodic", [True, False])
def test_standalone_after_moving_cache(tmp_path, monkeypatch, periodic):
    source, structure, checkpoint = _inputs(tmp_path, monkeypatch, periodic)
    # No checkpoint, geometry file, per-k spectra or bands.npz accompany the copy.
    moved = tmp_path / "copied/results"
    moved.mkdir(parents=True)
    for name in ("gap.json", "bandgap_state.json", "hs_blocks.npz"):
        shutil.copyfile(source / name, moved / name)
    source.rename(tmp_path / "old")
    structure.unlink()
    checkpoint.unlink()
    snapshot = _snapshot(moved)
    points = ["VBM", "CBM", [0, 0, 0.173]] if periodic else ["GAMMA", "CBM"]
    calc = BandGapCalculator(task_options=_options(moved.parent, bands=["VB", "CB+1"], kpoints=points))
    result = calc.compute()
    assert result["cache"]["hit"] and not result["cache"]["inference_performed"]
    assert not result["bandgap_search_performed"]
    assert result["wavefunction"]["matrix_identity"] == result["matrix_identity"]
    data = calc.wavefunction_states[-1]
    assert data["band_indices"].tolist() == [1, 3]
    assert data["coefficients"].shape == (3, 2)
    np.testing.assert_allclose(data["atomic_weights"].sum(axis=0), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data["eigenvalues_eV"][-1], 3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(data["positions"], [[0, 0, 0], [0, 0, 1]])
    if periodic:
        assert [0, 0, 0.173] not in result["kpoints_fractional"]
        np.testing.assert_allclose(data["kpoint_fractional"], points[-1])
    else:
        assert len(calc.wavefunction_states) == 1
    assert _snapshot(moved) == snapshot


def test_recover_file_based_cache_and_protect_original_cli(tmp_path, monkeypatch):
    from dpnegf.entrypoints.run import run

    source, structure, checkpoint = _inputs(tmp_path, monkeypatch)
    gap_path = source / "gap.json"
    gap = json.loads(gap_path.read_text())
    for key in ("positions_angstrom", "atomic_numbers"):
        del gap[key]
    gap_path.write_text(json.dumps(gap))
    write_bandgap_state(source, gap, {}, structure=structure, checkpoint=checkpoint)
    checkpoint.unlink()
    config = tmp_path / "input.json"
    config.write_text(json.dumps({"task_options": {"task": "cal_bandgap", **_options(gap_path, plot=True)}}))
    args = dict(INPUT=str(config), init_model=None, structure=None, log_path=None)
    original = _snapshot(source.parent)
    with pytest.raises(ValueError, match="separate output"):
        run(**args, output=str(source.parent))
    output = tmp_path / "recovered"
    result = run(**args, output=str(output))
    assert _snapshot(source.parent) == original
    results = output / "results"
    assert sorted(p.name for p in results.iterdir()) == ["wavefunctions"]
    wf = results / "wavefunctions"
    assert json.loads((wf / "manifest.json").read_text()) == result["wavefunction"]
    assert (wf / "k000/atomic.png").stat().st_size
    moved = structure.rename(tmp_path / "moved.xyz")
    with pytest.raises(ValueError, match="original structure"):
        BandGapCalculator(task_options=_options(source)).compute()
    BandGapCalculator(structure=moved, task_options=_options(source)).compute()
    moved.write_text("changed")
    with pytest.raises(ValueError, match="Structure fingerprint"):
        BandGapCalculator(structure=moved, task_options=_options(source)).compute()


@pytest.mark.parametrize("case,match", [
    ("gap", "gap.json does not match"), ("blocks", "matrix identity"),
    ("missing", "H/S cache is missing"), ("checkpoint", "Checkpoint fingerprint"),
    ("positions", "positions or atom ordering"), ("pbc", "PBC conflicts"),
])
def test_invalid_cache_never_triggers_inference(tmp_path, monkeypatch, case, match):
    source, structure, checkpoint = _inputs(tmp_path, monkeypatch)
    hs = source / "hs_blocks.npz"
    args = {}
    if case == "gap":
        with (source / "gap.json").open("a") as stream:
            stream.write(" ")
    elif case == "blocks":
        with np.load(hs) as archive:
            data = dict(archive)
        data["h_0"][0, 0] += 1e-9
        np.savez(hs, **data)
    elif case == "missing":
        hs.unlink()
    elif case == "checkpoint":
        checkpoint.write_bytes(b"wrong")
        args["checkpoint"] = checkpoint
    elif case == "positions":
        args["structure"] = Atoms("H2", positions=[[0, 0, 1], [0, 0, 0]])
    elif case == "pbc":
        args["pbc"] = [True, False, False]
    with pytest.raises(ValueError, match=match):
        BandGapCalculator(task_options=_options(source), **args).compute()


def test_unconverged_cache_accepts_explicit_points_only(tmp_path, monkeypatch):
    source, structure, _ = _inputs(tmp_path, monkeypatch)
    gap_path = source / "gap.json"
    gap = json.loads(gap_path.read_text())
    gap["converged"] = False
    gap_path.write_text(json.dumps(gap))
    write_bandgap_state(source, gap, {}, structure=structure)
    with pytest.raises(ValueError, match="not converged"):
        BandGapCalculator(task_options=_options(source)).compute()
    result = BandGapCalculator(task_options=_options(source, kpoints=["GAMMA"])).compute()
    assert not result["converged"] and len(result["wavefunction"]["points"]) == 1


@pytest.mark.parametrize("extra,match", [
    ({"legacy_path": None}, "legacy_path"), ({"use_saved": False}, "use_saved"),
])
def test_wavefunction_only_validation(extra, match):
    task = {"task": "cal_bandgap", **_options("source")}
    task["cache_options"].update(extra)
    with pytest.raises(ValueError, match=match):
        normalize_run({"task_options": task})
    task = {"task": "cal_bandgap", **_options("source"), "output_options": {"effective_mass": True}}
    with pytest.raises(ValueError, match="effective mass"):
        normalize_run({"task_options": task})
