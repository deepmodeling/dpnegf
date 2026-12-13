import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from dpnegf.band.bandgap_cache import (
    BandGapEvaluationSession as Session,
    build_matrix_identity,
    hs_blocks_content_fingerprint,
    load_hs_blocks,
)
from dpnegf.band.legacy_cache import legacy_spectrum_identity
from dpnegf.runner.band import BandGapCalculator as Gap
from dpnegf.tests.test_mass_spectrum_identity import _legacy_cache_case
from dpnegf.tests.test_phase11_freeze import blocks


def calc(src, out, strategy="five_point", reuse=True, verify=True, tol=1e-6):
    cache = {} if src is None else dict(
        mode="effective_mass_only", legacy_path=str(src),
        reuse_spectra=reuse, verify_band_edges=verify,
    )
    opt = dict(
        structure_options=dict(mode="periodic", pbc=[False, False, True]),
        occupation_options=dict(nel_atom={"C": 4.0}),
        solver_options=dict(
            method="inertia", backend="superlu", edge_tol=tol,
            energy_bounds=[-5.0, 5.0],
        ),
        output_options=dict(effective_mass=True, plot=False),
        effective_mass_options=dict(
            sampling_strategy=strategy, initial_half_width=1 / 32,
            position_tol=0.01,
        ),
        cache_options=cache,
    )
    return Gap(
        structure=Atoms("C", cell=[10, 10, 3], pbc=[0, 0, 1]),
        checkpoint=__file__, results_path=out, task_options=opt,
    )


def matrix_id(p):
    h, s, n, _ = load_hs_blocks(p / "hs_blocks.npz")
    return build_matrix_identity(hs_blocks_content_fingerprint(h, s), n)


def make(root, t=0.25, recorded=False):
    p = _legacy_cache_case(root)
    c = calc(None, root / "unused")
    key = c._cache_key(*c._read_structure(), c._source_fingerprint())
    blocks(p, t, key=key)
    g = json.loads((p / "gap.json").read_text())
    g["cache"]["hs_fingerprint"] = key
    g["matrix_identity"] = matrix_id(p)
    ss = Session(g, c.task_options, p / "hs_blocks.npz", root / "scratch")
    kpts = np.array([[0.0, 0.0, x] for x in (
        0.0, 1 / 512, 1 / 256, 1 / 128, 1 / 64, 1 / 32,
        1 / 16, 1 / 8, 0.25, 0.5,
    )])
    ranks = g["band_indices"]
    energies = []
    errors = []
    for k in kpts:
        s, a, name, probes = ss._solve(k)
        energies.append([s[i][0] for i in ranks])
        errors.append([s[i][1] for i in ranks])
        ident = legacy_spectrum_identity(k, ranks, 2, key, c.solver_options)
        meta = dict(
            identity=ident, allowance_eV=a, solver=name, inertia_probes=probes,
        )
        np.savez_compressed(
            p / "hs_blocks_spectra" / (ident + ".npz"),
            metadata=np.asarray(json.dumps(meta)), band_indices=ranks,
            eigenvalues_eV=energies[-1], band_allowances_eV=errors[-1],
        )
    np.savez_compressed(
        p / "bands.npz", kpoints_fractional=kpts, band_indices=ranks,
        eigenvalues_eV=energies, eigenvalue_allowances_eV=errors,
    )
    v, b = energies[0][1:3]
    g.update(
        kpoints_fractional=kpts.tolist(), vbm_eV=v, cbm_eV=b,
        signed_gap_eV=b - v, band_gap_eV=b - v,
    )
    if not recorded:
        g.pop("matrix_identity")
    (p / "gap.json").write_text(json.dumps(g))
    return p, key


def mass(r):
    m = r["effective_mass"]
    assert m["converged"], m["status"]
    return [m[x]["mass_over_m0"] for x in ("electron", "hole")]


@pytest.mark.parametrize("strategy", ["five_point", "adaptive"])
@pytest.mark.parametrize("reuse", [True, False])
def test_curvature(tmp_path, strategy, reuse):
    a, key = make(tmp_path / "a")
    blocks(a, 0.5, key=key)
    b, _ = make(tmp_path / "b", 0.5)
    got = calc(a, tmp_path / "out", strategy, reuse).compute()
    ref = calc(b, tmp_path / "clean", strategy, False).compute()
    np.testing.assert_allclose(mass(got), mass(ref), rtol=1e-7)
    assert got["cache"]["spectrum_migrations"] == 0


def test_normal_after_migration(tmp_path):
    a, key = make(tmp_path / "a")
    blocks(a, 0.5, key=key)
    out = tmp_path / "out"
    calc(a, out).compute()
    (out / "effective_mass").rename(tmp_path / "saved")
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    blocks(fresh, 0.5, key=key)
    ref = calc(None, fresh).compute()
    got = calc(None, out).compute()
    np.testing.assert_allclose(mass(got), mass(ref), rtol=1e-7)


@pytest.mark.parametrize("verify", [True, False])
def test_declared_mismatch(tmp_path, verify):
    p, key = make(tmp_path / "old", recorded=True)
    blocks(p, 0.5, key=key)
    with pytest.raises(ValueError, match="(?i)matrix"):
        calc(p, tmp_path / "out", reuse=False, verify=verify).compute()


def test_failed_migration(tmp_path):
    p, key = make(tmp_path / "old")
    h, s, n, metadata = load_hs_blocks(p / "hs_blocks.npz")
    h["0_0_0_0_0"][2, 2] += 0.5
    Gap._write_cached_blocks(p / "hs_blocks.npz", key, h, s, n, metadata)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="(?i)band.edge"):
        calc(p, out).compute()
    assert not list(out.rglob("*.npz"))
    assert not (out / "gap.json").exists()


@pytest.mark.parametrize("change", ["verify", "reuse", "tol", "source"])
def test_recheck(tmp_path, change):
    p, key = make(tmp_path / "old")
    out = tmp_path / "out"
    calc(p, out, verify=False).compute()
    if change == "source":
        blocks(p, 0.5, key=key)
    with pytest.raises(ValueError, match="(?i)migration|legacy"):
        calc(
            p, out, verify=change == "verify", reuse=change != "reuse",
            tol=1e-9 if change == "tol" else 1e-6,
        ).compute()


def test_local_scope(tmp_path):
    p, key = make(tmp_path / "old")
    h = {
        "0_0_0_0_0": np.diag([-4.0, -1.0, 1.0, 4.0]),
        "0_0_0_0_1": np.diag([0.0, -0.1, 0.1, 0.0]),
        "0_0_0_0_2": np.diag([0.0, 0.1, -0.1, 0.0]),
    }
    Gap._write_cached_blocks(
        p / "hs_blocks.npz", key, h, {"0_0_0_0_0": np.eye(4)}, [4], {},
    )
    out = tmp_path / "out"
    r = calc(p, out, reuse=False).compute()
    assert r["bandgap_search_performed"] is False
    disk = json.loads((out / "effective_mass/effective_mass.json").read_text())
    for obj in (r, r["effective_mass"], disk):
        assert obj.get("edge_scope") == "inherited_local"
        assert obj.get("global_extrema_verified") is False


def test_warm_readonly(tmp_path, monkeypatch):
    p, _ = make(tmp_path / "old")
    out = tmp_path / "out"

    def hashes():
        return {
            f.relative_to(p): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in p.rglob("*") if f.is_file()
        }

    def fail(*args, **kwargs):
        pytest.fail("unexpected global search, inference or repeated solve")

    before = hashes()
    monkeypatch.setattr(Gap, "_predict_blocks", fail)
    monkeypatch.setattr(Gap, "_run_periodic", fail)
    first = calc(p, out).compute()
    monkeypatch.setattr(Session, "_solve", fail)
    second = calc(p, out).compute()
    np.testing.assert_allclose(mass(first), mass(second), rtol=1e-10)
    assert before == hashes()


def test_verified_source(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    c = calc(None, src)
    key = c._cache_key(*c._read_structure(), c._source_fingerprint())
    blocks(src, 0.5, key=key)
    ref = c.compute()
    got = calc(src, tmp_path / "out").compute()
    assert got["cache"]["spectrum_migrations"] > 0
    np.testing.assert_allclose(mass(got), mass(ref), rtol=1e-7)


def test_reuse_off_without_spectra(tmp_path):
    p, _ = make(tmp_path / "old")
    (p / "hs_blocks_spectra").rename(tmp_path / "archive")
    (p / "bands.npz").rename(tmp_path / "old-bands.npz")
    out = tmp_path / "out"
    r = calc(p, out, reuse=False).compute()
    assert r["cache"]["spectrum_migrations"] == 0
    assert r["effective_mass"]["converged"]


def test_interrupted_publish(tmp_path, monkeypatch):
    from dpnegf.band.effective_mass import EffectiveMassCalculator

    p, _ = make(tmp_path / "old")
    out = tmp_path / "out"
    out.mkdir()

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    with monkeypatch.context() as patch:
        patch.setattr(EffectiveMassCalculator, "compute", fail)
        with pytest.raises(RuntimeError, match="injected"):
            calc(p, out).compute()
    assert not out.exists() or not list(out.iterdir())
    assert calc(p, out).compute()["effective_mass"]["converged"]
