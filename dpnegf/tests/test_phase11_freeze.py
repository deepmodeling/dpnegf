import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from scipy import sparse

import dpnegf
import dpnegf.band.spectrum as sp
from dpnegf.band.bandgap_cache import (
    BandGapEvaluationSession as Session,
    bandgap_result_identity,
    write_bandgap_state,
)
from dpnegf.band.effective_mass import EffectiveMassCalculator as Mass
from dpnegf.band.inertia_backend import InertiaBackendRuntime, resolve_inertia_backend
from dpnegf.runner.band import BandGapCalculator as Gap
from dpnegf.tests.test_effective_mass_five_point import _evaluator, _result
from dpnegf.tests.test_mass_spectrum_identity import (
    _production_case,
    _update_matrix_identity,
)


ROOT = Path(dpnegf.__file__).resolve().parents[1]
FP = dict(sampling_strategy="five_point", position_tol=0.01)
DENSE = {"solver_options": {"method": "dense"}}
K0 = "0_0_0_0_0"
K1 = "0_0_0_0_1"


def blocks(path, t=0.25, u=0.0, key="toy", aliases=()):
    h = {
        K0: np.diag([-4.0, -1.0 - 2 * t, 1.0 + 2 * t, 4.0]),
        K1: np.diag([0.0, t, -t, 0.0]),
    }
    s = {K0: np.diag([1.0, 1.0 + 2 * u, 1.0 + 2 * u, 1.0])}
    if u:
        s[K1] = np.diag([0.0, -u, -u, 0.0])
    Gap._write_cached_blocks(
        path / "hs_blocks.npz", key, h, s, [4], {}, legacy_keys=list(aliases),
    )


def save(path, gap):
    _update_matrix_identity(path, gap)
    (path / "gap.json").write_text(json.dumps(gap))
    write_bandgap_state(path, gap, DENSE)


def masses(result):
    assert result["converged"]
    return np.array([
        result[key]["mass_over_m0"] for key in ("electron", "hole")
    ])


@pytest.mark.parametrize("strategy", ["five_point", "adaptive", "nested"])
@pytest.mark.parametrize("t,u", [(0.5, 0.0), (0.25, 0.1)])
def test_changed_matrix(tmp_path, strategy, t, u):
    def run(folder, hopping, overlap):
        root = tmp_path / folder
        root.mkdir(exist_ok=True)
        path, gap = _production_case(root)
        blocks(path, hopping, overlap)
        save(path, gap)
        options = dict(FP, sampling_strategy=strategy)
        result = Mass.from_bandgap_cache(path, options=options).compute()
        return masses(result), result["spectrum_cache"]

    old, _ = run("same", 0.25, 0.0)
    got, cache = run("same", t, u)
    reference, _ = run("clean", t, u)
    assert not np.allclose(old, reference)
    np.testing.assert_allclose(got, reference, rtol=1e-7, atol=1e-10)
    assert cache["misses"] > 0
    assert cache["hits"] == 0

    warm, cache = run("same", t, u)
    np.testing.assert_allclose(warm, reference, rtol=1e-7)
    assert cache["misses"] == 0


class Chain(Gap):
    def _predict_blocks(self, atoms):
        t = self.hop
        diagonal = np.r_[
            np.arange(-14.0, -3.0), -1.0 - 2 * t, 1.0 + 2 * t,
            np.arange(4.1, 15.0),
        ]
        hopping = np.r_[np.zeros(11), t, -t, np.zeros(11)]
        return (
            {K0: np.diag(diagonal), K1: np.diag(hopping)},
            {K0: np.eye(24)}, [24], {},
        )


def test_runner(tmp_path):
    def run(name, hopping, read=True, mass=True):
        options = dict(
            structure_options=dict(mode="periodic", pbc=[False, False, True]),
            occupation_options=dict(nel_atom={"C": 24.0}),
            solver_options=dict(
                method="shift-invert", energy_shift=0.0, backend="zhetrf",
                dense_limit=1, shift_hint_policy="gap_window", bloch_assembly="grouped",
            ),
            k_options=dict(initial_nk=9, min_nk=17, max_nk=17),
            output_options=dict(effective_mass=mass, plot=False, bands_per_side=4),
            effective_mass_options=dict(FP, initial_half_width=0.025),
            cache_options=dict(use_saved=read, save=True),
        )
        calculator = Chain(
            structure=Atoms("C", cell=[10, 10, 3], pbc=[0, 0, 1]),
            checkpoint=__file__, results_path=tmp_path / name, task_options=options,
        )
        calculator.hop = hopping
        result = calculator.compute()
        assert result["signed_gap_eV"] == pytest.approx(2.0)
        return result

    old = run("same", 0.25)
    run("same", 0.5, False, False)
    got = run("same", 0.5)
    reference = run("clean", 0.5)
    assert old["cache"]["hs_fingerprint"] == got["cache"]["hs_fingerprint"]
    assert old["spectrum_source"] != got["spectrum_source"]
    np.testing.assert_allclose(
        masses(got["effective_mass"]), masses(reference["effective_mass"]), rtol=1e-7,
    )


@pytest.mark.parametrize("strategy", ["five_point", "adaptive", "nested"])
def test_custom_source(tmp_path, strategy):
    def run(curvature, source=None):
        calls = []
        calculator = Mass(
            dict(_result(), spectrum_source="gap-only"),
            _evaluator(electron_curvature=curvature, calls=calls),
            options=dict(
                FP, sampling_strategy=strategy, initial_half_width=0.05,
            ),
            results_path=tmp_path, spectrum_source=source,
        )
        return masses(calculator.compute())[0], len(calls)

    first, _ = run(4.0)
    second, calls = run(8.0)
    assert calls > 0
    assert second == pytest.approx(first / 2, rel=1e-7)
    run(8.0, "analytic-v8")
    assert run(8.0, "analytic-v8")[1] == 0


@pytest.mark.parametrize("kind", ["wrong", "disabled", "valid"])
def test_seeds(tmp_path, kind):
    path, gap = _production_case(tmp_path)
    current = Session(
        gap, DENSE, path / "hs_blocks.npz", path / "spectra",
    ).spectrum_source
    source = "old-source" if kind == "wrong" else current
    gap.update(spectrum_source=source, spectrum_reusable=True)
    save(path, gap)
    metadata = dict(
        schema_version=2,
        bandgap_result_identity=bandgap_result_identity(gap),
        spectrum_source=source,
        spectrum_reusable=kind != "disabled",
    )
    np.savez_compressed(
        path / "bands.npz",
        metadata=np.asarray(json.dumps(metadata)),
        kpoints_fractional=[[0.0, 0.0, x] for x in (0.0, 0.003, 0.006, 0.009)],
        band_indices=[1, 2, 3, 4],
        eigenvalue_allowances_eV=np.zeros((4, 4)),
        eigenvalues_eV=[
            [-4.0, -1.0, energy, 4.0]
            for energy in (1.0, 1.01, 1.001, 1.02)
        ],
    )
    calculator = Mass.from_bandgap_cache(path, options=FP)
    calculator.compute()
    assert calculator.spectrum_source == current
    assert len(calculator._seeded_spectrum_records()) == (4 if kind == "valid" else 0)
    plan = calculator._five_point_sampling_plans["electron"]
    assert plan["other_extrema"] == ([0.006] if kind == "valid" else [])


def test_inherited_fallback(monkeypatch):
    options = dict(method="inertia", backend="zhetrf")
    runtime = InertiaBackendRuntime(resolve_inertia_backend(
        dimension=2, method="inertia", solver_options=options,
    ))
    assert runtime.plan.selected == "zhetrf"

    def fail(*args, **kwargs):
        raise MemoryError("forced")

    monkeypatch.setattr(sp, "_zhetrf_negative_count", fail)
    negative, _ = sp._inertia_ops(options, runtime=runtime)
    matrix = sparse.diags([-1.0, 1.0])
    negative(matrix)
    snapshot = runtime.stats.snapshot()
    negative(matrix)
    statistics = runtime.statistics_since(snapshot)
    assert statistics["actual_inertia_backend"] == "superlu"
    assert statistics["runtime_fallbacks"] == 0
    assert statistics["fallback_reasons"] == {}
    assert statistics["runtime_degraded"]
    assert not statistics["spectrum_reusable"]
    assert statistics["inertia_fallback"]
    assert statistics["inertia_fallback_reason"] == "memory_error"


def test_reusable(tmp_path):
    path, gap = _production_case(tmp_path)
    gap["spectrum_reusable"] = False
    save(path, gap)
    result = Mass.from_bandgap_cache(path, options=FP).compute()
    output = path / "effective_mass"
    disk = json.loads((output / "effective_mass.json").read_text())
    state = json.loads((output / "state.json").read_text())
    for item in (result, result["solver_statistics"], disk, disk["solver_statistics"], state):
        assert item["spectrum_reusable"] is False


def test_near_alias(tmp_path):
    path, gap = _production_case(tmp_path)

    def read():
        session = Session(gap, DENSE, path / "hs_blocks.npz", path / "spectra")
        result = session.evaluate(0.25)
        return result["spectrum"][3][0], session.cache_counts

    read()
    blocks(path, t=0.25001, key="next", aliases=["toy"])
    gap["cache"].update(hs_fingerprint="next", legacy_hs_fingerprints=["toy"])
    _update_matrix_identity(path, gap)
    energy, counts = read()
    assert energy == pytest.approx(1.50002, abs=1e-12)
    assert counts == dict(hits=0, misses=1, migrations=0)


@pytest.mark.parametrize("version", [3, 4])
def test_reject_older_spectrum_versions(tmp_path, version):
    path, gap = _production_case(tmp_path)

    def read():
        session = Session(gap, DENSE, path / "hs_blocks.npz", path / "spectra")
        session.evaluate(0.25)
        return session.cache_counts

    assert read()["misses"] == 1
    assert read()["hits"] == 1
    cache_file, = (path / "spectra").glob("*.npz")
    with np.load(cache_file, allow_pickle=False) as archive:
        data = dict(archive)
    metadata = json.loads(data["metadata"].item())
    metadata["spectrum_cache_version"] = version
    data["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(cache_file, **data)
    assert read()["misses"] == 1


def test_migration(tmp_path):
    path, gap = _production_case(tmp_path)
    config = {"solver_options": dict(method="inertia", backend="zhetrf", edge_tol=1e-6)}

    def read():
        session = Session(gap, config, path / "hs_blocks.npz", path / "spectra")
        return session.evaluate(0.25), session.cache_counts

    first, _ = read()
    assert first["solver_statistics"]["actual_inertia_backend"] == "zhetrf"
    blocks(path, key="next", aliases=["toy"])
    gap["cache"].update(hs_fingerprint="next", legacy_hs_fingerprints=["toy"])
    for expected in (1, 0):
        record, counts = read()
        assert counts == dict(hits=1, misses=0, migrations=expected)
        assert record["solver_statistics"]["inertia_attempts"] == 0
        assert record["cache_metadata"]["actual_inertia_backend"] == "zhetrf"


def test_benchmark_cli():
    script = ROOT / "benchmarks" / "benchmark_cnt_bandgap.py"
    assert script.is_file()
    subprocess.run([sys.executable, str(script), "--help"], cwd=ROOT, check=True)


def test_cnt_threshold():
    from dpnegf.band.effective_mass_five_point import _BandWindowError, _check_band_window

    def check(separation):
        spectrum = {1: (-separation, 1e-8), 2: (0.0, 1e-8), 3: (0.598, 1e-8)}
        return _check_band_window({0: {"spectrum": spectrum}}, 2, 3, 0)

    with pytest.raises(_BandWindowError, match="degenerate_edge"):
        check(2e-7)
    assert check(2.44285324e-7)[1] is False


def test_cnt_readme():
    document = (ROOT / "examples" / "CNT_bandgap" / "README.md").read_text(encoding="utf-8")
    assert "0.12774" in document
    assert "degenerate_edge" in document
