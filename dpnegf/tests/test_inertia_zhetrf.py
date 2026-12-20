"""Regression tests for the LAPACK ZHETRF Hermitian inertia backend."""

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import eigh

import dpnegf.band.inertia_zhetrf as inertia_zhetrf
import dpnegf.band.spectrum as spectrum_module
from dpnegf.band.bandgap_cache import (
    BandGapEvaluationSession,
    build_matrix_identity,
    hs_blocks_content_fingerprint,
)
from dpnegf.band.effective_mass import EffectiveMassCalculator
from dpnegf.band.inertia_zhetrf import (
    BackendContractError,
    BackendUnavailable,
    UnreliableInertia,
    _count_d_lower,
    _zhetrf_negative_count,
)
from dpnegf.band.spectrum import _inertia_ops, _solve_inertia, _solve_shift_invert


def _options(backend):
    return {
        "backend": backend,
        "energy_bounds": [-10.0, 10.0],
        "edge_tol": 1e-6,
        "energy_shift": None,
        "dense_limit": 20,
    }


def _diagonal_problem():
    expected = np.linspace(-5.0, 5.0, 64)
    h = sparse.diags(expected, dtype=np.complex128, format="csr")
    s = sparse.eye(64, dtype=np.complex128, format="csr")
    return expected, h, s, list(range(30, 36))


@pytest.mark.parametrize(
    "diagonal,expected",
    [
        ([1.0, 2.0, 3.0], 0),
        ([-1.0, 2.0, 3.0], 1),
        ([-1.0, -2.0, 3.0], 2),
        ([-1.0, -2.0, -3.0], 3),
    ],
)
def test_zhetrf_diagonal(diagonal, expected):
    matrix = sparse.diags(diagonal, format="csr")
    assert _zhetrf_negative_count(matrix) == expected


@pytest.mark.parametrize("off_diagonal", [1.0, 1.0j])
def test_zhetrf_two_by_two_pivot(off_diagonal):
    matrix = np.array(
        [[0.0, off_diagonal], [off_diagonal.conjugate(), 0.0]],
        dtype=np.complex128,
    )
    assert _zhetrf_negative_count(sparse.csr_matrix(matrix)) == 1


@pytest.mark.parametrize(
    "a,b,c,expected",
    [(1.0, 0.2j, 2.0, 0), (-1.0, 0.2j, -2.0, 2), (1.0, 3.0j, -2.0, 1)],
)
def test_lower_pivot_decoder(a, b, c, expected):
    af = np.array(
        [[a, 777.0 + 3.0j], [b, c]],
        dtype=np.complex128,
    )
    ipiv = np.array([-2, -2], dtype=np.int32)
    assert _count_d_lower(af, ipiv, 1e-12) == expected


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 11, 16, 31, 64])
@pytest.mark.parametrize("real_matrix", [True, False])
def test_random_hermitian_inertia(n, real_matrix):
    rng = np.random.default_rng(20261213 + n)
    for _ in range(32):
        a = rng.normal(size=(n, n))
        if not real_matrix:
            a = a + 1j * rng.normal(size=(n, n))
        a = a + a.conj().T
        original = a.copy()
        reference = int(np.count_nonzero(np.linalg.eigvalsh(a) < 0.0))
        assert _zhetrf_negative_count(sparse.csr_matrix(a)) == reference
        assert np.array_equal(a, original)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_zhetrf_matrix_scaling(scale):
    rng = np.random.default_rng(1701)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    a = scale * (a + a.conj().T)
    expected = int(np.count_nonzero(np.linalg.eigvalsh(a) < 0.0))
    assert _zhetrf_negative_count(sparse.csr_matrix(a)) == expected


@pytest.mark.parametrize("n", [4, 8, 16, 32, 64])
def test_generalized_eigenvalue_count(n):
    rng = np.random.default_rng(20261213 + n)
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    y = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h = x + x.conj().T
    s = np.eye(n) + y.conj().T @ y / n
    exact = eigh(h, s, eigvals_only=True)
    _, count_below = _inertia_ops({"backend": "zhetrf"})
    hs = sparse.csr_matrix(h)
    ss = sparse.csr_matrix(s)
    probes = [exact[0] - 1.0, exact[-1] + 1.0]
    probes.extend(0.5 * (exact[:-1] + exact[1:]))
    for energy in probes:
        assert count_below(hs, ss, energy) == int(np.count_nonzero(exact < energy))


@pytest.mark.parametrize(
    "diagonal",
    [[1.0, 2.0, 0.0], [1.0, 2.0, 1e-16], [1.0, 2.0, -1e-16]],
)
def test_singular_and_ill_conditioned_matrices_rejected(diagonal):
    with pytest.raises(UnreliableInertia):
        _zhetrf_negative_count(sparse.diags(diagonal, format="csr"))


def test_zero_matrix_rejected():
    with pytest.raises(UnreliableInertia):
        _zhetrf_negative_count(sparse.csc_matrix((3, 3)))


def test_non_hermitian_matrix_rejected():
    matrix = sparse.csr_matrix([[1.0, 1.0j], [1.0j, 0.0]])
    with pytest.raises(ValueError, match="non-Hermitian"):
        _zhetrf_negative_count(matrix)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_matrix_rejected(bad_value):
    with pytest.raises(ValueError, match="NaN or Inf"):
        _zhetrf_negative_count(sparse.diags([1.0, bad_value], format="csr"))


@pytest.mark.parametrize("matrix", [np.empty((0, 0)), np.eye(2, 3)])
def test_invalid_matrix_shape_rejected(matrix):
    with pytest.raises(ValueError):
        _zhetrf_negative_count(matrix)


@pytest.mark.parametrize(
    "pivots",
    [[0, 1], [-2, -1], [-1, -1], [2, -2], [2, 1], [3, 3]],
)
def test_invalid_ipiv_rejected(pivots):
    with pytest.raises(BackendContractError):
        _count_d_lower(
            np.eye(2, dtype=np.complex128),
            np.asarray(pivots, dtype=np.int32),
            1e-12,
        )


@pytest.mark.parametrize(
    "af,ipiv",
    [
        (np.eye(2, dtype=np.complex128), np.array([1], dtype=np.int32)),
        (np.eye(2, dtype=np.complex128), np.array([1, 2], dtype=float)),
        (np.ones(2, dtype=np.complex128), np.array([1, 2], dtype=np.int32)),
    ],
)
def test_invalid_factor_arrays_rejected(af, ipiv):
    with pytest.raises(BackendContractError):
        _count_d_lower(af, ipiv, 1e-12)


def test_dimension_guard_precedes_dense_allocation(monkeypatch):
    def forbidden_toarray(*args, **kwargs):
        raise AssertionError("dense allocation occurred")

    monkeypatch.setattr(sparse.csc_matrix, "toarray", forbidden_toarray)
    with pytest.raises(BackendUnavailable, match="dimension"):
        _zhetrf_negative_count(sparse.eye(3001, format="csr"))


def test_workspace_guard_precedes_dense_allocation(monkeypatch):
    def forbidden_toarray(*args, **kwargs):
        raise AssertionError("dense allocation occurred")

    monkeypatch.setattr(inertia_zhetrf, "_ZHETRF_MAX_WORKSPACE_MIB", 0.0)
    monkeypatch.setattr(sparse.csc_matrix, "toarray", forbidden_toarray)
    with pytest.raises(BackendUnavailable, match="workspace"):
        _zhetrf_negative_count(sparse.eye(4, format="csr"))


def test_missing_lapack_wrapper_falls_back_to_superlu(monkeypatch):
    calls = []
    real_superlu = spectrum_module._checked_superlu_negative_count

    def checked(matrix):
        calls.append(matrix)
        return real_superlu(matrix)

    monkeypatch.setattr(inertia_zhetrf.lapack, "zhetrf", None)
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", checked)
    negative_count, _ = _inertia_ops({"backend": "zhetrf"})
    assert negative_count(sparse.diags([-1.0, 2.0])) == 1
    assert len(calls) == 1


def test_resource_limit_falls_back_to_superlu(monkeypatch):
    calls = []
    real_superlu = spectrum_module._checked_superlu_negative_count

    def checked(matrix):
        calls.append(matrix)
        return real_superlu(matrix)

    def forbidden(*args, **kwargs):
        raise AssertionError("ZHETRF must not run beyond its dimension limit")

    monkeypatch.setattr(inertia_zhetrf, "_ZHETRF_MAX_N", 8)
    monkeypatch.setattr(inertia_zhetrf.lapack, "zhetrf", forbidden)
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", checked)
    negative_count, _ = _inertia_ops({"backend": "zhetrf"})
    diagonal = np.linspace(-4.0, 4.0, 16)
    assert negative_count(sparse.diags(diagonal)) == 8
    assert len(calls) == 1


def test_memory_error_falls_back_but_numerical_failure_propagates(monkeypatch):
    matrix = sparse.diags([-1.0, 2.0])
    monkeypatch.setattr(
        spectrum_module,
        "_zhetrf_negative_count",
        lambda value, **kwargs: (_ for _ in ()).throw(MemoryError("test allocation failure")),
    )
    negative_count, _ = _inertia_ops({"backend": "zhetrf"})
    assert negative_count(matrix) == 1

    monkeypatch.setattr(
        spectrum_module,
        "_zhetrf_negative_count",
        lambda value, **kwargs: (_ for _ in ()).throw(UnreliableInertia("unresolved")),
    )
    negative_count, _ = _inertia_ops({"backend": "zhetrf"})
    with pytest.raises(UnreliableInertia, match="unresolved"):
        negative_count(matrix)


def test_contract_error_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(
        spectrum_module,
        "_zhetrf_negative_count",
        lambda value, **kwargs: (_ for _ in ()).throw(BackendContractError("bad factor")),
    )
    monkeypatch.setattr(
        spectrum_module,
        "_checked_superlu_negative_count",
        lambda value, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected fallback")),
    )
    negative_count, _ = _inertia_ops({"backend": "zhetrf"})
    with pytest.raises(BackendContractError, match="bad factor"):
        negative_count(sparse.eye(2))


@pytest.mark.parametrize("backend", ["superlu", "zhetrf"])
@pytest.mark.parametrize("warm_start", [False, True])
def test_shift_invert_backend_uses_requested_inertia_backend(
    backend, warm_start, monkeypatch
):
    zhetrf_calls = []
    superlu_calls = []
    real_zhetrf = spectrum_module._zhetrf_negative_count
    real_superlu = spectrum_module._checked_superlu_negative_count

    def count_zhetrf(matrix, **kwargs):
        zhetrf_calls.append(matrix)
        return real_zhetrf(matrix, **kwargs)

    def count_superlu(matrix):
        superlu_calls.append(matrix)
        return real_superlu(matrix)

    monkeypatch.setattr(spectrum_module, "_zhetrf_negative_count", count_zhetrf)
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", count_superlu)
    expected, h, s, ranks = _diagonal_problem()
    hint = 0.5 * (expected[31] + expected[32]) if warm_start else None
    spectrum, allowance, probes, solver = _solve_shift_invert(
        h, s, ranks, _options(backend), shift_hint=hint,
    )
    assert solver == "shift-invert"
    assert allowance <= 1e-7
    assert probes > 0
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-8)
    if backend == "zhetrf":
        assert zhetrf_calls
        assert not superlu_calls
    else:
        assert superlu_calls
        assert not zhetrf_calls


@pytest.mark.parametrize("backend", ["superlu", "zhetrf"])
def test_inertia_solver_backend(backend):
    expected, h, s, ranks = _diagonal_problem()
    spectrum, allowance, probes = _solve_inertia(h, s, ranks, _options(backend))
    assert probes > 0
    assert allowance <= 5e-7
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-6)


def test_inertia_bisection_retries_unreliable_zhetrf_probe(monkeypatch):
    expected, h, s, _ = _diagonal_problem()
    failures = []
    real = spectrum_module._zhetrf_negative_count

    def fail_at_zero(matrix, **kwargs):
        if np.array_equal(matrix.toarray(), h.toarray()):
            failures.append(0.0)
            raise UnreliableInertia("probe landed on an eigenvalue")
        return real(matrix, **kwargs)

    monkeypatch.setattr(spectrum_module, "_zhetrf_negative_count", fail_at_zero)
    h = sparse.diags(np.linspace(-5.0, 5.0, 65), dtype=np.complex128, format="csr")
    s = sparse.eye(65, dtype=np.complex128, format="csr")
    spectrum, _, _ = _solve_inertia(h, s, [32, 33, 34], _options("zhetrf"))
    assert failures
    assert spectrum[33][0] == pytest.approx(0.0, abs=1e-6)


def test_shift_invert_retries_unreliable_window_probe(monkeypatch):
    expected, h, s, ranks = _diagonal_problem()
    real = spectrum_module._zhetrf_negative_count
    state = {"failed": False}

    def fail_once_after_overlap(matrix, **kwargs):
        if matrix.shape == s.shape and np.array_equal(matrix.toarray(), s.toarray()):
            return real(matrix, **kwargs)
        if not state["failed"]:
            state["failed"] = True
            raise UnreliableInertia("unresolved window probe")
        return real(matrix, **kwargs)

    monkeypatch.setattr(spectrum_module, "_zhetrf_negative_count", fail_once_after_overlap)
    hint = 0.5 * (expected[31] + expected[32])
    spectrum, _, _, solver = _solve_shift_invert(
        h, s, ranks, _options("zhetrf"), shift_hint=hint,
    )
    assert solver == "shift-invert"
    assert state["failed"]
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-8)


def test_shift_invert_final_fallback_uses_zhetrf(monkeypatch):
    expected, h, s, ranks = _diagonal_problem()
    calls = []
    real = spectrum_module._zhetrf_negative_count

    def count(matrix, **kwargs):
        calls.append(matrix)
        return real(matrix, **kwargs)

    monkeypatch.setattr(spectrum_module, "_zhetrf_negative_count", count)
    monkeypatch.setattr(
        spectrum_module,
        "eigsh",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("forced ARPACK failure")),
    )
    spectrum, _, _, solver = _solve_shift_invert(h, s, ranks, _options("zhetrf"))
    assert solver == "inertia-fallback"
    assert calls
    for rank in ranks:
        assert spectrum[rank][0] == pytest.approx(expected[rank - 1], abs=1e-6)


@pytest.mark.parametrize("bad_value", [0.0, -1.0])
@pytest.mark.parametrize("solver", [_solve_inertia, _solve_shift_invert])
def test_invalid_overlap_rejected(bad_value, solver):
    _, h, _, ranks = _diagonal_problem()
    s = sparse.diags([bad_value] + [1.0] * 63, format="csr")
    with pytest.raises(ValueError):
        solver(h, s, ranks, _options("zhetrf"))


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="Unsupported inertia backend"):
        _inertia_ops({"backend": "unknown"})


def test_backend_specific_spectrum_caches_and_effective_mass_recovery(
    tmp_path, monkeypatch
):
    from dpnegf.band.bandgap_cache import write_bandgap_state
    from dpnegf.runner.band import BandGapCalculator

    results = tmp_path / "results"
    results.mkdir()
    cache_path = results / "hs_blocks.npz"
    key = "shared-hs-key"
    legacy_key = "legacy-hs-key"
    h_blocks = {
        "0_0_0_0_0": np.asarray([[-0.5]]),
        "1_1_0_0_0": np.asarray([[0.5]]),
    }
    s_blocks = {
        "0_0_0_0_0": np.asarray([[1.0]]),
        "1_1_0_0_0": np.asarray([[1.0]]),
    }
    BandGapCalculator._write_cached_blocks(
        cache_path, key, h_blocks, s_blocks, [1, 1], {}, legacy_keys=[legacy_key],
    )
    result = {
        "structure_mode": "periodic",
        "gap_status": "positive_gap",
        "converged": True,
        "periodic_axis": 2,
        "cell_angstrom": np.diag([10.0, 10.0, 2.0]).tolist(),
        "pbc": [False, False, True],
        "occupied_bands": 1,
        "band_indices": [1, 2],
        "vbm_eV": -0.5,
        "vbm_k_fractional": [0.0, 0.0, 0.1],
        "cbm_eV": 0.5,
        "cbm_k_fractional": [0.0, 0.0, 0.1],
        "signed_gap_eV": 1.0,
        "cache": {
            "hs_fingerprint": key,
            "legacy_hs_fingerprints": [legacy_key],
            "content_hit": True,
        },
    }
    result["matrix_identity"] = build_matrix_identity(
        hs_blocks_content_fingerprint(h_blocks, s_blocks), [1, 1],
    )
    sources = []
    hs_reads = []
    original_load = __import__(
        "dpnegf.band.bandgap_cache", fromlist=["load_hs_blocks"]
    ).load_hs_blocks

    def record_hs_read(*args, **kwargs):
        hs_reads.append(args[0])
        return original_load(*args, **kwargs)

    monkeypatch.setattr("dpnegf.band.bandgap_cache.load_hs_blocks", record_hs_read)
    sessions = {}
    for backend in ("superlu", "zhetrf", "zhetrf", "superlu"):
        task_options = {
            "solver_options": {
                "method": "inertia",
                "backend": backend,
                "energy_bounds": [-2.0, 2.0],
                "edge_tol": 1e-6,
            },
            "cache_options": {"use_saved": True, "save": True},
        }
        session = BandGapEvaluationSession(
            result, task_options, cache_path, results / "hs_blocks_spectra",
        )
        sessions.setdefault(backend, []).append(session)
        ordinary = session.evaluate(0.1)
        isolated = session.evaluate(0.1, source="effective_mass_five_point")
        expected_counts = {"hits": 0, "misses": 2, "migrations": 0}
        if (backend == "zhetrf" and len(sessions[backend]) == 2) or (
            backend == "superlu" and len(sessions[backend]) == 2
        ):
            expected_counts = {"hits": 2, "misses": 0, "migrations": 0}
        assert session.cache_counts == expected_counts
        for item in (ordinary, isolated):
            assert item["spectrum"][1][0] == pytest.approx(-0.5, abs=1e-6)
            assert item["spectrum"][2][0] == pytest.approx(0.5, abs=1e-6)
        sources.append(session.spectrum_source)
        task_options["solver_options"] = dict(task_options["solver_options"])
        task_options["solver_options"]["backend"] = backend
        (results / "gap.json").write_text(__import__("json").dumps(result))
        write_bandgap_state(results, result, task_options)
        restored = EffectiveMassCalculator.from_bandgap_cache(
            tmp_path, options={"sampling_strategy": "five_point"},
        )
        restored._ensure_evaluator()
        assert restored._session.solver_options["backend"] == backend
        assert restored.spectrum_source == session.spectrum_source

    assert sources[0] != sources[1]
    assert sources[1] == sources[2]
    assert sources[0] == sources[3]
    assert len(hs_reads) == 8
    assert all(path == cache_path for path in hs_reads)


def test_restored_session_rejects_unknown_backend(tmp_path):
    with pytest.raises(ValueError, match="Unsupported inertia backend"):
        BandGapEvaluationSession(
            {
                "periodic_axis": 2,
                "occupied_bands": 1,
                "band_indices": [1],
                "cache": {"hs_fingerprint": "unused"},
            },
            {"solver_options": {"backend": "unknown"}},
            tmp_path / "missing.npz",
            tmp_path,
        )
