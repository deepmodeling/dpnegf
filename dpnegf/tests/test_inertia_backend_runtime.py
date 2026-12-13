import logging

import numpy as np
import pytest
from scipy import sparse

import dpnegf.band.spectrum as spectrum_module
from dpnegf.band.inertia_backend import (
    InertiaBackendRuntime,
    InertiaStats,
    resolve_inertia_backend,
)
from dpnegf.band.inertia_zhetrf import (
    BackendContractError,
    UnreliableInertia,
    lapack,
)
from dpnegf.band.spectrum import _inertia_ops, _solve_dense, _solve_shift_invert


def _superlu_result(matrix):
    return int(np.count_nonzero(np.asarray(matrix.diagonal()) < 0.0))


def test_default_superlu_statistics():
    stats = InertiaStats()
    negative_count, _ = _inertia_ops({}, stats=stats)
    assert negative_count(sparse.diags([-1.0, 2.0])) == 1
    assert stats.superlu_calls == 1
    assert stats.zhetrf_calls == 0
    assert stats.attempts == stats.successes + stats.failures


def test_normal_zhetrf_statistics():
    stats = InertiaStats()
    negative_count, _ = _inertia_ops({"backend": "zhetrf"}, stats=stats)
    assert negative_count(sparse.diags([-1.0, 2.0])) == 1
    assert stats.zhetrf_calls == 1
    assert stats.superlu_calls == 0
    assert stats.failures == 0


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"backend": "zhetrf", "zhetrf_max_n": 1}, "dimension_limit"),
        ({"backend": "zhetrf", "zhetrf_max_workspace_mib": 1}, "workspace_limit"),
    ],
)
def test_deterministic_resource_fallback(options, reason, monkeypatch, caplog):
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", _superlu_result)
    stats = InertiaStats()
    negative_count, _ = _inertia_ops(options, stats=stats)
    with caplog.at_level(logging.WARNING):
        matrix = sparse.diags(np.linspace(-4, 4, 200))
        assert negative_count(matrix) == 100
        assert negative_count(matrix) == 100
    assert stats.zhetrf_calls == 0
    assert stats.superlu_calls == 2
    assert stats.failures == 0
    assert stats.runtime_fallbacks == 0
    assert len([record for record in caplog.records if reason in record.message]) == 1


def test_lapack_unavailable_preflight(monkeypatch):
    monkeypatch.setattr(lapack, "zhetrf", None)
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", _superlu_result)
    stats = InertiaStats()
    negative_count, _ = _inertia_ops({"backend": "zhetrf"}, stats=stats)
    assert negative_count(sparse.diags([-1.0, 2.0])) == 1
    assert stats.zhetrf_calls == 0
    assert stats.superlu_calls == 1


def test_memory_error_runtime_fallback_and_session_degrade(monkeypatch):
    calls = []

    def out_of_memory(matrix, **kwargs):
        calls.append(matrix)
        raise MemoryError("test allocation failure")

    monkeypatch.setattr(spectrum_module, "_zhetrf_negative_count", out_of_memory)
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", _superlu_result)
    stats = InertiaStats()
    negative_count, _ = _inertia_ops({"backend": "zhetrf"}, stats=stats)
    matrix = sparse.diags([-1.0, 2.0])
    assert negative_count(matrix) == 1
    assert negative_count(matrix) == 1
    assert len(calls) == 1
    assert stats.attempts == 3
    assert stats.successes == 2
    assert stats.failures == 1
    assert stats.zhetrf_calls == 1
    assert stats.superlu_calls == 2
    assert stats.runtime_fallbacks == 1
    assert stats.runtime_degraded is True
    assert stats.fallback_reasons == {"memory_error": 1}


@pytest.mark.parametrize("error", [UnreliableInertia("unresolved"), BackendContractError("bad factor")])
def test_numerical_errors_do_not_fallback(error, monkeypatch):
    monkeypatch.setattr(
        spectrum_module, "_zhetrf_negative_count",
        lambda matrix, **kwargs: (_ for _ in ()).throw(error),
    )
    monkeypatch.setattr(
        spectrum_module, "_checked_superlu_negative_count",
        lambda matrix: pytest.fail("numerical errors must not fall back"),
    )
    stats = InertiaStats()
    negative_count, _ = _inertia_ops({"backend": "zhetrf"}, stats=stats)
    with pytest.raises(type(error)):
        negative_count(sparse.eye(2))
    assert stats.failures == 1
    assert stats.superlu_calls == 0
    assert stats.runtime_fallbacks == 0


def test_non_hermitian_input_is_rejected(monkeypatch):
    monkeypatch.setattr(
        spectrum_module, "_checked_superlu_negative_count",
        lambda matrix: pytest.fail("invalid input must not fall back"),
    )
    negative_count, _ = _inertia_ops({"backend": "zhetrf"})
    with pytest.raises(ValueError, match="non-Hermitian"):
        negative_count(sparse.csr_matrix(np.array([[1.0, 2.0], [0.0, 1.0]])))


def test_dense_solver_has_no_inertia_calls():
    stats = InertiaStats()
    h = sparse.diags([-1.0, 1.0], format="csr")
    s = sparse.eye(2, format="csr")
    values, allowance = _solve_dense(h, s, [1, 2])
    assert allowance == 0.0
    assert values[1][0] == pytest.approx(-1.0)
    assert stats.attempts == 0


def test_every_eigsh_attempt_is_counted(monkeypatch):
    stats = InertiaStats()
    monkeypatch.setattr(
        spectrum_module, "eigsh",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("forced failure")),
    )
    h = sparse.diags(np.linspace(-2.0, 2.0, 8), format="csr")
    s = sparse.eye(8, format="csr")
    options = {
        "method": "shift-invert", "backend": "superlu", "dense_limit": 8,
        "edge_tol": 1e-5, "energy_bounds": [-3.0, 3.0], "energy_shift": 0.0,
    }
    _, _, _, solver = _solve_shift_invert(h, s, [4, 5], options, stats=stats)
    assert solver == "dense-fallback"
    assert stats.eigsh_calls >= 1
    assert stats.overlap_checks == 1


def test_runtime_statistics_report_mixed_backend(monkeypatch):
    monkeypatch.setattr(
        spectrum_module, "_zhetrf_negative_count",
        lambda matrix, **kwargs: (_ for _ in ()).throw(MemoryError("allocation")),
    )
    monkeypatch.setattr(spectrum_module, "_checked_superlu_negative_count", _superlu_result)
    plan = resolve_inertia_backend(
        dimension=2, method="inertia", solver_options={"backend": "zhetrf"},
    )
    runtime = InertiaBackendRuntime(plan)
    negative_count, _ = _inertia_ops(
        {"backend": "zhetrf"}, runtime=runtime, stats=runtime.stats,
    )
    assert negative_count(sparse.diags([-1.0, 2.0])) == 1
    statistics = runtime.statistics()
    assert statistics["requested_inertia_backend"] == "zhetrf"
    assert statistics["selected_inertia_backend"] == "zhetrf"
    assert statistics["actual_inertia_backend"] == "mixed"
    assert statistics["inertia_fallback"] is True
    assert statistics["inertia_fallback_reason"] == "memory_error"
    assert statistics["runtime_degraded"] is True
    assert statistics["spectrum_reusable"] is False
    assert statistics["inertia_attempts"] == 2
    assert statistics["inertia_successes"] == 1
    assert statistics["inertia_failures"] == 1
