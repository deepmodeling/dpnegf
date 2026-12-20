import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import lapack

from dpnegf.band.inertia_backend import resolve_inertia_backend
from dpnegf.band.inertia_zhetrf import (
    BackendUnavailable,
    _zhetrf_negative_count,
    prepare_zhetrf_workspace,
)
from dpnegf.band.solver_utils import normalize_solver_options
from dpnegf.runner.band import BandGapCalculator


def test_default_dimension_limit():
    with pytest.raises(BackendUnavailable) as error:
        prepare_zhetrf_workspace(3796)
    assert error.value.reason_code == "dimension_limit"


def test_configurable_dimension_limit(monkeypatch):
    monkeypatch.setattr(lapack, "zhetrf_lwork", lambda n, lower=1: (complex(64 * n), 0))
    prepared = prepare_zhetrf_workspace(3796, max_n=4096, max_workspace_mib=1024)
    assert prepared.dimension == 3796
    assert prepared.estimated_bytes < 1024 * 1024 * 1024


def test_memory_limit_still_applies(monkeypatch):
    monkeypatch.setattr(lapack, "zhetrf_lwork", lambda n, lower=1: (complex(64 * n), 0))
    with pytest.raises(BackendUnavailable) as error:
        prepare_zhetrf_workspace(3796, max_n=4096, max_workspace_mib=512)
    assert error.value.reason_code == "workspace_limit"


def test_resource_check_precedes_dense_allocation(monkeypatch):
    def forbidden_toarray(*args, **kwargs):
        raise AssertionError("Unexpected dense allocation.")

    monkeypatch.setattr(sparse.csc_matrix, "toarray", forbidden_toarray)
    with pytest.raises(BackendUnavailable):
        _zhetrf_negative_count(sparse.eye(3001, format="csr"))


@pytest.mark.parametrize("name", ["dense_limit", "zhetrf_max_n", "zhetrf_max_workspace_mib"])
@pytest.mark.parametrize("value", [0, -1, None, True, False, "3000", 1.5])
def test_invalid_positive_integer_options(name, value):
    with pytest.raises(ValueError):
        normalize_solver_options({name: value})


def test_calculator_resource_limits_are_independent():
    def calculator(limit):
        return BandGapCalculator(
            structure="unused.xyz", checkpoint="unused.pth",
            task_options={
                "structure_options": {"mode": "finite"},
                "solver_options": {"method": "dense", "zhetrf_max_n": limit},
            },
        )

    first = calculator(3000)
    second = calculator(4096)
    assert first.solver_options["zhetrf_max_n"] == 3000
    assert second.solver_options["zhetrf_max_n"] == 4096
    assert first.solver_options is not second.solver_options


def test_backend_plan_uses_configured_resources(monkeypatch):
    monkeypatch.setattr(lapack, "zhetrf_lwork", lambda n, lower=1: (complex(64 * n), 0))
    plan = resolve_inertia_backend(
        dimension=3796, method="inertia",
        solver_options={
            "backend": "zhetrf", "zhetrf_max_n": 4096,
            "zhetrf_max_workspace_mib": 1024,
        },
    )
    assert plan.selected == "zhetrf"
    assert plan.workspace.dimension == 3796


def test_workspace_query_is_reusable(monkeypatch):
    calls = []
    original = lapack.zhetrf_lwork

    def recording(n, lower=1):
        calls.append(n)
        return original(n, lower=lower)

    monkeypatch.setattr(lapack, "zhetrf_lwork", recording)
    workspace = prepare_zhetrf_workspace(4)
    matrix = sparse.diags([-2.0, -1.0, 1.0, 3.0], format="csr")
    assert _zhetrf_negative_count(matrix, workspace=workspace) == 2
    assert _zhetrf_negative_count(matrix, workspace=workspace) == 2
    assert calls == [4]
