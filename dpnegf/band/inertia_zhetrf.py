"""Complex Hermitian inertia counting using LAPACK ZHETRF."""

import math

import numpy as np
from scipy import sparse
from scipy.linalg import lapack


_ZHETRF_MAX_N = 3000
_ZHETRF_MAX_WORKSPACE_MIB = 512
_ZHETRF_MIN_RCOND = 1e-12
_ZHETRF_HERMITIAN_TOL = 1e-12


class BackendUnavailable(Exception):
    """The requested inertia backend cannot be used."""


class UnreliableInertia(RuntimeError):
    """The matrix inertia cannot be determined reliably."""


class BackendContractError(Exception):
    """Invalid LAPACK arguments or inconsistent factor data."""


def _count_d_lower(af, ipiv, tol):
    """Count negative eigenvalues of the lower-storage block diagonal D."""
    n = af.shape[0]
    if af.shape != (n, n) or ipiv.shape != (n,) or ipiv.dtype.kind != "i":
        raise BackendContractError("Invalid factor or IPIV array.")

    i = 0
    count = 0
    while i < n:
        p = int(ipiv[i])
        if i + 1 <= p <= n:
            d = float(af[i, i].real)
            if not math.isfinite(d) or abs(d) <= tol:
                raise UnreliableInertia("Numerically unresolved 1x1 pivot.")
            count += int(d < 0.0)
            i += 1
            continue

        if (
            i + 1 < n
            and i + 2 <= -p <= n
            and int(ipiv[i + 1]) == p
        ):
            a = af[i, i].real
            c = af[i + 1, i + 1].real
            b = af[i + 1, i]
            block = np.array(
                [[a, b.conjugate()], [b, c]],
                dtype=np.complex128,
            )
            try:
                vals = np.linalg.eigvalsh(block)
            except np.linalg.LinAlgError as exc:
                raise UnreliableInertia("Failed to resolve a 2x2 pivot.") from exc
            if not np.isfinite(vals).all() or np.min(np.abs(vals)) <= tol:
                raise UnreliableInertia("Numerically unresolved 2x2 pivot.")
            count += int(np.count_nonzero(vals < 0.0))
            i += 2
            continue

        raise BackendContractError(
            f"Invalid LOWER IPIV entry at index {i}: {p}."
        )

    if not 0 <= count <= n:
        raise BackendContractError("Invalid negative inertia count.")
    return int(count)


def _zhetrf_negative_count(matrix):
    """Count negative eigenvalues without modifying the input matrix."""
    if len(matrix.shape) != 2:
        raise ValueError("Expected a two-dimensional matrix.")
    n, m = matrix.shape
    if n == 0 or n != m:
        raise ValueError("Inertia counting requires a nonempty square matrix.")

    if n > _ZHETRF_MAX_N:
        raise BackendUnavailable(
            f"Matrix dimension {n} exceeds ZHETRF limit {_ZHETRF_MAX_N}."
        )

    required = ("zhetrf_lwork", "zhetrf", "zhecon")
    if not all(callable(getattr(lapack, name, None)) for name in required):
        raise BackendUnavailable(
            "Required complex Hermitian LAPACK wrappers are unavailable."
        )

    work, info = lapack.zhetrf_lwork(n, lower=1)
    if info != 0 or not np.isfinite(work) or work.real < n:
        raise BackendContractError("Invalid ZHETRF workspace query.")
    lwork = int(math.ceil(work.real))

    estimated_bytes = 4 * 16 * n * n + 16 * lwork + 128 * n
    budget_bytes = _ZHETRF_MAX_WORKSPACE_MIB * 1024 * 1024
    if estimated_bytes > budget_bytes:
        raise BackendUnavailable(
            "ZHETRF estimated temporary workspace exceeds the configured safety limit."
        )

    a = sparse.csc_matrix(matrix, dtype=np.complex128, copy=True)
    a.sum_duplicates()
    if not np.isfinite(a.data).all():
        raise ValueError("Matrix contains NaN or Inf.")

    diff = a - a.conj().T
    scale = float(np.max(np.abs(a.data), initial=0.0))
    asymmetry = float(np.max(np.abs(diff.data), initial=0.0))
    if not np.isfinite(scale) or asymmetry > _ZHETRF_HERMITIAN_TOL * scale:
        raise ValueError("ZHETRF received a non-Hermitian matrix.")
    if diff.nnz:
        a = 0.5 * a + 0.5 * a.conj().T

    anorm = float(np.max(np.asarray(abs(a).sum(axis=0))))
    if anorm <= 0.0 or not np.isfinite(anorm):
        raise UnreliableInertia("Invalid or zero matrix norm.")

    dense = a.toarray(order="F")
    af, ipiv, info = lapack.zhetrf(
        dense,
        lower=1,
        lwork=lwork,
        overwrite_a=True,
    )
    if info < 0:
        raise BackendContractError(f"Illegal ZHETRF argument {-info}.")
    if info > 0:
        raise UnreliableInertia(
            f"ZHETRF encountered a singular pivot at index {info}."
        )
    if not np.isfinite(af).all():
        raise UnreliableInertia("ZHETRF produced a nonfinite factor.")

    rcond, info = lapack.zhecon(af, ipiv, anorm, lower=1)
    if info < 0:
        raise BackendContractError(f"Illegal ZHECON argument {-info}.")
    relative_threshold = max(
        _ZHETRF_MIN_RCOND,
        16.0 * n * np.finfo(np.float64).eps,
    )
    if info != 0 or not np.isfinite(rcond) or rcond <= relative_threshold:
        raise UnreliableInertia(
            f"Ill-conditioned inertia probe. rcond={rcond:.6e}."
        )

    pivot_tolerance = relative_threshold * anorm
    return _count_d_lower(af, ipiv, pivot_tolerance)
