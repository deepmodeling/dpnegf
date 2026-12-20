"""Generalized eigensolvers for one-dimensional band-structure calculations."""

from __future__ import annotations

import logging
import math
import time
from typing import Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import ArpackNoConvergence, eigsh, splu

from dpnegf.band.inertia_backend import (
    InertiaBackendRuntime,
    InertiaStats,
    resolve_inertia_backend,
)
from dpnegf.band.inertia_zhetrf import (
    BackendContractError,
    BackendUnavailable,
    UnreliableInertia,
    _zhetrf_negative_count,
)

from dpnegf.band.solver_utils import normalize_solver_options

log = logging.getLogger(__name__)


def _real_symmetric_for_lu(matrix: sparse.spmatrix) -> Tuple[sparse.csc_matrix, int]:
    """Return a real symmetric matrix suitable for the checked SuperLU path.

    Complex Hermitian matrices are represented by their standard realification;
    every eigenvalue is duplicated, so the returned divisor is two.

    Args:
        matrix (scipy.sparse.spmatrix): Real symmetric or complex Hermitian matrix.

    Returns:
        tuple: A real sparse CSC matrix and its eigenvalue multiplicity divisor.
    """
    matrix = sparse.csc_matrix(matrix)
    scale = max(1.0, float(np.max(np.abs(matrix.data))) if matrix.nnz else 0.0)
    if np.iscomplexobj(matrix.data) and matrix.nnz:
        imag_max = float(np.max(np.abs(matrix.data.imag)))
        if imag_max <= 1e-14 * scale:
            return sparse.csc_matrix(matrix.real), 1
        real = sparse.csc_matrix(matrix.real)
        imag = sparse.csc_matrix(matrix.imag)
        return sparse.bmat([[real, -imag], [imag, real]], format="csc"), 2
    return sparse.csc_matrix(matrix.real), 1


def _checked_superlu_negative_count(matrix: sparse.spmatrix) -> int:
    """Count negative eigenvalues only when SuperLU behaves as symmetric LDL.

    Args:
        matrix (scipy.sparse.spmatrix): Hermitian matrix for inertia counting.

    Returns:
        int: Number of negative modes after numerical reliability checks.

    Raises:
        RuntimeError: If the factorization does not satisfy the required checks.
        ValueError: If the input is not a nonempty square Hermitian matrix.
    """
    matrix, divisor = _real_symmetric_for_lu(matrix)
    matrix = matrix.tocsc(copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.data = np.ascontiguousarray(matrix.data)
    matrix.indices = np.ascontiguousarray(matrix.indices)
    matrix.indptr = np.ascontiguousarray(matrix.indptr)
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("Inertia count requires a nonempty square matrix.")

    scale = max(1.0, float(np.max(np.abs(matrix.data))) if matrix.nnz else 0.0)
    asymmetry = matrix - matrix.T
    if asymmetry.nnz and float(np.max(np.abs(asymmetry.data))) > 1e-9 * scale:
        raise ValueError("Inertia count received a matrix that is not symmetric.")
    if asymmetry.nnz:
        matrix = (0.5 * (matrix + matrix.T)).tocsc()
        matrix.data = np.ascontiguousarray(matrix.data)
        matrix.indices = np.ascontiguousarray(matrix.indices)
        matrix.indptr = np.ascontiguousarray(matrix.indptr)

    try:
        factor = splu(
            matrix,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True, "Equil": False},
        )
    except Exception as exc:
        raise RuntimeError(f"SuperLU could not factor the Hermitian matrix reliably: {exc}") from exc

    if not np.array_equal(factor.perm_r, factor.perm_c):
        raise RuntimeError("SuperLU used different row/column permutations; inertia is not reliable.")

    diagonal = np.asarray(factor.U.diagonal())
    d_scale = max(1.0, float(np.max(np.abs(diagonal))) if diagonal.size else 0.0)
    if np.iscomplexobj(diagonal) and float(np.max(np.abs(diagonal.imag))) > 1e-8 * d_scale:
        raise RuntimeError("SuperLU produced a materially complex diagonal; inertia is not reliable.")
    diagonal = diagonal.real
    if not diagonal.size or float(np.min(np.abs(diagonal))) < 1e-12 * scale:
        raise RuntimeError("SuperLU encountered a near-zero pivot; inertia is not reliable.")

    l_factor = factor.L.tocsc()
    u_factor = factor.U.tocsc()
    ldl_residual = u_factor - sparse.diags(diagonal, format="csc") @ l_factor.T
    ldl_max = float(np.max(np.abs(ldl_residual.data))) if ldl_residual.nnz else 0.0
    u_scale = max(1.0, float(np.max(np.abs(u_factor.data))) if u_factor.nnz else 0.0)
    if ldl_max > 1e-8 * u_scale:
        raise RuntimeError("SuperLU factors do not satisfy the checked LDL structure.")
    if u_scale > 1e8 * scale:
        raise RuntimeError("SuperLU factor growth is too large for a reliable inertia count.")

    n = matrix.shape[0]
    indices = np.arange(n, dtype=np.float64)
    rhs = np.column_stack((1.0 + (indices % 7) / 7.0, np.where(indices % 2, -1.0, 1.0)))
    solution = factor.solve(rhs)
    residual = matrix @ solution - rhs
    a_inf = float(np.max(np.asarray(np.abs(matrix).sum(axis=1))))
    x_inf = float(np.max(np.abs(solution)))
    b_inf = float(np.max(np.abs(rhs)))
    residual_inf = float(np.max(np.abs(residual)))
    backward_error = residual_inf / max(a_inf * x_inf + b_inf, np.finfo(float).tiny)
    if not math.isfinite(backward_error) or backward_error > 1e-9:
        raise RuntimeError(f"SuperLU backward error {backward_error:.3e} exceeds 1e-9.")

    negative = int(np.count_nonzero(diagonal < 0))
    if divisor == 2:
        if negative % 2:
            raise RuntimeError("Complex-Hermitian realification returned an unpaired inertia count.")
        negative //= 2
    return negative


def _inertia_count_below(hamiltonian, overlap, energy: float) -> int:
    """Count generalized eigenvalues below one probe energy.

    Args:
        hamiltonian (scipy.sparse.spmatrix): Hamiltonian matrix.
        overlap (scipy.sparse.spmatrix): Positive-definite overlap matrix.
        energy (float): Probe energy in eV.

    Returns:
        int: Number of generalized eigenvalues below ``energy``.
    """
    shifted = hamiltonian - float(energy) * overlap
    return _checked_superlu_negative_count(shifted)


def _inertia_ops(solver_options, *, plan=None, stats=None, runtime=None):
    """Resolve negative-inertia and energy-counting operators."""
    options = normalize_solver_options(solver_options)
    if stats is None:
        stats = runtime.stats if runtime is not None else InertiaStats()
    active_runtime = runtime
    if active_runtime is None and plan is not None:
        active_runtime = InertiaBackendRuntime(plan, stats)

    def call_backend(backend, matrix):
        stats.attempts += 1
        if backend == "zhetrf":
            stats.zhetrf_calls += 1
        elif backend == "superlu":
            stats.superlu_calls += 1
        else:
            raise ValueError("Invalid active backend.")
        start = time.perf_counter()
        try:
            if backend == "zhetrf":
                result = _zhetrf_negative_count(
                    matrix, workspace=active_runtime.plan.workspace,
                )
            else:
                result = _checked_superlu_negative_count(matrix)
        except Exception:
            stats.failures += 1
            raise
        else:
            stats.successes += 1
            return result
        finally:
            stats.elapsed_seconds += time.perf_counter() - start

    def negative_count(matrix):
        nonlocal active_runtime
        if active_runtime is None:
            resolved = resolve_inertia_backend(
                dimension=matrix.shape[0], method="inertia", solver_options=solver_options,
            )
            active_runtime = InertiaBackendRuntime(resolved, stats)
        active_runtime.log_plan(options)
        if active_runtime.plan.dimension != matrix.shape[0]:
            raise ValueError("Inertia backend dimension mismatch.")
        if active_runtime.active_backend == "superlu":
            return call_backend("superlu", matrix)
        if active_runtime.active_backend != "zhetrf":
            raise ValueError("No active inertia backend.")
        try:
            return call_backend("zhetrf", matrix)
        except MemoryError as exc:
            active_runtime.degrade("memory_error", str(exc))
        except BackendUnavailable as exc:
            active_runtime.degrade(
                getattr(exc, "reason_code", "runtime_unavailable"), str(exc),
            )
        return call_backend("superlu", matrix)

    def count_below(hamiltonian, overlap, energy):
        shifted = hamiltonian - float(energy) * overlap
        return negative_count(shifted)

    return negative_count, count_below


def _bisect_rank_intervals(hamiltonian, overlap, ranks, energy_bounds, edge_tol, *, count_below=None):
    """Locate several one-based eigenvalue ranks with shared inertia probes.

    Args:
        hamiltonian (scipy.sparse.spmatrix): Hamiltonian matrix.
        overlap (scipy.sparse.spmatrix): Overlap matrix.
        ranks (list[int]): Requested one-based band indices.
        energy_bounds (list[float]): Initial lower and upper energies in eV.
        edge_tol (float): Maximum bisection interval width in eV.
        count_below (callable, optional): Backend-specific generalized
            eigenvalue counter.

    Returns:
        tuple: Per-rank ``(eigenvalue, half_width)`` intervals in eV and the
        number of inertia probes.
    """
    ranks = sorted(set(int(rank) for rank in ranks))
    n = hamiltonian.shape[0]
    if not ranks or ranks[0] < 1 or ranks[-1] > n:
        raise ValueError("Requested band rank is outside the model spectrum.")
    if count_below is None:
        count_below = _inertia_count_below
    counts = {}

    def count(energy):
        key = float(energy)
        if key not in counts:
            counts[key] = count_below(hamiltonian, overlap, key)
        return counts[key]

    lo, hi = map(float, energy_bounds)
    for _ in range(32):
        try:
            count_lo, count_hi = count(lo), count(hi)
        except (RuntimeError, ValueError):
            width = hi - lo
            lo -= width * 0.013
            hi += width * 0.017
            continue
        if count_lo < ranks[0] and count_hi >= ranks[-1]:
            break
        width = hi - lo
        if count_lo >= ranks[0]:
            lo -= width
        if count_hi < ranks[-1]:
            hi += width
    else:
        raise RuntimeError("Could not bracket requested bands by expanding energy_bounds.")

    intervals = {}

    def bisect(left, right, pending, depth=0):
        if not pending:
            return
        if right - left <= edge_tol:
            for rank in pending:
                intervals[rank] = (0.5 * (left + right), 0.5 * (right - left))
            return
        if depth > 128:
            raise RuntimeError("Inertia bisection exceeded 128 levels.")
        width = right - left
        probe = None
        below = None
        last_error = None
        for fraction in (0.5, 0.493, 0.517, 0.461, 0.539):
            candidate = left + fraction * width
            try:
                candidate_count = count(candidate)
            except (RuntimeError, ValueError) as exc:
                last_error = exc
                continue
            if left < candidate < right:
                probe, below = candidate, candidate_count
                break
        if probe is None:
            raise RuntimeError(f"All inertia probes failed inside [{left}, {right}].") from last_error
        lower_ranks = [rank for rank in pending if rank <= below]
        upper_ranks = [rank for rank in pending if rank > below]
        bisect(left, probe, lower_ranks, depth + 1)
        bisect(probe, right, upper_ranks, depth + 1)

    bisect(lo, hi, ranks)
    return intervals, len(counts)


def _solve_dense(hamiltonian, overlap, ranks, *, return_vectors=False):
    """Solve selected generalized eigenvalues with a dense LAPACK driver.

    Args:
        hamiltonian (scipy.sparse.spmatrix): Hamiltonian matrix.
        overlap (scipy.sparse.spmatrix): Overlap matrix.
        ranks (list[int]): Requested one-based band indices.
        return_vectors (bool): Return energies and corresponding columns instead
            of the energy-only spectrum and allowance.

    Returns:
        tuple: Ordered ``rank: (energy_eV, allowance_eV)`` values and the
        maximum allowance. Dense allowances are zero because no bisection
        interval is used, not because floating-point error is certified zero.
    """
    if not ranks:
        if return_vectors:
            return np.empty(0), np.empty((hamiltonian.shape[0], 0), complex)
        return {}, 0.0
    first, last = min(ranks) - 1, max(ranks) - 1
    try:
        solution = linalg.eigh(
            hamiltonian.toarray(), overlap.toarray(),
            eigvals_only=not return_vectors, subset_by_index=[first, last], driver="gvx",
            check_finite=False,
        )
    except linalg.LinAlgError as exc:
        raise ValueError(f"Dense generalized eigensolver failed; H/S may be non-Hermitian or S not positive definite: {exc}") from exc
    if return_vectors:
        values, vectors = solution
        indices = np.asarray(ranks) - first - 1
        return values[indices], vectors[:, indices]
    selected = {rank: float(solution[rank - first - 1]) for rank in ranks}
    return {rank: (value, 0.0) for rank, value in selected.items()}, 0.0


def _solve_inertia(hamiltonian, overlap, ranks, solver_options, *, plan=None, stats=None, runtime=None):
    """Solve selected bands using checked inertia bisection.

    Args:
        hamiltonian (scipy.sparse.spmatrix): Hamiltonian matrix.
        overlap (scipy.sparse.spmatrix): Overlap matrix.
        ranks (list[int]): Requested one-based band indices.
        solver_options (dict): Energy bounds and bisection controls.

    Returns:
        tuple: Per-rank energy intervals, maximum half-width in eV, and probe
        count.

    Raises:
        ValueError: If overlap positive definiteness cannot be verified.
    """
    if stats is None:
        stats = runtime.stats if runtime is not None else InertiaStats()
    negative_count, count_below = _inertia_ops(
        solver_options, plan=plan, stats=stats, runtime=runtime,
    )
    backend = solver_options.get("backend", "superlu")
    try:
        stats.overlap_checks += 1
        negative = negative_count(overlap)
    except (UnreliableInertia, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Could not verify overlap positive definiteness with {backend}: {exc}"
        ) from exc
    if negative:
        raise ValueError(f"Overlap matrix is not positive definite ({negative} negative modes).")
    intervals, probes = _bisect_rank_intervals(
        hamiltonian, overlap, ranks,
        solver_options["energy_bounds"], solver_options["edge_tol"],
        count_below=count_below,
    )
    return intervals, max((item[1] for item in intervals.values()), default=0.0), probes


def eigenpair_errors(energies, coefficients, hc, sc, *, floor=1.0):
    """Measure residuals and S-orthogonality, using an absolute test near zero."""
    residual_vectors = hc - sc * energies[np.newaxis, :]
    denominator = np.linalg.norm(hc, axis=0) + np.abs(energies) * np.linalg.norm(sc, axis=0)
    residuals = np.linalg.norm(residual_vectors, axis=0) / np.maximum(denominator, floor)
    gram = np.dot(coefficients.conj().T, sc)
    return residuals, float(np.max(np.abs(gram - np.eye(len(energies)))))


def _solve_shift_invert(
    hamiltonian, overlap, ranks, solver_options, shift_hint=None,
    *, plan=None, stats=None, runtime=None, secondary_shift_hint=None, return_vectors=False,
):
    """Solve requested bands near a shift and verify their global band indices.

    The shift comes from a warm start at a neighbouring k point, the user
    hint, or a coarse inertia bracket of the middle requested ranks.  The
    Ritz window is accepted only when inertia counts on both sides show that
    it contains exactly the returned levels and covers the requested ranks;
    otherwise the window is enlarged or the shift is moved.

    Args:
        hamiltonian (scipy.sparse.spmatrix): Hamiltonian matrix.
        overlap (scipy.sparse.spmatrix): Overlap matrix.
        ranks (list[int]): Requested one-based global band indices.
        solver_options (dict): Shift, energy-bound, and dense-fallback controls.
        shift_hint (float, optional): Warm-start shift in eV.
        return_vectors (bool): Return energies, verified Ritz columns and solver
            name. An energy-only inertia fallback is forbidden in this mode.

    Returns:
        tuple: Ordered spectrum, maximum allowance in eV, inertia-probe count,
        and the actual solver name.

    Raises:
        ValueError: If the overlap cannot be verified as positive definite.
    """
    n = hamiltonian.shape[0]
    if return_vectors and max(ranks) - min(ranks) + 1 > n - 2:
        if n > max(2, solver_options["dense_limit"]):
            raise RuntimeError("Requested eigenvector window exceeds the ARPACK limit. Use the dense solver.")
        return (*_solve_dense(hamiltonian, overlap, ranks, return_vectors=True), "dense-fallback")
    if n <= 2:
        values, allowance = _solve_dense(hamiltonian, overlap, ranks)
        return values, allowance, 0, "dense-fallback"

    if stats is None:
        stats = runtime.stats if runtime is not None else InertiaStats()
    negative_count, count_below = _inertia_ops(
        solver_options, plan=plan, stats=stats, runtime=runtime,
    )
    backend = solver_options.get("backend", "superlu")
    probes = 0
    try:
        stats.overlap_checks += 1
        negative = negative_count(overlap)
        probes += 1
    except (UnreliableInertia, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Could not verify overlap positive definiteness with {backend}: {exc}"
        ) from exc
    if negative:
        raise ValueError(f"Overlap matrix is not positive definite ({negative} negative modes).")

    base_shift = shift_hint
    if base_shift is None:
        base_shift = solver_options["energy_shift"]
    if base_shift is None:
        # No hint at all (first solved k point): bracket the middle requested
        # ranks with a coarse shared bisection.  This only seeds sigma; the
        # verified Ritz window below determines the returned values.
        middle = (ranks[(len(ranks) - 1) // 2], ranks[len(ranks) // 2])
        try:
            reference, used = _bisect_rank_intervals(
                hamiltonian, overlap, middle, solver_options["energy_bounds"], 0.05,
                count_below=count_below,
            )
            probes += used
            base_shift = 0.5 * sum(reference[rank][0] for rank in middle)
        except RuntimeError:
            base_shift = 0.5 * sum(map(float, solver_options["energy_bounds"]))
    base_shift = float(base_shift)

    shifts = []

    def append_unique_shift(value):
        if value is None:
            return
        value = float(value)
        if not np.isfinite(value):
            return
        if all(
            abs(value - old) > 1e-9 * max(1.0, abs(value), abs(old))
            for old in shifts
        ):
            shifts.append(value)

    append_unique_shift(base_shift)
    append_unique_shift(secondary_shift_hint)
    for step in range(6):
        for sign in (1.0, -1.0):
            candidate = base_shift + sign * 1e-3 * 3.0**step
            append_unique_shift(candidate)
    append_unique_shift(solver_options["energy_shift"])

    max_eigs = n - 2  # complex Hermitian eigsh delegates to eigs, which needs k < N - 1.
    initial_eigs = min(max_eigs, max(len(ranks) + 4, 8))
    last_error = None
    for shift in shifts:
        n_eigs = initial_eigs
        current_shift = shift
        shift_adjustments = 0
        last_direction = 0
        step_scale = 1.0
        while True:
            try:
                stats.eigsh_calls += 1
                values, vectors = eigsh(
                    hamiltonian, k=n_eigs, M=overlap, sigma=current_shift, which="LM",
                    tol=1e-10, maxiter=max(1000, 20 * n),
                )
            except ArpackNoConvergence:
                last_error = RuntimeError(f"ARPACK did not converge near shift {current_shift:g} eV.")
                if n_eigs >= max_eigs:
                    break
                n_eigs = min(max_eigs, max(n_eigs + 4, n_eigs * 2))
                continue
            except (RuntimeError, linalg.LinAlgError) as exc:
                # A singular or unfactorable shifted matrix is fixed by moving sigma.
                last_error = RuntimeError(f"Shift-invert factorization failed near shift {current_shift:g} eV: {exc}")
                break
            order = np.argsort(values)
            values, vectors = np.asarray(values[order]), np.asarray(vectors[:, order])

            # Rayleigh-Ritz removes loss of S-orthogonality from the ARPACK subspace.
            adjoint = vectors.conj().T
            projected_h = np.dot(adjoint, hamiltonian @ vectors)
            projected_s = np.dot(adjoint, overlap @ vectors)
            if not np.isfinite(projected_h).all() or not np.isfinite(projected_s).all():
                last_error = RuntimeError("Non-finite Rayleigh-Ritz projection.")
                break
            try:
                ritz, rotation = linalg.eigh(projected_h, projected_s, check_finite=False)
            except linalg.LinAlgError as exc:
                last_error = RuntimeError(f"Rayleigh-Ritz projection failed near shift {current_shift:g} eV: {exc}")
                break
            coefficients = np.dot(vectors, rotation)
            hc = hamiltonian @ coefficients
            sc = overlap @ coefficients
            # Preserve relative allowances for energy-only spectrum caches.
            residuals, orth_error = eigenpair_errors(
                ritz, coefficients, hc, sc, floor=1.0 if return_vectors else np.finfo(float).tiny,
            )
            if (not np.isfinite(residuals).all() or not math.isfinite(orth_error)
                    or float(np.max(residuals)) > 1e-8 or orth_error > 1e-7):
                last_error = RuntimeError(
                    "Shift-invert Ritz checks failed: max residual="
                    f"{np.max(residuals):.3e}, S-orthogonality error={orth_error:.3e}."
                )
                break

            margin = max(1e-6, float(np.max(np.abs(ritz))) * 1e-9)
            action = "fail"
            for _ in range(12):
                try:
                    low_count = count_below(hamiltonian, overlap, float(ritz[0] - margin))
                    high_count = count_below(hamiltonian, overlap, float(ritz[-1] + margin))
                    probes += 2
                except (RuntimeError, ValueError) as exc:
                    last_error = exc
                    margin *= 3
                    continue
                window_levels = high_count - low_count
                if (
                    window_levels == len(ritz)
                    and low_count < min(ranks)
                    and high_count >= max(ranks)
                ):
                    action = "complete"
                    break
                if window_levels > len(ritz):
                    # The window is missing levels; grow the Ritz window.
                    action = "enlarge"
                    break
                if window_levels == len(ritz):
                    # Complete but misaligned window; reposition sigma instead.
                    action = "adjust"
                    break
                margin *= 3
            if action == "complete":
                if return_vectors:
                    indices = np.asarray(ranks) - low_count - 1
                    return ritz[indices], coefficients[:, indices], "shift-invert"
                results = {}
                for rank in ranks:
                    index = rank - low_count - 1
                    if not 0 <= index < len(ritz):
                        action = "fail"
                        break
                    allowance = max(1e-8, float(residuals[index]) * max(1.0, abs(float(ritz[index]))))
                    results[rank] = (float(ritz[index]), allowance)
                if action == "complete":
                    return results, max(v[1] for v in results.values()), probes, "shift-invert"
            if action == "adjust":
                if shift_adjustments >= 8:
                    last_error = RuntimeError(
                        "Shift-invert could not align a complete Ritz window onto the requested band indices."
                    )
                    break
                # Move sigma by the counted band-index offset, estimated with
                # the mean level spacing of the current window; reverse
                # directions halve the step to avoid oscillation.
                spacing = max(
                    (float(ritz[-1]) - float(ritz[0])) / max(1, len(ritz) - 1),
                    1e-12,
                )
                window_center = 0.5 * (low_count + 1 + high_count)
                target_center = 0.5 * (min(ranks) + max(ranks))
                offset = (target_center - window_center) * spacing
                direction = 1 if offset > 0 else -1
                if direction == -last_direction:
                    step_scale *= 0.5
                last_direction = direction
                current_shift += offset * step_scale
                shift_adjustments += 1
                continue
            if action == "enlarge":
                last_error = RuntimeError(
                    "Shift-invert spectrum was incomplete or did not cover the requested global band indices."
                )
            if n_eigs >= max_eigs:
                break
            n_eigs = min(max_eigs, max(n_eigs + 4, n_eigs * 2))

    if n <= solver_options["dense_limit"]:
        if return_vectors:
            return (*_solve_dense(hamiltonian, overlap, ranks, return_vectors=True), "dense-fallback")
        dense_values, dense_allowance = _solve_dense(hamiltonian, overlap, ranks)
        return dense_values, dense_allowance, probes, "dense-fallback"
    if return_vectors:
        raise RuntimeError(
            f"Could not verify shift-invert eigenvectors ({last_error}). "
            "Inertia cannot supply wavefunctions. Use the dense solver if memory permits."
        )
    # A single Arnoldi run cannot resolve both copies of an exactly degenerate
    # eigenvalue: the returned subspace is then rank deficient and the Ritz
    # checks above reject every shift.  The checked inertia solver counts
    # degenerate levels correctly by construction.
    log.warning(
        "Shift-invert failed (%s); falling back to the checked inertia solver for this k point.",
        last_error,
    )
    intervals, extra = _bisect_rank_intervals(
        hamiltonian, overlap, ranks, solver_options["energy_bounds"], solver_options["edge_tol"],
        count_below=count_below,
    )
    probes += extra
    allowance = max((item[1] for item in intervals.values()), default=0.0)
    return intervals, allowance, probes, "inertia-fallback"



def assemble_sparse_blocks(blocks, atom_norbs, kpoint):
    """Assemble real-space orbital blocks into a sparse Bloch matrix.

    Args:
        blocks (dict): Real-space blocks keyed by
            ``atom_i_atom_j_shift_x_shift_y_shift_z``.
        atom_norbs (list[int]): Number of orbitals on each atom.
        kpoint (numpy.ndarray): Fractional k point with three components.

    Returns:
        scipy.sparse.csr_matrix: Hermitian Bloch matrix in complex128 format.

    Raises:
        ValueError: If an atom index or orbital-block shape is inconsistent.
    """
    offsets = np.concatenate(([0], np.cumsum(atom_norbs))).astype(np.int64)
    dimension = int(offsets[-1])
    rows, columns, values = [], [], []
    for key, block in blocks.items():
        parts = list(map(int, key.split("_")))
        atom_i, atom_j, shift = parts[0], parts[1], np.asarray(parts[2:5], dtype=float)
        if not (0 <= atom_i < len(atom_norbs) and 0 <= atom_j < len(atom_norbs)):
            raise ValueError(f"Invalid atom index in DeePTB real-space block {key}.")
        block = np.asarray(block)
        if block.shape != (atom_norbs[atom_i], atom_norbs[atom_j]):
            raise ValueError(f"Unexpected orbital block shape {block.shape} for {key}.")
        row = offsets[atom_i] + np.arange(atom_norbs[atom_i])
        col = offsets[atom_j] + np.arange(atom_norbs[atom_j])
        rr, cc = np.meshgrid(row, col, indexing="ij")
        phase = np.exp(-2j * np.pi * float(np.dot(kpoint, shift)))
        if atom_i == atom_j and not np.any(shift):
            block = 0.5 * (block + block.conj().T)
            rows.append(rr.ravel())
            columns.append(cc.ravel())
            values.append(block.ravel())
            continue
        phased = block * phase
        rows.extend((rr.ravel(), cc.T.ravel()))
        columns.extend((cc.ravel(), rr.T.ravel()))
        values.extend((phased.ravel(), phased.conj().T.ravel()))

    if values:
        matrix = sparse.coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(dimension, dimension), dtype=np.complex128,
        ).tocsr()
    else:
        matrix = sparse.csr_matrix((dimension, dimension), dtype=np.complex128)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def check_hermitian(matrix, name):
    """Check that a sparse matrix is finite and Hermitian.

    Args:
        matrix (scipy.sparse.spmatrix): Matrix to check.
        name (str): Matrix name used in error messages.

    Raises:
        ValueError: If the matrix contains non-finite values or is not Hermitian.
    """
    difference = matrix - matrix.getH()
    max_difference = float(np.max(np.abs(difference.data))) if difference.nnz else 0.0
    scale = max(1.0, float(np.max(np.abs(matrix.data))) if matrix.nnz else 0.0)
    if max_difference > 1e-9 * scale:
        raise ValueError(f"{name}(k) is not Hermitian: residual {max_difference:.3e} (scale {scale:.3e}).")
    if matrix.nnz and not np.all(np.isfinite(matrix.data)):
        raise ValueError(f"{name}(k) contains non-finite values.")
