"""Shared solver configuration and numerical-source identities."""

from __future__ import annotations

import hashlib
import json
import math
from numbers import Integral, Real


DENSE_ASSEMBLY_VERSION = "bloch-matrix-pair-v1"


def normalize_solver_options(options=None):
    result = {
        "method": "auto",
        "backend": "superlu",
        "dense_limit": 1000,
        "edge_tol": 1e-5,
        "energy_bounds": [-10.0, 10.0],
        "energy_shift": None,
        "zhetrf_max_n": 3000,
        "zhetrf_max_workspace_mib": 512,
        "shift_hint_policy": "midgap",
        "bloch_assembly": "direct",
    }
    if options is not None:
        result.update(dict(options))
    if result["method"] not in {"auto", "dense", "inertia", "shift-invert"}:
        raise ValueError("Unsupported solver method.")
    if result["backend"] not in {"superlu", "zhetrf"}:
        raise ValueError("Unsupported inertia backend; solver_options.backend must be 'superlu' or 'zhetrf'.")
    for name in ("dense_limit", "zhetrf_max_n", "zhetrf_max_workspace_mib"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"solver_options.{name} must be a positive integer.")
        result[name] = int(value)
    edge_tol = result["edge_tol"]
    if (
        isinstance(edge_tol, bool)
        or not isinstance(edge_tol, Real)
        or not math.isfinite(edge_tol)
        or edge_tol <= 0.0
    ):
        raise ValueError("Invalid edge_tol.")
    result["edge_tol"] = float(edge_tol)
    bounds = result["energy_bounds"]
    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
        or any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            for value in bounds
        )
        or bounds[0] >= bounds[1]
    ):
        raise ValueError("Invalid energy_bounds.")
    result["energy_bounds"] = [float(bounds[0]), float(bounds[1])]
    shift = result["energy_shift"]
    if shift is not None:
        if isinstance(shift, bool) or not isinstance(shift, Real) or not math.isfinite(shift):
            raise ValueError("Invalid energy_shift.")
        result["energy_shift"] = float(shift)
    if result["shift_hint_policy"] not in {"midgap", "gap_window"}:
        raise ValueError("Unsupported shift_hint_policy.")
    if result["bloch_assembly"] not in {"direct", "grouped"}:
        raise ValueError("Unsupported bloch_assembly.")
    return result


def stable_fingerprint(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_spectrum_source(
    *,
    hs_content_fingerprint,
    solver_options,
    occupied_bands,
    band_indices,
    atom_norbs,
    resolved_method,
    resolved_backend,
    five_point_isolated,
):
    payload = {
        "version": "spectrum-source-v4",
        "hs_content_fingerprint": str(hs_content_fingerprint),
        "solver_options": normalize_solver_options(solver_options),
        "occupied_bands": int(occupied_bands),
        "band_indices": [int(value) for value in band_indices],
        "atom_norbs": [int(value) for value in atom_norbs],
        "resolved_method": str(resolved_method),
        "resolved_backend": resolved_backend,
        "five_point_isolated": bool(five_point_isolated),
    }
    if resolved_method == "dense":
        payload["assembly_version"] = DENSE_ASSEMBLY_VERSION
    return stable_fingerprint(payload)


def choose_hints(spectrum, ranks, occ, source, policy):
    def midpoint(first, second):
        if first not in spectrum or second not in spectrum:
            return None
        low = float(spectrum[first][0])
        high = float(spectrum[second][0])
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            return None
        return 0.5 * low + 0.5 * high

    midgap = midpoint(occ, occ + 1)
    if source != "bandgap" or policy != "gap_window" or len(ranks) <= 2:
        return midgap, None
    outer = midpoint(min(ranks), max(ranks))
    if outer is None:
        return midgap, None
    if midgap is not None and math.isclose(outer, midgap, rel_tol=1e-9, abs_tol=1e-9):
        return midgap, None
    return outer, midgap
