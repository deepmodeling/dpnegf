"""Explicit migration of early cal_bandgap cache directories."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from dpnegf.band.bandgap_cache import (
    BandGapEvaluationSession,
    _json_fingerprint,
    _save_cached_spectrum,
    _spectrum_identity,
    build_matrix_identity,
    hs_blocks_content_fingerprint,
    load_hs_blocks,
)
from dpnegf.band.inertia_backend import resolve_inertia_backend
from dpnegf.band.solver_utils import normalize_solver_options


log = logging.getLogger(__name__)

_LEGACY_SOLVER_KEYS = (
    "method", "backend", "dense_limit", "edge_tol", "energy_bounds", "energy_shift",
)


def legacy_results_directory(path):
    path = Path(path).expanduser()
    if path.is_file():
        return path.parent
    if path.name == "results" or (path / "gap.json").is_file() or (path / "hs_blocks.npz").is_file():
        return path
    return path / "results"


def legacy_spectrum_identity(kpoint, ranks, occupied, hs_cache_key, solver_options):
    normalized = normalize_solver_options(solver_options)
    options = {key: normalized[key] for key in _LEGACY_SOLVER_KEYS}
    return _json_fingerprint({
        "cache_version": 2,
        "algorithm_version": "realspace-blocks-v3",
        "hs_cache_key": hs_cache_key,
        "kpoint_fractional": np.asarray(kpoint, dtype=float).round(12).tolist(),
        "occupied_bands": int(occupied),
        "band_indices": list(map(int, ranks)),
        "solver_options": options,
    })


def validate_legacy_structure(gap, atoms, atom_norbs, mode, axis):
    if mode != "periodic" or gap.get("structure_mode") != "periodic":
        raise ValueError("Legacy effective-mass-only recovery requires a periodic bandgap result.")
    if atoms.get_chemical_formula() != gap.get("formula"):
        raise ValueError("The input structure formula does not match the legacy bandgap result.")
    if len(atoms) != len(atom_norbs):
        raise ValueError("The input structure and legacy H/S atom counts differ.")
    if not np.allclose(np.asarray(atoms.cell, dtype=float), gap["cell_angstrom"], rtol=0.0, atol=1e-8):
        raise ValueError("The input structure cell does not match the legacy bandgap result.")
    if not np.array_equal(np.asarray(atoms.pbc, dtype=bool), gap["pbc"]):
        raise ValueError("The input structure PBC does not match the legacy bandgap result.")
    if int(axis) != int(gap["periodic_axis"]):
        raise ValueError("The input periodic axis does not match the legacy bandgap result.")


def _validate_bandgap(gap, kpoints, ranks, energies):
    occupied = int(gap["occupied_bands"])
    ranks = list(map(int, ranks))
    if ranks != list(map(int, gap["band_indices"])):
        raise ValueError("Legacy bands.npz and gap.json use different band indices.")
    valence_index = ranks.index(occupied)
    conduction_index = ranks.index(occupied + 1)
    vbm_index = int(np.argmax(energies[:, valence_index]))
    cbm_index = int(np.argmin(energies[:, conduction_index]))
    axis = int(gap["periodic_axis"])
    checks = (
        (energies[vbm_index, valence_index], gap["vbm_eV"], "VBM energy"),
        (energies[cbm_index, conduction_index], gap["cbm_eV"], "CBM energy"),
        (
            energies[cbm_index, conduction_index] - energies[vbm_index, valence_index],
            gap["signed_gap_eV"], "signed gap",
        ),
        (kpoints[vbm_index, axis], gap["vbm_k_fractional"][axis], "VBM position"),
        (kpoints[cbm_index, axis], gap["cbm_k_fractional"][axis], "CBM position"),
    )
    for actual, recorded, label in checks:
        if not np.isclose(actual, recorded, rtol=0.0, atol=1e-10):
            raise ValueError(f"Legacy bands.npz and gap.json disagree about the {label}.")


def _load_legacy_spectrum(path, expected_identity, ranks, values, allowances):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        cached_ranks = np.asarray(archive["band_indices"], dtype=int)
        cached_values = np.asarray(archive["eigenvalues_eV"], dtype=float)
        cached_allowances = np.asarray(archive["band_allowances_eV"], dtype=float)
    if metadata.get("identity") != expected_identity:
        raise ValueError(f"Legacy spectrum metadata identity mismatch: {path}")
    if not np.array_equal(cached_ranks, ranks):
        raise ValueError(f"Legacy spectrum band indices differ from bands.npz: {path}")
    if not np.array_equal(cached_values, values) or not np.array_equal(cached_allowances, allowances):
        raise ValueError(f"Legacy spectrum energies or allowances differ from bands.npz: {path}")
    return metadata


def _verify_band_edges(session, gap, evaluations):
    axis = int(gap["periodic_axis"])
    coordinates = {
        float(gap[label][axis])
        for label in ("vbm_k_fractional", "cbm_k_fractional")
    }
    max_difference = 0.0
    for coordinate in sorted(coordinates):
        key = float(round(coordinate, 12))
        kpoint = np.zeros(3, dtype=float)
        kpoint[axis] = key
        spectrum, _, _, _ = session._solve(kpoint)
        cached = evaluations[key]["spectrum"]
        for rank in gap["band_indices"]:
            old_energy, old_allowance = cached[rank]
            new_energy, new_allowance = spectrum[rank]
            difference = abs(new_energy - old_energy)
            tolerance = max(2e-6, old_allowance + new_allowance + 1e-8)
            if difference > tolerance:
                raise ValueError(
                    "Legacy band-edge verification failed at "
                    f"k={coordinate:.12g}, band {rank}: |delta E|={difference:.6g} eV "
                    f"exceeds {tolerance:.6g} eV."
                )
            max_difference = max(max_difference, difference)
    return {
        "performed": True,
        "global_search_performed": False,
        "kpoints_checked": len(coordinates),
        "max_energy_difference_eV": float(max_difference),
    }


def migrate_legacy_bandgap_cache(
    legacy_path, results_path, task_options, *, atoms, mode, axis,
    reuse_spectra=True, verify_band_edges=True,
):
    source = legacy_results_directory(legacy_path).resolve()
    destination = Path(results_path).resolve()
    if source == destination:
        raise ValueError("Legacy recovery must write to a separate output directory.")
    if (destination / "gap.json").exists():
        raise ValueError("The legacy recovery destination already contains gap.json.")
    gap_path = source / "gap.json"
    hs_path = source / "hs_blocks.npz"
    bands_path = source / "bands.npz"
    required = {
        "gap.json": gap_path,
        "hs_blocks.npz": hs_path,
        "bands.npz": bands_path,
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        message = (
            f"Legacy cache directory {source} is missing required files: "
            + ", ".join(missing)
            + ". Expected gap.json, hs_blocks.npz, and bands.npz."
        )
        log.error(message)
        raise ValueError(message)
    gap = json.loads(gap_path.read_text(encoding="utf-8"))
    if not gap.get("converged") or gap.get("gap_status") != "positive_gap":
        raise ValueError("Legacy effective-mass recovery requires a converged positive bandgap.")
    hs_key = gap["cache"]["hs_fingerprint"]
    h_blocks, s_blocks, atom_norbs, _ = load_hs_blocks(hs_path, expected_key=hs_key)
    validate_legacy_structure(gap, atoms, atom_norbs, mode, axis)
    if int(sum(atom_norbs)) != int(gap["n_orbitals"]):
        raise ValueError("Legacy H/S orbital count does not match gap.json.")

    options = normalize_solver_options(task_options.get("solver_options") or {})
    dimension = int(sum(atom_norbs))
    method = options["method"]
    if method == "auto":
        method = "dense" if dimension <= options["dense_limit"] else "inertia"
    if method == "dense" and reuse_spectra:
        raise ValueError(
            "Legacy Dense spectra predate the unified Bloch assembly and cannot be migrated; "
            "set cache_options.reuse_spectra=false."
        )
    plan = resolve_inertia_backend(
        dimension=dimension, method=method, solver_options=options,
    )
    content = hs_blocks_content_fingerprint(h_blocks, s_blocks)
    matrix_identity = build_matrix_identity(content, atom_norbs)

    with np.load(bands_path, allow_pickle=False) as archive:
        kpoints = np.asarray(archive["kpoints_fractional"], dtype=float)
        ranks = np.asarray(archive["band_indices"], dtype=int)
        energies = np.asarray(archive["eigenvalues_eV"], dtype=float)
        allowances = np.asarray(archive["eigenvalue_allowances_eV"], dtype=float)
    if kpoints.ndim != 2 or kpoints.shape[1] != 3 or energies.shape != allowances.shape:
        raise ValueError("Legacy bands.npz has invalid array shapes.")
    if energies.shape != (len(kpoints), len(ranks)):
        raise ValueError("Legacy bands.npz has inconsistent k-point, energy, and rank counts.")
    _validate_bandgap(gap, kpoints, ranks, energies)

    source_spectra = source / "hs_blocks_spectra"
    if reuse_spectra and not source_spectra.is_dir():
        message = (
            f"Legacy spectrum reuse was requested, but {source_spectra} does not exist. "
            "Provide the legacy per-k spectrum directory or set cache_options.reuse_spectra=false."
        )
        log.error(message)
        raise ValueError(message)

    destination.mkdir(parents=True, exist_ok=True)
    destination_hs = destination / "hs_blocks.npz"
    shutil.copy2(hs_path, destination_hs)
    spectra_dir = destination / "hs_blocks_spectra"
    spectra_dir.mkdir(exist_ok=True)
    occupied = int(gap["occupied_bands"])
    evaluations = {}
    migrated = 0
    missing = 0
    for kpoint, values, errors in zip(kpoints, energies, allowances):
        key = float(round(kpoint[int(axis)], 12))
        spectrum = {
            int(rank): (float(value), float(allowance))
            for rank, value, allowance in zip(ranks, values, errors)
        }
        evaluations[key] = {"spectrum": spectrum, "allowance": float(np.max(errors))}
        if not reuse_spectra:
            continue
        old_identity = legacy_spectrum_identity(
            kpoint, ranks, occupied, hs_key, options,
        )
        old_path = source_spectra / f"{old_identity}.npz"
        if not old_path.is_file():
            missing += 1
            continue
        metadata = _load_legacy_spectrum(old_path, old_identity, ranks, values, errors)
        new_identity = _spectrum_identity(
            kpoint, ranks, occupied, hs_key, options,
            matrix_identity=matrix_identity, resolved_method=method,
            selected_backend=plan.selected,
        )
        _save_cached_spectrum(
            spectra_dir / f"{new_identity}.npz", new_identity,
            spectrum, ranks, metadata["allowance_eV"], metadata["solver"],
            metadata["inertia_probes"], matrix_identity=matrix_identity,
            solver_options=options, resolved_method=method,
            selected_backend=plan.selected,
            actual_inertia_backend="superlu" if method != "dense" else None,
        )
        migrated += 1
    if reuse_spectra and migrated == 0:
        raise ValueError(
            "No legacy spectra matched the supplied solver_options and bands.npz; "
            "check the original solver configuration or set reuse_spectra=false."
        )

    gap["matrix_identity"] = matrix_identity
    gap["bandgap_search_performed"] = False
    gap["cache"] = dict(gap.get("cache") or {})
    gap["cache"].update({
        "hit": True,
        "status": "legacy_migrated",
        "path": str(destination_hs),
        "content_hit": False,
        "inference_performed": False,
        "legacy_hs_fingerprints": [],
        "spectrum_hits": 0,
        "spectrum_misses": 0,
        "spectrum_migrations": int(migrated),
        "legacy_migration": {
            "source": str(source),
            "bandgap_rows": int(len(kpoints)),
            "spectra_migrated": int(migrated),
            "spectra_missing": int(missing),
            "reuse_spectra": bool(reuse_spectra),
        },
    })
    session = BandGapEvaluationSession(
        gap, task_options, destination_hs, spectra_dir,
    )
    gap["spectrum_source"] = session.spectrum_source
    if verify_band_edges:
        gap["band_edge_verification"] = _verify_band_edges(session, gap, evaluations)
    else:
        gap["band_edge_verification"] = {
            "performed": False,
            "global_search_performed": False,
            "kpoints_checked": 0,
            "max_energy_difference_eV": None,
        }
    gap["solver_statistics"] = session.runtime.statistics()
    gap["solver_statistics"]["cached_inertia_backends"] = (
        ["superlu"] if migrated and method != "dense" else []
    )
    gap["spectrum_reusable"] = gap["solver_statistics"]["spectrum_reusable"]
    gap["warnings"] = list(gap.get("warnings") or [])
    gap["warnings"].append(
        "Bandgap convergence and global extrema were inherited from the explicitly selected legacy result."
    )
    gap["k_spectra"] = [
        {
            "k_fractional": list(map(float, kpoint)),
            "band_indices": list(map(int, ranks)),
            "eigenvalues_eV": list(map(float, values)),
            "band_allowances_eV": list(map(float, errors)),
            "numerical_allowance_eV": float(np.max(errors)),
            "numerical_allowance_type": "legacy_preserved",
            "solver": "legacy_migrated",
            "inertia_probes": 0,
        }
        for kpoint, values, errors in zip(kpoints, energies, allowances)
    ]
    return gap, evaluations
