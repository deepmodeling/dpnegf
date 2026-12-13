"""Explicit, provenance-aware migration of historical bandgap caches."""

from __future__ import annotations

import copy
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from dpnegf.band.bandgap_cache import (
    _LEGACY_MIGRATION_VERSION,
    _SPECTRUM_CACHE_VERSION,
    BandGapEvaluationSession,
    _json_fingerprint,
    _load_cached_spectrum,
    _sha256_file,
    _spectrum_identity,
    bandgap_result_identity,
    build_matrix_identity,
    hs_blocks_content_fingerprint,
    load_hs_blocks,
)
from dpnegf.band.inertia_backend import resolve_inertia_backend
from dpnegf.band.solver_utils import (
    build_spectrum_source,
    normalize_solver_options,
    stable_fingerprint,
)


log = logging.getLogger(__name__)

_MIGRATION_VERSION = _LEGACY_MIGRATION_VERSION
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


def build_migration_identity(
    *, source_path, source_gap_hash, source_matrix_identity, source_bands_hash,
    source_spectra_manifest_hash, solver_options, resolved_method, selected_backend,
    reuse_spectra, verify_band_edges, occupied_bands, band_indices, structure_identity,
):
    return stable_fingerprint({
        "migration_version": _MIGRATION_VERSION,
        "source_path": str(Path(source_path).resolve()),
        "source_gap_hash": source_gap_hash,
        "source_matrix_identity": source_matrix_identity,
        "source_bands_hash": source_bands_hash,
        "source_spectra_manifest_hash": source_spectra_manifest_hash,
        "solver_options": normalize_solver_options(solver_options),
        "resolved_method": resolved_method,
        "selected_backend": selected_backend,
        "reuse_spectra": bool(reuse_spectra),
        "verify_band_edges": bool(verify_band_edges),
        "occupied_bands": int(occupied_bands),
        "band_indices": [int(value) for value in band_indices],
        "structure_identity": structure_identity,
    })


def classify_legacy_spectrum_trust(
    *, reuse_spectra, recorded_matrix_identity, actual_matrix_identity,
    source_spectrum_version, source_spectrum_reusable,
):
    if (
        recorded_matrix_identity is not None
        and recorded_matrix_identity != actual_matrix_identity
    ):
        raise ValueError("Legacy matrix identity does not match the actual H/S matrices.")
    if not reuse_spectra:
        return "local_recompute"
    if recorded_matrix_identity is None:
        return "local_recompute"
    if source_spectrum_reusable is not True:
        return "local_recompute"
    if source_spectrum_version != _SPECTRUM_CACHE_VERSION:
        return "local_recompute"
    return "verified_reuse"


def _validate_bandgap(gap, kpoints, ranks, energies):
    occupied = int(gap["occupied_bands"])
    if list(map(int, ranks)) != list(map(int, gap["band_indices"])):
        raise ValueError("Legacy bands.npz and gap.json use different band indices.")
    valence_index = list(ranks).index(occupied)
    conduction_index = list(ranks).index(occupied + 1)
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


def _source_structure_identity(atoms, atom_norbs, mode, axis):
    return stable_fingerprint({
        "version": "legacy-structure-v1",
        "symbols": list(atoms.get_chemical_symbols()),
        "positions_angstrom": np.asarray(atoms.positions, dtype=float).tolist(),
        "cell_angstrom": np.asarray(atoms.cell, dtype=float).tolist(),
        "pbc": np.asarray(atoms.pbc, dtype=bool).tolist(),
        "atom_norbs": [int(value) for value in atom_norbs],
        "structure_mode": mode,
        "periodic_axis": int(axis),
    })


def _current_verified_records(
    gap, bands_path, spectra_dir, options, matrix_identity, method, backend,
    hs_content, atom_norbs,
):
    with np.load(bands_path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        kpoints = np.asarray(archive["kpoints_fractional"], dtype=float)
        ranks = np.asarray(archive["band_indices"], dtype=int)
        energies = np.asarray(archive["eigenvalues_eV"], dtype=float)
        allowances = np.asarray(archive["eigenvalue_allowances_eV"], dtype=float)
    if (
        metadata.get("schema_version") != 2
        or metadata.get("bandgap_result_identity") != bandgap_result_identity(gap)
        or metadata.get("spectrum_reusable") is not True
    ):
        raise ValueError("bands.npz lacks current verified numerical-source metadata.")
    cache = gap.get("cache") or {}
    isolated = bool(
        cache.get("content_hit") or cache.get("migrated_from_hs_fingerprint")
        or cache.get("legacy_hs_fingerprints")
    )
    expected_source = build_spectrum_source(
        hs_content_fingerprint=hs_content,
        solver_options=options,
        occupied_bands=gap["occupied_bands"],
        band_indices=ranks,
        atom_norbs=atom_norbs,
        resolved_method=method,
        resolved_backend=backend,
        five_point_isolated=isolated,
    )
    if metadata.get("spectrum_source") != expected_source:
        raise ValueError("bands.npz was generated by a different numerical spectrum source.")
    if (
        kpoints.ndim != 2 or kpoints.shape[1] != 3
        or energies.shape != (len(kpoints), len(ranks))
        or allowances.shape != energies.shape
        or not np.all(np.isfinite(kpoints))
        or not np.all(np.isfinite(energies))
        or not np.all(np.isfinite(allowances))
        or not np.all(allowances >= 0.0)
    ):
        raise ValueError("Legacy bands.npz has invalid or non-finite arrays.")
    _validate_bandgap(gap, kpoints, ranks, energies)
    records = []
    missing = 0
    rejected = 0
    occupied = int(gap["occupied_bands"])
    for kpoint in kpoints:
        identity = _spectrum_identity(
            kpoint, ranks, occupied, cache["hs_fingerprint"], options,
            matrix_identity=matrix_identity, resolved_method=method,
            selected_backend=backend,
        )
        path = spectra_dir / f"{identity}.npz"
        if not path.is_file():
            missing += 1
            continue
        cached_metadata = {}
        loaded = _load_cached_spectrum(
            path, identity, ranks, matrix_identity=matrix_identity,
            metadata_out=cached_metadata, solver_options=options,
            resolved_method=method, selected_backend=backend,
        )
        if loaded is None:
            rejected += 1
            continue
        spectrum, allowance, solver, probes = loaded
        records.append({
            "kpoint": np.asarray(kpoint, dtype=float).round(12),
            "ranks": np.asarray(ranks, dtype=int),
            "spectrum": spectrum,
            "allowance": allowance,
            "solver": solver,
            "probes": probes,
            "metadata": cached_metadata,
            "source_path": path,
            "identity": identity,
        })
    return records, missing, rejected


def prepare_legacy_migration(
    legacy_path, task_options, *, atoms, mode, axis,
    reuse_spectra=True, verify_band_edges=True,
):
    source = legacy_results_directory(legacy_path).resolve()
    gap_path = source / "gap.json"
    hs_path = source / "hs_blocks.npz"
    required = {"gap.json": gap_path, "hs_blocks.npz": hs_path}
    missing_files = [str(path) for path in required.values() if not path.is_file()]
    if missing_files:
        message = (
            f"Legacy cache directory {source} is missing required files: "
            + ", ".join(missing_files) + ". Expected gap.json and hs_blocks.npz."
        )
        log.error(message)
        raise ValueError(message)
    try:
        gap = json.loads(gap_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read legacy gap.json {gap_path}: {exc}") from exc
    if not gap.get("converged") or gap.get("gap_status") != "positive_gap":
        raise ValueError("Legacy effective-mass recovery requires a converged positive bandgap.")
    hs_key = (gap.get("cache") or {})["hs_fingerprint"]
    h_blocks, s_blocks, atom_norbs, _ = load_hs_blocks(hs_path, expected_key=hs_key)
    validate_legacy_structure(gap, atoms, atom_norbs, mode, axis)
    if int(sum(atom_norbs)) != int(gap["n_orbitals"]):
        raise ValueError("Legacy H/S orbital count does not match gap.json.")
    content = hs_blocks_content_fingerprint(h_blocks, s_blocks)
    matrix_identity = build_matrix_identity(content, atom_norbs)
    recorded_matrix_identity = gap.get("matrix_identity")
    identities = [("gap.json", recorded_matrix_identity)]
    state_path = source / "bandgap_state.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read legacy bandgap state {state_path}: {exc}") from exc
        identities.append(("bandgap_state.json", state.get("matrix_identity")))
    for label, recorded in identities:
        if recorded is not None and recorded != matrix_identity:
            raise ValueError(
                f"Legacy matrix identity in {label} does not match the actual H/S matrices."
            )

    options = normalize_solver_options(task_options.get("solver_options") or {})
    dimension = int(sum(atom_norbs))
    method = options["method"]
    if method == "auto":
        method = "dense" if dimension <= options["dense_limit"] else "inertia"
    plan = resolve_inertia_backend(dimension=dimension, method=method, solver_options=options)
    ranks = [int(value) for value in gap["band_indices"]]
    occupied = int(gap["occupied_bands"])
    source_matrix_verified = recorded_matrix_identity is not None
    strategy = "local_recompute"
    reason = "reuse_disabled" if not reuse_spectra else "missing_historical_matrix_identity"
    records = []
    missing = 0
    rejected = 0
    bands_path = source / "bands.npz"
    spectra_dir = source / "hs_blocks_spectra"
    if reuse_spectra and not source_matrix_verified:
        for optional_path in (bands_path, spectra_dir):
            if not optional_path.exists():
                log.warning(
                    "Legacy optional spectrum source %s is unavailable; local "
                    "recomputation will proceed from H/S and band-edge coordinates.",
                    optional_path,
                )
        rejected = len(list(spectra_dir.glob("*.npz"))) if spectra_dir.is_dir() else 0
        log.warning(
            "Historical H/S and band-edge coordinates loaded. Legacy spectra lack a "
            "verifiable matrix identity; only required local spectra will be recomputed."
        )
    elif reuse_spectra and (not bands_path.is_file() or not spectra_dir.is_dir()):
        missing_path = bands_path if not bands_path.is_file() else spectra_dir
        reason = "historical_spectra_unavailable"
        log.warning(
            "Legacy spectrum source %s is unavailable. Historical H/S and band-edge "
            "coordinates will be used for local recomputation.", missing_path,
        )
    elif reuse_spectra:
        try:
            records, missing, rejected = _current_verified_records(
                gap, bands_path, spectra_dir, options, matrix_identity,
                method, plan.selected, content, atom_norbs,
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            records = []
            reason = "invalid_or_unverified_spectra"
            log.warning(
                "Legacy spectra could not be verified against the current H/S and solver "
                "configuration: %s. Only required local spectra will be recomputed.", exc,
            )
        if records:
            strategy = "verified_reuse"
            reason = None
        elif reason == "missing_historical_matrix_identity":
            reason = "no_verified_compatible_spectra"

    imported_manifest = [
        {"identity": record["identity"], "sha256": _sha256_file(record["source_path"])}
        for record in records
    ]
    source_bands_hash = _sha256_file(bands_path) if records else None
    manifest_hash = stable_fingerprint(imported_manifest) if records else None
    structure_identity = _source_structure_identity(atoms, atom_norbs, mode, axis)
    migration_identity = build_migration_identity(
        source_path=source,
        source_gap_hash=_sha256_file(gap_path),
        source_matrix_identity=matrix_identity,
        source_bands_hash=source_bands_hash,
        source_spectra_manifest_hash=manifest_hash,
        solver_options=options,
        resolved_method=method,
        selected_backend=plan.selected,
        reuse_spectra=reuse_spectra,
        verify_band_edges=verify_band_edges,
        occupied_bands=occupied,
        band_indices=ranks,
        structure_identity=structure_identity,
    )
    migration = {
        "migration_version": _MIGRATION_VERSION,
        "migration_identity": migration_identity,
        "source": str(source),
        "strategy": strategy,
        "reuse_requested": bool(reuse_spectra),
        "verify_band_edges": bool(verify_band_edges),
        "source_matrix_identity": matrix_identity,
        "source_matrix_verified": bool(source_matrix_verified),
        "source_gap_sha256": _sha256_file(gap_path),
        "source_bands_sha256": source_bands_hash,
        "source_spectra_manifest_sha256": manifest_hash,
        "structure_identity": structure_identity,
        "spectra_migrated": len(records),
        "spectra_missing": int(missing),
        "spectra_rejected": int(rejected),
        "reason": reason,
        "edge_scope": "inherited_local",
        "global_extrema_verified": False,
        "bandgap_search_performed": False,
    }
    return {
        "source": source,
        "gap": gap,
        "hs_path": hs_path,
        "matrix_identity": matrix_identity,
        "records": records,
        "migration": migration,
    }


def _verify_band_edges(session, gap):
    axis = int(gap["periodic_axis"])
    checks = {}
    for label, rank in (("vbm", gap["occupied_bands"]), ("cbm", gap["occupied_bands"] + 1)):
        coordinate = float(gap[f"{label}_k_fractional"][axis])
        checks.setdefault(coordinate, []).append((rank, float(gap[f"{label}_eV"])))
    max_difference = 0.0
    solved = 0
    for coordinate in sorted(checks):
        item = session.evaluate(coordinate, source="band_edge_verification")
        solved += int(item.get("source") == "band_edge_verification" and not item.get("cache_metadata"))
        for rank, old_energy in checks[coordinate]:
            new_energy, new_allowance = item["spectrum"][rank]
            difference = abs(new_energy - old_energy)
            old_allowance = float(gap.get("numerical_allowance_eV") or 0.0)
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
        "kpoints_checked": len(checks),
        "max_energy_difference_eV": float(max_difference),
    }


def _trusted_output_records(evaluations, gap, spectrum_source):
    axis = int(gap["periodic_axis"])
    ranks = gap["band_indices"]
    records = []
    for key in sorted(evaluations):
        item = evaluations[key]
        kpoint = [0.0, 0.0, 0.0]
        kpoint[axis] = float(key)
        records.append({
            "k_fractional": kpoint,
            "band_indices": list(map(int, ranks)),
            "eigenvalues_eV": [float(item["spectrum"][rank][0]) for rank in ranks],
            "band_allowances_eV": [float(item["spectrum"][rank][1]) for rank in ranks],
            "numerical_allowance_eV": float(item["allowance"]),
            "numerical_allowance_type": "verified_current_spectrum",
            "solver": item["solver"],
            "inertia_probes": int(item["inertia_probes"]),
            "spectrum_source": spectrum_source,
        })
    return records


def migrate_legacy_bandgap_cache(
    legacy_path, results_path, task_options, *, atoms, mode, axis,
    reuse_spectra=True, verify_band_edges=True, prepared=None,
):
    destination = Path(results_path).resolve()
    prepared = prepared or prepare_legacy_migration(
        legacy_path, task_options, atoms=atoms, mode=mode, axis=axis,
        reuse_spectra=reuse_spectra, verify_band_edges=verify_band_edges,
    )
    source = prepared["source"]
    if source == destination:
        raise ValueError("Legacy recovery must write to a separate output directory.")
    if (destination / "gap.json").exists():
        raise ValueError("The legacy recovery destination already contains gap.json.")
    gap = copy.deepcopy(prepared["gap"])
    matrix_identity = prepared["matrix_identity"]
    migration = prepared["migration"]
    records = prepared["records"]
    destination.mkdir(parents=True, exist_ok=True)
    destination_hs = destination / "hs_blocks.npz"
    shutil.copy2(prepared["hs_path"], destination_hs)
    spectra_dir = destination / "hs_blocks_spectra"
    spectra_dir.mkdir(exist_ok=True)
    evaluations = {}
    axis_index = int(gap["periodic_axis"])
    for record in records:
        shutil.copy2(record["source_path"], spectra_dir / f"{record['identity']}.npz")
        key = float(round(record["kpoint"][axis_index], 12))
        evaluations[key] = {
            "kpoint": record["kpoint"],
            "spectrum": record["spectrum"],
            "allowance": float(record["allowance"]),
            "solver": record["solver"],
            "inertia_probes": int(record["probes"]),
            "source": "legacy_verified",
            "cache_metadata": dict(record["metadata"]),
            "solver_statistics": {},
        }
    gap.update({
        "matrix_identity": matrix_identity,
        "bandgap_search_performed": False,
        "edge_scope": "inherited_local",
        "global_extrema_verified": False,
    })
    gap["cache"] = dict(gap.get("cache") or {})
    gap["cache"].update({
        "hit": True,
        "status": "legacy_migrated",
        "path": str(destination_hs),
        "content_hit": False,
        "inference_performed": False,
        "legacy_hs_fingerprints": [],
        "migrated_from_hs_fingerprint": None,
        "spectrum_hits": 0,
        "spectrum_misses": 0,
        "spectrum_migrations": len(records),
        "legacy_migration": migration,
    })
    session = BandGapEvaluationSession(gap, task_options, destination_hs, spectra_dir)
    session._evaluations.update(evaluations)
    gap["spectrum_source"] = session.spectrum_source
    if verify_band_edges:
        gap["band_edge_verification"] = _verify_band_edges(session, gap)
    else:
        gap["band_edge_verification"] = {
            "performed": False,
            "global_search_performed": False,
            "kpoints_checked": 0,
            "max_energy_difference_eV": None,
        }
    evaluations = session._evaluations
    gap["solver_statistics"] = session.runtime.statistics()
    gap["solver_statistics"]["cached_inertia_backends"] = sorted({
        record["metadata"].get("actual_inertia_backend")
        for record in records if record["metadata"].get("actual_inertia_backend") is not None
    })
    gap["solver_statistics"]["cached_selected_inertia_backends"] = sorted({
        record["metadata"].get("selected_inertia_backend")
        for record in records if record["metadata"].get("selected_inertia_backend") is not None
    })
    gap["spectrum_reusable"] = gap["solver_statistics"]["spectrum_reusable"]
    gap["cache"]["spectrum_hits"] = int(session.cache_counts["hits"])
    gap["cache"]["spectrum_misses"] = int(session.cache_counts["misses"])
    migration["trusted_seed_pool_available"] = bool(evaluations)
    gap["kpoints_fractional"] = [
        [float(key) if index == axis_index else 0.0 for index in range(3)]
        for key in sorted(evaluations)
    ]
    gap["k_spectra"] = _trusted_output_records(evaluations, gap, session.spectrum_source)
    gap["solver"] = sorted({item["solver"] for item in evaluations.values()})
    gap["warnings"] = list(gap.get("warnings") or [])
    gap["warnings"].append(
        "The effective masses were evaluated near the band-edge coordinates inherited "
        "from a historical bandgap result. The current Hamiltonian has not undergone a "
        "new global band-edge search. Local convergence does not establish that these "
        "coordinates remain the global VBM or CBM."
    )
    if migration["strategy"] == "local_recompute":
        gap["warnings"].append(
            "Unverified historical spectra were excluded from the current spectrum and "
            "effective-mass sampling pools."
        )
    return gap, evaluations
