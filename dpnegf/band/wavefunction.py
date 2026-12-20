"""Selected Bloch eigenstates and atom-resolved Mulliken projections."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
from pathlib import Path

import numpy as np

from dpnegf.band.bandgap_cache import (
    BandGapCacheInspector, _atomic_write_json, _sha256_file, bandgap_result_identity, build_matrix_identity,
    hs_blocks_content_fingerprint, load_hs_blocks,
)
from dpnegf.band.bloch_assembler import BlochMatrixPair
from dpnegf.band.spectrum import _solve_dense, _solve_shift_invert, check_hermitian, eigenpair_errors
from dpnegf.band.wavefunction_output import staged_wavefunctions

log = logging.getLogger(__name__)


def check_recovery_destination(source, results_path, checkpoint=None):
    """Keep the original run configuration, H/S and previous plots read-only."""
    inspector = BandGapCacheInspector(source, checkpoint=checkpoint)
    if results_path is not None:
        destination = Path(results_path).resolve()
        original = inspector.results_dir.resolve()
        if destination == original or original in destination.parents:
            raise ValueError("wavefunction_only requires a separate output directory.")
    return inspector


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _is_triple(row):
    return isinstance(row, list) and len(row) == 3 and all(_finite_number(x) for x in row)


def _is_xyz_array(rows, count):
    return isinstance(rows, list) and len(rows) == count and all(_is_triple(row) for row in rows)


def _validate_cached_bands(result, norbs):
    occupied = result["occupied_bands"]
    electrons = result["n_electrons"]
    ranks = result["band_indices"]
    dimension = sum(norbs)
    if (not norbs or type(result["n_atoms"]) is not int or len(norbs) != result["n_atoms"]
            or min(norbs) < 1 or type(result["n_orbitals"]) is not int
            or dimension != result["n_orbitals"] or type(occupied) is not int
            or not 1 <= occupied < dimension or not _finite_number(electrons)
            or not math.isclose(electrons / 2, occupied, rel_tol=0, abs_tol=1e-8)
            or not isinstance(ranks, list) or occupied not in ranks or occupied + 1 not in ranks
            or any(type(rank) is not int or not 1 <= rank <= dimension for rank in ranks)):
        raise ValueError("Invalid orbital or occupation counts in cached result.")

    axis = result["periodic_axis"]
    grid = result["kpoints_fractional"]
    if (axis is not None and (type(axis) is not int or axis not in range(3))
            or type(result["converged"]) is not bool or not isinstance(grid, list)):
        raise ValueError("Invalid cached periodic axis or bandgap search metadata.")
    for name in ("vbm_k_fractional", "cbm_k_fractional"):
        point = result[name]
        if (not _is_triple(point) or any(x != 0 for i, x in enumerate(point) if i != axis)
                or (axis is not None and not 0 <= point[axis] <= 0.5) or point not in grid):
            raise ValueError(f"Invalid cached band edge {name}.")


def _verify_legacy_bands(inspection):
    """Without a state file the H/S key alone cannot verify filling or band edges."""
    try:
        with np.load(inspection.results_dir / "bands.npz", allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError("Legacy recovery without bandgap_state.json requires valid bands.npz.") from exc
    if (not isinstance(metadata, dict)
            or metadata.get("bandgap_result_identity") != bandgap_result_identity(inspection.bandgap_result)):
        raise ValueError("Legacy band edges or occupation do not match bands.npz.")


def _restore_atoms(result, recorded, structure):
    """Restore the atom ordering for the projected weights, including older file-based runs."""
    from ase import Atoms
    from ase.data import chemical_symbols
    from ase.io import read

    stored = "atomic_numbers" in result or "positions_angstrom" in result
    if stored:
        numbers = result.get("atomic_numbers")
        if (not isinstance(numbers, list) or len(numbers) != result["n_atoms"]
                or any(type(z) is not int or not 1 <= z < len(chemical_symbols) for z in numbers)
                or not _is_xyz_array(result.get("positions_angstrom"), result["n_atoms"])):
            raise ValueError("Invalid cached atomic numbers or positions.")
    pbc = result["pbc"]
    if (not _is_xyz_array(result["cell_angstrom"], 3) or not isinstance(pbc, list)
            or len(pbc) != 3 or any(type(value) is not bool for value in pbc)):
        raise ValueError("Invalid cached cell or PBC.")
    if structure is None and stored:
        atoms = Atoms(numbers=result["atomic_numbers"], positions=result["positions_angstrom"])
    elif isinstance(structure, Atoms):
        atoms = structure.copy()
    else:
        filename = structure or recorded.get("path")
        if not filename or not Path(filename).expanduser().is_file():
            raise ValueError("Cached coordinates are unavailable. Supply the original structure with -stu.")
        path = Path(filename).expanduser()
        if recorded.get("fingerprint") and _sha256_file(path) != recorded["fingerprint"]:
            raise ValueError("Structure fingerprint does not match bandgap_state.json.")
        atoms = read(path)
    if len(atoms) != result["n_atoms"] or atoms.get_chemical_formula() != result["formula"]:
        raise ValueError("Structure does not match the cached atom count or formula.")
    if stored and (not np.array_equal(atoms.numbers, result["atomic_numbers"])
                   or not np.array_equal(atoms.positions, result["positions_angstrom"])):
        raise ValueError("Structure positions or atom ordering do not match gap.json.")
    # The initial calculation may have overridden the input file's PBC or cell length.
    atoms.set_cell(result["cell_angstrom"])
    atoms.set_pbc(result["pbc"])
    axis = result["periodic_axis"]
    axes = np.flatnonzero(atoms.pbc).tolist()
    if (axes != ([] if axis is None else [axis])
            or result["structure_mode"] != ("finite" if axis is None else "periodic")
            or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all()
            or (axis is not None and np.linalg.norm(atoms.cell[axis]) <= 1e-12)):
        raise ValueError("Invalid cached structure or periodic axis.")
    verified = stored or (not isinstance(structure, Atoms) and bool(recorded.get("fingerprint")))
    return atoms, verified


def restore_wavefunction_inputs(inspector, structure, cache_options, solver_options):
    """Verify the saved result and exact H/S contents without loading the model."""
    inspection = inspector.inspect(for_wavefunctions=True, hs_cache_path=cache_options["path"])
    if not inspection.ready:
        raise ValueError("Cannot restore wavefunctions: " + "; ".join(inspection.messages))
    result = inspection.bandgap_result
    cache = result["cache"]
    h, s, norbs, model = load_hs_blocks(inspection.hs_cache_path, expected_key=cache["hs_fingerprint"])
    if build_matrix_identity(hs_blocks_content_fingerprint(h, s), norbs) != result["matrix_identity"]:
        raise ValueError("Cached H/S matrix identity does not match gap.json.")
    _validate_cached_bands(result, norbs)
    if inspection.legacy:
        _verify_legacy_bands(inspection)
    atoms, verified = _restore_atoms(result, inspection.structure_source or {}, structure)
    result.setdefault("basis", model.get("basis"))
    result["bandgap_search_performed"] = False
    result["cache"] = dict(
        cache, hit=True, status="wavefunction_only", path=str(inspection.hs_cache_path.resolve()),
        source_results=str(inspection.results_dir.resolve()), inference_performed=False,
        spectrum_hits=0, spectrum_misses=0, spectrum_migrations=0,
    )
    pair = BlochMatrixPair(h, s, norbs, mode=solver_options["bloch_assembly"])
    return result, atoms, pair, verified


def validate_wavefunction_options(options):
    """Check selectors before inference. Dimension and axis checks need the structure."""
    if options["solver"] not in ("auto", "dense", "shift-invert"):
        raise ValueError("wavefunction_options.solver must be auto, dense or shift-invert.")
    if options["projection"] != "mulliken":
        raise ValueError("Only mulliken wavefunction projection is supported.")
    tol = options["degeneracy_tol"]
    if isinstance(tol, bool) or not math.isfinite(tol) or tol < 0:
        raise ValueError("degeneracy_tol must be finite and nonnegative.")
    plots = options["plot_types"]
    if not plots or any(item not in ("atomic", "axial") for item in plots):
        raise ValueError("plot_types must contain atomic and/or axial.")
    if not options["bands"] or not options["kpoints"]:
        raise ValueError("Wavefunction bands and kpoints must be nonempty.")
    for band in options["bands"]:
        if type(band) is int and band > 0:
            continue
        if not isinstance(band, str) or not re.fullmatch(r"VB(-[0-9]+)?|CB(\+[0-9]+)?", band):
            raise ValueError(f"Invalid wavefunction band {band!r}. Use VB-1, VB, CB, CB+1 or a positive index.")
    for point in options["kpoints"]:
        if point in ("VBM", "CBM", "GAMMA", "ZONE_BOUNDARY"):
            continue
        if not _is_triple(point) or any(abs(x) > 0.5 for x in point):
            raise ValueError(f"Invalid wavefunction kpoint {point!r}. Expected a fractional triple in [-0.5, 0.5].")


def resolve_bands(bands, occupied, dimension):
    ranks = set()
    for band in bands:
        if isinstance(band, str):
            base = occupied if band.startswith("VB") else occupied + 1
            rank = base + int(band[2:] or 0)
        else:
            rank = band
        if not 1 <= rank <= dimension:
            raise ValueError(f"Wavefunction band {band} is outside the spectrum 1..{dimension}.")
        ranks.add(rank)
    return sorted(ranks)


def resolve_kpoints(points, axis, result):
    resolved = []
    for point in points:
        if point in ("VBM", "CBM"):
            point = result[point.lower() + "_k_fractional"]
        elif point == "GAMMA":
            point = [0.0] * 3
        elif point == "ZONE_BOUNDARY":
            if axis is None:
                raise ValueError("ZONE_BOUNDARY requires a periodic structure.")
            point = [0.0] * 3
            point[axis] = 0.5
        if any(x != 0 for i, x in enumerate(point) if i != axis):
            raise ValueError("Wavefunction kpoints must vanish along nonperiodic directions.")
        point = [float(x) for x in point]
        if point not in resolved:
            resolved.append(point)
    return resolved


def _solve_groups(h, s, requested, options, solver_options, shift_hint):
    """Probe both sides of each requested group until its boundaries are known."""
    n = h.shape[0]
    method = options["solver"]
    if method == "auto":
        method = "dense" if n <= solver_options["dense_limit"] else "shift-invert"
    # Two guards can certify an edge doublet without a second factorization.
    radius = 2 if n >= len(requested) + 6 else 1
    while True:
        first = max(1, requested[0] - radius)
        last = min(n, requested[-1] + radius)
        ranks = list(range(first, last + 1))
        if method == "dense":
            energies, vectors = _solve_dense(h, s, ranks, return_vectors=True)
            used = "dense"
        else:
            energies, vectors, used = _solve_shift_invert(
                h, s, ranks, solver_options, shift_hint=shift_hint, return_vectors=True,
            )
        cuts = np.flatnonzero(np.diff(energies) > options["degeneracy_tol"]) + 1
        groups = [g for g in np.split(np.asarray(ranks), cuts)
                  if any(g[0] <= r <= g[-1] for r in requested)]
        if (first == 1 or groups[0][0] > first) and (last == n or groups[-1][-1] < last):
            selected = np.concatenate(groups)
            indices = selected - first
            return (selected, energies[indices], vectors[:, indices], used,
                    [g.tolist() for g in groups if len(g) > 1])
        radius *= 2


def project_states(h, s, energies, coefficients, atom_norbs):
    """Validate generalized eigenpairs and sum signed orbital weights by atom."""
    sc = s @ coefficients
    residuals, orth_error = eigenpair_errors(energies, coefficients, h @ coefficients, sc)
    if (not np.isfinite(residuals).all() or not math.isfinite(orth_error)
            or residuals.max() > 1e-8 or orth_error > 1e-7):
        raise RuntimeError(f"Invalid eigenstates: residual={residuals.max():.3e}, S error={orth_error:.3e}")
    orbital = (coefficients.conj() * sc).real
    offsets = np.cumsum([0, *atom_norbs[:-1]])
    weights = np.add.reduceat(orbital, offsets, axis=0)
    if not np.allclose(weights.sum(axis=0), 1, rtol=0, atol=1e-7):
        raise RuntimeError("Mulliken weights do not sum to one.")
    return weights, residuals, orth_error


def _save_point(path, data, metadata, options):
    path.mkdir(parents=True, exist_ok=True)
    arrays = dict(data)
    if not options["save_coefficients"]:
        arrays.pop("coefficients")
    np.savez_compressed(path / "eigenstates.npz", **arrays, metadata=json.dumps(metadata))
    with (path / "atomic_weights.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["atom_index", "atomic_number", "x_A", "y_A", "z_A",
                         *(f"band_{i}" for i in data["band_indices"])])
        for i, number in enumerate(data["atomic_numbers"]):
            writer.writerow([i, number, *data["positions"][i], *data["atomic_weights"][i]])
    if options["plot"]:
        from dpnegf.band.wavefunction_plot import plot_wavefunctions

        plot_wavefunctions(path, data, metadata, options)


def compute_wavefunctions(pair, atoms, result, options, solver_options, path=None):
    """Keep extra points independent of gap search, energy caches and mass fits."""
    if path is None:
        return _compute_points(pair, atoms, result, options, solver_options, None)
    with staged_wavefunctions(path) as stage:
        return _compute_points(pair, atoms, result, options, solver_options, stage)


def _compute_points(pair, atoms, result, options, solver_options, path):
    requested = resolve_bands(options["bands"], result["occupied_bands"], pair.dimension)
    axis = result["periodic_axis"]
    points = resolve_kpoints(options["kpoints"], axis, result)
    if options["plot"] and axis is None and "atomic" not in options["plot_types"]:
        raise ValueError("An axial plot requires a periodic structure.")
    common = {
        "matrix_identity": result["matrix_identity"], "projection": options["projection"],
        "requested_band_indices": requested, "degeneracy_tol_eV": options["degeneracy_tol"],
        "basis": result["basis"], "periodic_axis": axis,
    }
    manifest = dict(common, points=[])
    if result.get("cache", {}).get("status") == "wavefunction_only":
        manifest["source_results"] = result["cache"]["source_results"]
        manifest["hs_fingerprint"] = result["cache"]["hs_fingerprint"]
    states = []
    for i, point in enumerate(points):
        h, s = pair.assemble(point)
        check_hermitian(h, "H")
        check_hermitian(s, "S")
        # A previously computed spectrum can seed the shift, never replace eigenvectors.
        hint = solver_options["energy_shift"]
        for spectrum in result.get("k_spectra", []):
            if spectrum["k_fractional"] == point and hint is None:
                levels = dict(zip(spectrum["band_indices"], spectrum["eigenvalues_eV"]))
                if requested[0] in levels and requested[-1] in levels and len(requested) > 1:
                    hint = 0.5 * (levels[requested[0]] + levels[requested[-1]])
                break
        ranks, energies, vectors, solver, groups = _solve_groups(
            h, s, requested, options, solver_options, hint,
        )
        weights, residuals, orth_error = project_states(h, s, energies, vectors, pair.atom_norbs)
        entry = {
            "kpoint_fractional": point, "band_indices": ranks.tolist(),
            "eigenvalues_eV": energies.tolist(), "solver": solver,
            "degenerate_groups": groups, "orthogonality_error": orth_error,
            "residuals": residuals.tolist(),
        }
        data = dict(
            kpoint_fractional=np.asarray(point), band_indices=ranks, eigenvalues_eV=energies,
            coefficients=vectors, atomic_weights=weights, residuals=residuals,
            atom_norbs=np.asarray(pair.atom_norbs), positions=atoms.positions,
            atomic_numbers=atoms.numbers, cell=np.asarray(atoms.cell), pbc=atoms.pbc,
        )
        if path is not None:
            entry["directory"] = f"k{i:03d}"
            _save_point(path / entry["directory"], data, {**common, **entry}, options)
        else:
            states.append(data)
        manifest["points"].append(entry)
        log.info("Wavefunctions at k=%s: bands %s, solver %s, degenerate groups %s.",
                 point, ranks.tolist(), solver, groups)
    if path is not None:
        _atomic_write_json(path / "manifest.json", manifest)
    return manifest, states
