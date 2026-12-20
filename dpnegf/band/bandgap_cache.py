"""Cache inspection and spectrum restoration for band-gap calculations."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from dpnegf.band.bloch_assembler import BlochMatrixPair
from dpnegf.band.inertia_backend import InertiaBackendRuntime, resolve_inertia_backend
from dpnegf.band.solver_utils import (
    DENSE_ASSEMBLY_VERSION, build_spectrum_source, choose_hints,
    normalize_solver_options,
)
from dpnegf.band.spectrum import (
    _solve_dense,
    _solve_inertia,
    _solve_shift_invert,
    check_hermitian,
)

log = logging.getLogger(__name__)

_CACHE_VERSION = 2
_SPECTRUM_CACHE_VERSION = 5
_LEGACY_MIGRATION_VERSION = 2
_ALGORITHM_VERSION = "realspace-blocks-v3"
_BANDGAP_STATE_VERSION = 1
_HS_CACHE_ABS_TOL = 5e-5


def _json_fingerprint(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload) -> None:
    """Write JSON without exposing a partially written state file.

    Args:
        path (pathlib.Path): Destination file.
        payload: JSON-serializable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, default=str)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def bandgap_result_identity(result) -> str:
    """Fingerprint the physical bandgap inputs used by effective mass.

    Args:
        result (dict): Bandgap result dictionary.

    Returns:
        str: Stable fingerprint excluding cache hit counters and spectra lists.
    """
    keys = (
        "structure_mode", "periodic_axis", "cell_angstrom", "pbc",
        "occupied_bands", "band_indices", "vbm_eV", "vbm_k_fractional",
        "cbm_eV", "cbm_k_fractional", "signed_gap_eV", "gap_status",
        "converged", "matrix_identity", "edge_scope",
        "global_extrema_verified", "bandgap_search_performed",
    )
    payload = {key: result.get(key) for key in keys}
    payload["hs_fingerprint"] = (result.get("cache") or {}).get("hs_fingerprint")
    return _json_fingerprint(payload)


def load_hs_blocks(cache_path, expected_key=None):
    """Load and validate cached real-space Hamiltonian and overlap blocks.

    Args:
        cache_path (str or pathlib.Path): H/S cache file.
        expected_key (str, optional): Required structure/model fingerprint.

    Returns:
        tuple: Hamiltonian blocks, overlap blocks, per-atom orbital counts, and
        model metadata.

    Raises:
        ValueError: If the cache format or fingerprint does not match.
        FileNotFoundError: If the cache file does not exist.
    """
    path = Path(cache_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"H/S cache does not exist: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("cache_version") != _CACHE_VERSION:
                raise ValueError("Unsupported H/S cache format version.")
            if expected_key is not None and metadata.get("cache_key") != expected_key:
                raise ValueError("The H/S cache fingerprint does not match the bandgap result.")
            h_blocks = {
                key: np.array(archive[f"h_{i}"], copy=True)
                for i, key in enumerate(metadata["h_keys"])
            }
            s_blocks = None
            if metadata["overlap_present"]:
                s_blocks = {
                    key: np.array(archive[f"s_{i}"], copy=True)
                    for i, key in enumerate(metadata["s_keys"])
                }
            norbs = [int(value) for value in metadata["atom_norbs"]]
            model_metadata = metadata.get("model_metadata", {})
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read H/S cache {path}: {exc}") from exc
    return h_blocks, s_blocks, norbs, model_metadata


def hs_blocks_within_tolerance(current_h, current_s, cached_h, cached_s):
    """Compare real-space H/S blocks using the cache absolute tolerance.

    Args:
        current_h (dict): Newly inferred Hamiltonian blocks.
        current_s (dict, optional): Newly inferred overlap blocks.
        cached_h (dict): Cached Hamiltonian blocks.
        cached_s (dict, optional): Cached overlap blocks.

    Returns:
        bool: Whether block keys, shapes, dtypes, and overlap presence match,
        and every H/S value differs by less than 5e-5 eV.
    """
    if (current_s is None) != (cached_s is None):
        return False

    def compare_blocks(first, second):
        if first is None or second is None:
            return first is second
        if set(first) != set(second):
            return False
        for key in first:
            left = np.asarray(first[key])
            right = np.asarray(second[key])
            if left.shape != right.shape or left.dtype != right.dtype:
                return False
            if not np.all(np.abs(left - right) < _HS_CACHE_ABS_TOL):
                return False
        return True

    return compare_blocks(current_h, cached_h) and compare_blocks(current_s, cached_s)


def hs_blocks_content_fingerprint(h_blocks, s_blocks):
    """Hash the exact real-space arrays used to assemble local spectra."""
    digest = hashlib.sha256()
    for label, blocks in (("H", h_blocks), ("S", s_blocks)):
        digest.update(label.encode("ascii"))
        if blocks is None:
            digest.update(b"<none>")
            continue
        for key in sorted(blocks):
            array = np.ascontiguousarray(blocks[key])
            encoded = key.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(json.dumps(array.shape).encode("ascii"))
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def build_matrix_identity(hs_content_fingerprint, atom_norbs):
    """Return the exact identity of the assembled matrix inputs."""
    from dpnegf.band.solver_utils import stable_fingerprint

    return stable_fingerprint({
        "version": "matrix-identity-v1",
        "hs_content_fingerprint": str(hs_content_fingerprint),
        "atom_norbs": [int(value) for value in atom_norbs],
    })


def five_point_spectrum_identity(
    kpoint, ranks, occupied, hs_content_fingerprint, solver_options,
    *, matrix_identity, resolved_method=None, selected_backend=None,
):
    if not matrix_identity:
        raise ValueError("A valid matrix identity is required for numerical spectrum caching.")
    options = normalize_solver_options(solver_options)
    method = resolved_method or options["method"]
    if method == "dense":
        selected_backend = None
    elif selected_backend is None:
        selected_backend = options["backend"]
    payload = {
        "spectrum_cache_version": _SPECTRUM_CACHE_VERSION,
        "algorithm_version": "five-point-local-spectrum-v1",
        "hs_content_fingerprint": hs_content_fingerprint,
        "matrix_identity": matrix_identity,
        "kpoint_fractional": np.asarray(kpoint, dtype=float).round(12).tolist(),
        "occupied_bands": int(occupied),
        "band_indices": list(map(int, ranks)),
        "solver_options": options,
        "resolved_method": method,
        "selected_inertia_backend": selected_backend,
    }
    if method == "dense":
        payload["assembly_version"] = DENSE_ASSEMBLY_VERSION
    return _json_fingerprint(payload)


def _spectrum_identity(
    kpoint, ranks, occupied, hs_cache_key, solver_options,
    *, matrix_identity, resolved_method=None, selected_backend=None,
) -> str:
    if not matrix_identity:
        raise ValueError("A valid matrix identity is required for numerical spectrum caching.")
    options = normalize_solver_options(solver_options)
    method = resolved_method or options["method"]
    if method == "dense":
        selected_backend = None
    elif selected_backend is None:
        selected_backend = options["backend"]
    payload = {
        "spectrum_cache_version": _SPECTRUM_CACHE_VERSION,
        "algorithm_version": _ALGORITHM_VERSION,
        "hs_cache_key": hs_cache_key,
        "matrix_identity": matrix_identity,
        "kpoint_fractional": np.asarray(kpoint, dtype=float).round(12).tolist(),
        "occupied_bands": int(occupied),
        "band_indices": list(map(int, ranks)),
        "solver_options": options,
        "resolved_method": method,
        "selected_inertia_backend": selected_backend,
    }
    if method == "dense":
        payload["assembly_version"] = DENSE_ASSEMBLY_VERSION
    return _json_fingerprint(payload)


def _load_cached_spectrum(
    path, identity, ranks, *, matrix_identity, metadata_out=None,
    solver_options=None, resolved_method=None, selected_backend=None,
):
    if path is None or not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("identity") != identity:
                return None
            if metadata.get("spectrum_cache_version") != _SPECTRUM_CACHE_VERSION:
                return None
            if metadata.get("matrix_identity") != matrix_identity:
                return None
            if metadata.get("spectrum_reusable") is not True:
                return None
            if solver_options is not None:
                expected_options = normalize_solver_options(solver_options)
                expected_method = resolved_method or expected_options["method"]
                expected_backend = (
                    None if expected_method == "dense"
                    else selected_backend or expected_options["backend"]
                )
                if (
                    metadata.get("solver_options") != expected_options
                    or metadata.get("resolved_method") != expected_method
                    or metadata.get("selected_inertia_backend") != expected_backend
                ):
                    return None
            cached_ranks = np.asarray(archive["band_indices"], dtype=int).tolist()
            values = np.asarray(archive["eigenvalues_eV"], dtype=float)
            allowances = np.asarray(archive["band_allowances_eV"], dtype=float)
            if (
                cached_ranks != list(map(int, ranks))
                or values.shape != (len(ranks),)
                or allowances.shape != (len(ranks),)
                or not np.all(np.isfinite(values))
                or not np.all(np.isfinite(allowances))
                or not np.all(allowances >= 0.0)
            ):
                return None
            allowance = float(metadata["allowance_eV"])
            if not np.isfinite(allowance) or allowance < 0.0:
                return None
            spectrum = {
                rank: (float(value), float(allowance))
                for rank, value, allowance in zip(ranks, values, allowances)
            }
            if metadata_out is not None:
                metadata_out.clear()
                metadata_out.update(metadata)
            return spectrum, float(metadata["allowance_eV"]), metadata["solver"], int(metadata["inertia_probes"])
    except Exception as exc:
        log.warning("Ignoring unreadable per-k spectrum cache %s: %s", path, exc)
        return None


def _save_cached_spectrum(
    path, identity, spectrum, ranks, allowance, solver, probes, *,
    matrix_identity, solver_options=None, resolved_method=None, selected_backend=None,
    actual_inertia_backend=None, spectrum_reusable=True,
):
    if path is None:
        return
    if not matrix_identity:
        raise ValueError("A valid matrix identity is required for numerical spectrum caching.")
    options = normalize_solver_options(solver_options)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "identity": identity,
        "spectrum_cache_version": _SPECTRUM_CACHE_VERSION,
        "matrix_identity": matrix_identity,
        "allowance_eV": float(allowance),
        "solver": str(solver),
        "inertia_probes": int(probes),
        "solver_options": options,
        "resolved_method": resolved_method or options["method"],
        "selected_inertia_backend": selected_backend,
        "actual_inertia_backend": actual_inertia_backend,
        "spectrum_reusable": bool(spectrum_reusable),
    }
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                band_indices=np.asarray(ranks, dtype=int),
                eigenvalues_eV=np.asarray([spectrum[rank][0] for rank in ranks]),
                band_allowances_eV=np.asarray([spectrum[rank][1] for rank in ranks]),
            )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


@dataclass
class BandGapCacheInspection:
    """Describe the recoverable state of a bandgap output directory.

    Attributes:
        stage (str): Detected calculation stage.
        ready (bool): Whether effective-mass processing can start.
        output_dir (pathlib.Path): Parent output directory.
        results_dir (pathlib.Path): Directory containing bandgap results.
        bandgap_result (dict, optional): Loaded final bandgap result.
        task_options (dict, optional): Normalized bandgap task options.
        hs_cache_path (pathlib.Path, optional): Restored H/S cache path.
        spectrum_cache_dir (pathlib.Path, optional): Per-k spectrum directory.
        messages (list[str]): Validation and compatibility diagnostics.
        legacy (bool): Whether recovery used a pre-state-file result.
    """

    stage: str
    ready: bool
    output_dir: Path
    results_dir: Path
    bandgap_result: Optional[dict] = None
    task_options: Optional[dict] = None
    hs_cache_path: Optional[Path] = None
    spectrum_cache_dir: Optional[Path] = None
    messages: list = field(default_factory=list)
    legacy: bool = False
    structure_source: Optional[dict] = None

    def to_dict(self):
        """Return a JSON-compatible inspection report."""
        return {
            "stage": self.stage,
            "ready": self.ready,
            "output_dir": str(self.output_dir),
            "results_dir": str(self.results_dir),
            "hs_cache_path": str(self.hs_cache_path) if self.hs_cache_path else None,
            "spectrum_cache_dir": str(self.spectrum_cache_dir) if self.spectrum_cache_dir else None,
            "messages": list(self.messages),
            "legacy": self.legacy,
        }


class BandGapCacheInspector:
    """Inspect final bandgap results and their restorable caches.

    Args:
        output_path (str or pathlib.Path): CLI output directory, results
            directory, or a ``gap.json`` path.
        run_config (str or pathlib.Path, optional): Explicit normalized run
            configuration for legacy outputs.
        structure (str or pathlib.Path, optional): Original structure used for
            additional provenance validation when a state file is available.
        checkpoint (str or pathlib.Path, optional): Original checkpoint used to
            validate the recorded source fingerprint.
    """

    def __init__(self, output_path, run_config=None, structure=None, checkpoint=None):
        supplied = Path(output_path).expanduser()
        if supplied.is_file():
            self.results_dir = supplied.parent
            self.output_dir = supplied.parent.parent
        elif supplied.name == "results" or (supplied / "gap.json").exists() or (supplied / "hs_blocks.npz").exists():
            self.output_dir = supplied.parent
            self.results_dir = supplied
        else:
            self.output_dir = supplied
            self.results_dir = supplied / "results"
        self.run_config = Path(run_config).expanduser() if run_config else None
        self.structure = Path(structure).expanduser() if structure else None
        self.checkpoint = Path(checkpoint).expanduser() if checkpoint else None

    def _report(self, stage, ready=False, **kwargs):
        return BandGapCacheInspection(
            stage=stage,
            ready=ready,
            output_dir=self.output_dir,
            results_dir=self.results_dir,
            **kwargs,
        )

    def inspect(self, *, for_wavefunctions=False, hs_cache_path=None):
        """Inspect the current files without running any eigensolver.

        Wavefunctions require H/S even for finite systems and band overlap.
        They use the new run's solver options and do not require a mass fit.

        Returns:
            BandGapCacheInspection: Detected stage, readiness, and restore data.
        """
        messages = []
        gap_path = self.results_dir / "gap.json"
        state_path = self.results_dir / "bandgap_state.json"
        local_hs = self.results_dir / "hs_blocks.npz"
        if not gap_path.is_file():
            spectra = self.results_dir / "hs_blocks_spectra"
            if local_hs.is_file() and spectra.is_dir() and any(spectra.glob("*.npz")):
                stage = "bandgap_incomplete"
            elif local_hs.is_file():
                stage = "hs_ready"
            else:
                stage = "empty"
            return self._report(stage, messages=[f"Final bandgap result is missing: {gap_path}"])

        state = None
        if state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if not isinstance(state, dict) or state.get("schema_version") != _BANDGAP_STATE_VERSION:
                    return self._report("cache_invalid", messages=["Unsupported bandgap state schema version."])
            except (OSError, ValueError) as exc:
                return self._report("cache_invalid", messages=[f"Could not read bandgap state: {exc}"])
        legacy = state is None
        try:
            # Hash the very same bytes that are used for recovery.
            raw = gap_path.read_bytes()
            recorded = (state or {}).get("result_fingerprint")
            if for_wavefunctions and not legacy and not recorded:
                return self._report("cache_invalid", messages=["Missing result_fingerprint in bandgap_state.json."])
            if recorded and recorded != hashlib.sha256(raw).hexdigest():
                return self._report("cache_invalid", messages=["gap.json does not match bandgap_state.json."])
            result = json.loads(raw)
            if not isinstance(result, dict) or not isinstance(result.get("cache", {}), dict):
                raise ValueError("Invalid bandgap result metadata.")
        except (OSError, ValueError) as exc:
            return self._report("cache_invalid", messages=[f"Could not read gap.json: {exc}"], legacy=legacy)

        if for_wavefunctions and legacy and ("atomic_numbers" in result or "positions_angstrom" in result):
            return self._report("cache_invalid", messages=["Cached coordinates require bandgap_state.json."])

        migration = (result.get("cache") or {}).get("legacy_migration")
        if migration:
            marker_path = self.results_dir / "migration_complete.json"
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return self._report(
                    "cache_invalid", bandgap_result=result, legacy=legacy,
                    messages=[
                        "This output was produced by an older or incomplete legacy migration. "
                        "Use a new output directory."
                    ],
                )
            if (
                migration.get("migration_version") != _LEGACY_MIGRATION_VERSION
                or marker.get("migration_version") != _LEGACY_MIGRATION_VERSION
                or marker.get("schema_version") != 1
                or marker.get("status") != "complete"
                or not migration.get("migration_identity")
                or marker.get("migration_identity") != migration.get("migration_identity")
                or marker.get("matrix_identity") != result.get("matrix_identity")
            ):
                return self._report(
                    "cache_invalid", bandgap_result=result, legacy=legacy,
                    messages=[
                        "Legacy migration metadata or its completion marker is invalid. "
                        "Use a new output directory."
                    ],
                )
        if state is not None and state.get("matrix_identity") is not None:
            if state["matrix_identity"] != result.get("matrix_identity"):
                return self._report(
                    "cache_invalid", bandgap_result=result, legacy=False,
                    messages=["Bandgap state and gap.json disagree about the matrix identity."],
                )

        converged = bool(result.get("converged", False))
        if state is not None:
            expected_stage = "bandgap_converged" if converged else "bandgap_not_converged"
            if state.get("stage") != expected_stage or bool(state.get("converged")) != converged:
                return self._report(
                    "cache_invalid", bandgap_result=result, legacy=False,
                    messages=["Bandgap state and gap.json disagree about convergence."],
                )
        if not converged and not for_wavefunctions:
            return self._report(
                "bandgap_not_converged", bandgap_result=result, legacy=legacy,
                messages=["Bandgap convergence is required before effective-mass calculation."],
            )

        applicable = result.get("structure_mode") == "periodic" and result.get("gap_status") == "positive_gap"
        common = {"bandgap_result": result, "legacy": legacy, "messages": messages}
        if not applicable and not for_wavefunctions:
            messages.append("Bandgap is converged; effective mass is not applicable to this result.")
            return self._report("bandgap_converged", ready=True, **common)

        required = ("periodic_axis", "cell_angstrom", "occupied_bands", "band_indices",
                    "vbm_k_fractional", "cbm_k_fractional")
        if for_wavefunctions:
            required += ("structure_mode", "pbc", "formula", "n_atoms", "n_orbitals", "gap_status",
                         "n_electrons", "converged", "kpoints_fractional")
        if any(key not in result for key in required):
            messages.append("Missing required bandgap metadata in gap.json.")
            return self._report("cache_invalid", **common)
        if not result.get("matrix_identity"):
            messages.append(
                "The legacy bandgap result does not contain a verifiable matrix identity. "
                "Rerun cal_bandgap using the trusted H/S cache before recovery."
            )
            return self._report("cache_invalid", ready=False, **common)

        task_options = (state or {}).get("task_options")
        config_path = self.run_config
        if config_path is None and state and state.get("run_config"):
            candidate = Path(state["run_config"]).expanduser()
            config_path = candidate if candidate.is_absolute() else self.results_dir / candidate
        if config_path is None:
            config_path = self.output_dir / "run_config.json"
        if not for_wavefunctions and task_options is None and config_path.is_file():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                task_options = config.get("task_options")
            except (OSError, json.JSONDecodeError) as exc:
                return self._report("cache_invalid", messages=[f"Could not read run configuration: {exc}"], **{k: v for k, v in common.items() if k != "messages"})
        common["task_options"] = task_options
        if not for_wavefunctions and (not task_options or not task_options.get("solver_options")):
            messages.append("Normalized solver options are required to restore additional k-point spectra.")
            return self._report("bandgap_converged", ready=False, **common)

        hs_value = (state or {}).get("hs_cache_file") or (result.get("cache") or {}).get("path")
        hs_path = Path(hs_value).expanduser() if hs_value else local_hs
        if not hs_path.is_absolute():
            hs_path = self.results_dir / hs_path
        if hs_cache_path is not None:
            hs_path = Path(hs_cache_path).expanduser()
        elif for_wavefunctions and local_hs.is_file() and hs_path.name == local_hs.name:
            # A copied results tree may still refer to the original absolute path.
            hs_path = local_hs
        elif not hs_path.is_file() and local_hs.is_file():
            hs_path = local_hs
            messages.append("Recorded H/S path was unavailable; using the validated local cache instead.")
        if not hs_path.is_file():
            messages.append(f"H/S cache is missing: {hs_path}")
            return self._report("bandgap_converged", ready=False, **common)
        expected_key = (result.get("cache") or {}).get("hs_fingerprint")
        if not expected_key:
            messages.append("The bandgap result lacks the H/S fingerprint required for safe restoration.")
            return self._report("bandgap_converged", ready=False, **common)
        try:
            with np.load(hs_path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("cache_version") != _CACHE_VERSION:
                raise ValueError("unsupported cache version")
            if expected_key and metadata.get("cache_key") != expected_key:
                raise ValueError("H/S fingerprint does not match gap.json")
        except Exception as exc:
            return self._report("cache_invalid", messages=[f"Could not validate H/S cache: {exc}"], **{k: v for k, v in common.items() if k != "messages"})

        if self.checkpoint is not None:
            source = (result.get("cache") or {}).get("source_fingerprint")
            if not self.checkpoint.is_file() or source != "checkpoint:" + _sha256_file(self.checkpoint):
                return self._report("cache_invalid", messages=["Checkpoint fingerprint does not match gap.json."], **{k: v for k, v in common.items() if k != "messages"})
        if self.structure is not None and state and (state.get("structure") or {}).get("fingerprint"):
            recorded = state["structure"]["fingerprint"]
            if not self.structure.is_file() or recorded != _sha256_file(self.structure):
                return self._report("cache_invalid", messages=["Structure fingerprint does not match bandgap_state.json."], **{k: v for k, v in common.items() if k != "messages"})

        spectrum_dir = hs_path.parent / (hs_path.stem + "_spectra")
        if legacy:
            messages.append("Recovered a legacy converged result using gap.json and the H/S fingerprint.")
        messages.append(
            "Matrix identity metadata is present; exact H/S content is verified "
            "when the evaluation session is created."
        )
        return self._report(
            "bandgap_converged" if converged else "bandgap_not_converged",
            ready=True, hs_cache_path=hs_path, structure_source=(state or {}).get("structure"),
            spectrum_cache_dir=spectrum_dir, **common,
        )


class BandGapEvaluationSession:
    """Evaluate and cache spectra restored from a converged bandgap result.

    Args:
        bandgap_result (dict): Final bandgap result.
        task_options (dict): Normalized bandgap task options.
        hs_cache_path (str or pathlib.Path): Validated H/S cache.
        spectrum_cache_dir (str or pathlib.Path): Per-k spectrum cache directory.
    """

    def __init__(self, bandgap_result, task_options, hs_cache_path, spectrum_cache_dir):
        self.bandgap_result = bandgap_result
        self.task_options = task_options
        self.hs_cache_path = Path(hs_cache_path)
        self.spectrum_cache_dir = Path(spectrum_cache_dir)
        self.axis = int(bandgap_result["periodic_axis"])
        self.occupied = int(bandgap_result["occupied_bands"])
        self.ranks = [int(rank) for rank in bandgap_result["band_indices"]]
        self.hs_cache_key = bandgap_result["cache"]["hs_fingerprint"]
        self.legacy_hs_cache_keys = list(bandgap_result["cache"].get("legacy_hs_fingerprints", []))
        self.solver_options = normalize_solver_options(task_options.get("solver_options") or {})
        self.cache_options = dict(task_options.get("cache_options") or {})
        self.cache_options.setdefault("use_saved", True)
        self.cache_options.setdefault("save", True)
        load_started = time.perf_counter()
        self.h_blocks, self.s_blocks, self.atom_norbs, self.model_metadata = load_hs_blocks(
            self.hs_cache_path, expected_key=self.hs_cache_key,
        )
        self.dimension = int(sum(self.atom_norbs))
        self.method = self.solver_options["method"]
        if self.method == "auto":
            self.method = "dense" if self.dimension <= int(self.solver_options["dense_limit"]) else "inertia"
        self.hs_content_fingerprint = hs_blocks_content_fingerprint(self.h_blocks, self.s_blocks)
        self.matrix_identity = build_matrix_identity(self.hs_content_fingerprint, self.atom_norbs)
        recorded_matrix_identity = bandgap_result.get("matrix_identity")
        if recorded_matrix_identity is not None and recorded_matrix_identity != self.matrix_identity:
            raise ValueError(
                "The bandgap result matrix identity does not match the actual H/S content; "
                "rerun cal_bandgap before restoring effective mass."
            )
        cache_metadata = bandgap_result.get("cache") or {}
        self.five_point_isolated = bool(
            cache_metadata.get("content_hit")
            or cache_metadata.get("migrated_from_hs_fingerprint")
            or self.legacy_hs_cache_keys
        )
        self._backend_plan = resolve_inertia_backend(
            dimension=self.dimension,
            method=self.method,
            solver_options=self.solver_options,
        )
        self.runtime = InertiaBackendRuntime(self._backend_plan)
        self.runtime.stats.hs_load_seconds += time.perf_counter() - load_started
        self._matrix_pair = BlochMatrixPair(
            self.h_blocks, self.s_blocks, self.atom_norbs,
            mode=self.solver_options["bloch_assembly"], runtime=self.runtime,
        )
        self.spectrum_source = build_spectrum_source(
            hs_content_fingerprint=self.hs_content_fingerprint,
            solver_options=self.solver_options,
            occupied_bands=self.occupied,
            band_indices=self.ranks,
            atom_norbs=self.atom_norbs,
            resolved_method=self.method,
            resolved_backend=self._backend_plan.selected,
            five_point_isolated=self.five_point_isolated,
        )
        self._evaluations = {}
        self._five_point_evaluations = {}
        self.cache_counts = {"hits": 0, "misses": 0, "migrations": 0}

    @classmethod
    def from_inspection(cls, inspection):
        """Build a session from a successful cache inspection.

        Args:
            inspection (BandGapCacheInspection): Inspection with ``ready=True``.

        Returns:
            BandGapEvaluationSession: Restored spectrum evaluator.

        Raises:
            RuntimeError: If the inspection is not ready for restoration.
        """
        if not inspection.ready:
            raise RuntimeError("Bandgap cache is not ready for spectrum restoration: " + "; ".join(inspection.messages))
        return cls(
            inspection.bandgap_result, inspection.task_options,
            inspection.hs_cache_path, inspection.spectrum_cache_dir,
        )

    def _cache_path(self, kpoint, hs_cache_key=None):
        identity = _spectrum_identity(
            kpoint, self.ranks, self.occupied,
            self.hs_cache_key if hs_cache_key is None else hs_cache_key,
            self.solver_options, matrix_identity=self.matrix_identity,
            resolved_method=self.method,
            selected_backend=self._backend_plan.selected,
        )
        return self.spectrum_cache_dir / f"{identity}.npz", identity

    def _solve(self, kpoint, shift_hint=None, secondary_shift_hint=None):
        started = time.perf_counter()
        self.runtime.log_plan(self.solver_options)
        h, s = self._matrix_pair.assemble(kpoint)
        check_hermitian(h, "H")
        check_hermitian(s, "S")
        try:
            if self.method == "dense":
                spectrum, allowance = _solve_dense(h, s, self.ranks)
                return spectrum, allowance, "dense", 0
            if self.method == "inertia":
                spectrum, allowance, probes = _solve_inertia(
                    h, s, self.ranks, self.solver_options,
                    plan=self._backend_plan, stats=self.runtime.stats, runtime=self.runtime,
                )
                return spectrum, allowance, "inertia", probes
            if self.method == "shift-invert":
                spectrum, allowance, probes, solver = _solve_shift_invert(
                    h, s, self.ranks, self.solver_options, shift_hint=shift_hint,
                    plan=self._backend_plan, stats=self.runtime.stats, runtime=self.runtime,
                    secondary_shift_hint=secondary_shift_hint,
                )
                return spectrum, allowance, solver, probes
            raise ValueError(f"Unknown spectrum solver {self.method!r}.")
        finally:
            self.runtime.stats.solver_seconds += time.perf_counter() - started

    def _evaluate_isolated_five_point(self, coordinate, source):
        key = float(round(coordinate, 12))
        if key in self._five_point_evaluations:
            return self._five_point_evaluations[key]
        kpoint = np.zeros(3, dtype=float)
        kpoint[self.axis] = key
        identity = five_point_spectrum_identity(
            kpoint, self.ranks, self.occupied,
            self.hs_content_fingerprint, self.solver_options,
            matrix_identity=self.matrix_identity,
            resolved_method=self.method,
            selected_backend=self._backend_plan.selected,
        )
        path = self.spectrum_cache_dir / f"{identity}.npz"
        cache_metadata = {}
        cached = _load_cached_spectrum(
            path, identity, self.ranks, matrix_identity=self.matrix_identity,
            metadata_out=cache_metadata, solver_options=self.solver_options,
            resolved_method=self.method, selected_backend=self._backend_plan.selected,
        ) if self.cache_options["use_saved"] else None
        snapshot = self.runtime.stats.snapshot()
        if cached is None:
            shift_hint = None
            secondary_shift_hint = None
            if self.method == "shift-invert" and self._five_point_evaluations:
                nearest = min(self._five_point_evaluations, key=lambda item: abs(item - key))
                previous = self._five_point_evaluations[nearest]["spectrum"]
                shift_hint, secondary_shift_hint = choose_hints(
                    previous, self.ranks, self.occupied, source,
                    self.solver_options["shift_hint_policy"],
                )
            spectrum, allowance, solver, probes = self._solve(
                kpoint, shift_hint=shift_hint, secondary_shift_hint=secondary_shift_hint,
            )
            self.cache_counts["misses"] += 1
        else:
            spectrum, allowance, solver, probes = cached
            self.cache_counts["hits"] += 1
        if self.cache_options["save"] and cached is None:
            statistics = self.runtime.statistics_since(snapshot)
            if statistics["spectrum_reusable"]:
                _save_cached_spectrum(
                    path, identity, spectrum, self.ranks, allowance, solver, probes,
                    solver_options=self.solver_options, matrix_identity=self.matrix_identity,
                    resolved_method=self.method,
                    selected_backend=self._backend_plan.selected,
                    actual_inertia_backend=statistics["actual_inertia_backend"],
                )
        self._five_point_evaluations[key] = {
            "kpoint": kpoint,
            "spectrum": spectrum,
            "allowance": float(allowance),
            "solver": solver,
            "inertia_probes": int(probes),
            "source": source,
            "cache_metadata": cache_metadata,
            "solver_statistics": self.runtime.statistics_since(snapshot),
        }
        return self._five_point_evaluations[key]

    def evaluate(self, coordinate, source="effective_mass"):
        """Evaluate one fractional axial coordinate using the shared cache.

        Args:
            coordinate (float): Fractional coordinate in the half Brillouin zone
                interval ``[0, 0.5]``.
            source (str): Provenance label stored in the in-memory record.

        Returns:
            dict: Ordered spectrum, numerical allowance, solver, and k point.

        Raises:
            ValueError: If the coordinate lies outside the half Brillouin zone.
        """
        coordinate = float(coordinate)
        if not -1e-12 <= coordinate <= 0.5 + 1e-12:
            raise ValueError("One-dimensional k coordinates must lie in [0, 0.5].")
        if source == "effective_mass_five_point" and self.five_point_isolated:
            return self._evaluate_isolated_five_point(coordinate, source)
        key = float(round(coordinate, 12))
        if key not in self._evaluations:
            kpoint = np.zeros(3, dtype=float)
            kpoint[self.axis] = key
            path, identity = self._cache_path(kpoint)
            cache_metadata = {}
            cached = _load_cached_spectrum(
                path, identity, self.ranks, matrix_identity=self.matrix_identity,
                metadata_out=cache_metadata, solver_options=self.solver_options,
                resolved_method=self.method, selected_backend=self._backend_plan.selected,
            ) if self.cache_options["use_saved"] else None
            snapshot = self.runtime.stats.snapshot()
            migrated = False
            if cached is None and self.cache_options["use_saved"]:
                for legacy_key in self.legacy_hs_cache_keys:
                    legacy_path, legacy_identity = self._cache_path(kpoint, hs_cache_key=legacy_key)
                    cached = _load_cached_spectrum(
                        legacy_path, legacy_identity, self.ranks,
                        matrix_identity=self.matrix_identity, metadata_out=cache_metadata,
                        solver_options=self.solver_options, resolved_method=self.method,
                        selected_backend=self._backend_plan.selected,
                    )
                    if cached is not None:
                        migrated = True
                        self.cache_counts["migrations"] += 1
                        break
            if cached is None:
                shift_hint = None
                secondary_shift_hint = None
                if self.method == "shift-invert" and self._evaluations:
                    nearest = min(self._evaluations, key=lambda item: abs(item - key))
                    previous = self._evaluations[nearest]["spectrum"]
                    shift_hint, secondary_shift_hint = choose_hints(
                        previous, self.ranks, self.occupied, source,
                        self.solver_options["shift_hint_policy"],
                    )
                spectrum, allowance, solver, probes = self._solve(
                    kpoint, shift_hint=shift_hint, secondary_shift_hint=secondary_shift_hint,
                )
                self.cache_counts["misses"] += 1
            else:
                spectrum, allowance, solver, probes = cached
                self.cache_counts["hits"] += 1
            if self.cache_options["save"] and (cached is None or migrated):
                statistics = self.runtime.statistics_since(snapshot)
                if statistics["spectrum_reusable"]:
                    saved_actual_backend = (
                        cache_metadata.get("actual_inertia_backend")
                        if migrated else statistics.get("actual_inertia_backend")
                    )
                    _save_cached_spectrum(
                        path, identity, spectrum, self.ranks, allowance, solver, probes,
                        solver_options=self.solver_options, matrix_identity=self.matrix_identity,
                        resolved_method=self.method,
                        selected_backend=self._backend_plan.selected,
                        actual_inertia_backend=saved_actual_backend,
                    )
            self._evaluations[key] = {
                "kpoint": kpoint,
                "spectrum": spectrum,
                "allowance": float(allowance),
                "solver": solver,
                "inertia_probes": int(probes),
                "source": source,
                "cache_metadata": cache_metadata,
                "solver_statistics": self.runtime.statistics_since(snapshot),
            }
        return self._evaluations[key]


def write_bandgap_state(results_path, result, task_options, structure=None,
                        checkpoint=None, run_config=None):
    """Persist the completed bandgap stage for independent property recovery.

    Args:
        results_path (str or pathlib.Path): Bandgap results directory.
        result (dict): Final bandgap result already written to ``gap.json``.
        task_options (dict): Normalized task options needed to restore spectra.
        structure (str or pathlib.Path, optional): Original structure source.
        checkpoint (str or pathlib.Path, optional): Original model checkpoint.
        run_config (str or pathlib.Path, optional): Normalized CLI run config.

    Returns:
        pathlib.Path: Written ``bandgap_state.json`` path.
    """
    results_path = Path(results_path)
    gap_path = results_path / "gap.json"

    def source_metadata(value):
        if value is None or not isinstance(value, (str, os.PathLike)):
            return {"path": None, "fingerprint": None}
        path = Path(value).expanduser().absolute()
        return {
            "path": str(path),
            "fingerprint": _sha256_file(path) if path.is_file() else None,
        }

    hs_value = (result.get("cache") or {}).get("path")
    hs_path = Path(hs_value).expanduser() if hs_value else results_path / "hs_blocks.npz"
    payload = {
        "schema_version": _BANDGAP_STATE_VERSION,
        "task": "cal_bandgap",
        "stage": "bandgap_converged" if result.get("converged") else "bandgap_not_converged",
        "converged": bool(result.get("converged")),
        "gap_status": result.get("gap_status"),
        "structure_mode": result.get("structure_mode"),
        "result_file": "gap.json",
        "result_fingerprint": _sha256_file(gap_path),
        "result_identity": bandgap_result_identity(result),
        "hs_cache_file": str(hs_path.absolute()),
        "hs_fingerprint": (result.get("cache") or {}).get("hs_fingerprint"),
        "matrix_identity": result.get("matrix_identity"),
        "spectrum_cache_dir": str((hs_path.parent / (hs_path.stem + "_spectra")).absolute()),
        "run_config": str(Path(run_config).expanduser().absolute()) if run_config else None,
        "task_options": task_options,
        "structure": source_metadata(structure),
        "checkpoint": source_metadata(checkpoint),
    }
    path = results_path / "bandgap_state.json"
    _atomic_write_json(path, payload)
    return path
