"""Standalone single-particle band-gap calculations from DeePTB checkpoints.

The model is evaluated once for a fixed geometry.  Its real-space Hamiltonian
and overlap blocks are then Fourier transformed for each requested k point.
The module deliberately keeps DeePTB imports inside the model/cache-miss path
so a validated H/S cache can be used without constructing a checkpoint model.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar

from dpnegf.band.bloch_assembler import BlochMatrixPair
from dpnegf.band.inertia_backend import InertiaBackendRuntime, resolve_inertia_backend
from dpnegf.band.solver_utils import build_spectrum_source, choose_hints, normalize_solver_options
from dpnegf.band.spectrum import (
    _bisect_rank_intervals,
    _checked_superlu_negative_count,
    _inertia_count_below,
    _real_symmetric_for_lu,
    _solve_dense,
    _solve_inertia,
    _solve_shift_invert,
    assemble_sparse_blocks,
    check_hermitian,
)

log = logging.getLogger(__name__)

_CACHE_VERSION = 2
_ALGORITHM_VERSION = "realspace-blocks-v3"


@contextlib.contextmanager
def _torch_default_dtype(dtype):
    """Temporarily set the torch default dtype, restoring it on exit.

    The process-global default dtype belongs to the caller (or to leaky
    third-party code); model inference must be insensitive to it, and the
    caller's value must be restored afterwards.
    """
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _finite_number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        qualifier = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {qualifier}.")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_fingerprint(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class BandGapCalculator:
    """Calculate a finite HOMO-LUMO gap or one-dimensional periodic gap.

    Parameters follow the `cal_bandgap` task schema. The checkpoint is loaded
    on cache misses and for tolerance-based content verification after
    provenance mismatches.
    """

    def __init__(
        self,
        structure=None,
        checkpoint: Optional[str] = None,
        device: str = "cpu",
        dtype: Optional[str] = None,
        task_options: Optional[dict] = None,
        results_path: Optional[str] = None,
        pbc=None,
        AtomicData_options: Optional[dict] = None,
    ):
        if device is not None and str(device) != "cpu":
            raise ValueError("cal_bandgap currently supports CPU model inference and eigensolving only.")
        if dtype not in (None, "float32"):
            raise ValueError("cal_bandgap supports float32 inference only; DeePTB checkpoints are trained in float32.")
        self.structure = structure
        self.checkpoint = Path(checkpoint).expanduser() if checkpoint is not None else None
        self._model = None
        self._hr2hk_data = None
        self._hr2hk_h = None
        self._hr2hk_s = None
        self.dtype = dtype
        supplied_options = dict(task_options or {})
        supplied_options.pop("task", None)
        supplied_options.pop("use_gui", None)
        # Keep the Python API under the same strict schema and cross-field
        # validation as `dpnegf run`; the calculator remains usable without the
        # CLI and receives normalized defaults either way.
        from dpnegf.utils.argcheck import normalize_run

        normalized = normalize_run({
            "pbc": pbc,
            "task_options": {"task": "cal_bandgap", **supplied_options},
        })
        self.task_options = normalized["task_options"]
        self.pbc_override = normalized.get("pbc")
        self.results_path = Path(results_path) if results_path is not None else None
        self.atomic_data_options = AtomicData_options
        self.structure_options = dict(self.task_options.get("structure_options") or {})
        self.occupation_options = dict(self.task_options.get("occupation_options") or {})
        self.solver_options = dict(self.task_options.get("solver_options") or {})
        self.k_options = dict(self.task_options.get("k_options") or {})
        self.output_options = dict(self.task_options.get("output_options") or {})
        self.wavefunction_options = self.task_options["wavefunction_options"]
        self.wavefunction_states = []
        self.effective_mass_options = dict(self.task_options.get("effective_mass_options") or {})
        self.cache_options = dict(self.task_options.get("cache_options") or {})
        self._set_defaults()
        if self.checkpoint is None and self.cache_options["mode"] != "wavefunction_only":
            raise ValueError("A model checkpoint is required to validate the H/S cache.")

    def _set_defaults(self):
        self.structure_options.setdefault("mode", "auto")
        self.structure_options.setdefault("pbc", None)
        self.structure_options.setdefault("periodic_length", None)
        self.occupation_options.setdefault("nel_atom", None)
        self.occupation_options.setdefault("charge", 0.0)
        self.solver_options = normalize_solver_options(self.solver_options)
        for key, value in {"initial_nk": 9, "min_nk": 17, "max_nk": 65, "gap_tol": 0.01, "local_refine": False}.items():
            self.k_options.setdefault(key, value)
        for key, value in {"bands_per_side": 4, "all_bands": False, "plot": True,
                           "plot_nk": 0, "plot_window": None, "effective_mass": False}.items():
            self.output_options.setdefault(key, value)
        for key, value in {
            "relative_tol": 0.05, "absolute_tol": 0.01, "position_tol": 1e-5,
            "initial_half_width": None, "max_refinements": 4,
            "sampling_strategy": "adaptive",
        }.items():
            self.effective_mass_options.setdefault(key, value)
        self.cache_options.setdefault("use_saved", True)
        self.cache_options.setdefault("save", True)
        self.cache_options.setdefault("path", None)
        self.cache_options.setdefault("legacy_path", None)
        self.cache_options.setdefault("mode", "normal")
        self.cache_options.setdefault("reuse_spectra", True)
        self.cache_options.setdefault("verify_band_edges", True)
        if self.solver_options["backend"] not in ("superlu", "zhetrf"):
            raise ValueError("Unsupported inertia backend.")

    def _read_structure(self):
        from ase import Atoms
        from ase.io import read

        if isinstance(self.structure, Atoms):
            atoms = self.structure.copy()
        elif isinstance(self.structure, (str, os.PathLike)):
            atoms = read(os.fspath(self.structure))
        else:
            raise TypeError("structure must be an ASE Atoms object or a structure file path.")
        if len(atoms) == 0:
            raise ValueError("The input structure contains no atoms.")
        if self.pbc_override is not None:
            pbc = self.pbc_override
            if isinstance(pbc, bool):
                pbc = [pbc] * 3
            if len(pbc) != 3 or not all(isinstance(value, (bool, np.bool_)) for value in pbc):
                raise ValueError("pbc must be a bool or a list of three booleans.")
            atoms.set_pbc(pbc)

        mode = self.structure_options["mode"]
        task_pbc = self.structure_options["pbc"]
        if mode not in ("auto", "finite", "periodic"):
            raise ValueError("Invalid structure mode.")
        task_axes = None
        if task_pbc is not None:
            if (
                not isinstance(task_pbc, list)
                or len(task_pbc) != 3
                or any(not isinstance(value, (bool, np.bool_)) for value in task_pbc)
            ):
                raise ValueError("structure_options.pbc must be null or a list of three booleans.")
            task_axes = [i for i, value in enumerate(task_pbc) if value]
            if len(task_axes) > 1:
                raise ValueError(
                    "cal_bandgap currently supports only one-dimensional periodic boundary conditions; "
                    "multi-axis structure_options.pbc will be implemented in a future release."
                )
        active_axes = np.flatnonzero(np.asarray(atoms.pbc, dtype=bool)).tolist()
        if len(active_axes) > 1:
            raise ValueError(
                "cal_bandgap currently supports only one-dimensional periodic boundary conditions; "
                "multi-axis structure PBC will be implemented in a future release."
            )
        if task_axes is not None and active_axes and task_axes != active_axes:
            raise ValueError("structure_options.pbc conflicts with the structure's periodic boundary conditions.")
        if mode == "auto":
            mode = "periodic" if (active_axes or task_axes) else "finite"
        if mode == "finite":
            if active_axes or task_axes or self.structure_options["periodic_length"] is not None:
                raise ValueError("Finite mode conflicts with a periodic boundary or periodic_length.")
            atoms.set_pbc([False, False, False])
            axis = None
        else:
            if task_axes is None and not active_axes:
                raise ValueError(
                    "Periodic mode needs structure_options.pbc or periodic boundary conditions in the structure."
                )
            axis = (task_axes or active_axes)[0]
            periodic_length = self.structure_options["periodic_length"]
            cell = np.asarray(atoms.cell, dtype=float).copy()
            vector = cell[axis]
            vector_length = float(np.linalg.norm(vector))
            if periodic_length is not None:
                periodic_length = _finite_number(periodic_length, "periodic_length", positive=True)
                if vector_length <= 1e-12:
                    vector = np.eye(3)[axis] * periodic_length
                else:
                    vector = vector * (periodic_length / vector_length)
                cell[axis] = vector
                atoms.set_cell(cell, scale_atoms=False)
            elif vector_length <= 1e-12:
                raise ValueError("Periodic mode needs a nonzero cell vector or periodic_length.")
            atoms.set_pbc([i == axis for i in range(3)])
        if not np.all(np.isfinite(atoms.positions)) or not np.all(np.isfinite(np.asarray(atoms.cell))):
            raise ValueError("Structure positions and cell must be finite.")
        return atoms, mode, axis

    def _source_fingerprint(self):
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Model checkpoint does not exist: {self.checkpoint}")
        return "checkpoint:" + _sha256_file(self.checkpoint)

    def _cache_path(self):
        path = self.cache_options.get("path")
        if path is not None:
            return Path(path).expanduser()
        return self.results_path / "hs_blocks.npz" if self.results_path is not None else None

    def _spectrum_cache_path(self, identity):
        hs_path = self._cache_path()
        if hs_path is None:
            return None
        cache_dir = hs_path.parent / (hs_path.stem + "_spectra")
        return cache_dir / f"{identity}.npz"

    def _spectrum_identity(self, kpoint, ranks, occupied, hs_cache_key=None):
        from dpnegf.band.bandgap_cache import _spectrum_identity

        method = getattr(self, "_resolved_method", self.solver_options["method"])
        plan = getattr(self, "_backend_plan", None)
        selected = plan.selected if plan is not None else self.solver_options["backend"]
        return _spectrum_identity(
            kpoint, ranks, occupied,
            self._hs_cache_key if hs_cache_key is None else hs_cache_key,
            self.solver_options, matrix_identity=self._matrix_identity,
            resolved_method=method, selected_backend=selected,
        )

    def _load_cached_spectrum(self, path, identity, ranks, *, metadata_out=None):
        if path is None or not self.cache_options["use_saved"]:
            return None
        from dpnegf.band.bandgap_cache import _load_cached_spectrum

        return _load_cached_spectrum(
            path, identity, ranks, matrix_identity=self._matrix_identity,
            metadata_out=metadata_out,
        )

    def _save_cached_spectrum(
        self, path, identity, spectrum, ranks, allowance, solver, probes,
        *, statistics=None, source_metadata=None,
    ):
        if path is None or not self.cache_options["save"]:
            return
        if statistics is not None and not statistics["spectrum_reusable"]:
            return
        from dpnegf.band.bandgap_cache import _save_cached_spectrum

        plan = self._backend_plan
        if source_metadata is not None:
            actual_inertia_backend = source_metadata.get("actual_inertia_backend")
        else:
            actual_inertia_backend = (
                statistics["actual_inertia_backend"] if statistics is not None else None
            )
        _save_cached_spectrum(
            path, identity, spectrum, ranks, allowance, solver, probes,
            matrix_identity=self._matrix_identity,
            solver_options=self.solver_options, resolved_method=self._resolved_method,
            selected_backend=plan.selected, actual_inertia_backend=actual_inertia_backend,
        )

    def _cache_key(self, atoms, mode, axis, source_fingerprint):
        explicit_cutoffs = self.atomic_data_options
        payload = {
            "cache_version": _CACHE_VERSION,
            "algorithm_version": _ALGORITHM_VERSION,
            "dpnegf_version": _package_version("dpnegf"),
            "dptb_version": _package_version("dptb"),
            "source": source_fingerprint,
            "symbols": atoms.get_chemical_symbols(),
            "positions": np.asarray(atoms.positions, dtype=np.float64).tolist(),
            "cell": np.asarray(atoms.cell, dtype=np.float64).tolist(),
            "pbc": np.asarray(atoms.pbc, dtype=bool).tolist(),
            "mode": mode,
            "axis": axis,
            "dtype": self.dtype,
            "AtomicData_options": explicit_cutoffs,
        }
        return _json_fingerprint(payload)

    def _load_cached_blocks(self, cache_path, cache_key):
        if cache_path is None or not self.cache_options["use_saved"] or not cache_path.is_file():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
                if metadata.get("cache_key") != cache_key or metadata.get("cache_version") != _CACHE_VERSION:
                    log.info("Ignoring H/S cache with mismatched structure, model, cutoff, or format fingerprint.")
                    return None
                self._cache_legacy_keys = list(metadata.get("legacy_cache_keys", []))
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
            return h_blocks, s_blocks, norbs, model_metadata
        except Exception as exc:
            log.warning("Ignoring unreadable H/S cache %s: %s", cache_path, exc)
            return None

    def _load_cached_block_candidate(self, cache_path):
        """Read a provenance-mismatched cache for tolerant H/S comparison.

        Args:
            cache_path (pathlib.Path): Candidate H/S cache.

        Returns:
            tuple, optional: Cached provenance key, block data, and older
            spectrum-cache aliases. No current provenance match is assumed.
        """
        if cache_path is None or not self.cache_options["use_saved"] or not cache_path.is_file():
            return None
        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"].item()))
            cached_key = metadata["cache_key"]
            cached = self._load_cached_blocks(cache_path, cached_key)
            if cached is None:
                return None
            return cached_key, cached, list(metadata.get("legacy_cache_keys", []))
        except Exception as exc:
            log.warning("Ignoring H/S comparison candidate %s: %s", cache_path, exc)
            return None

    @staticmethod
    def _write_cached_blocks(cache_path, cache_key, h_blocks, s_blocks, norbs, model_metadata,
                             legacy_keys=()):
        if cache_path is None:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        h_keys = sorted(h_blocks)
        s_keys = sorted(s_blocks) if s_blocks is not None else []
        metadata = {
            "cache_version": _CACHE_VERSION,
            "cache_key": cache_key,
            "algorithm_version": _ALGORITHM_VERSION,
            "atom_norbs": list(map(int, norbs)),
            "overlap_present": s_blocks is not None,
            "h_keys": h_keys,
            "s_keys": s_keys,
            "model_metadata": model_metadata,
            "legacy_cache_keys": sorted(set(legacy_keys) - {cache_key}),
        }
        arrays = {f"h_{i}": np.asarray(h_blocks[key]) for i, key in enumerate(h_keys)}
        arrays.update({f"s_{i}": np.asarray(s_blocks[key]) for i, key in enumerate(s_keys)})
        arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True, default=str))
        temporary = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            os.replace(temporary, cache_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _load_model(self):
        if self._model is None:
            import torch
            from dptb.nn.build import build_model

            common_options = {"device": "cpu"}
            if self.dtype is not None:
                common_options["dtype"] = self.dtype
            # DeePTB builds some plain attributes (e.g. r_map) with the ambient
            # default dtype; force float32 so the whole model is consistent.
            with _torch_default_dtype(torch.float32):
                self._model = build_model(checkpoint=str(self.checkpoint), common_options=common_options)
            # build_model sets the model dtype but can leave submodule weights
            # and buffers in the checkpoint's original precision; cast the
            # whole model so inference runs entirely in the effective dtype.
            model_dtype = getattr(self._model, "dtype", None)
            if isinstance(model_dtype, torch.dtype):
                self._model.to(dtype=model_dtype)
        model_device = getattr(self._model, "device", None)
        if model_device is None:
            try:
                model_device = next(self._model.parameters()).device
            except (AttributeError, StopIteration):
                model_device = "cpu"
        if str(model_device).split(":")[0] != "cpu":
            raise ValueError(
                f"The checkpoint model is on {model_device}; cal_bandgap requires CPU model inference."
            )
        effective_dtype = str(getattr(self._model, "dtype", "")).split(".")[-1]
        if self.dtype is not None and effective_dtype != self.dtype:
            raise ValueError("The checkpoint model dtype does not match the requested dtype.")
        if effective_dtype != "float32":
            raise ValueError(
                f"The checkpoint model dtype is {effective_dtype}; cal_bandgap supports float32 checkpoints only."
            )
        self._model.eval()
        return self._model

    def _effective_atomic_data_options(self, model):
        from dptb.utils.argcheck import get_cutoffs_from_model_options

        expected = dict(zip(("r_max", "er_max", "oer_max"), get_cutoffs_from_model_options(model.model_options)))
        if self.atomic_data_options is not None:
            for key, value in self.atomic_data_options.items():
                if value is not None and value != expected.get(key):
                    raise ValueError(
                        f"AtomicData_options.{key}={value!r} differs from the model cutoff "
                        f"{expected.get(key)!r}; changing the graph cutoff changes the prediction."
                    )
        return expected

    @staticmethod
    def _to_numpy_blocks(blocks):
        converted = {}
        for key, value in blocks.items():
            array = value.detach().to(device="cpu").numpy() if hasattr(value, "detach") else np.asarray(value)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"Predicted real-space block {key} contains non-finite values.")
            converted[key] = np.asarray(array, dtype=np.float64)
        return converted

    def _predict_blocks(self, atoms):
        import torch
        from dptb.data import AtomicData, AtomicDataDict
        from dptb.data.interfaces.ham_to_feature import feature_to_block

        model = self._load_model()
        options = self._effective_atomic_data_options(model)
        # Force a sane default dtype: graph tensors and anything DeePTB builds
        # with torch.get_default_dtype() must match the float32 model.
        with _torch_default_dtype(model.dtype):
            data = AtomicData.from_ase(atoms, **options)
            data = AtomicData.to_AtomicDataDict(data.to(device="cpu"))
            # Sync every floating graph field (edge vectors, cell shifts, ...) to
            # the model dtype; mixed float32/float64 fields break the model's
            # internal einsum/phase operations.
            for key, value in data.items():
                if torch.is_tensor(value) and value.dtype.is_floating_point:
                    data[key] = value.to(dtype=model.dtype)
            data = model.idp(data)
            # idp may add further floating fields; sync those as well.
            for key, value in data.items():
                if torch.is_tensor(value) and value.dtype.is_floating_point:
                    data[key] = value.to(dtype=model.dtype)
            data[AtomicDataDict.KPOINT_KEY] = torch.nested.as_nested_tensor(
                [torch.zeros((1, 3), dtype=model.dtype, device="cpu")]
            )
            with torch.no_grad():
                predicted = model(data)

            soc_key = AtomicDataDict.NODE_SOC_SWITCH_KEY
            soc = predicted.get(soc_key, False)
            if hasattr(soc, "numel") and soc.numel():
                soc = bool(soc.bool().all().item())
            if soc:
                raise ValueError("SOC/spinor Hamiltonians are outside the initial cal_bandgap scope.")

            h_blocks = self._to_numpy_blocks(feature_to_block(predicted, model.idp))
            overlap_present = AtomicDataDict.NODE_OVERLAP_KEY in predicted
            s_blocks = self._to_numpy_blocks(feature_to_block(predicted, model.idp, overlap=True)) if overlap_present else None
        atom_norbs = []
        for symbol in atoms.get_chemical_symbols():
            try:
                type_index = model.idp.chemical_symbol_to_type[symbol]
            except KeyError as exc:
                raise ValueError(f"The model basis does not include element {symbol}.") from exc
            atom_norbs.append(int(model.idp.atom_norb[type_index]))
        if not h_blocks:
            raise ValueError("DeePTB did not produce any real-space Hamiltonian blocks.")
        model_metadata = {
            "basis": model.idp.basis,
            "idp_method": model.idp.method,
            "AtomicData_options": options,
            "dtype": str(model.dtype).split(".")[-1],
        }
        return h_blocks, s_blocks, atom_norbs, model_metadata

    def _prepare_hr2hk(self, h_blocks, s_blocks, model_metadata):
        """Rebuild DeePTB feature data from cached real-space blocks for HR2HK."""
        self._hr2hk_data = None
        self._hr2hk_h = None
        self._hr2hk_s = None
        if model_metadata.get("idp_method", "e3tb") != "e3tb":
            return False

        import torch
        from dptb.data import AtomicData, AtomicDataDict
        from dptb.data.interfaces.ham_to_feature import block_to_feature
        from dptb.data.transforms import OrbitalMapper
        from dptb.nn.hr2hk import HR2HK

        basis = model_metadata.get("basis")
        atomic_options = model_metadata.get("AtomicData_options")
        if not basis or not atomic_options:
            raise ValueError("The H/S cache lacks the DeePTB basis or graph cutoffs needed by HR2HK.")

        dtype = getattr(torch, model_metadata.get("dtype", "float32"))
        with _torch_default_dtype(dtype):
            idp = OrbitalMapper(basis=basis, method="e3tb", device="cpu")
            graph = AtomicData.from_ase(self._atoms, **atomic_options)
            if graph[AtomicDataDict.EDGE_INDEX_KEY].shape[1] == 0:
                return False
            data = AtomicData.to_AtomicDataDict(graph.to(device="cpu"))
            data = idp(data)
            block_to_feature(
                data,
                idp,
                blocks=h_blocks,
                overlap_blocks=s_blocks if s_blocks is not None else False,
            )
            # Convert every floating field (features, positions, edge vectors,
            # cell shifts); HR2HK mixes them with the k point in one dtype.
            for key, value in data.items():
                if torch.is_tensor(value) and value.dtype.is_floating_point:
                    data[key] = value.to(dtype=dtype, device="cpu")

            self._hr2hk_data = data
            self._hr2hk_h = HR2HK(idp=idp, dtype=dtype, device="cpu")
            self._hr2hk_s = None
            if s_blocks is not None:
                self._hr2hk_s = HR2HK(
                    idp=idp,
                    edge_field=AtomicDataDict.EDGE_OVERLAP_KEY,
                    node_field=AtomicDataDict.NODE_OVERLAP_KEY,
                    out_field=AtomicDataDict.OVERLAP_KEY,
                    overlap=True,
                    dtype=dtype,
                    device="cpu",
                )
        return True

    def _hr2hk_fourier(self, kpoint, *, overlap=False):
        import torch
        from dptb.data import AtomicDataDict

        transform = self._hr2hk_s if overlap else self._hr2hk_h
        if transform is None:
            raise ValueError("The checkpoint does not provide overlap blocks.")
        dtype = transform.dtype
        with _torch_default_dtype(dtype):
            data = dict(self._hr2hk_data)
            point = torch.as_tensor(np.asarray(kpoint).reshape(1, 3), dtype=dtype, device="cpu")
            data[AtomicDataDict.KPOINT_KEY] = torch.nested.as_nested_tensor([point])
            output_key = AtomicDataDict.OVERLAP_KEY if overlap else AtomicDataDict.HAMILTONIAN_KEY
            matrix = transform(data)[output_key][0].detach().cpu().numpy()
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"DeePTB HR2HK produced non-finite {'S' if overlap else 'H'}(k).")
        return sparse.csr_matrix(np.asarray(matrix, dtype=np.complex128))

    @staticmethod
    def _assemble_sparse_blocks(blocks, atom_norbs, kpoint):
        return assemble_sparse_blocks(blocks, atom_norbs, kpoint)

    def _make_solver(self, h_blocks, s_blocks, atom_norbs, model_metadata):
        if self.output_options["all_bands"] and self.solver_options["method"] not in ("auto", "dense"):
            raise ValueError("all_bands=True requires the dense solver.")
        dimension = sum(atom_norbs)
        if dimension < 2:
            raise ValueError("At least two spatial orbitals are required for an occupied/unoccupied gap.")
        nel_atom = self.occupation_options["nel_atom"]
        if nel_atom is None:
            from dpnegf.utils.constants import valence_electron
            nel_atom = valence_electron
        electrons = 0.0
        for symbol in self._atoms.get_chemical_symbols():
            if symbol not in nel_atom:
                raise ValueError(f"No valence electron count was provided for element {symbol}.")
            electrons += float(nel_atom[symbol])
        electrons -= _finite_number(self.occupation_options["charge"], "charge")
        if electrons <= 0:
            raise ValueError("The electron count must be positive after applying charge.")
        occupied_float = electrons / 2.0
        occupied = int(round(occupied_float))
        if not math.isclose(occupied_float, occupied, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("The initial calculator supports nonmagnetic even-electron integer filling only.")
        if not 1 <= occupied < dimension:
            raise ValueError(f"Occupied band index {occupied} is outside the {dimension}-orbital spectrum.")
        self._electron_count = float(electrons)
        if self._model is not None and getattr(self._model, "soc_param", None) is not None:
            raise ValueError("SOC/spinor Hamiltonians are outside the initial cal_bandgap scope.")

        if self.output_options["all_bands"]:
            ranks = list(range(1, dimension + 1))
        else:
            side = int(self.output_options["bands_per_side"])
            ranks = list(range(max(1, occupied - side + 1), min(dimension, occupied + side) + 1))
        method = self.solver_options["method"]
        if method == "auto":
            method = "dense" if dimension <= self.solver_options["dense_limit"] else "inertia"
        if self.output_options["all_bands"] and method != "dense":
            raise ValueError("The selected automatic solver is sparse; all_bands requires dimension <= dense_limit or method='dense'.")
        self._resolved_method = method
        self._backend_plan = resolve_inertia_backend(
            dimension=dimension, method=method, solver_options=self.solver_options,
        )
        self.runtime = InertiaBackendRuntime(self._backend_plan)
        matrix_pair = BlochMatrixPair(
            h_blocks, s_blocks, atom_norbs,
            mode=self.solver_options["bloch_assembly"], runtime=self.runtime,
        )

        def solve(kpoint, shift_hint=None, secondary_shift_hint=None):
            started = time.perf_counter()
            self.runtime.log_plan(self.solver_options)
            try:
                h, s = matrix_pair.assemble(kpoint)
                self._check_hermitian(h, "H")
                self._check_hermitian(s, "S")
                if method == "dense":
                    spectrum, allowance = _solve_dense(h, s, ranks)
                    return spectrum, allowance, "dense", 0
                if method == "inertia":
                    spectrum, allowance, probes = _solve_inertia(
                        h, s, ranks, self.solver_options,
                        plan=self._backend_plan, stats=self.runtime.stats, runtime=self.runtime,
                    )
                    return spectrum, allowance, "inertia", probes
                if method == "shift-invert":
                    spectrum, allowance, probes, solver_name = _solve_shift_invert(
                        h, s, ranks, self.solver_options, shift_hint=shift_hint,
                        plan=self._backend_plan, stats=self.runtime.stats, runtime=self.runtime,
                        secondary_shift_hint=secondary_shift_hint,
                    )
                    return spectrum, allowance, solver_name, probes
                raise ValueError(f"Unknown spectrum solver {method!r}.")
            finally:
                self.runtime.stats.solver_seconds += time.perf_counter() - started

        return occupied, ranks, solve, matrix_pair

    @staticmethod
    def _check_hermitian(matrix, name):
        check_hermitian(matrix, name)

    @staticmethod
    def _band_edges(evaluations, occupied):
        ordered = sorted(evaluations.items(), key=lambda item: item[0])
        valence = [(key, value["spectrum"][occupied][0]) for key, value in ordered]
        conduction = [(key, value["spectrum"][occupied + 1][0]) for key, value in ordered]
        vbm_key, vbm = max(valence, key=lambda item: item[1])
        cbm_key, cbm = min(conduction, key=lambda item: item[1])
        direct_gap = min(value["spectrum"][occupied + 1][0] - value["spectrum"][occupied][0]
                         for _, value in ordered)
        uncertainty = max((value["allowance"] for _, value in ordered), default=0.0)
        return {
            "vbm_eV": float(vbm), "vbm_k_fractional": [float(vbm_key)],
            "cbm_eV": float(cbm), "cbm_k_fractional": [float(cbm_key)],
            "signed_gap_eV": float(cbm - vbm),
            "band_gap_eV": float(max(0.0, cbm - vbm)),
            "minimum_direct_gap_eV": float(direct_gap),
            "numerical_allowance_eV": float(uncertainty),
        }

    def _refine_extrema_quadratic(self, evaluations, evaluate, occupied, xatol=1e-5):
        for band_rank, sign, better in (
            (occupied, -1.0, max), (occupied + 1, 1.0, min),
        ):
            converged = False
            for _ in range(3):
                points = sorted(evaluations)
                if len(points) < 3:
                    return False
                energies = [evaluations[x]["spectrum"][band_rank][0] for x in points]
                index = int(np.argmax(energies) if better is max else np.argmin(energies))
                center = points[index]
                nearest = sorted(points, key=lambda x: abs(x - center))[:5]
                offsets = np.asarray([x - center for x in nearest], dtype=float)
                values = np.asarray([
                    evaluations[x]["spectrum"][band_rank][0] for x in nearest
                ])
                design = np.column_stack((np.ones(len(offsets)), offsets, 0.5 * offsets ** 2))
                if np.linalg.matrix_rank(design) < 3:
                    return False
                coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
                curvature = float(coefficients[2])
                if not math.isfinite(curvature) or sign * curvature <= 0.0:
                    return False
                offset = float(-coefficients[1] / curvature)
                if (
                    not math.isfinite(offset)
                    or offset < float(np.min(offsets)) - 1e-12
                    or offset > float(np.max(offsets)) + 1e-12
                ):
                    return False
                coordinate = center + offset
                if not -1e-12 <= coordinate <= 0.5 + 1e-12:
                    return False
                evaluate(float(np.clip(coordinate, 0.0, 0.5)))
                if abs(offset) <= xatol:
                    converged = True
                    break
            if not converged:
                return False
        return True

    def _refine_extrema(self, evaluations, evaluate, occupied, xatol=1e-5):
        points = sorted(evaluations)
        if len(points) < 2:
            return
        # Candidate intervals for -E_v and E_c are independent: refine each
        # band only around its own local extrema (including grid endpoints).
        last = len(points) - 1
        candidates = {occupied: set(), occupied + 1: set()}
        for band_rank, better in ((occupied, max), (occupied + 1, min)):
            sequence = [evaluations[x]["spectrum"][band_rank][0] for x in points]
            for i in range(len(points)):
                neighbours = [sequence[j] for j in (i - 1, i + 1) if 0 <= j <= last]
                if sequence[i] == better([sequence[i], *neighbours]):
                    if i > 0:
                        candidates[band_rank].add((points[i - 1], points[i]))
                    if i < last:
                        candidates[band_rank].add((points[i], points[i + 1]))
        for band_rank, sign in ((occupied, -1.0), (occupied + 1, 1.0)):
            for left, right in sorted(candidates[band_rank]):
                result = minimize_scalar(
                    lambda x: sign * evaluate(float(x))["spectrum"][band_rank][0],
                    bounds=(left, right), method="bounded",
                    options={"xatol": xatol, "maxiter": 32},
                )
                evaluate(float(result.x))

    def _run_periodic(self, evaluate, occupied, axis):
        n_k = int(self.k_options["initial_nk"])
        min_nk = int(self.k_options["min_nk"])
        max_nk = int(self.k_options["max_nk"])
        previous = None
        convergence = []
        converged = False
        while True:
            for coordinate in np.linspace(0.0, 0.5, n_k):
                evaluate(float(coordinate))
            edges = self._band_edges(self._evaluations, occupied)
            delta = None
            stable = False
            if previous is not None:
                delta = max(abs(edges["vbm_eV"] - previous["vbm_eV"]),
                            abs(edges["cbm_eV"] - previous["cbm_eV"]))
                stable = delta + 2.0 * edges["numerical_allowance_eV"] <= self.k_options["gap_tol"]
                # Coarse grids can be accidentally stable at a local extremum
                # of the sampled band edges; convergence is only accepted once
                # the grid reaches min_nk.
                converged = bool(stable and n_k >= min_nk)
            next_n = 2 * (n_k - 1) + 1
            stop = converged or next_n > max_nk
            convergence.append({
                "nk": n_k, "vbm_eV": edges["vbm_eV"], "cbm_eV": edges["cbm_eV"],
                "max_edge_change_eV": None if delta is None else float(delta),
                "numerical_allowance_eV": edges["numerical_allowance_eV"],
                "converged": bool(converged),
            })
            if previous is None:
                log.info(
                    "cal_bandgap k-grid nk=%d: gap=%.6f eV (VBM=%.6f, CBM=%.6f eV); first grid level.",
                    n_k, edges["signed_gap_eV"], edges["vbm_eV"], edges["cbm_eV"],
                )
            else:
                gap_change = abs(edges["signed_gap_eV"] - previous["signed_gap_eV"])
                if converged:
                    outcome = f"converged (tolerance {self.k_options['gap_tol']:g} eV)"
                elif stop:
                    outcome = f"not converged within max_nk={max_nk}"
                elif n_k < min_nk and stable:
                    outcome = f"stable but below min_nk={min_nk}, refining"
                else:
                    outcome = "refining"
                log.info(
                    "cal_bandgap k-grid nk=%d: gap=%.6f eV; band-edge change %.6f eV, gap change %.6f eV -> %s.",
                    n_k, edges["signed_gap_eV"], delta, gap_change, outcome,
                )
            if stop:
                break
            previous, n_k = edges, next_n

        mass_enabled = getattr(self, "output_options", {}).get("effective_mass", False)
        if self.k_options["local_refine"] or mass_enabled:
            old_edges = self._band_edges(self._evaluations, occupied)
            position_tol = getattr(self, "effective_mass_options", {}).get("position_tol", 1e-5)
            strategy = getattr(self, "effective_mass_options", {}).get("sampling_strategy", "adaptive")
            quadratic_refinement = mass_enabled and strategy in ("adaptive", "five_point")
            refined = False
            if quadratic_refinement:
                refined = self._refine_extrema_quadratic(
                    self._evaluations, evaluate, occupied, xatol=position_tol,
                )
                if not refined:
                    log.info("cal_bandgap: quadratic band-edge refinement failed; falling back to bounded search.")
            if not quadratic_refinement or not refined:
                self._refine_extrema(self._evaluations, evaluate, occupied, xatol=position_tol)
            new_edges = self._band_edges(self._evaluations, occupied)
            if convergence:
                convergence[-1]["local_refinement_change_eV"] = float(max(
                    abs(new_edges["vbm_eV"] - old_edges["vbm_eV"]),
                    abs(new_edges["cbm_eV"] - old_edges["cbm_eV"]),
                ))
                revoked = convergence[-1]["local_refinement_change_eV"] + 2 * new_edges["numerical_allowance_eV"] > self.k_options["gap_tol"]
                if revoked:
                    converged = False
                    convergence[-1]["converged"] = False
                log.info(
                    "cal_bandgap local refinement: band-edge change %.6f eV%s.",
                    convergence[-1]["local_refinement_change_eV"],
                    "; convergence revoked" if revoked else "",
                )

        return converged, convergence

    def _save_outputs(self, result):
        if self.results_path is None:
            return
        self.results_path.mkdir(parents=True, exist_ok=True)
        with (self.results_path / "gap.json").open("w", encoding="utf-8") as stream:
            metadata = {key: value for key, value in result.items() if key != "k_spectra"}
            json.dump(metadata, stream, indent=2, sort_keys=True)

        k_values = sorted(self._evaluations)
        ranks = result["band_indices"]
        eigenvalues = np.asarray([
            [self._evaluations[key]["spectrum"][rank][0] for rank in ranks]
            for key in k_values
        ], dtype=float)
        eigenvalue_allowances = np.asarray([
            [self._evaluations[key]["spectrum"][rank][1] for rank in ranks]
            for key in k_values
        ], dtype=float)
        kpoints = np.zeros((len(k_values), 3), dtype=float)
        if result["structure_mode"] == "periodic":
            kpoints[:, result["periodic_axis"]] = k_values
        from dpnegf.band.bandgap_cache import bandgap_result_identity

        bands_metadata = {
            "schema_version": 2,
            "bandgap_result_identity": bandgap_result_identity(result),
            "spectrum_source": result["spectrum_source"],
            "spectrum_reusable": result["spectrum_reusable"],
        }
        np.savez_compressed(
            self.results_path / "bands.npz", kpoints_fractional=kpoints,
            band_indices=np.asarray(ranks, dtype=int), eigenvalues_eV=eigenvalues,
            eigenvalue_allowances_eV=eigenvalue_allowances,
            metadata=np.asarray(json.dumps(bands_metadata, sort_keys=True)),
        )
        with (self.results_path / "bands.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["kx_fractional", "ky_fractional", "kz_fractional", "band_index", "energy_eV", "numeric_allowance_eV"])
            for kpoint, row, allowances in zip(kpoints, eigenvalues, eigenvalue_allowances):
                for rank, energy, allowance in zip(ranks, row, allowances):
                    writer.writerow([*kpoint.tolist(), rank, f"{energy:.12g}", f"{allowance:.12g}"])

        with (self.results_path / "band_edges.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["k_fractional", "vbm_eV", "cbm_eV", "direct_gap_eV", "numerical_allowance_eV"])
            for key in k_values:
                item = self._evaluations[key]
                writer.writerow([
                    key, item["spectrum"][result["occupied_bands"]][0],
                    item["spectrum"][result["occupied_bands"] + 1][0],
                    item["spectrum"][result["occupied_bands"] + 1][0] - item["spectrum"][result["occupied_bands"]][0],
                    item["allowance"],
                ])
        if self.output_options["plot"]:
            self._plot_outputs(result, k_values, ranks, eigenvalues)
        from dpnegf.band.bandgap_cache import write_bandgap_state

        run_config = self.results_path.parent / "run_config.json"
        write_bandgap_state(
            self.results_path, result, self.task_options,
            structure=self.structure,
            checkpoint=None if result.get("cache", {}).get("legacy_migration") else self.checkpoint,
            run_config=run_config if run_config.is_file() else None,
        )

    def _plot_outputs(self, result, k_values, ranks, eigenvalues):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        reference = 0.5 * (result["vbm_eV"] + result["cbm_eV"])
        relative = eigenvalues - reference
        window = self.output_options["plot_window"]
        fig = Figure(figsize=(8, 5), dpi=150)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        x = np.asarray(k_values) if result["structure_mode"] == "periodic" else np.zeros(len(k_values))
        for column, _rank in enumerate(ranks):
            energies = relative[:, column]
            if window is not None:
                visible = (energies >= window[0]) & (energies <= window[1])
                energies = np.where(visible, energies, np.nan)
            if result["structure_mode"] == "finite":
                if np.isfinite(energies[0]):
                    ax.hlines(energies[0], -0.3, 0.3, color="#245b91", linewidth=0.8)
            else:
                ax.plot(x, energies, color="#245b91", linewidth=0.8)
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.6)
        ax.set_ylabel("Energy relative to mid-gap (eV)")
        ax.set_xlabel("Fractional k along periodic axis" if result["structure_mode"] == "periodic" else "Finite structure")
        title = "Calculated near-gap spectrum"
        if result.get("below_requested_resolution"):
            title += " (gap below requested resolution)"
        ax.set_title(title)
        if result["structure_mode"] == "finite":
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([0], ["finite"])
        fig.tight_layout()
        fig.savefig(self.results_path / "bands.png")

        gap_fig = Figure(figsize=(8, 4), dpi=150)
        FigureCanvasAgg(gap_fig)
        gap_ax = gap_fig.add_subplot(111)
        vbm = np.asarray([self._evaluations[key]["spectrum"][result["occupied_bands"]][0] for key in k_values])
        cbm = np.asarray([self._evaluations[key]["spectrum"][result["occupied_bands"] + 1][0] for key in k_values])
        gap_ax.plot(x, vbm - reference, "o-", label="VBM")
        gap_ax.plot(x, cbm - reference, "o-", label="CBM")
        gap_ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.6)
        gap_ax.set_ylabel("Energy relative to mid-gap (eV)")
        gap_ax.set_xlabel("Fractional k along periodic axis" if result["structure_mode"] == "periodic" else "Finite structure")
        axis = result["periodic_axis"]
        vbm_x = result["vbm_k_fractional"][axis] if axis is not None else 0.0
        cbm_x = result["cbm_k_fractional"][axis] if axis is not None else 0.0
        for edge_x, edge_e in ((vbm_x, result["vbm_eV"]), (cbm_x, result["cbm_eV"])):
            gap_ax.plot(
                [edge_x], [edge_e - reference], marker="o", markersize=9,
                markerfacecolor="none", markeredgecolor="#b03a2e",
                markeredgewidth=1.5, linestyle="none",
            )
        gap_ax.set_title(f"band gap = {result['signed_gap_eV']:.4f} eV ({result['gap_status']})")
        gap_ax.annotate(
            f"VBM = {result['vbm_eV']:.4f} eV @ k={result['vbm_k_fractional']}\n"
            f"CBM = {result['cbm_eV']:.4f} eV @ k={result['cbm_k_fractional']}",
            xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )
        gap_ax.legend()
        gap_fig.tight_layout()
        gap_fig.savefig(self.results_path / "gap.png")

    def _resume_existing_legacy_migration(self, prepared):
        from dpnegf.band.bandgap_cache import BandGapCacheInspector, load_hs_blocks
        from dpnegf.band.effective_mass import EffectiveMassCalculator
        from dpnegf.band.legacy_cache import validate_legacy_structure

        inspection = BandGapCacheInspector(self.results_path).inspect()
        result = inspection.bandgap_result or {}
        migration = (result.get("cache") or {}).get("legacy_migration") or {}
        requested = prepared["migration"]
        if not inspection.ready:
            raise ValueError("The migrated bandgap cache is invalid: " + "; ".join(inspection.messages))
        if (
            migration.get("source") != str(prepared["source"])
            or migration.get("migration_identity") != requested["migration_identity"]
        ):
            raise ValueError(
                "Legacy migration inputs or solver options have changed. "
                "Use a new output directory."
            )
        _, _, atom_norbs, _ = load_hs_blocks(
            inspection.hs_cache_path, expected_key=result["cache"]["hs_fingerprint"],
        )
        validate_legacy_structure(result, self._atoms, atom_norbs, *self._legacy_structure_mode)
        calculator = EffectiveMassCalculator.from_bandgap_cache(
            self.results_path, options=self.effective_mass_options,
            results_path=self.results_path / "effective_mass",
            plot=self.output_options["plot"],
        )
        result["effective_mass"] = calculator.compute()
        return result

    def _compute_legacy_effective_mass_in_directory(self, staging, prepared):
        from dpnegf.band.bandgap_cache import BandGapEvaluationSession
        from dpnegf.band.effective_mass import EffectiveMassCalculator
        from dpnegf.band.legacy_cache import migrate_legacy_bandgap_cache

        result, self._evaluations = migrate_legacy_bandgap_cache(
            prepared["source"], staging, self.task_options,
            atoms=self._atoms, mode=self._legacy_structure_mode[0],
            axis=self._legacy_structure_mode[1],
            reuse_spectra=self.cache_options["reuse_spectra"],
            verify_band_edges=self.cache_options["verify_band_edges"],
            prepared=prepared,
        )
        self._five_point_evaluations = {}
        result["solver_statistics"]["stage_wall_seconds"] = (
            time.perf_counter() - self._gap_stage_started
        )
        self._save_outputs(result)
        session = BandGapEvaluationSession(
            result, self.task_options, staging / "hs_blocks.npz",
            staging / "hs_blocks_spectra",
        )
        session._evaluations.update(self._evaluations)
        calculator = EffectiveMassCalculator(
            result, evaluate=session.evaluate, options=self.effective_mass_options,
            results_path=staging / "effective_mass", plot=self.output_options["plot"],
            spectrum_source=session.spectrum_source, runtime=session.runtime,
        )
        calculator._session = session
        result["effective_mass"] = calculator.compute()
        return result

    def _finalize_legacy_migration(self, staging, destination, result):
        from dpnegf.band.bandgap_cache import (
            BandGapCacheInspector, _atomic_write_json, write_bandgap_state,
        )

        disk_path = staging / "gap.json"
        disk_result = json.loads(disk_path.read_text(encoding="utf-8"))
        final_hs = destination / "hs_blocks.npz"
        disk_result["cache"]["path"] = str(final_hs)
        result["cache"]["path"] = str(final_hs)
        _atomic_write_json(disk_path, disk_result)
        run_config = destination.parent / "run_config.json"
        write_bandgap_state(
            staging, disk_result, self.task_options, structure=self.structure,
            checkpoint=None, run_config=run_config if run_config.is_file() else None,
        )
        migration = disk_result["cache"]["legacy_migration"]
        _atomic_write_json(staging / "migration_complete.json", {
            "schema_version": 1,
            "migration_version": migration["migration_version"],
            "migration_identity": migration["migration_identity"],
            "matrix_identity": disk_result["matrix_identity"],
            "status": "complete",
        })
        inspection = BandGapCacheInspector(staging).inspect()
        if not inspection.ready:
            raise ValueError(
                "The staged legacy migration is incomplete: " + "; ".join(inspection.messages)
            )
        if not (staging / "effective_mass" / "effective_mass.json").is_file():
            raise ValueError("The staged legacy migration lacks effective-mass output.")

    def _compute_legacy_effective_mass(self):
        if self.results_path is None:
            raise ValueError("effective_mass_only cache recovery requires an output results path.")
        from dpnegf.band.legacy_cache import (
            legacy_results_directory, prepare_legacy_migration,
        )

        source = legacy_results_directory(self.cache_options["legacy_path"]).resolve()
        destination = self.results_path.resolve()
        if source == destination:
            raise ValueError("Legacy recovery must write to a separate output directory.")
        self._atoms, mode, axis = self._read_structure()
        self._legacy_structure_mode = (mode, axis)
        prepared = prepare_legacy_migration(
            source, self.task_options, atoms=self._atoms, mode=mode, axis=axis,
            reuse_spectra=self.cache_options["reuse_spectra"],
            verify_band_edges=self.cache_options["verify_band_edges"],
        )
        if (destination / "migration_complete.json").is_file():
            return self._resume_existing_legacy_migration(prepared)
        if destination.exists() and any(destination.iterdir()):
            raise ValueError(
                "The legacy migration destination is nonempty or was produced by an older "
                "implementation. Use a new output directory."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        lock_name = hashlib.sha256(str(destination).encode("utf-8")).hexdigest()[:16]
        lock_path = destination.parent / f".dpnegf-migration-{lock_name}.lock"
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise RuntimeError(
                f"Another legacy migration is publishing to {destination}: {lock_path}"
            ) from exc
        os.close(lock_fd)
        staging = Path(tempfile.mkdtemp(
            prefix=".dpnegf-migration-", dir=destination.parent,
        ))
        published = False
        original_results_path = self.results_path
        try:
            self.results_path = staging
            result = self._compute_legacy_effective_mass_in_directory(staging, prepared)
            self._finalize_legacy_migration(staging, destination, result)
            if destination.exists():
                destination.rmdir()
            os.replace(staging, destination)
            published = True
            self.results_path = destination
            log.info(
                "Legacy bandgap restored without global k search; strategy=%s, migrated %d spectra.",
                result["cache"]["legacy_migration"]["strategy"],
                result["cache"]["spectrum_migrations"],
            )
            return result
        finally:
            self.results_path = destination if published else original_results_path
            if staging.exists():
                shutil.rmtree(staging)
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    def _compute_wavefunctions(self, result, pair):
        from dpnegf.band.wavefunction import compute_wavefunctions
        from threadpoolctl import threadpool_limits

        path = self.results_path / "wavefunctions" if self.results_path is not None else None
        with threadpool_limits(limits=1):
            result["wavefunction"], self.wavefunction_states = compute_wavefunctions(
                pair, self._atoms, result, self.wavefunction_options, self.solver_options, path,
            )
        return result

    def _compute_wavefunction_only(self):
        from dpnegf.band.wavefunction import check_recovery_destination, restore_wavefunction_inputs

        inspector = check_recovery_destination(
            self.cache_options["legacy_path"], self.results_path, self.checkpoint,
        )
        result, self._atoms, pair, verified = restore_wavefunction_inputs(
            inspector, self.structure, self.cache_options, self.solver_options,
        )
        axis = result["periodic_axis"]
        mode = result["structure_mode"]
        if not verified:
            # Older ASE runs have no structure file hash. Match the full original input key.
            cache = result["cache"]
            key = self._cache_key(self._atoms, mode, axis, cache.get("source_fingerprint"))
            if key != cache["hs_fingerprint"]:
                raise ValueError("Cannot verify the original structure against the H/S cache.")
        if self.structure_options["mode"] not in ("auto", mode):
            raise ValueError("Structure mode conflicts with the cached bandgap.")
        for pbc in (self.pbc_override, self.structure_options["pbc"]):
            if pbc is not None and not np.all(self._atoms.pbc == pbc):
                raise ValueError("PBC conflicts with the cached bandgap.")
        length = self.structure_options["periodic_length"]
        if length is not None and (axis is None or not math.isclose(length, self._atoms.cell.lengths()[axis])):
            raise ValueError("Periodic length conflicts with the cached bandgap.")
        if not result["converged"] and any(k in ("VBM", "CBM") for k in self.wavefunction_options["kpoints"]):
            raise ValueError("Cached band edges are not converged. Specify explicit wavefunction kpoints.")
        log.info("Restored H/S blocks from %s. Skipping inference and bandgap search.",
                 result["cache"]["source_results"])
        return self._compute_wavefunctions(result, pair)

    def compute(self):
        """Compute and return a JSON-compatible result dictionary."""
        self._gap_stage_started = time.perf_counter()
        self.wavefunction_states = []
        if self.cache_options["mode"] == "wavefunction_only":
            return self._compute_wavefunction_only()
        if self.cache_options["mode"] == "effective_mass_only":
            return self._compute_legacy_effective_mass()
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            threadpool_limits = None
            log.info("threadpoolctl is not installed; BLAS thread limiting is skipped.")

        self._atoms, mode, axis = self._read_structure()
        if self.output_options["wavefunction"]:
            from dpnegf.band.wavefunction import resolve_kpoints

            explicit = [k for k in self.wavefunction_options["kpoints"] if k not in ("VBM", "CBM")]
            resolve_kpoints(explicit, axis, {})
        log.info(
            "cal_bandgap: %s, %d atoms, mode=%s%s.",
            self._atoms.get_chemical_formula(), len(self._atoms), mode,
            f", periodic axis={axis}" if mode == "periodic" else "",
        )
        source_fingerprint = self._source_fingerprint()
        cache_path = self._cache_path()
        cache_key = self._cache_key(self._atoms, mode, axis, source_fingerprint)
        self._hs_cache_key = cache_key
        self._legacy_hs_cache_keys = []
        self._cache_legacy_keys = []
        hs_load_started = time.perf_counter()
        cached = self._load_cached_blocks(cache_path, cache_key)
        hs_load_seconds = time.perf_counter() - hs_load_started
        cache_hit = cached is not None
        content_hit = False
        if cache_hit:
            log.info("cal_bandgap: H/S cache hit (%s); skipping model build and inference.", cache_path)
            h_blocks, s_blocks, atom_norbs, model_metadata = cached
            self._legacy_hs_cache_keys = [
                key for key in self._cache_legacy_keys if key != cache_key
            ]
            cache_status = "hit"
        else:
            candidate = self._load_cached_block_candidate(cache_path)
            log.info("cal_bandgap: running DeePTB inference once for the full structure.")
            h_blocks, s_blocks, atom_norbs, model_metadata = self._predict_blocks(self._atoms)
            if candidate is not None:
                from dpnegf.band.bandgap_cache import (
                    _HS_CACHE_ABS_TOL,
                    hs_blocks_within_tolerance,
                )

                cached_key, cached_data, older_keys = candidate
                cached_h, cached_s = cached_data[0], cached_data[1]
                if hs_blocks_within_tolerance(h_blocks, s_blocks, cached_h, cached_s):
                    content_hit = True
                    aliases = list(dict.fromkeys([cached_key, *older_keys]))
                    aliases = [key for key in aliases if key != cache_key]
                    if self.cache_options["save"]:
                        self._hs_cache_key = cache_key
                        self._legacy_hs_cache_keys = aliases
                        self._write_cached_blocks(
                            cache_path, cache_key, h_blocks, s_blocks, atom_norbs, model_metadata,
                            legacy_keys=aliases,
                        )
                    else:
                        self._hs_cache_key = cached_key
                        self._legacy_hs_cache_keys = [
                            key for key in older_keys if key != cached_key
                        ]
                    log.info(
                        "cal_bandgap: inferred H/S matches cached blocks within "
                        "absolute tolerance %.1g eV; reusing compatible spectra "
                        "despite the provenance mismatch.",
                        _HS_CACHE_ABS_TOL,
                    )
            if content_hit:
                cache_status = "content_verified"
            else:
                cache_status = "miss"
                self._hs_cache_key = cache_key
                self._legacy_hs_cache_keys = []
                if self.cache_options["save"]:
                    self._write_cached_blocks(
                        cache_path, cache_key, h_blocks, s_blocks, atom_norbs, model_metadata,
                    )

        self._evaluations = {}
        occupied, ranks, solve, matrix_pair = self._make_solver(
            h_blocks, s_blocks, atom_norbs, model_metadata,
        )
        if self.output_options["wavefunction"]:
            from dpnegf.band.wavefunction import resolve_bands

            resolve_bands(self.wavefunction_options["bands"], occupied, matrix_pair.dimension)
        self.runtime.stats.hs_load_seconds += hs_load_seconds
        log.info(
            "cal_bandgap: %d orbitals, %.4g electrons, %d occupied bands; solving bands %d..%d; spectrum solver: %s.",
            sum(atom_norbs), self._electron_count, occupied, ranks[0], ranks[-1], self._resolved_method,
        )
        isolation_required = bool(content_hit or self._legacy_hs_cache_keys)
        from dpnegf.band.bandgap_cache import build_matrix_identity, hs_blocks_content_fingerprint

        hs_content = hs_blocks_content_fingerprint(h_blocks, s_blocks)
        self._hs_content_fingerprint = hs_content
        self._matrix_identity = build_matrix_identity(hs_content, atom_norbs)
        spectrum_source = build_spectrum_source(
            hs_content_fingerprint=hs_content,
            solver_options=self.solver_options,
            occupied_bands=occupied,
            band_indices=ranks,
            atom_norbs=atom_norbs,
            resolved_method=self._resolved_method,
            resolved_backend=self._backend_plan.selected,
            five_point_isolated=isolation_required,
        )
        five_point_isolated = isolation_required
        five_point_hs_content = hs_content
        self._five_point_evaluations = {}
        solver_names = set()
        spectrum_cache_counts = {"hits": 0, "misses": 0, "migrations": 0}

        def evaluate(coordinate, source="bandgap"):
            coordinate = float(coordinate)
            if mode == "periodic":
                if not -1e-12 <= coordinate <= 0.5 + 1e-12:
                    raise ValueError("One-dimensional k coordinates must lie in [0, 0.5].")
                kpoint = np.zeros(3, dtype=float)
                kpoint[axis] = coordinate
                key = float(round(coordinate, 12))
            else:
                kpoint = np.zeros(3, dtype=float)
                key = 0.0
            isolated_five_point = source == "effective_mass_five_point" and five_point_isolated
            evaluations = self._five_point_evaluations if isolated_five_point else self._evaluations
            if key not in evaluations:
                snapshot = self.runtime.stats.snapshot()
                cache_metadata = {}
                kpoint = np.asarray(kpoint, dtype=float).round(12)
                if isolated_five_point:
                    from dpnegf.band.bandgap_cache import five_point_spectrum_identity

                    identity = five_point_spectrum_identity(
                        kpoint, ranks, occupied, five_point_hs_content, self.solver_options,
                        matrix_identity=self._matrix_identity,
                        resolved_method=self._resolved_method,
                        selected_backend=self._backend_plan.selected,
                    )
                else:
                    identity = self._spectrum_identity(kpoint, ranks, occupied)
                spectrum_path = self._spectrum_cache_path(identity)
                cached_spectrum = self._load_cached_spectrum(
                    spectrum_path, identity, ranks, metadata_out=cache_metadata,
                )
                migrated = False
                if cached_spectrum is None and not isolated_five_point:
                    for legacy_key in self._legacy_hs_cache_keys:
                        legacy_identity = self._spectrum_identity(
                            kpoint, ranks, occupied, hs_cache_key=legacy_key,
                        )
                        legacy_path = self._spectrum_cache_path(legacy_identity)
                        cached_spectrum = self._load_cached_spectrum(
                            legacy_path, legacy_identity, ranks, metadata_out=cache_metadata,
                        )
                        if cached_spectrum is not None:
                            migrated = True
                            spectrum_cache_counts["migrations"] += 1
                            break
                if cached_spectrum is None:
                    shift_hint = None
                    secondary_shift_hint = None
                    if self._resolved_method == "shift-invert" and evaluations:
                        nearest = min(evaluations, key=lambda item: abs(item - key))
                        previous_spectrum = evaluations[nearest]["spectrum"]
                        shift_hint, secondary_shift_hint = choose_hints(
                            spectrum=previous_spectrum, ranks=ranks, occ=occupied,
                            source=source, policy=self.solver_options["shift_hint_policy"],
                        )
                    spectrum, allowance, solver_name, probes = solve(
                        kpoint, shift_hint=shift_hint,
                        secondary_shift_hint=secondary_shift_hint,
                    )
                    spectrum_cache_counts["misses"] += 1
                else:
                    spectrum, allowance, solver_name, probes = cached_spectrum
                    spectrum_cache_counts["hits"] += 1
                if cached_spectrum is None or migrated:
                    statistics = self.runtime.statistics_since(snapshot)
                    self._save_cached_spectrum(
                        spectrum_path, identity, spectrum, ranks, allowance, solver_name, probes,
                        statistics=statistics,
                        source_metadata=cache_metadata if migrated else None,
                    )
                evaluations[key] = {
                    "spectrum": spectrum, "allowance": float(allowance),
                    "solver": solver_name, "inertia_probes": int(probes),
                    "source": source,
                    "cache_metadata": cache_metadata,
                    "solver_statistics": self.runtime.statistics_since(snapshot),
                }
                solver_names.add(solver_name)
            return evaluations[key]

        with threadpool_limits(limits=1) if threadpool_limits is not None else contextlib.nullcontext():
            if mode == "finite":
                evaluate(0.0)
                converged, convergence = True, []
            else:
                converged, convergence = self._run_periodic(evaluate, occupied, axis)
            base_edges = self._band_edges(self._evaluations, occupied)
            if mode == "periodic" and self.output_options["plot_nk"]:
                for coordinate in np.linspace(0.0, 0.5, int(self.output_options["plot_nk"])):
                    evaluate(float(coordinate))
                edges_with_plot = self._band_edges(self._evaluations, occupied)
                plot_change = max(
                    abs(edges_with_plot["vbm_eV"] - base_edges["vbm_eV"]),
                    abs(edges_with_plot["cbm_eV"] - base_edges["cbm_eV"]),
                )
                if convergence:
                    convergence[-1]["plot_added_change_eV"] = float(plot_change)
                revoked = plot_change + 2 * edges_with_plot["numerical_allowance_eV"] > self.k_options["gap_tol"]
                if revoked:
                    converged = False
                    if convergence:
                        convergence[-1]["converged"] = False
                log.info(
                    "cal_bandgap: added %d plot k points; band-edge change %.6f eV%s.",
                    int(self.output_options["plot_nk"]), plot_change,
                    "; convergence revoked" if revoked else "",
                )
                base_edges = edges_with_plot

        signed_gap = base_edges["signed_gap_eV"]
        uncertainty = 2 * base_edges["numerical_allowance_eV"]
        if signed_gap > uncertainty:
            gap_status = "positive_gap"
        elif signed_gap < -uncertainty:
            gap_status = "band_overlap"
        else:
            gap_status = "unresolved_zero_gap"
        for edge_key in ("vbm_k_fractional", "cbm_k_fractional"):
            coordinate = base_edges[edge_key][0]
            base_edges[edge_key] = (
                [float(coordinate) if i == axis else 0.0 for i in range(3)]
                if mode == "periodic" else [0.0, 0.0, 0.0]
            )
        gap_statistics = self.runtime.statistics()
        gap_statistics["cached_inertia_backends"] = sorted({
            item["cache_metadata"]["actual_inertia_backend"]
            for item in self._evaluations.values()
            if item["cache_metadata"].get("actual_inertia_backend") is not None
        })
        gap_statistics["cached_selected_inertia_backends"] = sorted({
            item["cache_metadata"]["selected_inertia_backend"]
            for item in self._evaluations.values()
            if item["cache_metadata"].get("selected_inertia_backend") is not None
        })
        result = {
            "algorithm_version": _ALGORITHM_VERSION,
            "spectrum_source": spectrum_source,
            "matrix_identity": self._matrix_identity,
            "solver_statistics": gap_statistics,
            "spectrum_reusable": gap_statistics["spectrum_reusable"],
            "structure_mode": mode,
            "gap_type": "periodic_band_gap" if mode == "periodic" else "finite_homo_lumo_gap",
            "periodic_axis": int(axis) if mode == "periodic" else None,
            "formula": self._atoms.get_chemical_formula(),
            "n_atoms": len(self._atoms),
            "atomic_numbers": self._atoms.numbers.tolist(),
            "positions_angstrom": self._atoms.positions.tolist(),
            "n_orbitals": int(sum(atom_norbs)),
            "checkpoint": str(self.checkpoint) if self.checkpoint is not None else None,
            "cell_angstrom": np.asarray(self._atoms.cell, dtype=float).tolist(),
            "pbc": np.asarray(self._atoms.pbc, dtype=bool).tolist(),
            "basis": model_metadata.get("basis"),
            "AtomicData_options": model_metadata.get("AtomicData_options"),
            "model_dtype": model_metadata.get("dtype"),
            "n_electrons": self._electron_count,
            "occupied_bands": int(occupied),
            "band_indices": [int(rank) for rank in ranks],
            "solver": sorted(solver_names),
            "overlap_included": s_blocks is not None,
            **base_edges,
            "numerical_allowance_type": sorted({
                "dense": "not_estimated_dense",
                "dense-fallback": "not_estimated_dense",
                "inertia": "bisection_half_width",
                "inertia-fallback": "bisection_half_width",
                "shift-invert": "residual_based_estimate",
            }[name] for name in solver_names),
            "gap_status": gap_status,
            "requested_resolution_eV": float(self.k_options["gap_tol"]),
            "below_requested_resolution": bool(abs(signed_gap) < self.k_options["gap_tol"]),
            "converged": bool(converged),
            "k_convergence": convergence,
            "kpoints_fractional": [
                ([float(key) if i == axis else 0.0 for i in range(3)]
                 if mode == "periodic" else [0.0, 0.0, 0.0])
                for key in sorted(self._evaluations)
            ],
            "k_spectra": [
                {
                    "k_fractional": ([float(key) if i == axis else 0.0 for i in range(3)]
                                     if mode == "periodic" else [0.0, 0.0, 0.0]),
                    "band_indices": [int(rank) for rank in ranks],
                    "eigenvalues_eV": [
                        float(self._evaluations[key]["spectrum"][rank][0]) for rank in ranks
                    ],
                    "band_allowances_eV": [
                        float(self._evaluations[key]["spectrum"][rank][1]) for rank in ranks
                    ],
                    "numerical_allowance_eV": float(self._evaluations[key]["allowance"]),
                    "numerical_allowance_type": {
                        "dense": "not_estimated_dense",
                        "dense-fallback": "not_estimated_dense",
                        "inertia": "bisection_half_width",
                        "inertia-fallback": "bisection_half_width",
                        "shift-invert": "residual_based_estimate",
                    }[self._evaluations[key]["solver"]],
                    "solver": self._evaluations[key]["solver"],
                    "inertia_probes": self._evaluations[key]["inertia_probes"],
                }
                for key in sorted(self._evaluations)
            ],
            "cache": {
                "hit": bool(cache_hit), "path": str(cache_path) if cache_path else None,
                "status": cache_status,
                "content_hit": bool(content_hit),
                "inference_performed": not bool(cache_hit),
                "hs_fingerprint": self._hs_cache_key,
                "computed_hs_fingerprint": cache_key,
                "legacy_hs_fingerprints": list(self._legacy_hs_cache_keys),
                "migrated_from_hs_fingerprint": (
                    self._legacy_hs_cache_keys[0] if content_hit and self._legacy_hs_cache_keys else None
                ),
                "source_fingerprint": source_fingerprint,
                "spectrum_hits": int(spectrum_cache_counts["hits"]),
                "spectrum_misses": int(spectrum_cache_counts["misses"]),
                "spectrum_migrations": int(spectrum_cache_counts["migrations"]),
            },
            "warnings": [
                "k-grid stability is not a mathematical proof of a global Brillouin-zone extremum."
            ] if mode == "periodic" else [],
        }
        if any(name.startswith("dense") for name in solver_names):
            result["warnings"].append(
                "Dense solving reports zero interval allowance because no bisection interval is used; this is not a zero floating-point error bound."
            )
        if "shift-invert" in solver_names:
            result["warnings"].append(
                "Shift-invert residual allowances are numerical estimates, not certified eigenvalue brackets."
            )
        if result["below_requested_resolution"] and signed_gap > 0:
            result["warnings"].append(
                f"Signed gap {signed_gap:.6g} eV is below the requested resolution "
                f"{float(self.k_options['gap_tol']):g} eV; it is not reliably resolved "
                "as a positive gap at this scale."
            )
        log.info("cal_bandgap finished: %s, converged=%s.", gap_status, result["converged"])
        if signed_gap < 0:
            log.info("  band overlap = %.6f eV (no positive gap)", -signed_gap)
        else:
            log.info("  band gap = %.6f eV", signed_gap)
        log.info(
            "  VBM = %.6f eV at k=%s, CBM = %.6f eV at k=%s",
            base_edges["vbm_eV"], base_edges["vbm_k_fractional"],
            base_edges["cbm_eV"], base_edges["cbm_k_fractional"],
        )
        direct_gap = base_edges["minimum_direct_gap_eV"]
        if direct_gap > signed_gap + 1e-9:
            log.info("  minimum direct gap = %.6f eV", direct_gap)
        result["solver_statistics"]["stage_wall_seconds"] = (
            time.perf_counter() - self._gap_stage_started
        )
        self._save_outputs(result)
        if self.output_options["effective_mass"]:
            from dpnegf.band.effective_mass import EffectiveMassCalculator

            if not result["converged"]:
                result["effective_mass"] = {
                    "status": "bandgap_not_converged",
                    "converged": False,
                    "reason": "Bandgap convergence is required before effective-mass calculation.",
                    "electron": None,
                    "hole": None,
                }
            else:
                mass_path = self.results_path / "effective_mass" if self.results_path is not None else None
                mass_calculator = EffectiveMassCalculator(
                    result, evaluate=evaluate, options=self.effective_mass_options,
                    results_path=mass_path, plot=self.output_options["plot"],
                    spectrum_source=spectrum_source, runtime=self.runtime,
                )
                with threadpool_limits(limits=1) if threadpool_limits is not None else contextlib.nullcontext():
                    result["effective_mass"] = mass_calculator.compute()
                for carrier in ("electron", "hole"):
                    item = result["effective_mass"].get(carrier)
                    if item and item.get("converged"):
                        log.info(
                            "  %s effective mass = %.6g m0 at k=%s",
                            carrier, item["mass_over_m0"], item["k_fractional"],
                        )
        if self.output_options["wavefunction"]:
            return self._compute_wavefunctions(result, matrix_pair)
        return result

