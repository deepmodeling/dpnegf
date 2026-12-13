"""Electron and hole effective masses from converged one-dimensional bands."""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.constants import electron_mass, elementary_charge, hbar

from dpnegf.band.bandgap_cache import (
    BandGapCacheInspection,
    BandGapCacheInspector,
    BandGapEvaluationSession,
    _atomic_write_json,
    _json_fingerprint,
    bandgap_result_identity,
)
from dpnegf.band.effective_mass_five_point import (
    _FIVE_POINT_ALGORITHM_VERSION,
    compute_five_point_edge,
    resolve_five_point_sampling_plan,
)

log = logging.getLogger(__name__)

_ALGORITHM_VERSION = "effective-mass-v1"
_MASS_CONSTANT_EV_A2 = hbar ** 2 / electron_mass / elementary_charge * 1e20
_MASS_STATE_VERSION = 4
_MAX_WINDOW_REFINEMENTS = 2


class BandGapNotConvergedError(RuntimeError):
    """Raise when effective mass is requested before bandgap convergence."""


class EffectiveMassCalculator:
    """Compute carrier effective masses near converged VBM and CBM positions.

    Args:
        bandgap_result (dict): Converged result returned by ``BandGapCalculator``.
        evaluate (callable, optional): Function accepting one fractional axial
            coordinate and returning an ordered-spectrum record. It is supplied
            directly for in-process calculations or restored from cache.
        options (dict, optional): Local sampling and convergence controls.
        results_path (str or pathlib.Path, optional): Directory for independent
            effective-mass state and result files.
        plot (bool): Whether to write a local-fit plot when output is enabled.
        inspection (BandGapCacheInspection, optional): Cache inspection used by
            a standalone restored calculation.
        spectrum_source (str, optional): Stable numerical-spectrum identity used
            to validate five-point resume state.
    """

    def __init__(self, bandgap_result, evaluate=None, options=None,
                 results_path=None, plot=False, inspection=None, spectrum_source=None,
                 runtime=None):
        self.bandgap_result = bandgap_result
        self._evaluate = evaluate
        self._runtime = runtime
        self._custom_evaluator = evaluate is not None and runtime is None
        if evaluate is not None:
            self.spectrum_source = spectrum_source or getattr(evaluate, "spectrum_source", None)
            if self.spectrum_source is None:
                self.spectrum_source = "unstable:" + uuid.uuid4().hex
        elif inspection is not None:
            self.spectrum_source = None
        else:
            self.spectrum_source = spectrum_source
        self.options = dict(options or {})
        for key, value in {
            "relative_tol": 0.05,
            "absolute_tol": 0.01,
            "position_tol": 1e-5,
            "initial_half_width": None,
            "max_refinements": 4,
            "sampling_strategy": "adaptive",
        }.items():
            self.options.setdefault(key, value)
        self._validate_options()
        self.results_path = Path(results_path) if results_path is not None else None
        self.plot = bool(plot)
        self.inspection = inspection
        self._session = None
        self._edge_states = {}
        self._adaptive_pools = {}
        self._seeded_spectra = None
        self._state_loaded = False
        self.axis = bandgap_result.get("periodic_axis")
        self.reciprocal_vector = self._reciprocal_vector()
        self.reciprocal_norm = float(np.linalg.norm(self.reciprocal_vector)) if self.reciprocal_vector is not None else None
        self._bandgap_identity = bandgap_result_identity(bandgap_result)
        self._five_point_sampling_plans = None
        self._options_identity = _json_fingerprint({
            "algorithm_version": _ALGORITHM_VERSION,
            "options": self.options,
        })
        restored_mode = inspection is not None and evaluate is None
        if not restored_mode:
            self._update_mass_identity()

    @classmethod
    def from_bandgap_cache(cls, output_path, options=None, results_path=None,
                           run_config=None, structure=None, checkpoint=None,
                           plot=False):
        """Create an independent calculator from an existing bandgap output.

        Args:
            output_path (str or pathlib.Path): CLI output directory, results
                directory, or ``gap.json`` path.
            options (dict, optional): Effective-mass fitting controls.
            results_path (str or pathlib.Path, optional): Property output
                directory. Defaults to ``results/effective_mass``.
            run_config (str or pathlib.Path, optional): Explicit legacy config.
            structure (str or pathlib.Path, optional): Original structure for
                additional provenance validation.
            checkpoint (str or pathlib.Path, optional): Original checkpoint for
                source fingerprint validation.
            plot (bool): Whether to write a local-fit plot.

        Returns:
            EffectiveMassCalculator: Calculator whose ``inspect_cache`` method
            reports whether ``compute`` can start.
        """
        inspection = BandGapCacheInspector(
            output_path, run_config=run_config,
            structure=structure, checkpoint=checkpoint,
        ).inspect()
        destination = results_path or inspection.results_dir / "effective_mass"
        return cls(
            inspection.bandgap_result or {},
            options=options,
            results_path=destination,
            plot=plot,
            inspection=inspection,
        )

    def inspect_cache(self):
        """Return the current bandgap cache inspection.

        Returns:
            BandGapCacheInspection: Stage and readiness information.
        """
        if self.inspection is not None:
            return self.inspection
        converged = bool(self.bandgap_result.get("converged"))
        results_path = self.results_path or Path(".")
        return BandGapCacheInspection(
            stage="bandgap_converged" if converged else "bandgap_not_converged",
            ready=converged,
            output_dir=results_path.parent,
            results_dir=results_path,
            bandgap_result=self.bandgap_result,
        )

    def _reciprocal_vector(self):
        if self.axis is None or "cell_angstrom" not in self.bandgap_result:
            return None
        cell = np.asarray(self.bandgap_result["cell_angstrom"], dtype=float)
        axis = int(self.axis)
        try:
            reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
            return reciprocal[axis]
        except np.linalg.LinAlgError:
            vector = cell[axis]
            norm2 = float(np.dot(vector, vector))
            if norm2 <= 0.0:
                raise ValueError("The periodic cell vector must be nonzero for effective mass.")
            return 2.0 * np.pi * vector / norm2

    def _resolved_five_point_sampling_plans(self):
        if self._five_point_sampling_plans is not None:
            return self._five_point_sampling_plans
        if (
            not self.bandgap_result.get("converged", False)
            or self.bandgap_result.get("structure_mode") != "periodic"
            or self.bandgap_result.get("gap_status") != "positive_gap"
        ):
            return None
        seeds = self._seeded_spectrum_records()
        plans = {}
        for label in ("electron", "hole"):
            edge = self._edge_definition(label)
            plans[label] = resolve_five_point_sampling_plan(
                rank=edge["rank"],
                seed_center=edge["center"],
                curvature_sign=edge["sign"],
                initial_half_width=self._five_point_initial_half_width(),
                max_refinements=self.options["max_refinements"],
                seed_spectra=seeds,
                n_orbitals=self.bandgap_result.get("n_orbitals"),
            )
        self._five_point_sampling_plans = plans
        return plans

    def _scope_metadata(self):
        migration = (self.bandgap_result.get("cache") or {}).get("legacy_migration") or {}
        return {
            "edge_scope": self.bandgap_result.get("edge_scope"),
            "global_extrema_verified": self.bandgap_result.get("global_extrema_verified"),
            "bandgap_search_performed": self.bandgap_result.get("bandgap_search_performed"),
            "migration_identity": migration.get("migration_identity"),
        }

    def _update_mass_identity(self):
        if self.spectrum_source is None:
            return
        strategy = self.options["sampling_strategy"]
        payload = {
            "algorithm_version": _ALGORITHM_VERSION,
            "identity_version": "mass-resume-v4",
            "options": self.options,
            "spectrum_source": self.spectrum_source,
            "calculation_scope": self._scope_metadata(),
        }
        if strategy == "five_point":
            payload.update({
                "five_point_algorithm_version": _FIVE_POINT_ALGORITHM_VERSION,
                "sampling_plan": self._resolved_five_point_sampling_plans(),
            })
        else:
            payload["initial_half_width"] = self._initial_half_width()
            if strategy == "adaptive":
                seeds = self._seeded_spectrum_records()
                payload["sampling_pool"] = _json_fingerprint([
                    (
                        coordinate,
                        {str(rank): list(values) for rank, values in sorted(spectrum.items())},
                    )
                    for coordinate, spectrum in sorted(seeds, key=lambda item: item[0])
                ])
        self._options_identity = _json_fingerprint(payload)

    def _invalidate_sampling_context(self):
        self._seeded_spectra = None
        self._five_point_sampling_plans = None
        self._adaptive_pools = {}
        self._edge_states = {}
        self._state_loaded = False

    def _ensure_evaluator(self):
        if self._evaluate is not None:
            return
        if self.inspection is None or not self.inspection.ready:
            messages = "; ".join(self.inspection.messages) if self.inspection else "No spectrum evaluator was provided."
            raise BandGapNotConvergedError(messages)
        session = BandGapEvaluationSession.from_inspection(self.inspection)
        previous_source = self.spectrum_source
        self._session = session
        self._evaluate = session.evaluate
        self.spectrum_source = session.spectrum_source
        if previous_source != self.spectrum_source:
            self._invalidate_sampling_context()
        self._update_mass_identity()

    def _validate_options(self):
        for key in ("relative_tol", "absolute_tol", "position_tol"):
            value = self.options[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"effective_mass_options.{key} must be finite and positive.")
        if self.options["sampling_strategy"] not in ("nested", "adaptive", "five_point"):
            raise ValueError("effective_mass_options.sampling_strategy must be 'nested', 'adaptive', or 'five_point'.")
        half_width = self.options["initial_half_width"]
        if half_width is not None and (
            isinstance(half_width, bool) or not isinstance(half_width, (int, float))
            or not math.isfinite(half_width) or not 0 < half_width <= 0.5
        ):
            raise ValueError("effective_mass_options.initial_half_width must be null or in (0, 0.5].")
        maximum = self.options["max_refinements"]
        if not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 2:
            raise ValueError("effective_mass_options.max_refinements must be an integer of at least 2.")

    def _not_applicable(self, reason):
        result = {
            "algorithm_version": _ALGORITHM_VERSION,
            "status": "not_applicable",
            "converged": False,
            "reason": reason,
            "bandgap_result_identity": self._bandgap_identity,
            "electron": None,
            "hole": None,
        }
        self._persist_state("not_applicable")
        self._save_outputs(result)
        return result

    def _load_resume_state(self):
        if self._state_loaded:
            return
        self._state_loaded = True
        if self.results_path is None:
            return
        path = self.results_path / "state.json"
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read effective-mass state {path}: {exc}") from exc
        if payload.get("schema_version") != _MASS_STATE_VERSION:
            log.info("Ignoring effective-mass state without a current numerical-source identity.")
            return
        if payload.get("bandgap_result_identity") != self._bandgap_identity:
            log.info("Ignoring effective-mass state with a different bandgap result.")
            return
        if self.spectrum_source is None or payload.get("spectrum_source") != self.spectrum_source:
            log.info("Ignoring effective-mass state with a different numerical spectrum source.")
            return
        if (
            payload.get("spectrum_reusable") is not True
            or self.bandgap_result.get("spectrum_reusable", True) is not True
        ):
            log.info("Ignoring effective-mass state from a non-reusable spectrum calculation.")
            return
        if payload.get("options_identity") != self._options_identity:
            log.info("Ignoring effective-mass state with different effective-mass options.")
            return
        if payload.get("calculation_scope") != self._scope_metadata():
            log.info("Ignoring effective-mass state with a different local or global scope.")
            return
        self._edge_states = payload.get("edges", {})

    def _spectrum_is_reusable(self):
        upstream_reusable = self.bandgap_result.get("spectrum_reusable", True) is True
        runtime = self._session.runtime if self._session is not None else self._runtime
        if runtime is None:
            runtime_reusable = True
        else:
            runtime_reusable = runtime.statistics().get("spectrum_reusable", False) is True
        return bool(upstream_reusable and runtime_reusable)

    def _persist_state(self, status="running"):
        if self.results_path is None:
            return
        payload = {
            "schema_version": _MASS_STATE_VERSION,
            "algorithm_version": _ALGORITHM_VERSION,
            "status": status,
            "bandgap_result_identity": self._bandgap_identity,
            "options_identity": self._options_identity,
            "spectrum_source": self.spectrum_source,
            "spectrum_reusable": self._spectrum_is_reusable(),
            "calculation_scope": self._scope_metadata(),
            "edge_scope": self.bandgap_result.get("edge_scope"),
            "global_extrema_verified": self.bandgap_result.get("global_extrema_verified"),
            "bandgap_search_performed": self.bandgap_result.get("bandgap_search_performed"),
            "legacy_migration": (
                (self.bandgap_result.get("cache") or {}).get("legacy_migration")
            ),
            "options": self.options,
            "edges": self._edge_states,
        }
        if self.options["sampling_strategy"] == "five_point":
            payload["five_point_algorithm_version"] = _FIVE_POINT_ALGORITHM_VERSION
        _atomic_write_json(self.results_path / "state.json", payload)

    def _initial_half_width(self):
        if self.options["initial_half_width"] is not None:
            return float(self.options["initial_half_width"])
        levels = self.bandgap_result.get("k_convergence") or []
        if levels and int(levels[-1].get("nk", 1)) > 1:
            spacing = 0.5 / (int(levels[-1]["nk"]) - 1)
        else:
            coordinates = sorted(
                float(point[self.axis]) for point in self.bandgap_result.get("kpoints_fractional", [])
            )
            differences = [b - a for a, b in zip(coordinates, coordinates[1:]) if b - a > 1e-8]
            spacing = float(np.median(differences)) if differences else 0.0625
        return min(2.0 * spacing, 0.125)

    def _five_point_initial_half_width(self):
        if self.options["initial_half_width"] is not None:
            return float(self.options["initial_half_width"])
        levels = self.bandgap_result.get("k_convergence") or []
        if levels and int(levels[-1].get("nk", 1)) > 1:
            return 0.5 / (int(levels[-1]["nk"]) - 1)
        coordinates = sorted(
            float(point[self.axis]) for point in self.bandgap_result.get("kpoints_fractional", [])
        )
        differences = [b - a for a, b in zip(coordinates, coordinates[1:]) if b - a > 0.0]
        return float(np.median(differences)) if differences else 0.03125

    def _is_close(self, first, second):
        if first is None or second is None:
            return False
        difference = abs(first - second)
        return difference <= float(self.options["absolute_tol"]) + float(
            self.options["relative_tol"]
        ) * max(abs(first), abs(second))

    def _mapped_coordinate(self, center, offset):
        coordinate = float((center + offset) % 1.0)
        if coordinate > 0.5:
            coordinate = 1.0 - coordinate
        if math.isclose(coordinate, 1.0, abs_tol=1e-12) or math.isclose(coordinate, 0.0, abs_tol=1e-12):
            coordinate = 0.0
        return float(round(coordinate, 12))

    def _edge_definition(self, label):
        occupied = int(self.bandgap_result["occupied_bands"])
        if label == "electron":
            return {
                "rank": occupied + 1,
                "center": float(self.bandgap_result["cbm_k_fractional"][self.axis]),
                "k_fractional": self.bandgap_result["cbm_k_fractional"],
                "edge_energy": float(self.bandgap_result["cbm_eV"]),
                "sign": 1.0,
            }
        return {
            "rank": occupied,
            "center": float(self.bandgap_result["vbm_k_fractional"][self.axis]),
            "k_fractional": self.bandgap_result["vbm_k_fractional"],
            "edge_energy": float(self.bandgap_result["vbm_eV"]),
            "sign": -1.0,
        }

    def _degeneracy_status(self, edge):
        rank = edge["rank"]
        adjacent = rank - 1 if edge["sign"] < 0 else rank + 1
        item = self._evaluate(edge["center"], source="effective_mass_edge")
        spectrum = item["spectrum"]
        if adjacent not in spectrum:
            return None
        allowance = max(spectrum[rank][1], spectrum[adjacent][1])
        tolerance = max(1e-7, 10.0 * allowance)
        if abs(spectrum[rank][0] - spectrum[adjacent][0]) <= tolerance:
            return "degenerate_edge"
        return None

    def _make_fit(self, edge, half_width, density_level, window_index, samples,
                  sampling_strategy="nested"):
        q = np.asarray([item["offset_fractional"] for item in samples]) * self.reciprocal_norm
        energies = np.asarray([item["energy_eV"] for item in samples])
        allowances = np.asarray([item["allowance_eV"] for item in samples])
        design = np.column_stack((np.ones(len(q)), q, 0.5 * q ** 2))
        coefficients, _, _, _ = np.linalg.lstsq(design, energies, rcond=None)
        weights = np.linalg.pinv(design)[2]
        curvature_allowance = float(np.sum(np.abs(weights) * allowances))
        fitted = design @ coefficients
        residual = float(np.sqrt(np.mean((energies - fitted) ** 2)))
        curvature = float(coefficients[2])
        sign_ok = curvature * edge["sign"] > 0.0 and math.isfinite(curvature)
        unresolved = curvature_allowance > 0.0 and abs(curvature) <= 2.0 * curvature_allowance
        flat = abs(curvature) <= 1e-12
        valid = sign_ok and not unresolved and not flat
        if sign_ok and not flat:
            mass = float(edge["sign"] * _MASS_CONSTANT_EV_A2 / curvature)
            mass_allowance = float(
                abs(_MASS_CONSTANT_EV_A2 * curvature_allowance / curvature ** 2)
            )
        else:
            mass = None
            mass_allowance = None
        if flat or unresolved:
            reason = "unresolved_curvature"
        elif not sign_ok:
            reason = "wrong_curvature_sign"
        else:
            reason = None
        vertex_offset = None
        if abs(curvature) > 1e-14:
            vertex_offset = float(-coefficients[1] / curvature / self.reciprocal_norm)
        return {
            "window_index": int(window_index),
            "density_level": int(density_level),
            "half_width_fractional": float(half_width),
            "sampling_strategy": sampling_strategy,
            "n_points": len(samples),
            "mass_over_m0": mass,
            "curvature_eV_A2": curvature,
            "curvature_allowance_eV_A2": curvature_allowance,
            "mass_allowance_over_m0": mass_allowance,
            "fit_coefficients": [float(value) for value in coefficients],
            "fit_residual_eV": residual,
            "fit_vertex_offset_fractional": vertex_offset,
            "valid": bool(valid),
            "reason": reason,
            "samples": samples,
        }

    def _fit_level(self, edge, half_width, density_level, window_index, pool=None):
        intervals = 4 * 2 ** int(density_level)
        offsets = np.linspace(-half_width, half_width, intervals + 1)
        samples = []
        used = set()
        tolerance = float(offsets[1] - offsets[0]) / 4.0 + 1e-12
        for offset in offsets:
            if pool is None or abs(offset) <= 1e-14:
                nearest = None if pool is None else self._sample_at_offset(edge, pool, float(offset))
            else:
                candidates = [
                    sample for sample in pool.values()
                    if self._pool_key(sample) not in used
                ]
                nearest = min(
                    candidates,
                    key=lambda sample: abs(sample["offset_fractional"] - offset),
                ) if candidates else None
                if nearest is None or abs(nearest["offset_fractional"] - offset) > tolerance:
                    nearest = None
            if nearest is None:
                if pool is None:
                    coordinate = self._mapped_coordinate(edge["center"], float(offset))
                    item = self._evaluate(coordinate, source="effective_mass")
                    energy, allowance = item["spectrum"][edge["rank"]]
                    nearest = {
                        "offset_fractional": float(offset),
                        "coordinate_fractional": float(coordinate),
                        "energy_eV": float(energy),
                        "allowance_eV": float(allowance),
                    }
                else:
                    nearest = self._sample_at_offset(edge, pool, float(offset))
            samples.append(nearest)
            if pool is not None:
                used.add(self._pool_key(nearest))
        return self._make_fit(
            edge, half_width, density_level, window_index, samples,
            sampling_strategy="nested" if pool is None else "nested-cached",
        )

    @staticmethod
    def _change(first, second):
        if first is None or second is None:
            return None, None
        absolute = abs(first - second)
        return float(absolute), float(absolute / max(abs(first), abs(second), 1e-14))

    def _terminal_result(self, label, edge, fit, history, status):
        converged = status == "converged"
        return {
            "status": status,
            "converged": converged,
            "mass_over_m0": fit["mass_over_m0"] if converged else None,
            "last_estimate_over_m0": fit["mass_over_m0"],
            "band_index": int(edge["rank"]),
            "k_fractional": list(map(float, edge["k_fractional"])),
            "edge_energy_eV": edge["edge_energy"],
            "curvature_eV_A2": fit["curvature_eV_A2"],
            "curvature_allowance_eV_A2": fit["curvature_allowance_eV_A2"],
            "mass_allowance_over_m0": fit["mass_allowance_over_m0"],
            "fit_half_width_fractional": fit["half_width_fractional"],
            "fit_window_index": fit["window_index"],
            "fit_density_level": fit["density_level"],
            "fit_residual_eV": fit["fit_residual_eV"],
            "fit_vertex_offset_fractional": fit["fit_vertex_offset_fractional"],
            "history": history,
        }

    def _seeded_spectrum_records(self):
        if self._seeded_spectra is not None:
            return self._seeded_spectra
        if self.inspection is not None and self._session is None and self._evaluate is None:
            return []
        records = []
        migration = (self.bandgap_result.get("cache") or {}).get("legacy_migration") or {}
        if (
            migration.get("strategy") == "local_recompute"
            and not migration.get("trusted_seed_pool_available", False)
        ):
            self._seeded_spectra = records
            return records
        declared_source = self.bandgap_result.get("spectrum_source")
        if (
            (declared_source is not None and declared_source != self.spectrum_source)
            or self.bandgap_result.get("spectrum_reusable") is False
        ):
            self._seeded_spectra = records
            return records
        spectra = self.bandgap_result.get("k_spectra") or []
        for item in spectra:
            if item.get("spectrum_source", declared_source) not in (None, self.spectrum_source):
                continue
            coordinate = float(item["k_fractional"][self.axis])
            spectrum = {
                int(rank): (float(energy), float(allowance))
                for rank, energy, allowance in zip(
                    item["band_indices"], item["eigenvalues_eV"],
                    item["band_allowances_eV"],
                )
            }
            records.append((coordinate, spectrum))
        if not records and self.inspection is not None:
            path = self.inspection.results_dir / "bands.npz"
            if path.is_file():
                try:
                    with np.load(path, allow_pickle=False) as archive:
                        metadata = json.loads(str(archive["metadata"].item()))
                        if self._session is not None:
                            if metadata.get("schema_version") != 2:
                                raise ValueError("bands.npz has an unsupported schema version")
                            if metadata.get("bandgap_result_identity") != self._bandgap_identity:
                                raise ValueError("bands.npz does not match the validated bandgap result")
                            if metadata.get("spectrum_source") != self.spectrum_source:
                                raise ValueError("bands.npz was generated by a different numerical spectrum source")
                            if metadata.get("spectrum_reusable") is not True:
                                raise ValueError("bands.npz contains a non-reusable numerical spectrum")
                        else:
                            if metadata.get("bandgap_result_identity") != self._bandgap_identity:
                                raise ValueError("bands.npz does not match the validated bandgap result")
                            saved_source = metadata.get("spectrum_source")
                            if saved_source != self.spectrum_source and saved_source is not None:
                                raise ValueError("bands.npz was generated by a different numerical spectrum source")
                        kpoints = np.asarray(archive["kpoints_fractional"], dtype=float)
                        ranks = np.asarray(archive["band_indices"], dtype=int)
                        energies = np.asarray(archive["eigenvalues_eV"], dtype=float)
                        allowances = np.asarray(archive["eigenvalue_allowances_eV"], dtype=float)
                    for kpoint, values, errors in zip(kpoints, energies, allowances):
                        records.append((float(kpoint[self.axis]), {
                            int(rank): (float(energy), float(allowance))
                            for rank, energy, allowance in zip(ranks, values, errors)
                        }))
                except (OSError, KeyError, ValueError) as exc:
                    log.info("Ignoring unavailable bandgap sample pool %s: %s", path, exc)
        self._seeded_spectra = records
        return records

    @staticmethod
    def _pool_key(sample):
        return (
            round(float(sample["offset_fractional"]), 12),
            round(float(sample["coordinate_fractional"]), 12),
        )

    def _coordinate_offset(self, center, coordinate):
        candidates = []
        for period in (-1, 0, 1):
            candidates.extend((coordinate + period, -coordinate + period))
        image = min(candidates, key=lambda value: abs(value - center))
        return float(image - center)

    def _adaptive_pool(self, label, edge):
        if label in self._adaptive_pools:
            return self._adaptive_pools[label]
        pool = {}
        for coordinate, spectrum in self._seeded_spectrum_records():
            if edge["rank"] not in spectrum:
                continue
            energy, allowance = spectrum[edge["rank"]]
            sample = {
                "offset_fractional": self._coordinate_offset(edge["center"], coordinate),
                "coordinate_fractional": float(coordinate),
                "energy_eV": float(energy),
                "allowance_eV": float(allowance),
            }
            pool[self._pool_key(sample)] = sample
        for sample in (self._edge_states.get(label, {}).get("adaptive_pool") or []):
            pool[self._pool_key(sample)] = sample
        self._adaptive_pools[label] = pool
        return pool

    def _sample_at_offset(self, edge, pool, offset):
        offset = float(offset)
        coordinate = self._mapped_coordinate(edge["center"], offset)
        item = self._evaluate(coordinate, source="effective_mass")
        energy, allowance = item["spectrum"][edge["rank"]]
        sample = {
            "offset_fractional": offset,
            "coordinate_fractional": float(coordinate),
            "energy_eV": float(energy),
            "allowance_eV": float(allowance),
        }
        pool[self._pool_key(sample)] = sample
        return sample

    def _adaptive_samples(self, edge, pool, half_width):
        targets = np.linspace(-half_width, half_width, 5)
        selected = []
        used = set()
        for target in targets:
            if abs(target) <= 1e-14:
                selected.append(self._sample_at_offset(edge, pool, 0.0))
                continue
            candidates = [
                sample for sample in pool.values()
                if self._pool_key(sample) not in used
            ]
            if candidates:
                nearest = min(
                    candidates,
                    key=lambda sample: abs(sample["offset_fractional"] - target),
                )
            else:
                nearest = None
            if nearest is None or abs(nearest["offset_fractional"] - target) > half_width / 8.0 + 1e-12:
                nearest = self._sample_at_offset(edge, pool, float(target))
            selected.append(nearest)
            used.add(self._pool_key(nearest))
        return sorted(selected, key=lambda sample: sample["offset_fractional"])

    @staticmethod
    def _adaptive_fit_is_resolved(fit, half_width, reciprocal_norm):
        if not fit["valid"] or fit["fit_vertex_offset_fractional"] is None:
            return False
        if abs(fit["fit_vertex_offset_fractional"]) > half_width:
            return False
        allowance = max(
            (sample["allowance_eV"] for sample in fit["samples"]), default=0.0,
        )
        energy_scale = (
            abs(fit["curvature_eV_A2"])
            * (reciprocal_norm * half_width) ** 2 / 2.0
        )
        residual_limit = max(1e-7, 10.0 * allowance, 0.01 * energy_scale)
        return fit["fit_residual_eV"] <= residual_limit

    def _validate_adaptive_vertex(self, edge, pool, fit):
        offset = fit["fit_vertex_offset_fractional"]
        sample = self._sample_at_offset(edge, pool, offset)
        q = offset * self.reciprocal_norm
        coefficients = fit["fit_coefficients"]
        predicted = coefficients[0] + coefficients[1] * q + 0.5 * coefficients[2] * q ** 2
        error = abs(sample["energy_eV"] - predicted)
        allowance = max(sample["allowance_eV"], fit["curvature_allowance_eV_A2"] * q ** 2)
        limit = max(1e-6, 4.0 * fit["fit_residual_eV"], 10.0 * allowance)
        fit["vertex_validation_eV"] = float(error)
        fit["vertex_validation_limit_eV"] = float(limit)
        return error <= limit

    def _compute_edge_adaptive(self, label):
        edge = self._edge_definition(label)
        degeneracy = self._degeneracy_status(edge)
        if degeneracy is not None:
            result = {
                "status": degeneracy,
                "converged": False,
                "mass_over_m0": None,
                "last_estimate_over_m0": None,
                "band_index": int(edge["rank"]),
                "k_fractional": list(map(float, edge["k_fractional"])),
                "edge_energy_eV": float(edge["edge_energy"]),
                "history": [],
            }
            self._edge_states[label] = {"result": result, "history": []}
            self._persist_state("partially_converged")
            return result

        saved = self._edge_states.get(label, {})
        pool = self._adaptive_pool(label, edge)
        history = saved.get("history", [])
        half_width = float(saved.get("half_width", self._initial_half_width()))
        start_window = int(saved.get("next_window_index", 0))
        reference_mass = saved.get("reference_mass")
        for window_index in range(start_window, _MAX_WINDOW_REFINEMENTS + 1):
            samples = self._adaptive_samples(edge, pool, half_width)
            fit = self._make_fit(
                edge, half_width, 0, window_index, samples,
                sampling_strategy="adaptive",
            )
            mass = fit["mass_over_m0"]
            absolute_change, relative_change = self._change(mass, reference_mass)
            fit["absolute_change_over_m0"] = absolute_change
            fit["relative_change"] = relative_change
            fit["stable_count"] = 0
            fit["window_change_over_m0"] = absolute_change
            history.append(fit)
            log.info(
                "effective mass %s: adaptive window=%d, points=%d, estimate=%s m0.",
                label, window_index, fit["n_points"],
                f"{mass:.6g}" if mass is not None else "unresolved",
            )
            resolved = self._adaptive_fit_is_resolved(
                fit, half_width, self.reciprocal_norm,
            )
            close = resolved and self._is_close(mass, reference_mass)
            if close and self._validate_adaptive_vertex(edge, pool, fit):
                result = self._terminal_result(label, edge, fit, history, "converged")
                result["sampling_strategy"] = "adaptive"
                self._edge_states[label] = {
                    "result": result,
                    "history": history,
                    "adaptive_pool": list(pool.values()),
                }
                self._persist_state("partially_converged")
                return result
            if mass is not None:
                reference_mass = mass
            self._edge_states[label] = {
                "history": history,
                "adaptive_pool": list(pool.values()),
                "half_width": half_width / 2.0,
                "next_window_index": window_index + 1,
                "reference_mass": reference_mass,
            }
            self._persist_state("running")
            half_width /= 2.0

        log.info(
            "effective mass %s: adaptive sampling did not converge; falling back to nested grids.",
            label,
        )
        self._edge_states[label] = {
            "fallback_to_nested": True,
            "adaptive_pool": list(pool.values()),
        }
        return self._compute_edge_nested(label)

    def _compute_edge_five_point(self, label):
        edge = self._edge_definition(label)
        saved = self._edge_states.get(label, {})
        if saved.get("result") is not None:
            result = dict(saved["result"])
            result["history"] = saved.get("history", [])
            return result

        def persist_five_point(state):
            self._edge_states[label] = state
            self._persist_state("partially_converged" if state.get("result") else "running")

        return compute_five_point_edge(
            rank=edge["rank"],
            seed_center=edge["center"],
            curvature_sign=edge["sign"],
            reciprocal_norm=self.reciprocal_norm,
            options=self.options,
            evaluate=self._evaluate,
            n_orbitals=self.bandgap_result.get("n_orbitals"),
            initial_half_width=self._five_point_initial_half_width(),
            axis=self.axis,
            seed_k_fractional=edge["k_fractional"],
            seed_edge_energy=edge["edge_energy"],
            seed_spectra=self._seeded_spectrum_records(),
            state=saved if saved.get("sampling_strategy") == "five_point" else None,
            checkpoint=persist_five_point,
            mass_constant=_MASS_CONSTANT_EV_A2,
            sampling_plan=self._resolved_five_point_sampling_plans()[label],
        )

    def _compute_edge(self, label):
        saved = self._edge_states.get(label, {})
        if (saved.get("result") or {}).get("converged"):
            result = dict(saved["result"])
            result["history"] = saved.get("history", [])
            return result
        if saved.get("fallback_to_nested"):
            return self._compute_edge_nested(label)
        if self.options["sampling_strategy"] == "five_point":
            return self._compute_edge_five_point(label)
        if self.options["sampling_strategy"] == "adaptive":
            return self._compute_edge_adaptive(label)
        return self._compute_edge_nested(label)

    def _compute_edge_nested(self, label):
        edge = self._edge_definition(label)
        saved = self._edge_states.get(label, {})
        if (saved.get("result") or {}).get("converged"):
            result = dict(saved["result"])
            result["history"] = saved.get("history", [])
            return result
        fallback_to_nested = bool(saved.get("fallback_to_nested"))
        pool = self._adaptive_pool(label, edge) if fallback_to_nested else None

        def persist_nested(state, status):
            if fallback_to_nested:
                state["fallback_to_nested"] = True
                state["adaptive_pool"] = list(pool.values())
            self._edge_states[label] = state
            self._persist_state(status)

        degeneracy = self._degeneracy_status(edge)
        if degeneracy is not None:
            result = {
                "status": degeneracy,
                "converged": False,
                "mass_over_m0": None,
                "last_estimate_over_m0": None,
                "band_index": int(edge["rank"]),
                "k_fractional": list(map(float, edge["k_fractional"])),
                "history": saved.get("history", []),
            }
            persist_nested({"result": result, "history": result["history"]}, "partially_converged")
            return result

        history = saved.get("history", [])
        checkpoint = saved.get("checkpoint") or {
            "half_width": self._initial_half_width(),
            "window_index": 0,
            "next_density_level": 0,
            "previous_mass": None,
            "stable_count": 0,
            "reference_mass": None,
        }
        while True:
            half_width = float(checkpoint["half_width"])
            window_index = int(checkpoint["window_index"])
            level = int(checkpoint["next_density_level"])
            fit = self._fit_level(edge, half_width, level, window_index, pool=pool)
            mass = fit["mass_over_m0"]
            previous_mass = checkpoint.get("previous_mass")
            absolute_change, relative_change = self._change(mass, previous_mass)
            stable_count = int(checkpoint.get("stable_count", 0))
            if level > 0 and fit["valid"] and self._is_close(mass, previous_mass):
                stable_count += 1
            elif level > 0:
                stable_count = 0
            fit["absolute_change_over_m0"] = absolute_change
            fit["relative_change"] = relative_change
            fit["stable_count"] = int(stable_count)
            fit["window_change_over_m0"] = None
            history.append(fit)
            log.info(
                "effective mass %s: window=%d, density=%d, points=%d, estimate=%s m0.",
                label, window_index, level, fit["n_points"],
                f"{mass:.6g}" if mass is not None else "unresolved",
            )

            terminal = None
            shrink = False
            if not fit["valid"]:
                if fit["reason"] == "wrong_curvature_sign" and window_index < _MAX_WINDOW_REFINEMENTS:
                    shrink = True
                else:
                    terminal = fit["reason"] or "invalid_curvature"
            elif stable_count >= 2:
                reference_mass = checkpoint.get("reference_mass")
                if reference_mass is None:
                    shrink = True
                else:
                    window_change, _ = self._change(mass, reference_mass)
                    fit["window_change_over_m0"] = window_change
                    if self._is_close(mass, reference_mass):
                        terminal = "converged"
                    elif window_index < _MAX_WINDOW_REFINEMENTS:
                        shrink = True
                    else:
                        terminal = "not_converged"
            elif level >= int(self.options["max_refinements"]):
                terminal = "not_converged"

            if terminal is not None:
                result = self._terminal_result(label, edge, fit, history, terminal)
                persist_nested({"result": result, "history": history}, "partially_converged")
                return result

            if shrink:
                checkpoint = {
                    "half_width": half_width / 2.0,
                    "window_index": window_index + 1,
                    "next_density_level": 0,
                    "previous_mass": None,
                    "stable_count": 0,
                    "reference_mass": mass,
                }
            else:
                checkpoint = {
                    "half_width": half_width,
                    "window_index": window_index,
                    "next_density_level": level + 1,
                    "previous_mass": mass,
                    "stable_count": stable_count,
                    "reference_mass": checkpoint.get("reference_mass"),
                }
            persist_nested({"checkpoint": checkpoint, "history": history}, "running")

    def _save_outputs(self, result):
        if self.results_path is None:
            return
        self.results_path.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.results_path / "effective_mass.json", result)
        with (self.results_path / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = [
                "carrier", "window_index", "density_level", "half_width_fractional",
                "n_points", "mass_over_m0", "curvature_eV_A2", "absolute_change_over_m0",
                "relative_change", "window_change_over_m0", "fit_residual_eV", "status",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for label in ("electron", "hole"):
                edge = result.get(label) or {}
                for item in edge.get("history", []):
                    writer.writerow({
                        "carrier": label,
                        "window_index": item["window_index"],
                        "density_level": item["density_level"],
                        "half_width_fractional": item["half_width_fractional"],
                        "n_points": item["n_points"],
                        "mass_over_m0": item["mass_over_m0"],
                        "curvature_eV_A2": item["curvature_eV_A2"],
                        "absolute_change_over_m0": item.get("absolute_change_over_m0"),
                        "relative_change": item.get("relative_change"),
                        "window_change_over_m0": item.get("window_change_over_m0"),
                        "fit_residual_eV": item["fit_residual_eV"],
                        "status": item.get("reason") or "valid",
                    })
        rows = []
        for label_index, label in enumerate(("electron", "hole")):
            edge = result.get(label) or {}
            for item in edge.get("history", []):
                for sample in item["samples"]:
                    rows.append([
                        label_index, item["window_index"], item["density_level"],
                        sample["offset_fractional"], sample["coordinate_fractional"],
                        sample["energy_eV"], sample["allowance_eV"],
                    ])
        array = np.asarray(rows, dtype=float)
        if not rows:
            array = np.empty((0, 7), dtype=float)
        np.savez_compressed(
            self.results_path / "local_samples.npz",
            samples=array,
            columns=np.asarray([
                "carrier_index", "window_index", "density_level", "offset_fractional",
                "coordinate_fractional", "energy_eV", "allowance_eV",
            ]),
        )
        if self.plot:
            self._plot_outputs(result)

    def _plot_outputs(self, result):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(9, 4.5), dpi=150)
        FigureCanvasAgg(figure)
        for index, label in enumerate(("electron", "hole"), start=1):
            axis = figure.add_subplot(1, 2, index)
            edge = result.get(label) or {}
            history = edge.get("history", [])
            if not history:
                axis.set_title(f"{label}: unavailable")
                continue
            fit = history[-1]
            samples = fit["samples"]
            x = np.asarray([item["offset_fractional"] for item in samples]) * self.reciprocal_norm
            y = np.asarray([item["energy_eV"] for item in samples]) - edge["edge_energy_eV"]
            axis.plot(x, y, "o", markersize=3, label="sampled")
            coefficients = fit["fit_coefficients"]
            dense_x = np.linspace(float(np.min(x)), float(np.max(x)), 200)
            dense_y = (
                coefficients[0] + coefficients[1] * dense_x
                + 0.5 * coefficients[2] * dense_x ** 2 - edge["edge_energy_eV"]
            )
            axis.plot(dense_x, dense_y, "-", label="local Taylor" if edge.get("sampling_strategy") == "five_point" else "quadratic fit")
            mass = edge.get("mass_over_m0") if edge.get("converged") else edge.get("last_estimate_over_m0")
            if edge.get("sampling_strategy") == "five_point":
                title = f"{label}: {edge.get('status', 'unresolved')}"
                if mass is not None:
                    title += f", {mass:.4g} m0"
            else:
                title = f"{label}: " + (f"{mass:.4g} m0" if mass is not None else edge.get("status", "unresolved"))
            axis.set_title(title)
            axis.set_xlabel("q relative to band edge (Å$^{-1}$)")
            axis.set_ylabel("Energy relative to edge (eV)")
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(self.results_path / "fit.png")

    def compute(self):
        """Compute electron and hole effective masses from converged band edges.

        Returns:
            dict: Mass estimates, curvature diagnostics, convergence status, and
            local fitting histories.

        Raises:
            BandGapNotConvergedError: If the source bandgap or cache is not ready.
            ValueError: If restored state or structural metadata is inconsistent.
        """
        mass_wall_started = time.perf_counter()
        if self.inspection is not None and not self.inspection.ready:
            messages = "; ".join(self.inspection.messages) or self.inspection.stage
            raise BandGapNotConvergedError(messages)
        if not self.bandgap_result.get("converged", False):
            raise BandGapNotConvergedError("Bandgap convergence is required before effective-mass calculation.")
        if self.bandgap_result.get("structure_mode") != "periodic":
            return self._not_applicable("Effective mass requires a periodic band structure.")
        if self.bandgap_result.get("gap_status") != "positive_gap":
            return self._not_applicable("Electron and hole masses require a converged positive bandgap.")

        if self._evaluate is None:
            self._ensure_evaluator()
            created_session = self._session is not None
        else:
            created_session = False
        self._update_mass_identity()
        runtime = self._session.runtime if self._session is not None else self._runtime
        statistics_snapshot = runtime.stats.snapshot() if runtime is not None else None
        if created_session:
            statistics_snapshot["hs_load_seconds"] = 0.0
        self._load_resume_state()
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            threadpool_limits = None
        results = {}
        with threadpool_limits(limits=1) if threadpool_limits is not None else contextlib.nullcontext():
            for label in ("electron", "hole"):
                saved = self._edge_states.get(label, {})
                if (saved.get("result") or {}).get("converged"):
                    results[label] = dict(saved["result"])
                    results[label]["history"] = saved.get("history", [])
                    continue
                self._ensure_evaluator()
                results[label] = self._compute_edge(label)

        statuses = [results[label]["status"] for label in ("electron", "hole")]
        converged = all(status == "converged" for status in statuses)
        if converged:
            status = "converged"
        elif any(status == "converged" for status in statuses):
            status = "partially_converged"
        else:
            status = "not_converged"
        result = {
            "algorithm_version": _ALGORITHM_VERSION,
            "status": status,
            "converged": converged,
            "direction": "periodic_axis_reciprocal",
            "periodic_axis": int(self.axis),
            "reciprocal_vector_inv_angstrom": self.reciprocal_vector.tolist(),
            "bandgap_result_identity": self._bandgap_identity,
            "options": self.options,
            "electron": results["electron"],
            "hole": results["hole"],
            "warnings": [
                "Effective masses are directional scalar curvatures of the selected ordered bands, not a general effective-mass tensor.",
                "Dense-solver zero allowances do not constitute certified zero eigenvalue errors.",
                (
                    "Five-point mass intervals combine spectrum allowances with finite-difference diagnostics; they are not certified bounds."
                    if self.options["sampling_strategy"] == "five_point"
                    else "Mass allowances are linearized propagations of eigenvalue allowances, not certified bounds."
                ),
            ],
        }
        for key in ("edge_scope", "global_extrema_verified", "bandgap_search_performed"):
            if key in self.bandgap_result:
                result[key] = self.bandgap_result[key]
        migration = (self.bandgap_result.get("cache") or {}).get("legacy_migration")
        if migration:
            result["legacy_migration"] = migration
            result["warnings"].append(
                "The effective masses were evaluated near inherited historical band-edge "
                "coordinates. No new global band-edge search was performed; local "
                "convergence does not establish global VBM or CBM coordinates."
            )
            log.info("Effective mass scope: inherited local band edges")
            log.info("Global extrema verified: false")
        if self._session is not None:
            result["spectrum_cache"] = dict(self._session.cache_counts)
        if runtime is not None:
            statistics = runtime.statistics_since(statistics_snapshot)
            statistics["stage_wall_seconds"] = time.perf_counter() - mass_wall_started
            if self._session is not None:
                cached_records = [
                    *self._session._evaluations.values(),
                    *self._session._five_point_evaluations.values(),
                ]
                statistics["cached_inertia_backends"] = sorted({
                    item["cache_metadata"]["actual_inertia_backend"]
                    for item in cached_records
                    if item["cache_metadata"].get("actual_inertia_backend") is not None
                })
            result["solver_statistics"] = statistics
        reusable = self._spectrum_is_reusable()
        result["spectrum_reusable"] = reusable
        if "solver_statistics" in result:
            result["solver_statistics"]["spectrum_reusable"] = reusable
        self._persist_state(status)
        self._save_outputs(result)
        return result
