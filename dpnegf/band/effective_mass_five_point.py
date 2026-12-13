"""Five-point finite-difference effective masses in one dimension."""

from __future__ import annotations

import logging
import math

import numpy as np
from scipy.constants import electron_mass, elementary_charge, hbar

log = logging.getLogger(__name__)

_FIVE_POINT_ALGORITHM_VERSION = "five-point-v5"
_MASS_CONSTANT_EV_A2 = hbar ** 2 / electron_mass / elementary_charge * 1e20
_COORDINATE_SCALE = 10 ** 12
_HALF_ZONE_TICKS = _COORDINATE_SCALE // 2
_FLOAT_ALLOWANCE_FACTOR = 32.0 * np.finfo(np.float64).eps
_RAPID_SEPARATION_FACTOR = 2.0
_MULTIBAND_DISPERSION_FACTOR = 2.0
_MIN_ASYMPTOTIC_ORDER = 2.0
_CURVATURE_CANCELLATION_LIMIT = 0.1
_EXTRAPOLATION_ALLOWANCE_FACTOR = 1.25
_MIN_PHYSICAL_RESIDUAL_ORDER = 2.0
_MAX_STABLE_RESIDUAL_RATIO = 1.0 / 3.0


class _BandWindowError(RuntimeError):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


def _coordinate_tick(value):
    return int(round(float(value) * _COORDINATE_SCALE))


def _mapped_tick(center_tick, offset_tick):
    coordinate = (center_tick + offset_tick) % _COORDINATE_SCALE
    if coordinate > _HALF_ZONE_TICKS:
        coordinate = _COORDINATE_SCALE - coordinate
    return int(coordinate)


def _mass_interval(curvature, uncertainty, mass_constant):
    magnitude = abs(curvature)
    if not math.isfinite(magnitude) or magnitude <= 0.0 or magnitude <= uncertainty:
        return None, None
    estimate = mass_constant / magnitude
    interval = [mass_constant / (magnitude + uncertainty), mass_constant / (magnitude - uncertainty)]
    allowance = max(abs(value - estimate) for value in interval)
    return interval, float(allowance)


def _weighted_measurement(samples, weights, reference=0.0):
    grouped = {}
    for sample, weight in zip(samples, weights):
        key = int(sample["coordinate_tick"])
        if key not in grouped:
            grouped[key] = [0.0, float(sample["energy_eV"]) - float(reference), float(sample["difference_allowance_eV"])]
        grouped[key][0] += float(weight)
    value = 0.0
    allowance = 0.0
    for weight, energy, uncertainty in grouped.values():
        value += weight * energy
        allowance += abs(weight) * uncertainty
    return float(value), float(allowance)


def _check_band_window(records, rank, n_orbitals, center_tick):
    if n_orbitals is None:
        raise _BandWindowError("insufficient_band_window")
    neighbours = []
    if rank > 1:
        neighbours.append(rank - 1)
    if rank < int(n_orbitals):
        neighbours.append(rank + 1)
    minimum = math.inf
    peripheral_degenerate = False
    for coordinate_tick, item in records.items():
        spectrum = item["spectrum"]
        if rank not in spectrum or any(neighbour not in spectrum for neighbour in neighbours):
            raise _BandWindowError("insufficient_band_window")
        energy, allowance = spectrum[rank]
        for neighbour in neighbours:
            neighbour_energy, neighbour_allowance = spectrum[neighbour]
            separation = abs(float(energy) - float(neighbour_energy))
            minimum = min(minimum, separation)
            tolerance = max(1e-7, 10.0 * (float(allowance) + float(neighbour_allowance)))
            if separation <= tolerance:
                if coordinate_tick == center_tick:
                    raise _BandWindowError("degenerate_edge")
                peripheral_degenerate = True
    return minimum, peripheral_degenerate


def assess_directional_separation(
    center_separation,
    center_allowance,
    inner_separation,
    inner_allowance,
):
    uncertainty = 10.0 * max(center_allowance, inner_allowance)
    change = abs(inner_separation - center_separation)
    ratio = inner_separation / max(center_separation, 1e-15)
    rapid_change = (
        ratio > _RAPID_SEPARATION_FACTOR
        or ratio < 1.0 / _RAPID_SEPARATION_FACTOR
    )
    return {
        "ratio": float(ratio),
        "change": float(change),
        "uncertainty": float(uncertainty),
        "risk": bool(change > uncertainty and rapid_change),
    }


def assess_band_separation_risk(
    records,
    rank,
    center_tick,
    offsets_ticks,
    options=None,
):
    center_item = records[center_tick]
    center_spectrum = center_item["spectrum"]
    diagnostics = []
    for neighbour in (rank - 1, rank + 1):
        if neighbour < 1 or neighbour not in center_spectrum:
            continue

        def separation(item):
            energy, allowance = item["spectrum"][rank]
            neighbour_energy, neighbour_allowance = item["spectrum"][neighbour]
            energy = float(energy)
            neighbour_energy = float(neighbour_energy)
            floating = _FLOAT_ALLOWANCE_FACTOR * max(
                1.0, abs(energy), abs(neighbour_energy),
            )
            uncertainty = (
                float(allowance) + float(neighbour_allowance) + 2.0 * floating
            )
            return abs(energy - neighbour_energy), uncertainty

        center_separation, center_allowance = separation(center_item)
        directional = []
        for direction, index in (("left", 1), ("right", 3)):
            tick = _mapped_tick(center_tick, offsets_ticks[index])
            item = records[tick]
            if rank not in item["spectrum"] or neighbour not in item["spectrum"]:
                continue
            inner_separation, inner_allowance = separation(item)
            assessment = assess_directional_separation(
                center_separation,
                center_allowance,
                inner_separation,
                inner_allowance,
            )
            directional.append({
                "direction": direction,
                "inner_separation_eV": float(inner_separation),
                **assessment,
            })
        if not directional:
            continue
        risk = any(item["risk"] for item in directional)
        diagnostics.append({
            "neighbor_band_index": int(neighbour),
            "center_separation_eV": float(center_separation),
            "inner_separation_eV": float(max(
                item["inner_separation_eV"] for item in directional
            )),
            "separation_change_eV": float(max(
                item["change"] for item in directional
            )),
            "separation_allowance_eV": float(max(
                item["uncertainty"] for item in directional
            )),
            "separation_ratio": float(max(item["ratio"] for item in directional)),
            "near_degenerate_risk": bool(risk),
            "directional": directional,
        })

    risky = [item for item in diagnostics if item["near_degenerate_risk"]]
    selected = (risky or diagnostics or [None])[0]
    left = None
    right = None
    if selected is not None:
        for item in selected["directional"]:
            if item["direction"] == "left":
                left = item["inner_separation_eV"]
            elif item["direction"] == "right":
                right = item["inner_separation_eV"]
    return {
        "near_degenerate_risk": bool(risky),
        "neighbor_band_index": (
            selected["neighbor_band_index"] if selected is not None else None
        ),
        "center_band_separation_eV": (
            selected["center_separation_eV"] if selected is not None else None
        ),
        "inner_band_separation_eV": (
            selected["inner_separation_eV"] if selected is not None else None
        ),
        "left_band_separation_eV": left,
        "right_band_separation_eV": right,
        "band_separation_ratio": (
            selected["separation_ratio"] if selected is not None else None
        ),
        "band_separation_diagnostics": diagnostics,
    }


def assess_multiband_scale(records, rank, center_tick, offsets_ticks):
    center_spectrum = records[center_tick]["spectrum"]
    center_energy, center_allowance = center_spectrum[rank]
    center_energy = float(center_energy)
    dispersion = 0.0
    dispersion_allowance = float(center_allowance)
    for item in records.values():
        if rank not in item["spectrum"]:
            continue
        energy, allowance = item["spectrum"][rank]
        dispersion = max(dispersion, abs(float(energy) - center_energy))
        dispersion_allowance = max(dispersion_allowance, float(allowance))
    floating = _FLOAT_ALLOWANCE_FACTOR * max(
        1.0,
        *(abs(float(item["spectrum"][rank][0])) for item in records.values()),
    )
    dispersion_allowance += floating

    def symmetric_measurement(band, offset):
        left_tick = _mapped_tick(center_tick, -abs(offset))
        right_tick = _mapped_tick(center_tick, abs(offset))
        left_energy, left_allowance = records[left_tick]["spectrum"][band]
        right_energy, right_allowance = records[right_tick]["spectrum"][band]
        if left_tick == right_tick:
            energy = float(left_energy)
            allowance = float(left_allowance)
        else:
            energy = 0.5 * (float(left_energy) + float(right_energy))
            allowance = 0.5 * (float(left_allowance) + float(right_allowance))
        allowance += _FLOAT_ALLOWANCE_FACTOR * max(1.0, abs(energy))
        return energy, allowance

    def center_extrapolation(band):
        inner, inner_allowance = symmetric_measurement(band, offsets_ticks[1])
        outer, outer_allowance = symmetric_measurement(band, offsets_ticks[-1])
        energy, allowance = records[center_tick]["spectrum"][band]
        energy = float(energy)
        allowance = float(allowance) + _FLOAT_ALLOWANCE_FACTOR * max(1.0, abs(energy))
        residual = (4.0 * inner - outer - 3.0 * energy) / 3.0
        residual_allowance = (
            4.0 * inner_allowance / 3.0 + outer_allowance / 3.0 + allowance
        )
        return residual, residual_allowance

    target_residual, target_residual_allowance = center_extrapolation(rank)
    diagnostics = []
    for neighbour in sorted(center_spectrum):
        if neighbour == rank or any(
            neighbour not in item["spectrum"] for item in records.values()
        ):
            continue
        neighbour_energy, neighbour_allowance = center_spectrum[neighbour]
        separation = abs(center_energy - float(neighbour_energy))
        separation_allowance = (
            float(center_allowance) + float(neighbour_allowance) + 2.0 * floating
        )
        scale = max(separation, separation_allowance, 1e-15)
        ratio = dispersion / scale
        risk = (
            dispersion > 10.0 * dispersion_allowance
            and dispersion > _MULTIBAND_DISPERSION_FACTOR * scale
        )
        neighbour_residual, neighbour_residual_allowance = center_extrapolation(neighbour)
        extrapolation_residual = abs(neighbour_residual - target_residual)
        extrapolation_allowance = target_residual_allowance + neighbour_residual_allowance
        diagnostics.append({
            "neighbor_band_index": int(neighbour),
            "center_separation_eV": float(separation),
            "target_dispersion_eV": float(dispersion),
            "dispersion_allowance_eV": float(dispersion_allowance),
            "dispersion_separation_ratio": float(ratio),
            "multiband_risk": bool(risk),
            "center_extrapolation_residual_eV": float(extrapolation_residual),
            "center_extrapolation_allowance_eV": float(extrapolation_allowance),
            "center_extrapolation_ratio": float(
                extrapolation_residual / max(extrapolation_allowance, 1e-30)
            ),
        })
    risky = [item for item in diagnostics if item["multiband_risk"]]
    selected = max(
        risky or diagnostics,
        key=lambda item: item["dispersion_separation_ratio"],
        default=None,
    )
    return {
        "multiband_risk": bool(risky),
        "multiband_neighbor_band_index": (
            selected["neighbor_band_index"] if selected is not None else None
        ),
        "multiband_center_separation_eV": (
            selected["center_separation_eV"] if selected is not None else None
        ),
        "target_dispersion_eV": float(dispersion),
        "dispersion_separation_ratio": (
            selected["dispersion_separation_ratio"] if selected is not None else None
        ),
        "center_extrapolation_residual_eV": (
            selected["center_extrapolation_residual_eV"] if selected is not None else None
        ),
        "center_extrapolation_allowance_eV": (
            selected["center_extrapolation_allowance_eV"] if selected is not None else None
        ),
        "multiband_diagnostics": diagnostics,
    }


def assess_curvature_convergence(history, near_degenerate_risk=False):
    result = {
        "curvature_change_ratio": None,
        "observed_convergence_order": None,
        "observed_convergence_order_reliable": False,
        "asymptotic_regime_verified": False,
        "noise_dominated": False,
        "curvature_stable_within_precision": False,
        "convergence_evidence": "insufficient_history",
    }
    if not history or not history[-1].get("valid", False):
        result["convergence_evidence"] = "invalid_template"
        return result

    center_tick = int(history[-1]["center_tick"])
    recent = []
    for item in reversed(history):
        if int(item["center_tick"]) != center_tick or not item.get("valid", False):
            break
        recent.append(item)
        if len(recent) == 3:
            break
    recent.reverse()
    if len(recent) < 2:
        return result

    changes = [
        abs(
            float(current["curvature_eV_A2"])
            - float(previous["curvature_eV_A2"])
        )
        for previous, current in zip(recent, recent[1:])
    ]
    noise = max(
        float(item["curvature_spectral_allowance_eV_A2"])
        for item in recent[-2:]
    )
    if max(changes) <= noise:
        result["noise_dominated"] = noise > 0.0
        result["curvature_stable_within_precision"] = True
        result["convergence_evidence"] = "curvature_stable_within_precision"
        return result
    if len(recent) < 3:
        return result

    previous_change, current_change = changes[-2:]
    if previous_change > 0.0:
        ratio = current_change / previous_change
        result["curvature_change_ratio"] = float(ratio)
        if ratio > 0.0 and math.isfinite(ratio):
            result["observed_convergence_order"] = float(-math.log2(ratio))
    differences_resolved = previous_change > noise and current_change > noise
    if not differences_resolved:
        result["noise_dominated"] = True
        result["convergence_evidence"] = "noise_dominated"
        return result

    result["observed_convergence_order_reliable"] = bool(
        result["observed_convergence_order"] is not None
    )
    if (
        result["observed_convergence_order"] is not None
        and result["observed_convergence_order"] >= _MIN_ASYMPTOTIC_ORDER
    ):
        result["asymptotic_regime_verified"] = True
        result["convergence_evidence"] = "resolved_curvature_trend"
    else:
        result["convergence_evidence"] = "unresolved_curvature_trend"
    return result


def assess_multiband_resolution(fit, history, options=None):
    center_tick = int(fit["center_tick"])
    same_center = [
        item for item in history if int(item["center_tick"]) == center_tick
    ]
    risk_detected = any(
        item.get("near_degenerate_risk", False)
        or item.get("multiband_risk", False)
        for item in same_center
    )
    if not risk_detected:
        return {
            "risk_detected": False,
            "risk_resolved": None,
            "risk_resolution_reason": None,
            "target_curvature_stable": fit["curvature_stable_within_precision"],
            "band_character_stable": None,
            "numerical_convergence_verified": bool(
                fit["curvature_stable_within_precision"]
                or fit["asymptotic_regime_verified"]
            ),
            "physical_resolution_verified": None,
            "additional_refinement_required": False,
        }

    stable = fit["curvature_stable_within_precision"]
    asymptotic = fit["asymptotic_regime_verified"]
    numerical_verified = bool(stable or asymptotic)
    recent = []
    for item in reversed(history):
        if int(item["center_tick"]) != center_tick or not item.get("valid", False):
            break
        recent.append(item)
        if len(recent) == 3:
            break
    recent.reverse()

    diagnostics = fit.get("multiband_diagnostics", [])
    risky = [item for item in diagnostics if item["multiband_risk"]]
    if not risky and fit["near_degenerate_risk"]:
        risky = [
            item for item in diagnostics
            if item["neighbor_band_index"] == fit.get("neighbor_band_index")
        ]
    scale_resolved = not fit["multiband_risk"] and not fit["near_degenerate_risk"]
    bounded_contracting = bool(risky) and len(recent) >= 2
    residual_trend = bool(risky) and len(recent) >= 3

    def diagnostic(item, neighbour):
        return next(
            (
                entry for entry in item.get("multiband_diagnostics", [])
                if entry["neighbor_band_index"] == neighbour
            ),
            None,
        )

    for current in risky:
        neighbour = current["neighbor_band_index"]
        residual = current["center_extrapolation_residual_eV"]
        allowance = current["center_extrapolation_allowance_eV"]
        previous = diagnostic(recent[-2], neighbour) if len(recent) >= 2 else None
        bounded = residual <= _EXTRAPOLATION_ALLOWANCE_FACTOR * allowance
        bounded_contracting = bounded_contracting and bounded
        if len(recent) == 2:
            contracting = bool(
                residual == 0.0
                and previous["center_extrapolation_residual_eV"] == 0.0
            )
        elif len(recent) >= 3:
            sequence = [diagnostic(item, neighbour) for item in recent]
            contracting = bool(
                all(item is not None for item in sequence)
                and sequence[2]["center_extrapolation_residual_eV"] <= (
                    _MAX_STABLE_RESIDUAL_RATIO
                    * sequence[1]["center_extrapolation_residual_eV"]
                )
                and sequence[1]["center_extrapolation_residual_eV"] <= (
                    sequence[0]["center_extrapolation_residual_eV"]
                )
            )
        else:
            contracting = False
        bounded_contracting = bounded_contracting and contracting

        if len(recent) < 3:
            residual_trend = False
            continue
        sequence = [diagnostic(item, neighbour) for item in recent]
        if any(item is None for item in sequence):
            residual_trend = False
            continue
        first, second, third = (
            item["center_extrapolation_residual_eV"] for item in sequence
        )
        previous_change = abs(second - first)
        current_change = abs(third - second)
        noise = max(
            item["center_extrapolation_allowance_eV"] for item in sequence[-2:]
        )
        if (
            previous_change <= noise
            or current_change <= noise
            or previous_change <= 0.0
            or third >= second
        ):
            residual_trend = False
            continue
        observed_order = -math.log2(current_change / previous_change)
        residual_trend = residual_trend and observed_order >= _MIN_PHYSICAL_RESIDUAL_ORDER

    physical_verified = bool(
        scale_resolved or bounded_contracting or residual_trend
    )
    resolved = bool(
        (numerical_verified and (scale_resolved or bounded_contracting))
        or (asymptotic and residual_trend)
    )
    if scale_resolved and numerical_verified:
        reason = "local_band_scale_resolved"
    elif residual_trend and asymptotic:
        reason = "center_extrapolation_trend"
    elif bounded_contracting and numerical_verified:
        reason = "center_extrapolation_within_precision"
    elif not numerical_verified or stable:
        reason = "unresolved_curvature_trend"
    else:
        reason = "unresolved_center_extrapolation"
    return {
        "risk_detected": True,
        "risk_resolved": bool(resolved),
        "risk_resolution_reason": reason,
        "target_curvature_stable": numerical_verified,
        "band_character_stable": None,
        "numerical_convergence_verified": numerical_verified,
        "physical_resolution_verified": physical_verified,
        "additional_refinement_required": not resolved,
    }


def assess_curvature_cancellation(fit):
    full = float(fit["full_second_difference_eV_A2"])
    half = float(fit["half_second_difference_eV_A2"])
    numerator = abs(4.0 * half - full)
    denominator = 4.0 * abs(half) + abs(full) + 1e-30
    return float(numerator / denominator)


def can_refine_curvature(fit, options, curvature_sign, mass_constant=_MASS_CONSTANT_EV_A2):
    if not fit.get("extremum_ok", False):
        return False
    inner_curvature = float(fit["half_second_difference_eV_A2"])
    if not math.isfinite(inner_curvature) or inner_curvature * float(curvature_sign) <= 0.0:
        return False
    if abs(inner_curvature) <= float(fit.get("half_second_difference_spectral_allowance_eV_A2", 0.0)):
        return False
    predicted_spectral = 4.0 * float(fit["curvature_spectral_allowance_eV_A2"])
    estimate = float(mass_constant / abs(inner_curvature))
    _, allowance = _mass_interval(inner_curvature, predicted_spectral, mass_constant)
    budget = float(options["absolute_tol"]) + float(options["relative_tol"]) * estimate
    return allowance is not None and allowance <= budget


def evaluate_five_point_template(
    records,
    offsets_ticks,
    center_tick,
    rank,
    curvature_sign,
    reciprocal_norm,
    options,
    n_orbitals=None,
    previous=None,
    mass_constant=_MASS_CONSTANT_EV_A2,
):
    """Evaluate curvature, gradient, and propagated errors for one template."""
    step_ticks = int(max(abs(offset) for offset in offsets_ticks))
    step_fractional = step_ticks / _COORDINATE_SCALE
    step = step_fractional * float(reciprocal_norm)
    if step_ticks <= 0 or step_ticks % 2 or step <= 0.0:
        raise ValueError("The five-point step must be positive, even in ticks, and have a finite physical scale.")

    samples = []
    records_by_tick = {}
    energies = []
    for offset_tick in offsets_ticks:
        coordinate_tick = _mapped_tick(center_tick, offset_tick)
        item = records[coordinate_tick]
        records_by_tick[coordinate_tick] = item
        if rank not in item["spectrum"]:
            raise _BandWindowError("insufficient_band_window")
        energy, allowance = item["spectrum"][rank]
        energy = float(energy)
        allowance = float(allowance)
        if not math.isfinite(energy) or not math.isfinite(allowance) or allowance < 0.0:
            raise ValueError("Spectrum energies and allowances must be finite, with nonnegative allowances.")
        energies.append(energy)
        samples.append({
            "offset_fractional": offset_tick / _COORDINATE_SCALE,
            "coordinate_fractional": coordinate_tick / _COORDINATE_SCALE,
            "coordinate_tick": coordinate_tick,
            "energy_eV": energy,
            "allowance_eV": allowance,
        })

    symmetric_center = center_tick in (0, _HALF_ZONE_TICKS)
    expected_unique = 3 if symmetric_center else 5
    if len(records_by_tick) != expected_unique:
        raise _BandWindowError("stencil_unavailable")
    minimum_separation, peripheral_degenerate = _check_band_window(
        records_by_tick, rank, n_orbitals, center_tick,
    )
    separation_risk = assess_band_separation_risk(
        records_by_tick, rank, center_tick, offsets_ticks, options,
    )
    multiband_scale = assess_multiband_scale(
        records_by_tick, rank, center_tick, offsets_ticks,
    )

    floating_allowance = _FLOAT_ALLOWANCE_FACTOR * max(1.0, max(abs(value) for value in energies))
    for sample in samples:
        sample["difference_allowance_eV"] = float(max(sample["allowance_eV"], floating_allowance))

    h2 = step ** 2
    center_energy = samples[2]["energy_eV"]
    curvature_weights = np.asarray([-1.0, 16.0, -30.0, 16.0, -1.0]) / (3.0 * h2)
    gradient_weights = np.asarray([1.0, -8.0, 0.0, 8.0, -1.0]) / (6.0 * step)
    full_weights = np.asarray([1.0, 0.0, -2.0, 0.0, 1.0]) / h2
    half_weights = np.asarray([0.0, 1.0, -2.0, 1.0, 0.0]) / ((step / 2.0) ** 2)
    curvature, curvature_spectral = _weighted_measurement(samples, curvature_weights, reference=center_energy)
    full_difference, full_difference_spectral = _weighted_measurement(samples, full_weights, reference=center_energy)
    half_difference, half_difference_spectral = _weighted_measurement(samples, half_weights, reference=center_energy)
    cancellation_ratio = assess_curvature_cancellation({
        "full_second_difference_eV_A2": full_difference,
        "half_second_difference_eV_A2": half_difference,
    })
    if symmetric_center:
        gradient = 0.0
        gradient_spectral = 0.0
    else:
        gradient, gradient_spectral = _weighted_measurement(samples, gradient_weights, reference=center_energy)

    same_center = previous is not None and int(previous["center_tick"]) == center_tick
    curvature_discretization = max(
        abs(curvature - half_difference),
        abs(curvature - float(previous["curvature_eV_A2"])) if same_center else 0.0,
    ) if same_center else 0.0
    gradient_discretization = (
        abs(gradient - float(previous["gradient_eV_A"])) if same_center and not symmetric_center else 0.0
    )
    curvature_uncertainty = float(curvature_spectral + curvature_discretization)
    gradient_uncertainty = float(gradient_spectral + gradient_discretization)
    magnitude = abs(curvature)
    sign_ok = math.isfinite(curvature) and curvature * float(curvature_sign) > 0.0
    estimate = float(mass_constant / magnitude) if sign_ok and magnitude > 1e-12 else None
    mass_interval, mass_allowance = _mass_interval(curvature, curvature_uncertainty, mass_constant)
    spectral_interval, spectral_mass_allowance = _mass_interval(curvature, curvature_spectral, mass_constant)
    budget = float(options["absolute_tol"]) + float(options["relative_tol"]) * estimate if estimate is not None else None

    position_error = None
    position_limit = min(float(options["position_tol"]), step_fractional / 10.0)
    if symmetric_center and magnitude > curvature_uncertainty:
        position_error = 0.0
    elif magnitude > curvature_uncertainty:
        position_error = float(
            (abs(gradient) + gradient_uncertainty)
            / ((magnitude - curvature_uncertainty) * float(reciprocal_norm))
        )
    position_ok = position_error is not None and position_error <= position_limit

    center_allowance = samples[2]["difference_allowance_eV"]
    extremum_ok = True
    for index in (1, 3):
        neighbour = samples[index]
        difference = float(curvature_sign) * (center_energy - neighbour["energy_eV"])
        tolerance = center_allowance + neighbour["difference_allowance_eV"]
        extremum_ok = extremum_ok and difference <= tolerance

    vertex_offset = 0.0 if symmetric_center else None
    if not symmetric_center and magnitude > 1e-14:
        vertex_offset = float(-gradient / (curvature * float(reciprocal_norm)))
    return {
        "window_index": 0,
        "density_level": 0,
        "sampling_strategy": "five_point",
        "center_fractional": center_tick / _COORDINATE_SCALE,
        "center_tick": int(center_tick),
        "center_energy_eV": float(center_energy),
        "half_width_fractional": float(step_fractional),
        "step_fractional": float(step_fractional),
        "step_inv_angstrom": float(step),
        "step_ticks": int(step_ticks),
        "n_points": 5,
        "mass_over_m0": estimate,
        "curvature_eV_A2": float(curvature),
        "curvature_allowance_eV_A2": curvature_uncertainty,
        "curvature_spectral_allowance_eV_A2": float(curvature_spectral),
        "curvature_discretization_eV_A2": float(curvature_discretization),
        "full_second_difference_eV_A2": float(full_difference),
        "full_second_difference_spectral_allowance_eV_A2": float(full_difference_spectral),
        "half_second_difference_eV_A2": float(half_difference),
        "half_second_difference_spectral_allowance_eV_A2": float(half_difference_spectral),
        "curvature_cancellation_ratio": float(cancellation_ratio),
        "gradient_eV_A": float(gradient),
        "gradient_allowance_eV_A": gradient_uncertainty,
        "gradient_spectral_allowance_eV_A": float(gradient_spectral),
        "gradient_discretization_eV_A": float(gradient_discretization),
        "mass_allowance_over_m0": mass_allowance,
        "mass_error_budget_over_m0": budget,
        "mass_interval_over_m0": mass_interval,
        "spectral_mass_interval_over_m0": spectral_interval,
        "spectral_mass_allowance_over_m0": spectral_mass_allowance,
        "position_error_fractional": position_error,
        "position_limit_fractional": float(position_limit),
        "position_ok": bool(position_ok),
        "extremum_ok": bool(extremum_ok),
        "min_band_separation_eV": float(minimum_separation),
        "peripheral_degeneracy": bool(peripheral_degenerate),
        **separation_risk,
        **multiband_scale,
        "curvature_change_ratio": None,
        "observed_convergence_order": None,
        "observed_convergence_order_reliable": False,
        "asymptotic_regime_verified": False,
        "noise_dominated": False,
        "curvature_stable_within_precision": False,
        "convergence_evidence": "insufficient_history",
        "risk_detected": False,
        "risk_resolved": None,
        "risk_resolution_reason": None,
        "target_curvature_stable": False,
        "band_character_stable": None,
        "numerical_convergence_verified": False,
        "physical_resolution_verified": None,
        "additional_refinement_required": False,
        "refinement_reason": None,
        "fit_coefficients": [float(center_energy), float(gradient), float(curvature)],
        "fit_residual_eV": None,
        "fit_vertex_offset_fractional": vertex_offset,
        "valid": bool(sign_ok and magnitude > curvature_uncertainty and not peripheral_degenerate),
        "reason": "degenerate_neighbor" if peripheral_degenerate else None,
        "samples": samples,
    }


def _resolvable_extrema(seed_spectra, rank, curvature_sign, center, half_width):
    points = sorted(
        (float(coordinate), spectrum) for coordinate, spectrum in seed_spectra
        if rank in spectrum and abs(float(coordinate) - center) <= half_width + 1e-12
    )
    extrema = []
    for index, (coordinate, spectrum) in enumerate(points):
        if math.isclose(coordinate, center, abs_tol=1e-12):
            continue
        neighbours = []
        if index > 0:
            neighbours.append(points[index - 1])
        if index + 1 < len(points):
            neighbours.append(points[index + 1])
        if not neighbours:
            continue
        energy, allowance = spectrum[rank]
        resolved = True
        for _, neighbour_spectrum in neighbours:
            neighbour_energy, neighbour_allowance = neighbour_spectrum[rank]
            tolerance = max(1e-12, float(allowance) + float(neighbour_allowance))
            if float(curvature_sign) * (float(energy) - float(neighbour_energy)) >= -tolerance:
                resolved = False
                break
        if resolved:
            extrema.append(coordinate)
    return extrema


def _aligned_step(center_tick, requested, max_refinements, bracket, extrema, moved):
    center = center_tick / _COORDINATE_SCALE
    limit = float(requested)
    if center_tick not in (0, _HALF_ZONE_TICKS):
        limit = min(limit, 0.9 * min(center, 0.5 - center))
    for coordinate in extrema:
        distance = abs(coordinate - center)
        if distance > 0.0:
            limit = min(limit, 0.9 * distance)
    if moved:
        lower, upper = bracket
        if center_tick == 0:
            if upper > center:
                limit = min(limit, 0.9 * (upper - center))
        elif center_tick == _HALF_ZONE_TICKS:
            if center > lower:
                limit = min(limit, 0.9 * (center - lower))
        else:
            limit = min(limit, 0.9 * (center - lower), 0.9 * (upper - center))
    quantum = 2 ** (int(max_refinements) + 1)
    ticks = int(math.floor(limit * _COORDINATE_SCALE / quantum)) * quantum
    return ticks if ticks >= quantum and math.isfinite(limit) and limit > 0.0 else None


def resolve_five_point_sampling_plan(
    rank,
    seed_center,
    curvature_sign,
    initial_half_width,
    max_refinements,
    seed_spectra,
    n_orbitals,
):
    rank = int(rank)
    seed_tick = _coordinate_tick(seed_center)
    seed = seed_tick / _COORDINATE_SCALE
    requested = float(initial_half_width)
    extrema = _resolvable_extrema(
        seed_spectra, rank, curvature_sign, seed, requested,
    )
    lower = max([0.0, seed - requested, *[value for value in extrema if value < seed]])
    upper = min([0.5, seed + requested, *[value for value in extrema if value > seed]])
    bracket = (lower, upper)
    step_ticks = _aligned_step(
        seed_tick, requested, max_refinements, bracket, extrema, moved=False,
    )
    return {
        "rank": rank,
        "seed_center_tick": int(seed_tick),
        "requested_half_width": requested,
        "initial_step_ticks": None if step_ticks is None else int(step_ticks),
        "bracket": [float(lower), float(upper)],
        "bracket_ticks": [_coordinate_tick(lower), _coordinate_tick(upper)],
        "other_extrema": [float(value) for value in extrema],
        "other_extrema_ticks": [_coordinate_tick(value) for value in extrema],
        "n_orbitals": None if n_orbitals is None else int(n_orbitals),
    }


def _result(edge, fit, history, status, shifts):
    converged = status == "converged"
    estimate = fit.get("mass_over_m0") if fit else None
    final_center = edge["center"]
    final_k = list(map(float, edge["seed_k_fractional"]))
    final_k[edge["axis"]] = float(final_center)
    result = {
        "status": status,
        "converged": converged,
        "reason": None if converged else status,
        "algorithm_version": _FIVE_POINT_ALGORITHM_VERSION,
        "sampling_strategy": "five_point",
        "mass_over_m0": estimate if converged else None,
        "last_estimate_over_m0": estimate,
        "band_index": int(edge["rank"]),
        "seed_k_fractional": list(map(float, edge["seed_k_fractional"])),
        "k_fractional": final_k,
        "seed_edge_energy_eV": float(edge["seed_edge_energy"]),
        "edge_energy_eV": float(edge["center_energy"]),
        "curvature_eV_A2": fit.get("curvature_eV_A2") if fit else None,
        "curvature_allowance_eV_A2": fit.get("curvature_allowance_eV_A2") if fit else None,
        "mass_allowance_over_m0": fit.get("mass_allowance_over_m0") if fit else None,
        "fit_half_width_fractional": fit.get("half_width_fractional") if fit else None,
        "fit_window_index": fit.get("window_index") if fit else None,
        "fit_density_level": 0 if fit else None,
        "fit_residual_eV": None,
        "fit_vertex_offset_fractional": fit.get("fit_vertex_offset_fractional") if fit else None,
        "step_fractional": fit.get("step_fractional") if fit else None,
        "step_inv_angstrom": fit.get("step_inv_angstrom") if fit else None,
        "gradient_eV_A": fit.get("gradient_eV_A") if fit else None,
        "position_error_fractional": fit.get("position_error_fractional") if fit else None,
        "min_band_separation_eV": fit.get("min_band_separation_eV") if fit else None,
        "near_degenerate_risk": fit.get("near_degenerate_risk", False) if fit else False,
        "neighbor_band_index": fit.get("neighbor_band_index") if fit else None,
        "center_band_separation_eV": fit.get("center_band_separation_eV") if fit else None,
        "inner_band_separation_eV": fit.get("inner_band_separation_eV") if fit else None,
        "left_band_separation_eV": fit.get("left_band_separation_eV") if fit else None,
        "right_band_separation_eV": fit.get("right_band_separation_eV") if fit else None,
        "band_separation_ratio": fit.get("band_separation_ratio") if fit else None,
        "multiband_risk": fit.get("multiband_risk", False) if fit else False,
        "multiband_neighbor_band_index": fit.get("multiband_neighbor_band_index") if fit else None,
        "multiband_center_separation_eV": fit.get("multiband_center_separation_eV") if fit else None,
        "dispersion_separation_ratio": fit.get("dispersion_separation_ratio") if fit else None,
        "risk_resolved": fit.get("risk_resolved") if fit else None,
        "risk_resolution_reason": fit.get("risk_resolution_reason") if fit else None,
        "band_character_stable": fit.get("band_character_stable") if fit else None,
        "center_extrapolation_residual_eV": fit.get("center_extrapolation_residual_eV") if fit else None,
        "center_extrapolation_allowance_eV": fit.get("center_extrapolation_allowance_eV") if fit else None,
        "curvature_cancellation_ratio": fit.get("curvature_cancellation_ratio") if fit else None,
        "curvature_change_ratio": fit.get("curvature_change_ratio") if fit else None,
        "observed_convergence_order": fit.get("observed_convergence_order") if fit else None,
        "observed_convergence_order_reliable": fit.get("observed_convergence_order_reliable", False) if fit else False,
        "asymptotic_regime_verified": fit.get("asymptotic_regime_verified", False) if fit else False,
        "noise_dominated": fit.get("noise_dominated", False) if fit else False,
        "convergence_evidence": fit.get("convergence_evidence") if fit else None,
        "mass_interval_over_m0": fit.get("mass_interval_over_m0") if fit else None,
        "n_center_shifts": int(shifts),
        "history": history,
    }
    return result


def compute_five_point_edge(
    rank,
    seed_center,
    curvature_sign,
    reciprocal_norm,
    options,
    evaluate,
    n_orbitals,
    initial_half_width,
    axis,
    seed_k_fractional,
    seed_edge_energy,
    seed_spectra=(),
    state=None,
    checkpoint=None,
    mass_constant=_MASS_CONSTANT_EV_A2,
    sampling_plan=None,
):
    """Compute one carrier edge using validated, same-center five-point templates."""
    rank = int(rank)
    seed_tick = _coordinate_tick(seed_center)
    if not 0 <= seed_tick <= _HALF_ZONE_TICKS:
        raise ValueError("The five-point seed must lie in the half Brillouin zone [0, 0.5].")
    max_refinements = int(options["max_refinements"])
    history = list((state or {}).get("history", []))
    shifts = int((state or {}).get("n_center_shifts", 0))
    center_tick = int((state or {}).get("next_center_tick", seed_tick))
    level = int((state or {}).get("next_level", 0))
    step_ticks = (state or {}).get("next_step_ticks")

    if state:
        bracket = tuple((state or {}).get("bracket", [0.0, 0.5]))
        extrema = list((state or {}).get("other_extrema", []))
        requested = float((state or {}).get("requested_half_width", initial_half_width))
    else:
        plan = sampling_plan or resolve_five_point_sampling_plan(
            rank=rank,
            seed_center=seed_center,
            curvature_sign=curvature_sign,
            initial_half_width=initial_half_width,
            max_refinements=max_refinements,
            seed_spectra=seed_spectra,
            n_orbitals=n_orbitals,
        )
        requested = float(plan["requested_half_width"])
        extrema = list(plan["other_extrema"])
        bracket = tuple(plan["bracket"])
        step_ticks = plan["initial_step_ticks"]

    center_energy = (state or {}).get("center_energy")
    if center_energy is None:
        if history and int(history[-1]["center_tick"]) == center_tick:
            center_energy = history[-1]["center_energy_eV"]
        else:
            center_energy = seed_edge_energy
    edge = {
        "rank": rank,
        "axis": int(axis),
        "seed_k_fractional": seed_k_fractional,
        "seed_edge_energy": seed_edge_energy,
        "center": center_tick / _COORDINATE_SCALE,
        "center_energy": float(center_energy),
    }
    records = {}

    def get_record(coordinate_tick):
        if coordinate_tick not in records:
            records[coordinate_tick] = evaluate(
                coordinate_tick / _COORDINATE_SCALE,
                source="effective_mass_five_point",
            )
        return records[coordinate_tick]

    def commit(result=None):
        if checkpoint is None:
            return
        payload = {
            "sampling_strategy": "five_point",
            "seed_center": seed_tick / _COORDINATE_SCALE,
            "next_center_tick": int(center_tick),
            "next_level": int(level),
            "next_step_ticks": None if step_ticks is None else int(step_ticks),
            "requested_half_width": float(requested),
            "bracket": [float(bracket[0]), float(bracket[1])],
            "other_extrema": [float(value) for value in extrema],
            "n_center_shifts": int(shifts),
            "center_energy": float(edge["center_energy"]),
            "history": list(history),
        }
        if result is not None:
            payload["result"] = result
        checkpoint(payload)

    def finish(status, fit=None):
        fit = history[-1] if fit is None and history else fit
        edge["center"] = center_tick / _COORDINATE_SCALE
        result = _result(edge, fit, list(history), status, shifts)
        if fit is not None:
            fit["reason"] = None if status == "converged" else status
        commit(result)
        log.info(
            "effective mass band %d: five-point level=%d, shifts=%d, status=%s, estimate=%s m0.",
            rank, level, shifts, status,
            f"{result['last_estimate_over_m0']:.6g}" if result["last_estimate_over_m0"] is not None else "unresolved",
        )
        return result

    while True:
        if step_ticks is None or step_ticks <= 0:
            return finish("stencil_unavailable", fit=None)
        previous = None
        if level > 0 and history:
            candidate = history[-1]
            if (
                int(candidate["center_tick"]) == center_tick
                and int(candidate["window_index"]) == level - 1
                and candidate.get("valid", False)
            ):
                previous = candidate
        offsets = (-step_ticks, -step_ticks // 2, 0, step_ticks // 2, step_ticks)
        template_records = {}
        try:
            for offset in offsets:
                coordinate_tick = _mapped_tick(center_tick, offset)
                if coordinate_tick not in template_records:
                    template_records[coordinate_tick] = get_record(coordinate_tick)
            if rank in template_records[center_tick]["spectrum"]:
                edge["center_energy"] = float(template_records[center_tick]["spectrum"][rank][0])
            fit = evaluate_five_point_template(
                template_records, offsets, center_tick, rank, curvature_sign,
                reciprocal_norm, options, n_orbitals=n_orbitals, previous=previous,
                mass_constant=mass_constant,
            )
        except _BandWindowError as exc:
            return finish(exc.status)
        fit["window_index"] = int(level)
        history.append(fit)
        fit.update(assess_curvature_convergence(
            history, near_degenerate_risk=fit["near_degenerate_risk"],
        ))
        fit.update(assess_multiband_resolution(fit, history, options))
        risk_history = fit["risk_detected"]

        curvature = float(fit["curvature_eV_A2"])
        magnitude = abs(curvature)
        sign_ok = curvature * float(curvature_sign) > 0.0 and math.isfinite(curvature)
        spectral_allowance = float(fit["curvature_spectral_allowance_eV_A2"])
        raw_allowance = max(sample["allowance_eV"] for sample in fit["samples"])
        if fit["peripheral_degeneracy"]:
            if level < max_refinements:
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("degenerate_edge", fit)
        if (
            fit["curvature_cancellation_ratio"] < _CURVATURE_CANCELLATION_LIMIT
            and (sign_ok or magnitude <= 1e-12)
            and level < max_refinements
            and can_refine_curvature(
                fit, options, curvature_sign, mass_constant=mass_constant,
            )
        ):
            fit["valid"] = False
            fit["reason"] = "curvature_cancellation"
            fit["refinement_reason"] = "curvature_cancellation"
            level += 1
            step_ticks //= 2
            commit()
            continue
        if magnitude <= 1e-12 and raw_allowance == 0.0:
            return finish("unresolved_curvature", fit)
        if not sign_ok:
            fit["valid"] = False
            fit["reason"] = "wrong_curvature_sign"
            if (
                level < max_refinements
                and can_refine_curvature(
                    fit, options, curvature_sign, mass_constant=mass_constant,
                )
            ):
                fit["refinement_reason"] = "wrong_curvature_sign"
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("wrong_curvature_sign", fit)
        spectral_budget = fit["spectral_mass_allowance_over_m0"]
        if (
            magnitude <= spectral_allowance
            or spectral_budget is None
            or spectral_budget > fit["mass_error_budget_over_m0"]
        ):
            return finish("spectral_resolution_limited", fit)
        if magnitude <= fit["curvature_allowance_eV_A2"]:
            if level < max_refinements:
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("unresolved_curvature", fit)

        if not fit["position_ok"] or not fit["extremum_ok"]:
            gradient_resolved = abs(fit["gradient_eV_A"]) > fit["gradient_allowance_eV_A"]
            can_move = (
                center_tick not in (0, _HALF_ZONE_TICKS)
                and gradient_resolved
                and fit["fit_vertex_offset_fractional"] is not None
                and shifts < 2
            )
            if can_move:
                maximum_shift = fit["step_fractional"] / 2.0
                shift = float(np.clip(fit["fit_vertex_offset_fractional"], -maximum_shift, maximum_shift))
                candidate = center_tick / _COORDINATE_SCALE + shift
                candidate = float(np.clip(candidate, bracket[0], bracket[1]))
                candidate_tick = min(_HALF_ZONE_TICKS, max(0, _coordinate_tick(candidate)))
                if candidate_tick != center_tick:
                    candidate_item = get_record(candidate_tick)
                    if rank not in candidate_item["spectrum"]:
                        return finish("insufficient_band_window", fit)
                    candidate_energy, candidate_allowance = candidate_item["spectrum"][rank]
                    center_item = template_records[center_tick]
                    center_energy, center_allowance = center_item["spectrum"][rank]
                    improvement = float(curvature_sign) * (float(candidate_energy) - float(center_energy))
                    tolerance = max(1e-12, float(candidate_allowance) + float(center_allowance))
                    if improvement <= tolerance:
                        center_tick = candidate_tick
                        edge["center_energy"] = float(candidate_energy)
                        shifts += 1
                        level = 0
                        requested = fit["step_fractional"]
                        step_ticks = _aligned_step(
                            center_tick, requested, max_refinements, bracket, extrema, moved=True,
                        )
                        commit()
                        continue
                    if level < max_refinements:
                        level += 1
                        step_ticks //= 2
                        commit()
                        continue
                    return finish("edge_position_unresolved", fit)
            if level < max_refinements and (
                fit["gradient_discretization_eV_A"] > fit["gradient_spectral_allowance_eV_A"]
                or fit["curvature_discretization_eV_A2"] > fit["curvature_spectral_allowance_eV_A2"]
            ):
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("edge_position_unresolved", fit)

        if risk_history and not fit["risk_resolved"]:
            fit["refinement_reason"] = (
                "multiband_coupling"
                if fit["multiband_risk"]
                else "near_degenerate_curvature_trend"
            )
            if level < max_refinements:
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("unresolved_near_degenerate_curvature", fit)

        mass_allowance = fit["mass_allowance_over_m0"]
        if mass_allowance is None or mass_allowance > fit["mass_error_budget_over_m0"]:
            if level < max_refinements:
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("not_converged", fit)
        if level == 0 or previous is None:
            if level < max_refinements:
                level += 1
                step_ticks //= 2
                commit()
                continue
            return finish("not_converged", fit)
        return finish("converged", fit)
