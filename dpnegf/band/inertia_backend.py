"""Inertia backend planning, runtime fallback, and execution statistics."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from dpnegf.band.inertia_zhetrf import (
    BackendUnavailable,
    ZhetrfWorkspace,
    prepare_zhetrf_workspace,
)
from dpnegf.band.solver_utils import normalize_solver_options

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class InertiaBackendPlan:
    requested: str
    selected: Optional[str]
    dimension: int
    fallback_reason: Optional[str] = None
    fallback_detail: Optional[str] = None
    workspace: Optional[ZhetrfWorkspace] = None


@dataclass
class InertiaStats:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    overlap_checks: int = 0
    zhetrf_calls: int = 0
    superlu_calls: int = 0
    runtime_fallbacks: int = 0
    eigsh_calls: int = 0
    elapsed_seconds: float = 0.0
    runtime_degraded: bool = False
    assembly_initialization_seconds: float = 0.0
    assembly_seconds: float = 0.0
    solver_seconds: float = 0.0
    hs_load_seconds: float = 0.0
    fallback_reasons: dict = field(default_factory=dict)

    def record_fallback(self, reason):
        self.runtime_fallbacks += 1
        self.runtime_degraded = True
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1

    def as_dict(self):
        return {
            "attempts": int(self.attempts),
            "successes": int(self.successes),
            "failures": int(self.failures),
            "overlap_checks": int(self.overlap_checks),
            "zhetrf_calls": int(self.zhetrf_calls),
            "superlu_calls": int(self.superlu_calls),
            "runtime_fallbacks": int(self.runtime_fallbacks),
            "eigsh_calls": int(self.eigsh_calls),
            "elapsed_seconds": float(self.elapsed_seconds),
            "runtime_degraded": bool(self.runtime_degraded),
            "assembly_initialization_seconds": float(self.assembly_initialization_seconds),
            "assembly_seconds": float(self.assembly_seconds),
            "solver_seconds": float(self.solver_seconds),
            "hs_load_seconds": float(self.hs_load_seconds),
            "fallback_reasons": dict(self.fallback_reasons),
        }

    def snapshot(self):
        return self.as_dict()

    def delta(self, previous):
        current = self.as_dict()
        result = {}
        for key, value in current.items():
            if key == "fallback_reasons":
                result[key] = {
                    reason: count - previous.get(key, {}).get(reason, 0)
                    for reason, count in value.items()
                    if count - previous.get(key, {}).get(reason, 0)
                }
            elif key == "runtime_degraded":
                result[key] = bool(value)
            else:
                result[key] = value - previous.get(key, 0)
        return result


def resolve_inertia_backend(*, dimension, method, solver_options):
    supplied = dict(solver_options or {})
    options = normalize_solver_options(supplied)
    requested = options["backend"]
    dimension = int(dimension)
    if dimension <= 0:
        raise ValueError("Matrix dimension must be positive.")
    if method == "dense":
        return InertiaBackendPlan(requested, None, dimension)
    if requested == "superlu":
        return InertiaBackendPlan(requested, "superlu", dimension)
    try:
        workspace = prepare_zhetrf_workspace(
            dimension,
            max_n=supplied.get("zhetrf_max_n"),
            max_workspace_mib=supplied.get("zhetrf_max_workspace_mib"),
        )
    except BackendUnavailable as exc:
        return InertiaBackendPlan(
            requested,
            "superlu",
            dimension,
            fallback_reason=getattr(exc, "reason_code", "unavailable"),
            fallback_detail=str(exc),
        )
    return InertiaBackendPlan(requested, "zhetrf", dimension, workspace=workspace)


def actual_backend(stats):
    values = stats if isinstance(stats, dict) else stats.as_dict()
    if values["zhetrf_calls"] > 0 and values["superlu_calls"] > 0:
        return "mixed"
    if values["zhetrf_calls"] > 0:
        return "zhetrf"
    if values["superlu_calls"] > 0:
        return "superlu"
    return None


class InertiaBackendRuntime:
    def __init__(self, plan, stats=None):
        self.plan = plan
        self.stats = stats if stats is not None else InertiaStats()
        self.active_backend = plan.selected
        self._logged_plan = False
        self._runtime_warning = False
        self.degraded_reason = None
        self.degraded_detail = None

    def log_plan(self, solver_options):
        if self._logged_plan:
            return
        self._logged_plan = True
        plan = self.plan
        log.info("Inertia backend requested: %s", plan.requested)
        log.info("Inertia backend selected: %s", plan.selected)
        log.info("Matrix dimension: %d", plan.dimension)
        if plan.workspace is not None:
            log.info("ZHETRF dimension limit: %d", solver_options["zhetrf_max_n"])
            log.info(
                "Estimated ZHETRF workspace: %.2f MiB",
                plan.workspace.estimated_bytes / 1024**2,
            )
            log.info(
                "ZHETRF workspace budget: %d MiB",
                solver_options["zhetrf_max_workspace_mib"],
            )
        if plan.fallback_reason is not None:
            log.warning(
                "ZHETRF disabled for this calculation. Reason: %s. Matrix "
                "dimension: %d. %s Using checked SuperLU.",
                plan.fallback_reason,
                plan.dimension,
                plan.fallback_detail or "",
            )

    def degrade(self, reason, detail):
        if self.degraded_reason is not None:
            return
        self.degraded_reason = str(reason)
        self.degraded_detail = str(detail)
        self.active_backend = "superlu"
        self.stats.record_fallback(reason)
        if not self._runtime_warning:
            self._runtime_warning = True
            log.warning(
                "ZHETRF disabled for the remainder of this calculation. "
                "Reason: %s. %s Using checked SuperLU.",
                reason,
                detail,
            )

    def statistics(self, values=None):
        stats = self.stats.as_dict() if values is None else values
        reasons = stats.get("fallback_reasons", {})
        persistent_reasons = []
        if self.plan.fallback_reason is not None:
            persistent_reasons.append(self.plan.fallback_reason)
        if self.degraded_reason is not None:
            persistent_reasons.append(self.degraded_reason)
        persistent_reasons.extend(sorted(reasons))
        persistent_reasons = list(dict.fromkeys(persistent_reasons))
        fallback_reason = "+".join(persistent_reasons) if persistent_reasons else None
        runtime_degraded = bool(
            self.degraded_reason is not None or stats.get("runtime_degraded", False)
        )
        return {
            "requested_inertia_backend": self.plan.requested,
            "selected_inertia_backend": self.plan.selected,
            "actual_inertia_backend": actual_backend(stats),
            "inertia_fallback": bool(fallback_reason),
            "inertia_fallback_reason": fallback_reason,
            "runtime_degraded": runtime_degraded,
            "spectrum_reusable": not runtime_degraded,
            "inertia_attempts": int(stats.get("attempts", 0)),
            "inertia_successes": int(stats.get("successes", 0)),
            "inertia_failures": int(stats.get("failures", 0)),
            "overlap_checks": int(stats.get("overlap_checks", 0)),
            "zhetrf_calls": int(stats.get("zhetrf_calls", 0)),
            "superlu_calls": int(stats.get("superlu_calls", 0)),
            "runtime_fallbacks": int(stats.get("runtime_fallbacks", 0)),
            "eigsh_calls": int(stats.get("eigsh_calls", 0)),
            "inertia_seconds": float(stats.get("elapsed_seconds", 0.0)),
            "assembly_initialization_seconds": float(
                stats.get("assembly_initialization_seconds", 0.0)
            ),
            "assembly_seconds": float(stats.get("assembly_seconds", 0.0)),
            "solver_seconds": float(stats.get("solver_seconds", 0.0)),
            "hs_load_seconds": float(stats.get("hs_load_seconds", 0.0)),
            "fallback_reasons": dict(reasons),
        }

    def statistics_since(self, snapshot):
        return self.statistics(self.stats.delta(snapshot))
