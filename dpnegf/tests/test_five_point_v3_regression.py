"""
Regression tests for DPNEGF five-point effective-mass refinements.

Baseline commit:
    a419e57847d5ee48d0003c619f2433df4e45cb97

Covered issues:
    FP-04
    FP-05
    FP-06
    FP-07
    FP-09
    FP-10
    FP-11
    FP-12

Reuse the existing handoff test harness.

No DeePTB model inference is required.
"""

from functools import wraps
import json
from math import cos, hypot, pi, sin, sqrt

import numpy as np
import pytest

from dpnegf.band.effective_mass_five_point import (
    assess_band_separation_risk,
    assess_curvature_convergence,
)

from dpnegf.tests.test_five_point_handoff import (
    C,
    CNT_DENSE_VALUES,
    CNT_REFERENCE_ELECTRON,
    CNT_REFERENCE_HOLE,
    STRICT,
    compute,
)


# ============================================================
# Shared utilities
# ============================================================

def periodic_t(x):

    return (
        (1.0 - cos(2.0*pi*x))
        / (2.0*pi)**2
    )


def assert_accurate_if_converged(
    result,
    reference,
):

    if result["converged"]:

        assert result["status"] == "converged"

        mass = result["mass_over_m0"]

        assert mass is not None

        budget = (
            STRICT["absolute_tol"]
            + STRICT["relative_tol"] * mass
        )

        error = abs(
            mass - reference
        )

        assert error <= budget, {
            "estimated_mass": mass,
            "reference_mass": reference,
            "absolute_error": error,
            "budget": budget,
            "history": [
                (
                    fit["step_fractional"],
                    fit["curvature_eV_A2"],
                )
                for fit in result["history"]
            ],
        }

    else:

        assert (
            result["status"]
            != "converged"
        )

        assert result["mass_over_m0"] is None

        assert result["reason"]


# ============================================================
# FP-04 / FP-05
#
# Three interacting conduction bands
# ============================================================

@pytest.mark.parametrize(
    "diagonal",
    [
        1.25,
        1.35,
        1.45,
        1.55,
        1.90,
        2.00,
        2.10,
        2.90,
        3.50,
    ],
)
def test_three_interacting_conduction_bands(
    diagonal,
):
    """
    H(x) = I + A + T(x)*D

    At Gamma:

        H'(0) = 0
        H''(0) = D

    The exact curvature is v.T @ D @ v.

    In particular, diagonal=2.00 gives an almost
    unchanged nearest-band separation despite a
    large error in the five-point effective mass.
    """

    A = 1e-6 * np.array([
        [0.0, 0.05, 0.0],
        [0.05, 1.0, 0.05],
        [0.0, 0.05, diagonal],
    ])

    D = np.diag([
        80.0,
        40.0,
        40.0,
    ])

    def bands(x):

        t = periodic_t(x)

        eigenvalues = np.linalg.eigvalsh(
            A + t*D
        )

        a, b, _ = eigenvalues

        # The Hamiltonian has two valence bands
        # and three conduction bands.
        #
        # Expose the four bands required by the
        # existing effective mass test harness.

        return [
            -1.0 - 2.0*t,
            -2.0*t,
            1.0 + a,
            1.0 + b,
        ]

    _, vectors = np.linalg.eigh(A)

    v = vectors[:, 0]

    exact_curvature = float(
        v @ D @ v
    )

    reference = C / exact_curvature

    result = compute(
        bands,
        nk=17,
        norm=1.0,
        norb=5,
        err=1e-8,
        options=STRICT,
    )

    electron = result["electron"]

    hole = result["hole"]

    # The unaffected hole must remain accurate.

    assert hole["converged"]

    assert hole["mass_over_m0"] == pytest.approx(
        C/2,
        rel=1e-4,
    )

    assert_accurate_if_converged(
        electron,
        reference,
    )

    if not electron["converged"]:

        assert (
            result["status"]
            == "partially_converged"
        )


# ============================================================
# FP-06
#
# Two nonparallel but completely uncoupled bands
# ============================================================

@pytest.mark.parametrize(
    "allowance",
    [
        0.0,
        1e-8,
    ],
)
def test_uncoupled_nearby_nonparallel_bands(
    allowance,
):
    """
    The two conduction bands have distinct curvatures
    and a small positive separation at Gamma.

    The eigenvectors are constant.

    The bands never cross.

    A stable lower-band curvature should be accepted.
    """

    def bands(x):

        t = periodic_t(x)

        return [
            -1.0 - 2.0*t,
            -2.0*t,
            1.0 + 4.0*t,
            1.0 + 4e-7 + 8.0*t,
        ]

    result = compute(
        bands,
        nk=17,
        err=allowance,
        options=STRICT,
    )

    electron = result["electron"]

    reference = C / 4.0

    assert electron["converged"], {
        "status": electron["status"],

        "last_estimate": (
            electron["last_estimate_over_m0"]
        ),

        "history": [
            (
                fit["step_fractional"],
                fit["curvature_eV_A2"],
                fit.get("near_degenerate_risk"),
            )
            for fit in electron["history"]
        ],
    }

    assert_accurate_if_converged(
        electron,
        reference,
    )


# ============================================================
# FP-07
#
# Coarse-step curvature cancellation
# ============================================================

@pytest.mark.parametrize(
    "coefficient",
    [
        0.019596,
        0.019598,
    ],
)
def test_recoverable_curvature_cancellation(
    coefficient,
):
    """
    A high-order term produces a nearly zero
    five-point curvature at the initial step.

    The exact curvature is always eight.

    The positive and negative cancellation cases
    should both recover.
    """

    def bands(x):

        t = periodic_t(x)

        e = (
            1.0
            + 8.0*t
            + coefficient
            * (1.0 - cos(16.0*pi*x))**3
        )

        return [
            -1.0 - 2.0*t,
            -2.0*t,
            e,
            e + 1.0,
        ]

    coarse = compute(
        bands,
        nk=17,
        err=1e-8,
        options=STRICT,
    )["electron"]

    fine = compute(
        bands,
        nk=33,
        err=1e-8,
        options=STRICT,
    )["electron"]

    reference = C / 8.0

    assert fine["converged"]

    assert abs(
        fine["mass_over_m0"]
        - reference
    ) < 1e-3

    assert coarse["converged"], {
        "coarse_status": coarse["status"],

        "coarse_last_estimate": (
            coarse["last_estimate_over_m0"]
        ),

        "fine_mass": (
            fine["mass_over_m0"]
        ),
    }

    assert abs(
        coarse["mass_over_m0"]
        - reference
    ) < 1e-3

    assert len(
        coarse["history"]
    ) <= 5

    # At least the final two templates must
    # be valid and have the correct sign.

    assert len(
        coarse["history"]
    ) >= 2

    assert all(
        fit["valid"]
        and fit["curvature_eV_A2"] > 0
        for fit in coarse["history"][-2:]
    )


@pytest.mark.parametrize(
    "left,right,expected,left_risk,right_risk",
    [
        (1e-6, 1e-6, False, False, False),
        (4e-6, 4e-6, True, True, True),
        (0.3e-6, 0.3e-6, True, True, True),
        (0.3e-6, 1e-6, True, True, False),
        (1e-6, 0.3e-6, True, False, True),
    ],
)
def test_directional_band_separation_risk(
    left,
    right,
    expected,
    left_risk,
    right_risk,
):
    center = 250_000_000_000
    step = 20_000_000_000
    offsets = (-step, -step//2, 0, step//2, step)
    separations = {
        center-step: 1e-6,
        center-step//2: left,
        center: 1e-6,
        center+step//2: right,
        center+step: 1e-6,
    }
    records = {
        tick: {
            "spectrum": {
                1: (0.0, 1e-12),
                2: (separation, 1e-12),
            },
        }
        for tick, separation in separations.items()
    }

    result = assess_band_separation_risk(
        records, 1, center, offsets,
    )

    assert result["near_degenerate_risk"] is expected
    assert result["left_band_separation_eV"] == pytest.approx(left)
    assert result["right_band_separation_eV"] == pytest.approx(right)
    diagnostic = result["band_separation_diagnostics"][0]
    directions = {
        item["direction"]: item for item in diagnostic["directional"]
    }
    assert directions["left"]["risk"] is left_risk
    assert directions["right"]["risk"] is right_risk


def convergence_history(curvatures, noise=1e-8, center=0):
    return [
        {
            "center_tick": center,
            "curvature_eV_A2": curvature,
            "curvature_spectral_allowance_eV_A2": noise,
            "valid": True,
        }
        for curvature in curvatures
    ]


@pytest.mark.parametrize(
    "curvatures,noise,evidence,asymptotic,noise_dominated",
    [
        ([4.0], 1e-8, "insufficient_history", False, False),
        ([4.0, 3.9], 1e-8, "insufficient_history", False, False),
        (
            [4.16, 4.01, 4.000625],
            1e-8,
            "resolved_curvature_trend",
            True,
            False,
        ),
        (
            [4.0, 4.0001, 4.0002],
            1e-2,
            "curvature_stable_within_precision",
            False,
            True,
        ),
        (
            [4.0, 4.1, 4.4],
            1e-8,
            "unresolved_curvature_trend",
            False,
            False,
        ),
        (
            [4.0, 4.0, 4.0],
            0.0,
            "curvature_stable_within_precision",
            False,
            False,
        ),
    ],
)
def test_curvature_convergence_evidence(
    curvatures,
    noise,
    evidence,
    asymptotic,
    noise_dominated,
):
    result = assess_curvature_convergence(
        convergence_history(curvatures, noise),
    )

    assert result["convergence_evidence"] == evidence
    assert result["asymptotic_regime_verified"] is asymptotic
    assert result["noise_dominated"] is noise_dominated
    json.dumps(result, allow_nan=False)


def test_curvature_convergence_marks_partially_noisy_order_unreliable():
    result = assess_curvature_convergence(
        convergence_history([4.0, 4.1, 4.10001], noise=1e-3),
    )

    assert result["convergence_evidence"] == "noise_dominated"
    assert result["observed_convergence_order"] is not None
    assert not result["observed_convergence_order_reliable"]
    assert not result["asymptotic_regime_verified"]


def test_curvature_convergence_rejects_invalid_and_moved_history():
    invalid = convergence_history([4.0, 4.1, 4.01])
    invalid[-1]["valid"] = False
    assert assess_curvature_convergence(invalid)["convergence_evidence"] == "invalid_template"

    interrupted = convergence_history([4.0, 4.1, 4.01])
    interrupted[1]["valid"] = False
    result = assess_curvature_convergence(interrupted)
    assert result["convergence_evidence"] == "insufficient_history"
    assert not result["asymptotic_regime_verified"]

    moved = convergence_history([4.0, 4.1])
    moved.extend(convergence_history([4.01], center=1))
    result = assess_curvature_convergence(moved)
    assert result["convergence_evidence"] == "insufficient_history"
    assert not result["asymptotic_regime_verified"]


def test_high_risk_template_checkpoint_resume(tmp_path):
    def uncoupled(x):
        t = periodic_t(x)
        return [
            -1.0 - 2.0*t,
            -2.0*t,
            1.0 + 4.0*t,
            1.0 + 4e-7 + 8.0*t,
        ]

    calls = []

    @wraps(uncoupled)
    def interrupted(x):
        if len(calls) == 5:
            raise RuntimeError("interrupted after high-risk checkpoint")
        return uncoupled(x)

    with pytest.raises(RuntimeError, match="high-risk checkpoint"):
        compute(
            interrupted,
            nk=17,
            err=0.0,
            options=STRICT,
            out=tmp_path,
            counters=calls,
        )

    state = json.loads((tmp_path / "state.json").read_text())
    saved = state["edges"]["electron"]
    assert saved["next_level"] == 2
    assert len(saved["history"]) == 2
    assert saved["history"][-1]["risk_detected"]
    assert not saved["history"][-1]["risk_resolved"]

    resumed = compute(
        uncoupled,
        nk=17,
        err=0.0,
        options=STRICT,
        out=tmp_path,
    )["electron"]
    fresh = compute(
        uncoupled,
        nk=17,
        err=0.0,
        options=STRICT,
    )["electron"]

    assert resumed["converged"]
    assert resumed["risk_resolved"]
    assert resumed["mass_over_m0"] == pytest.approx(fresh["mass_over_m0"])
    assert [fit["step_fractional"] for fit in resumed["history"]] == [
        fit["step_fractional"] for fit in fresh["history"]
    ]


@pytest.mark.parametrize("configuration", ["default", "dense"])
def test_cnt_convergence_and_diagnostic_evidence(configuration):
    table = {
        round(float(k), 12): value
        for k, value in CNT_DENSE_VALUES.items()
    }

    def cnt(x):
        return table[round(float(x), 12)]

    if configuration == "default":
        allowance = 1e-8
        options = {
            "relative_tol": 0.05,
            "absolute_tol": 0.01,
            "position_tol": 0.01,
            "initial_half_width": None,
            "max_refinements": 4,
        }
    else:
        allowance = 0.0
        options = dict(STRICT, initial_half_width=0.0078125)

    calls = []
    result = compute(
        cnt,
        norm=2*pi/25.56,
        err=allowance,
        options=options,
        norb=2184,
        ranks=(335, 336, 337, 338),
        seeds=[0.0, 0.03125],
        counters=calls,
    )

    electron = result["electron"]
    hole = result["hole"]
    assert electron["converged"]
    assert hole["converged"]
    assert electron["mass_over_m0"] == pytest.approx(
        CNT_REFERENCE_ELECTRON, rel=1e-5,
    )
    mass = hole["mass_over_m0"]
    error = abs(mass - CNT_REFERENCE_HOLE)
    budget = options["absolute_tol"] + options["relative_tol"]*mass
    assert error <= budget
    assert len(electron["history"]) == 2
    assert len(hole["history"]) == 5
    assert len(calls) == 11
    assert len(set(calls)) == 7

    if configuration == "default":
        assert hole["noise_dominated"]
        assert not hole["asymptotic_regime_verified"]
        assert hole["convergence_evidence"] == "curvature_stable_within_precision"
    else:
        assert mass == pytest.approx(CNT_REFERENCE_HOLE, rel=2e-4)
        assert hole["asymptotic_regime_verified"]
        assert not hole["noise_dominated"]
        assert hole["convergence_evidence"] == "resolved_curvature_trend"


@pytest.mark.parametrize(
    "case,err",
    [
        ("noise", 1e-8),
        ("noise", 5e-9),
        ("noise", 0.0),
        ("order", 1e-8),
        ("order", 0.0),
    ],
)
@pytest.mark.parametrize("carrier", ["electron", "hole"])
def test_coupled_edge(case, err, carrier):
    def bands(x):
        t = (1.0-cos(2.0*pi*x))/(2.0*pi)**2
        if case == "noise":
            d = 4e-7
            g = d+40.0*t
            a = 1.0+4.0*t+g/2.0
            r = hypot(
                g/2.0,
                sqrt(d)*sin(2.0*pi*x)/(2.0*pi),
            )
            lo = a-r
            hi = a+r
        else:
            a = 1.0+0.004*(1.0-cos(16.0*pi*x))**3
            lo, hi = a+np.linalg.eigvalsh([
                [80.0*t, 5e-8],
                [5e-8, 40.0*t+1e-6],
            ])
        return [-hi, -lo, lo, hi]

    if case == "noise":
        reference = C/2.0
    else:
        reference = C/(60.0+20.0/sqrt(1.01))
    result = compute(bands, err=err, options=STRICT)
    mass_result = result[carrier]

    if mass_result["converged"]:
        mass = mass_result["mass_over_m0"]
        assert mass is not None
        budget = STRICT["absolute_tol"]+STRICT["relative_tol"]*mass
        error = abs(mass-reference)
        assert error <= budget, {
            "case": case,
            "carrier": carrier,
            "energy_allowance": err,
            "estimated_mass": mass,
            "reference_mass": reference,
            "absolute_error": error,
            "budget": budget,
            "history": [
                {
                    "step": fit["step_fractional"],
                    "curvature": fit["curvature_eV_A2"],
                    "risk": fit.get("multiband_risk"),
                    "resolved": fit.get("risk_resolved"),
                    "noise": fit.get("noise_dominated"),
                    "order": fit.get("observed_convergence_order"),
                    "evidence": fit.get("convergence_evidence"),
                }
                for fit in mass_result["history"]
            ],
        }
    else:
        assert mass_result["mass_over_m0"] is None
        assert mass_result["status"] in {
            "unresolved_near_degenerate_curvature",
            "spectral_resolution_limited",
        }


@pytest.mark.parametrize(
    "initial_half_width",
    [None, 0.03125, 0.0625, 0.1, 0.125, 0.15, 0.2, 0.25],
)
def test_three_band_initial_width_independence(initial_half_width):
    A = 1e-6*np.array([
        [0.0, 0.05, 0.0],
        [0.05, 1.0, 0.05],
        [0.0, 0.05, 1.35],
    ])
    D = np.diag([80.0, 40.0, 40.0])

    def bands(x):
        t = (1.0-cos(2.0*pi*x))/(2.0*pi)**2
        a, b, _ = np.linalg.eigvalsh(A+t*D)
        return [-1.0-2.0*t, -2.0*t, 1.0+a, 1.0+b]

    _, vectors = np.linalg.eigh(A)
    exact_curvature = float(vectors[:, 0] @ D @ vectors[:, 0])
    reference = C/exact_curvature
    result = compute(
        bands,
        nk=17,
        norb=5,
        err=1e-8,
        options=dict(STRICT, initial_half_width=initial_half_width),
    )
    electron = result["electron"]

    if electron["converged"]:
        mass = electron["mass_over_m0"]
        error = abs(mass-reference)
        budget = STRICT["absolute_tol"]+STRICT["relative_tol"]*mass
        assert error <= budget
    else:
        assert electron["mass_over_m0"] is None
        assert electron["status"] in {
            "unresolved_near_degenerate_curvature",
            "spectral_resolution_limited",
        }
    assert result["hole"]["converged"]


def test_multiband_diagnostic_identifies_triggering_neighbor():
    A = 1e-6*np.array([
        [0.0, 0.05, 0.0],
        [0.05, 1.0, 0.05],
        [0.0, 0.05, 2.0],
    ])
    D = np.diag([80.0, 40.0, 40.0])

    def bands(x):
        t = (1.0-cos(2.0*pi*x))/(2.0*pi)**2
        a, b, _ = np.linalg.eigvalsh(A+t*D)
        return [-1.0-2.0*t, -2.0*t, 1.0+a, 1.0+b]

    electron = compute(
        bands,
        nk=17,
        norb=5,
        err=1e-8,
        options=STRICT,
    )["electron"]

    assert electron["algorithm_version"] == "five-point-v5"
    assert electron["multiband_risk"]
    assert electron["multiband_neighbor_band_index"] == 4
    assert electron["multiband_center_separation_eV"] < 1e-4
    assert electron["dispersion_separation_ratio"] > 1.0
    assert electron["risk_resolution_reason"]
    final = electron["history"][-1]
    diagnostic = next(
        item for item in final["multiband_diagnostics"]
        if item["neighbor_band_index"] == 4
    )
    assert electron["dispersion_separation_ratio"] == pytest.approx(
        diagnostic["dispersion_separation_ratio"]
    )
