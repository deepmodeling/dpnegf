"""
Regression tests for DPNEGF five-point effective mass calculation.

Target repository:
    https://github.com/AsymmetryChou/dpnegf-dpm

Target branch:
    band_acc

Baseline commit:
    b8f2c415cd838aaf2aaf0a703ce55fd014298708

Original baseline:
    7 failed, 4 passed

The regression tests intentionally fail on the original implementation.

No DeePTB inference or Hamiltonian diagonalization is required.
"""

from functools import wraps
import json
from math import cos, sin, pi, sqrt
from tempfile import TemporaryDirectory

import pytest

from scipy.constants import (
    hbar,
    electron_mass,
    elementary_charge,
)

from dpnegf.band.effective_mass import (
    EffectiveMassCalculator,
)


# ============================================================
# Physical constants
# ============================================================

C = hbar**2 * 1e20 / (
    electron_mass * elementary_charge
)

STRICT = {
    "relative_tol": 0.01,
    "absolute_tol": 1e-5,
    "position_tol": 1e-5,
}


# ============================================================
# Frozen CNT(7,0), C168 reference spectra
#
# Source:
#   examples/CNT_bandgap/cnt7_0_len6.xyz
#   examples/CNT_bandgap/nnenv.cnt.pth
#
# 168 atoms
# 2184 orbitals
# 336 occupied bands
# Periodic length = 25.56 Angstrom
#
# Each row contains energies of bands:
#   335, 336, 337, 338
#
# Units:
#   fractional k coordinate
#   eigenvalues in eV
#
# These values were obtained from independent dense generalized
# Hermitian eigensolves on the same frozen Hamiltonian and overlap.
# ============================================================

CNT_DENSE_VALUES = {
    0.0: [
        0.7209461518645061,
        0.7209463961497938,
        1.3190747084897354,
        1.884708031017611,
    ],

    0.03125: [
        0.7191059714804389,
        0.7191154072016529,
        1.320315844246788,
        1.8859617398770898,
    ],

    0.015625: [
        0.7204845048185268,
        0.7204892374705526,
        1.319385106673276,
        1.8850204695796329,
    ],

    0.0078125: [
        0.7208302030269632,
        0.7208325800476435,
        1.3191523151820923,
        1.8847856377186143,
    ],

    0.00390625: [
        0.7209169477301498,
        0.7209181550772423,
        1.3190941106095944,
        1.8847272145032792,
    ],

    0.001953125: [
        0.7209387733878166,
        0.7209394130764964,
        1.319079559047657,
        1.8847127470302412,
    ],

    0.0009765625: [
        0.7209442870647663,
        0.7209446705466324,
        1.3190759211309957,
        1.8847091885857057,
    ],

    0.00048828125: [
        0.7209456824467025,
        0.7209459679658664,
        1.3190750116501575,
        1.8847083168626302,
    ],

    0.000244140625: [
        0.7209460341973889,
        0.7209462894164559,
        1.3190747842798265,
        1.884708102124082,
    ],

    0.0001220703125: [
        0.7209461224250319,
        0.7209463694891373,
        1.3190747274372678,
        1.8847080487681809,
    ],

    6.103515625e-05: [
        0.7209461445031137,
        0.7209463894861613,
        1.319074713226618,
        1.8847080354535297,
    ],

    3.0517578125e-05: [
        0.7209461500241002,
        0.7209463944839866,
        1.3190747096739526,
        1.884708032126512,
    ],
}


CNT_REFERENCE_ELECTRON = 0.181062506511373
CNT_REFERENCE_HOLE = 0.1287179058627895


# ============================================================
# Generic effective mass test harness
# ============================================================

def compute(
    fn,
    *,
    nk=17,
    norm=1.0,
    center=0.0,
    err=0.0,
    out=None,
    options=None,
    counters=None,
    ranks=(1, 2, 3, 4),
    norb=4,
    seeds=None,
):
    """
    Run the actual EffectiveMassCalculator using a synthetic
    or frozen spectrum provider.

    Parameters
    ----------
    fn
        Function accepting fractional k and returning four
        ordered eigenvalues.

    nk
        Final number of points in the bandgap k-grid.

    norm
        Reciprocal vector norm in inverse Angstrom.

    center
        Fractional location of the band edge.

    err
        Numerical energy allowance in eV.

    out
        Optional effective mass output directory.

    options
        Additional effective mass options.

    counters
        Optional list collecting evaluator calls.

    ranks
        Four consecutive band indices.

    norb
        Total number of orbitals.

    seeds
        Optional list of available bandgap spectrum coordinates.
    """

    def evaluate(x, source="bandgap"):

        if counters is not None:
            counters.append(x)

        values = fn(x)

        assert len(values) == 4
        assert list(values) == sorted(values)

        spectrum = {
            i: (float(v), err)
            for i, v in zip(ranks, values)
        }

        return {
            "spectrum": spectrum,
            "allowance": err,
        }

    if seeds is None:
        ks = [
            i * 0.5 / (nk - 1)
            for i in range(nk)
        ]
    else:
        ks = seeds

    k0 = [0.0, 0.0, center]

    vbm, cbm = fn(center)[1:3]

    tag = fn.__name__ + repr(
        (center, norm, err)
    )

    gap = {
        "structure_mode": "periodic",
        "periodic_axis": 2,
        "gap_status": "positive_gap",

        "pbc": [False, False, True],

        "converged": True,

        "signed_gap_eV": cbm - vbm,

        "cell_angstrom": [
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 2*pi/norm],
        ],

        "occupied_bands": ranks[1],
        "n_orbitals": norb,
        "band_indices": list(ranks),

        "vbm_eV": vbm,
        "cbm_eV": cbm,

        "vbm_k_fractional": k0,
        "cbm_k_fractional": k0,

        "k_convergence": [
            {"nk": nk},
        ],

        "cache": {
            "hs_fingerprint": tag,
        },

        "k_spectra": [
            {
                "k_fractional": [0.0, 0.0, x],
                "band_indices": list(ranks),
                "eigenvalues_eV": list(fn(x)),
                "band_allowances_eV": [err] * 4,
            }
            for x in ks
        ],
    }

    opts = {
        "sampling_strategy": "five_point",
        "initial_half_width": None,
        "max_refinements": 4,
    }

    opts.update(options or {})

    calculator = EffectiveMassCalculator(
        gap,
        evaluate,
        options=opts,
        results_path=out,
        spectrum_source=tag,
    )

    return calculator.compute()


# ============================================================
# Analytical band models
# ============================================================

def avoided(x):
    """
    FP-01.

    Smooth avoided crossing with known exact curvature.

    The lower conduction band is

        E(x) = 1 + 80*T(x) + delta
               - sqrt(delta^2 + 40*delta*Y(x)^2)

    where

        T(x) = (1-cos(2*pi*x))/(2*pi)^2
        Y(x) = sin(2*pi*x)/(2*pi)

    At Gamma:

        E''(0) = 80 - 40 = 40

    With reciprocal norm equal to one:

        m*/m0 = C / 40

    The original implementation reports approximately
    0.0962559 instead of 0.1904991.
    """

    t = (
        (1 - cos(2*pi*x))
        / (2*pi)**2
    )

    y = sin(2*pi*x) / (2*pi)

    delta = 2e-7

    base = 1 + 80*t + delta

    split = sqrt(
        delta**2
        + 40*delta*y*y
    )

    return [
        -1 - 2*t,
        -2*t,
        base - split,
        base + split,
    ]


def sextic(x):
    """
    FP-02.

    A smooth periodic conduction band with positive
    exact curvature and a large sixth-order contribution.

    The original implementation produces a negative
    five-point curvature at the first coarse template.

    A smaller step recovers the correct curvature.
    """

    f = 1 - cos(2*pi*x)

    conduction = (
        1
        + 1e-4*f
        + 2*f**3
    )

    return [
        -2 - 0.01*f,
        -0.01*f,
        conduction,
        conduction + 1,
    ]


def multivalley(x):
    """
    FP-03.

    Multiple nearby conduction valleys.

    Adding local bandgap seeds changes the allowed
    five-point sampling window without changing nk
    or the explicit requested half-width.
    """

    f = 1 - cos(2*pi*x)

    conduction = (
        1
        + 0.01*f
        + 0.0001*(1 - cos(64*pi*x))
    )

    return [
        -2 - 0.01*f,
        -0.01*f,
        conduction,
        conduction + 1,
    ]


# ============================================================
# Frozen CNT spectrum replay
# ============================================================

def cnt_run():
    """
    Replay independently computed CNT eigenvalues.

    Use a 1e-8 eV allowance to emulate the original
    shift-invert allowance model.

    The actual dense-solver eigenvalues have much higher
    numerical precision than this assigned allowance.
    """

    table = {
        round(float(k), 12): v
        for k, v in CNT_DENSE_VALUES.items()
    }

    def cnt(x):

        key = round(float(x), 12)

        if key not in table:
            raise KeyError(
                f"No frozen CNT spectrum at k={x}. "
                "Extend the reference table using the "
                "original Hamiltonian and overlap matrices."
            )

        return table[key]

    return compute(
        cnt,
        norm=2*pi/25.56,
        err=1e-8,
        options=STRICT,
        norb=2184,
        ranks=(335, 336, 337, 338),
        seeds=[0.0, 0.03125],
    )


# ============================================================
# Shared assertions and diagnostics
# ============================================================

def brief(m):
    """
    Compact representation of one mass result.
    """

    return (
        m["status"],

        [
            (
                fit["step_fractional"],
                fit["curvature_eV_A2"],
                fit["mass_over_m0"],
            )
            for fit in m["history"]
        ],
    )


def check_strict_or_diagnostic(
    result,
    carrier,
    reference,
):
    """
    A result reported as converged must satisfy the
    requested error budget against the independent reference.

    If resolving the curvature is impossible inside the
    available numerical budget, a diagnostic failure is valid.

    The unaffected carrier must remain converged.
    """

    m = result[carrier]

    if m["converged"]:

        assert m["status"] == "converged"

        assert m["mass_over_m0"] is not None

        estimate = m["mass_over_m0"]

        budget = (
            STRICT["absolute_tol"]
            + STRICT["relative_tol"] * estimate
        )

        actual_error = abs(
            estimate - reference
        )

        assert actual_error <= budget, (
            carrier,
            brief(m),
            reference,
            budget,
            actual_error,
        )

    else:

        assert m["status"] != "converged"

        assert m["mass_over_m0"] is None

        assert m["reason"]

        assert (
            result["status"]
            == "partially_converged"
        )

        assert not result["converged"]


# ============================================================
# FP-01: False convergence
# ============================================================

def test_fp01_cnt168_hole():
    """
    Real CNT regression test.

    The original implementation reports

        hole = 0.1236346162 m0

    while the independent Gamma derivative gives

        hole = 0.1287179059 m0

    The actual relative error is approximately 3.949%.
    """

    result = cnt_run()

    electron = result["electron"]

    assert electron["mass_over_m0"] == pytest.approx(
        CNT_REFERENCE_ELECTRON,
        rel=1e-5,
    )

    check_strict_or_diagnostic(
        result,
        "hole",
        CNT_REFERENCE_HOLE,
    )


def test_fp01_analytic_avoided_crossing():
    """
    Analytical avoided-crossing regression test.

    The exact lower conduction-band curvature is 40.

    Original five-point-v2 result:

        mass = 0.0962559260

    Exact result:

        mass = 0.1904991058
    """

    result = compute(
        avoided,
        err=1e-8,
        options=STRICT,
    )

    assert result["hole"]["mass_over_m0"] == (
        pytest.approx(
            C/2,
            rel=1e-4,
        )
    )

    check_strict_or_diagnostic(
        result,
        "electron",
        C/40,
    )


# ============================================================
# FP-02: Recoverable first curvature sign failure
# ============================================================

def run_sextic(nk, out=None):

    result = compute(
        sextic,
        nk=nk,
        norm=0.05,
        out=out,
    )

    return result["electron"]


def test_fp02_first_sign_is_recoverable():
    """
    The first five-point curvature is negative because
    of the coarse sampling width.

    The exact conduction-band curvature is positive.

    The algorithm must recover by reducing the step.
    """

    m = run_sextic(17)

    exact_curvature = (
        1e-4 * (2*pi/0.05)**2
    )

    exact_mass = C / exact_curvature

    assert m["converged"], brief(m)

    assert m["mass_over_m0"] == pytest.approx(
        exact_mass,
        rel=0.01,
    )

    assert len(m["history"]) >= 2

    assert all(
        fit["valid"]
        and fit["curvature_eV_A2"] > 0
        for fit in m["history"][-2:]
    )

    assert len(m["history"]) <= 5


# ============================================================
# FP-03: Cache identity and invalidation
# ============================================================

def assert_matches_fresh(warm, fresh):
    """
    A resumed calculation with changed sampling inputs
    must match a fresh calculation of the same new inputs.
    """

    def steps(m):

        return [
            fit["step_fractional"]
            for fit in m["history"]
        ]

    assert steps(warm) == steps(fresh), (
        brief(warm),
        brief(fresh),
    )

    assert warm["status"] == fresh["status"]

    if fresh["converged"]:

        assert warm["mass_over_m0"] == (
            pytest.approx(
                fresh["mass_over_m0"],
                rel=1e-10,
            )
        )

    else:

        assert warm["mass_over_m0"] is None


@pytest.mark.parametrize(
    "old,new",
    [
        (17, 33),
        (33, 65),
    ],
)
def test_fp03_automatic_grid_changes(
    tmp_path,
    old,
    new,
):
    """
    Changing nk changes the auto-resolved initial width.

    The original implementation incorrectly reuses
    a completed result from the previous nk.
    """

    run_sextic(old, tmp_path)

    warm = run_sextic(new, tmp_path)

    fresh = run_sextic(new)

    assert fresh["converged"]

    assert_matches_fresh(
        warm,
        fresh,
    )


def test_fp03_grid_changes_after_spectral_failure(
    tmp_path,
):
    """
    Independent of FP-02.

    A narrow initial step can be limited by spectral
    uncertainty, while a wider initial step succeeds.

    An old failure must not be reused for a new grid.
    """

    def parabola(x):

        return [
            -2 - x*x,
            -x*x,
            1 + 2*x*x,
            3 + 2*x*x,
        ]

    def run(nk, dest):

        result = compute(
            parabola,
            err=1e-6,
            nk=nk,
            out=dest,
        )

        return result["electron"]

    old = run(65, tmp_path)

    assert not old["converged"]

    fresh = run(9, None)

    assert fresh["converged"]

    warm = run(9, tmp_path)

    assert_matches_fresh(
        warm,
        fresh,
    )


def test_fp03_same_width_different_seed_extrema(
    tmp_path,
):
    """
    Same nk, identical physical spectrum, identical
    explicit half-width, but different local seed points.

    Additional seeds reveal another nearby extremum.

    The initial aligned step must therefore change.
    """

    def run(extra, dest):

        seeds = sorted(
            [i/16 for i in range(9)]
            + extra
        )

        result = compute(
            multivalley,
            nk=9,
            seeds=seeds,
            out=dest,
            options={
                "initial_half_width": 0.0625,
            },
        )

        return result["electron"]

    extra = [
        0.015625,
        0.03125,
        0.046875,
    ]

    first = run([], tmp_path)

    fresh = run(extra, None)

    warm = run(extra, tmp_path)

    first_step = (
        first["history"][0]["step_fractional"]
    )

    fresh_step = (
        fresh["history"][0]["step_fractional"]
    )

    assert first_step != fresh_step

    assert_matches_fresh(
        warm,
        fresh,
    )


# ============================================================
# Positive controls
# ============================================================

@pytest.mark.parametrize(
    "center,limit",
    [
        (0.0, 4),
        (0.25, 7),
        (0.5, 4),
    ],
)
def test_control_isolated_parabolas_and_unchanged_resume(
    tmp_path,
    center,
    limit,
):
    """
    Preserve the existing fast path.

    Exact parabolas should converge in two templates.

    At Gamma or the half-zone boundary:
        at most four unique spectrum coordinates.

    At an interior point:
        at most seven unique spectrum coordinates.

    Repeated calculations with identical inputs should
    reuse the completed state without evaluator calls.
    """

    def bands(x):

        t = (x-center)**2

        return [
            -2-t,
            -t,
            1+2*t,
            3+2*t,
        ]

    calls = []

    first = compute(
        bands,
        center=center,
        out=tmp_path,
        counters=calls,
    )

    assert first["converged"]

    for edge, reference in (
        ("electron", C/4),
        ("hole", C/2),
    ):

        m = first[edge]

        assert m["mass_over_m0"] == pytest.approx(
            reference,
            rel=1e-9,
        )

        assert len(m["history"]) == 2

    assert len(set(calls)) <= limit

    calls.clear()

    second = compute(
        bands,
        center=center,
        out=tmp_path,
        counters=calls,
    )

    assert second["converged"]

    assert calls == []


def test_control_persistent_wrong_sign():
    """
    An actual maximum falsely supplied as a CBM must
    never be accepted as a valid electron minimum.
    """

    def wrong(x):

        return [
            -2-x*x,
            -x*x,
            1-x*x,
            2-x*x,
        ]

    result = compute(wrong)

    m = result["electron"]

    assert m["status"] == "wrong_curvature_sign"

    assert m["mass_over_m0"] is None


def test_nearby_parallel_bands_keep_fast_path():
    def parallel(x):
        conduction = 1 + 2*x*x
        return [
            -2 - x*x,
            -x*x,
            conduction,
            conduction + 4e-7,
        ]

    result = compute(parallel)
    electron = result["electron"]

    assert electron["converged"]
    assert electron["mass_over_m0"] == pytest.approx(C/4, rel=1e-9)
    assert len(electron["history"]) == 2
    assert not any(fit["near_degenerate_risk"] for fit in electron["history"])


def test_fp01_near_degenerate_valence_band_mirror():
    def avoided_hole(x):
        t = (1 - cos(2*pi*x)) / (2*pi)**2
        y = sin(2*pi*x) / (2*pi)
        delta = 2e-7
        base = 1 + 80*t + delta
        split = sqrt(delta**2 + 40*delta*y*y)
        return [
            -base - split,
            -base + split,
            1 + 4*t,
            3 + 4*t,
        ]

    result = compute(avoided_hole, err=1e-8, options=STRICT)

    assert result["electron"]["mass_over_m0"] == pytest.approx(C/4, rel=1e-4)
    check_strict_or_diagnostic(result, "hole", C/40)


def test_fp02_wrong_sign_checkpoint_resume(tmp_path):
    calls = []

    @wraps(sextic)
    def interrupted(x):
        if len(calls) == 4:
            raise RuntimeError("interrupted after wrong-sign checkpoint")
        return sextic(x)

    with pytest.raises(RuntimeError, match="wrong-sign checkpoint"):
        compute(
            interrupted,
            nk=17,
            norm=0.05,
            out=tmp_path,
            counters=calls,
        )

    state = json.loads((tmp_path / "state.json").read_text())
    saved = state["edges"]["electron"]
    assert saved["next_level"] == 1
    assert saved["history"][0]["reason"] == "wrong_curvature_sign"
    assert not saved["history"][0]["valid"]

    resumed = run_sextic(17, tmp_path)
    fresh = run_sextic(17)
    assert_matches_fresh(resumed, fresh)


# ============================================================
# Interactive diagnostic output
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("FP-01: Real CNT and analytical avoided crossing")
    print("=" * 70)

    for name, result in [
        (
            "CNT",
            cnt_run(),
        ),
        (
            "avoided",
            compute(
                avoided,
                err=1e-8,
                options=STRICT,
            ),
        ),
    ]:

        for carrier in ("electron", "hole"):

            print(
                name,
                carrier,
                brief(result[carrier]),
            )

    print()

    print(
        "Exact avoided-crossing mass:",
        C/40,
    )

    print(
        "Exact sextic mass:",
        C/(1e-4*(2*pi/0.05)**2),
    )

    print()

    print("=" * 70)
    print("FP-02 and FP-03: Sign recovery and cache identity")
    print("=" * 70)

    for old, new in [
        (17, 33),
        (33, 65),
    ]:

        with TemporaryDirectory() as dest:

            print(
                "old",
                old,
                brief(run_sextic(old, dest)),
            )

            print(
                "warm",
                new,
                brief(run_sextic(new, dest)),
            )

            print(
                "fresh",
                new,
                brief(run_sextic(new)),
            )

            print()
