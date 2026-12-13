# CNT band-gap example

Band-gap calculation of a (7,0) zigzag carbon nanotube with the `cal_bandgap`
task: a one-dimensional periodic supercell (168 atoms, 2184 orbitals from the
DeePTB e3 checkpoint) solved on CPU with the verified shift-invert solver.

The full structure is kept as provided — no unit-cell reduction, no end
clipping — and the model is evaluated once; all k points reuse the same
real-space H/S blocks through the two-level cache.

## Files

| file | role |
| :--- | :--- |
| `cnt7_0_len6.xyz` | (7,0) CNT, 6 translational periods (168 atoms), seamless z cell 25.56 Å, `pbc="F F T"` |
| `nnenv.cnt.pth` | DeePTB e3 checkpoint for carbon (~21 MB) used for the H/S inference |
| `input_superlu.json` | CLI configuration using checked SuperLU inertia counting |
| `input_zhetrf.json` | The same configuration using LAPACK ZHETRF Hermitian inertia counting |
| `input_five_point_optimized.json` | ZHETRF with configurable resources, gap-window warm starts, and grouped Bloch assembly |
| `run_api.py` | the same calculation through the `BandGapCalculator` Python API |
| `output_cli/` | SuperLU CLI outputs (created by the run) |
| `output_zhetrf/` | ZHETRF CLI outputs (created by the run) |
| `output_api/` | API outputs (created by `run_api.py`) |

## Supported systems

`cal_bandgap` is limited to **finite structures** (HOMO–LUMO gap) and
**one-dimensional periodic structures** (a single periodic axis, as in this
example). Two- or three-dimensional periodic boundary conditions are rejected
with an explicit error; arbitrary 2D/3D k-space search is out of scope for
this first version. Magnetic/SOC models, odd-electron counts and GPU solving
are  not supported yet. Inference runs on CPU in **float32 only**: DeePTB
checkpoints are trained in float32, so requesting float64 (or loading a
float64 checkpoint) raises an explicit error.

## Solver input core options

Note: `dpnegf run` parses strict JSON (`json.load`), so the shipped
`input_superlu.json` and `input_zhetrf.json` **cannot** contain comments. The
annotated snippets below are for explanation only; field values match the two
input files except for the documented `backend` switch.

```jsonc
"structure_options": {
  "mode": "periodic",        // structure mode: auto / finite / periodic; here: 1D-periodic supercell
  "pbc": [false, false, true],  // periodic boundary flags [x, y, z]; at most one may be true
                                // (1D only; multi-axis PBC is rejected pending a future release)
  "periodic_length": null    // optional: replace the axial lattice-vector length (Å) without scaling
                             // coordinates; null keeps the cell from the structure file
},
"occupation_options": {
  "nel_atom": {"C": 4.0},    // valence electrons per element; sets the occupied band count m = N_e/2
  "charge": 0.0              // total charge; positive values remove electrons (occupation count only, no SCF)
},
"solver_options": {
  "method": "shift-invert",  // spectrum solver: auto / dense / inertia / shift-invert
  "backend": "superlu",      // checked SuperLU here; input_zhetrf.json selects "zhetrf" for
                             // dense complex Hermitian Bunch-Kaufman inertia counting
  "dense_limit": 1000,       // with method=auto, dimensions <= this use dense, larger use inertia
  "edge_tol": 1e-05,         // energy interval width of the inertia bisection (eV)
  "energy_bounds": [-10.0, 10.0],  // initial energy interval for inertia counts (eV); expands when needed
  "energy_shift": null       // shift-invert sigma hint (eV); null = coarse location on the first k,
                             // warm start from the nearest solved k afterwards
},
"k_options": {
  "initial_nk": 9,           // initial half-BZ nested grid (>= 3); grids refine as n -> 2(n-1)+1
  "min_nk": 17,              // convergence is not accepted below this grid size (avoids false
                             // convergence on coarse grids)
  "max_nk": 65,              // maximum grid size; 9 -> 17 -> 33 -> 65
  "gap_tol": 0.01,           // adjacent-grid band-edge stability criterion (eV); must exceed 2*edge_tol
  "local_refine": false      // refine sampled extrema with additional real k-point evaluations
},
"output_options": {
  "bands_per_side": 4,       // number of bands kept on each side of the occupation edge
  "all_bands": false,        // keep the full spectrum (dense solver only, expensive for large systems)
  "plot": true,              // write bands.png / gap.png (no display server required)
  "plot_nk": 0,              // extra evenly spaced k points for plotting (0 = none); new points
                             // re-summarize the gap
  "plot_window": null,       // plotted energy window [min, max] (eV) relative to the mid-gap reference;
                             // null = all retained bands
  "effective_mass": true     // after gap convergence, compute electron/hole curvature along the periodic axis
},
"effective_mass_options": {
  "relative_tol": 0.05,      // relative tolerance for local density and fitting-window convergence
  "absolute_tol": 0.01,      // absolute mass tolerance in units of the free-electron mass m0
  "position_tol": 1e-2,      // fractional axial tolerance for automatic band-edge refinement
  "initial_half_width": null,// local fractional fitting half-width; null = inferred from the final global grid
  "max_refinements": 4,      // five_point: at most four step-halving refinements per center
  "sampling_strategy": "five_point" // Richardson-extrapolated five-point derivatives
}
```

### ZHETRF backend and resource options

Select ZHETRF with `"backend": "zhetrf"`. It performs dense complex Hermitian
Bunch–Kaufman factorization for inertia counting when `method` is `inertia` or
`shift-invert`, or when `method="auto"` resolves to inertia; shift-invert still
obtains the requested eigenpairs separately.
With `method="dense"`, no inertia backend is used. The resource-related solver
configuration used by `input_five_point_optimized.json` is:

```json
"solver_options": {
  "method": "shift-invert",
  "backend": "zhetrf",
  "zhetrf_max_n": 4096,
  "zhetrf_max_workspace_mib": 1024,
  "shift_hint_policy": "gap_window",
  "bloch_assembly": "grouped"
}
```

| Option | Default | Meaning |
|---|---:|---|
| `backend` | `"superlu"` | Inertia-counting backend: checked sparse SuperLU or LAPACK ZHETRF. |
| `zhetrf_max_n` | `3000` | Largest matrix dimension allowed to enter the ZHETRF backend. This is an orbital-dimension limit, independent of `dense_limit`. |
| `zhetrf_max_workspace_mib` | `512` | Estimated ZHETRF temporary-memory budget in MiB. The estimate uses the LAPACK workspace query and includes the dense matrix and work arrays; it is checked before dense allocation. It is not a fixed allocation or a limit on total process RSS. |
| `shift_hint_policy` | `"midgap"` | Shift-invert warm-start policy: `midgap` or `gap_window`. This policy is available with either inertia backend. |
| `bloch_assembly` | `"direct"` | Bloch H/S assembly strategy: `direct` or `grouped`. This is also independent of the inertia backend. |

Both `zhetrf_*` values must be positive integers; zero, negative values,
booleans, fractional numbers, and numeric strings are rejected. Raising
`zhetrf_max_n` only lifts the dimension gate: the estimated workspace must also
fit `zhetrf_max_workspace_mib`. Increasing the workspace budget permits larger
estimates; it does not reserve that amount of memory. ZHETRF storage grows
quadratically with matrix dimension.

If the dimension or workspace check fails, or the required LAPACK wrappers are
unavailable, backend planning selects checked SuperLU and logs the reason. A
runtime memory or backend failure disables ZHETRF for the remainder of that
calculation. Check `requested_inertia_backend`, `selected_inertia_backend`,
`actual_inertia_backend`, `zhetrf_calls`, `superlu_calls`,
`inertia_fallback_reason`, and `runtime_fallbacks` in the solver statistics to
confirm what actually ran. Runtime degradation also sets
`runtime_degraded=true` and `spectrum_reusable=false`.

For this 2184-orbital CNT, the default 3000-dimensional and 512-MiB limits are
sufficient. The optimized input uses 4096 and 1024 as an explicit larger-system
configuration; those values are not required to run this example.

The library default is `sampling_strategy="adaptive"`: band-edge refinement
first validates a quadratic-model vertex with a real spectrum, and the
effective-mass stage reuses global, refinement, and identity-validated
`bands.npz` samples as a nonuniform local pool. Adjacent-window mass stability,
fit residual, curvature allowance, and a real vertex-energy check must all
pass; otherwise it falls back to an independent `nested-cached` convergence
history that reuses nearby real adaptive samples before requesting new spectra.
The fallback marker and sample pool are preserved for resume. Set
`sampling_strategy="nested"` explicitly to require the original uniform-grid
convergence path.

### Five-point finite-difference strategy

The shipped CNT inputs select `"sampling_strategy": "five_point"`, while the
library default remains `adaptive`. Five-point sampling replaces the local
fitting grids with Richardson-extrapolated five-point derivatives; the other
strategies are unchanged. A five-point configuration is:

```jsonc
"effective_mass_options": {
  "sampling_strategy": "five_point",
  "initial_half_width": 0.0078125, // fractional-k outer half-width; null uses one final global-grid spacing
  "max_refinements": 4,            // at most four halvings after the initial template at the same center
  "position_tol": 1e-2,            // fractional-k stationary-position tolerance used by the shipped inputs
  "absolute_tol": 0.01,            // m0
  "relative_tol": 0.05
}
```

The first template samples offsets `-h, -h/2, 0, h/2, h`; the next template
halves `h` and reuses its center and two inner points. A fixed interior edge
therefore needs at most seven distinct spectrum keys for the first two levels
(six new keys if the center is already cached). At exactly Γ or the zone
boundary, symmetry reduces two levels to four distinct keys. This count does
not include global band-edge search or any stationary-center correction.

Each estimate checks the curvature sign, adjacent-band separation, propagated
spectrum allowances, discretization error, gradient-derived position error, and
the actual neighboring energies. An offset center can be corrected at most
twice, with every candidate verified by a real spectrum. Failure returns an
explicit status such as `stencil_unavailable`, `degenerate_edge`,
`edge_position_unresolved`, `spectral_resolution_limited`, or
`wrong_curvature_sign`; `mass_over_m0` is then `null`, while a resolved estimate
is retained in `last_estimate_over_m0`. Use `bands_per_side >= 2` so both
neighbours of an interior target band are available.

To reuse an existing CLI bandgap without repeating its global search:

```python
from dpnegf.band.effective_mass import EffectiveMassCalculator

calculator = EffectiveMassCalculator.from_bandgap_cache(
    "output_cli",
    options={"sampling_strategy": "five_point"},
    results_path="output_cli/results/effective_mass_five_point",
)
result = calculator.compute()
```

Five-point outputs additionally record `seed_k_fractional`, the corrected
`k_fractional`, `step_fractional`, `step_inv_angstrom`, `gradient_eV_A`,
`position_error_fractional`, `min_band_separation_eV`, and
`mass_interval_over_m0`. The frozen `gap.json` is not modified. Per-k spectra
are reused only when the exact H/S content and orbital partition identities
match. A provenance change with identical matrix content permits explicit
migration; different matrices remain isolated even when their difference is
below `5e-5`.

## Requirements

The DeePTB e3 checkpoint for carbon is shipped with this example as
`nnenv.cnt.pth` (about 21 MB). Pass a different path with `-i` / the
`checkpoint=` argument if you want to use another checkpoint.

## Run with the CLI

Run the checked SuperLU backend:

```bash
dpnegf run input_superlu.json \
  -i nnenv.cnt.pth \
  -stu cnt7_0_len6.xyz \
  -o output_cli
```

Run the same calculation with LAPACK ZHETRF inertia counting:

```bash
dpnegf run input_zhetrf.json \
  -i nnenv.cnt.pth \
  -stu cnt7_0_len6.xyz \
  -o output_zhetrf
```

The two input files differ only in `solver_options.backend`; their physical
parameters, k-grid search, energy tolerances and effective-mass settings are
identical.

Run the Phase 2 optimized configuration:

```bash
dpnegf run input_five_point_optimized.json \
  -i nnenv.cnt.pth \
  -stu cnt7_0_len6.xyz \
  -o output_optimized
```

This configuration explicitly selects `"shift_hint_policy": "gap_window"` and
`"bloch_assembly": "grouped"`. The library defaults remain `midgap` and
`direct`. It also raises the ZHETRF limits to 4096 orbitals and 1024 MiB; the
2184-orbital example already fits the default 3000-orbital and 512-MiB limits.
`gap.json` and `effective_mass/effective_mass.json` report separate real-call
statistics for the bandgap and effective-mass stages.

For a controlled comparison, `benchmarks/benchmark_cnt_bandgap.py` provides
this fixed five-point matrix:

| Variant | Inertia backend | Shift hint | Bloch assembly |
|---|---|---|---|
| A | SuperLU | midgap | direct |
| B | ZHETRF | midgap | direct |
| C | ZHETRF | gap_window | direct |
| D | ZHETRF | midgap | grouped |
| E | ZHETRF | gap_window | grouped |

All variants use the same structure, frozen H/S, k grids, tolerances, and
effective-mass settings. Each run starts with an empty per-k spectrum cache,
one BLAS thread, and a fresh process:

```bash
python benchmarks/benchmark_cnt_bandgap.py \
  --variant E --output benchmark_results/E_1 \
  --hs-cache /path/to/current/hs_blocks.npz
```

The full mode exports a bandgap-only snapshot immediately after the gap outputs
are saved. Mass mode copies that snapshot to a separate working directory and
rewrites its cache paths before restoration, so the snapshot is never modified:

```bash
python benchmarks/benchmark_cnt_bandgap.py \
  --variant E --mode mass --output benchmark_results/mass_E_1 \
  --bandgap-cache benchmark_results/E_1/gap_snapshot
```

Each summary records wall and CPU time, stage timings, assembly and inertia
costs, real backend calls, cache counts, numerical results, and peak RSS.

The first run performs the e3 inference and solves the nested k grids; on this
structure each sparse solve takes tens of seconds on CPU, so expect a few
minutes for the bandgap (about 6 minutes for inference plus the 9-point and
17-point grids). Effective-mass refinement adds real local solves around the
converged VBM and CBM and therefore increases the runtime. Reruns hit the
two-level cache in the selected output directory (`results/hs_blocks.npz` plus
per-k spectra) and
skip both the model build and already solved k points. If provenance changes
(for example after a package-version change), the calculator performs one
current inference and compares every real-space H/S block with an absolute
tolerance of `5e-5` as a source-consistency diagnostic. This tolerance does not
authorize spectrum reuse. Legacy spectra migrate only when the actual H/S
arrays and `atom_norbs` partition are exactly identical; H or S changes always
invalidate them. Spectrum cache v3, spectrum-source v2, and mass-state v2 are
not restored by the stabilized version. Keep trusted H/S files, but rerun both
bandgap and effective mass once in a new output directory when upgrading.

The log reports the resolved spectrum solver and orbital count, then tracks
the adaptive k search level by level — grid size, gap, band-edge and gap
changes versus the previous grid — and finishes with the final gap summary:

```text
cal_bandgap: 2184 orbitals, 672 electrons, 336 occupied bands; solving bands 333..340; spectrum solver: shift-invert.
cal_bandgap k-grid nk=9: gap=0.598129 eV (VBM=0.720946, CBM=1.319075 eV); first grid level.
cal_bandgap k-grid nk=17: gap=0.598129 eV; band-edge change 0.000000 eV, gap change 0.000000 eV -> converged (tolerance 0.01 eV).
cal_bandgap finished: positive_gap, converged=True.
  band gap = 0.598129 eV
  VBM = 0.720946 eV at k=[0.0, 0.0, 0.0], CBM = 1.319075 eV at k=[0.0, 0.0, 0.0]
```

## Run with the Python API

```bash
python run_api.py
```

`run_api.py` points its cache at the CLI output directory, so after a CLI run
with effective mass enabled it starts from the cached H/S blocks (no model
construction) and reuses both the 17 global-grid spectra and matching local
spectra. A legacy gap-only cache still needs the additional local solves.
Outputs are written under `output_api/results`.

## Expected effective-mass results

For the supplied (7,0) CNT example, using the frozen Hamiltonian and overlap
matrices and the optimized five-point configuration, a representative
calculation gives approximately:

| Quantity | Reference value |
|---|---:|
| Band gap | 0.59812831 eV |
| VBM | 0.72094640 eV |
| CBM | 1.31907471 eV |
| Electron effective mass | 0.18106 m0 |
| Hole effective mass | 0.12774 m0 |

Both band edges are located at Gamma. The gap is converged on the 17-point
grid, with unchanged VBM/CBM between the 9- and 17-point grids.

The two highest valence bands are nearly degenerate. Their separation at Gamma
is approximately `2.44e-7 eV` for this reference Hamiltonian. The five-point
implementation classifies the central band edge as degenerate when the
adjacent-band separation is less than or equal to the larger of `1e-7 eV` and
ten times the sum of the two numerical eigenvalue allowances.

Depending on the numerical spectrum, solver allowances, and exact Hamiltonian,
the hole calculation can return `degenerate_edge` or another unresolved status.
In that case the reported hole mass is `null`. The independently resumed
adaptive legacy-cache example with `max_refinements = 2` gives electron and
hole masses of approximately `0.18115 m0` and `0.12276 m0`.

The reported reference masses are directional curvatures of the selected
ordered bands along the periodic direction. The numerical convergence status
does not certify a unique multiband effective mass in a nearly degenerate
subspace. Extreme near-degeneracy, strong multiband coupling, and very narrow
avoided crossings can still produce incorrect convergence. Inspect the
`near-degeneracy`, `noise_dominated`, and `asymptotic_regime_verified`
diagnostics; five-point mass intervals are numerical diagnostics rather than
strict mathematical error bounds.

Solver entries per k point are `shift-invert`, with inertia-probe counts showing
the warm start. The first k point needs a coarse shift location; later points
normally need only the window-verification probes.

Outputs (under `OUTPUT/results/`): `gap.json` (headline values and
diagnostics), `bandgap_state.json` (recovery manifest), `bands.npz` /
`bands.csv` (near-gap spectra per k), `band_edges.csv`, and `bands.png` /
`gap.png` plots. Effective-mass results are independent of the frozen bandgap
files and are written under `OUTPUT/results/effective_mass/`:
`effective_mass.json`, `state.json`, `history.csv`, `local_samples.npz`, and
`fit.png` when plotting is enabled.

## Resume effective mass from an existing bandgap cache

A completed `output_cli` can be reused without rebuilding the model or running
the global bandgap search again. Disk restoration requires a verifiable
`matrix_identity` in `gap.json`. Legacy results without this field are rejected;
rerun `cal_bandgap` with the trusted H/S cache before computing effective mass:

```python
from dpnegf.band.effective_mass import EffectiveMassCalculator

calculator = EffectiveMassCalculator.from_bandgap_cache("output_cli")
state = calculator.inspect_cache()
print(state.stage, state.ready)  # bandgap_converged True
result = calculator.compute()
```

The standalone calculator first checks the cache stage and bandgap
convergence. It reuses matching per-k spectra, appends only newly required
local spectra to the shared cache, and does not rewrite `gap.json` or the
original band-structure outputs. Its own `state.json` supports continuation
from the last committed local fitting level.

### Migrate an early cache and compute only effective mass

Historical cache directories containing `gap.json` and `hs_blocks.npz` can be
migrated explicitly through the existing `cache_options`. `bands.npz` and
per-k spectra are optional inputs for local recomputation:

```json
"cache_options": {
  "legacy_path": "/path/to/legacy/output/results",
  "mode": "effective_mass_only",
  "reuse_spectra": true,
  "verify_band_edges": true
}
```

Use a separate output directory. The legacy directory is read-only. This mode
skips model inference and the global k-grid search, preserves the legacy
VBM/CBM as local band-edge centers, and runs only band-edge verification plus
the requested effective-mass calculation. `verify_band_edges=true` performs
fresh spectrum solves at the VBM/CBM positions and compares the recorded VBM
and CBM energies before starting the mass calculation. The result is explicitly
labelled `edge_scope=inherited_local` and `global_extrema_verified=false`;
local mass convergence does not assert that the inherited coordinates are
still the global extrema of the current Hamiltonian.

Matrix identity, edge coordinates, and spectrum trust are checked separately.
An explicit matrix-identity mismatch always rejects migration. With
`reuse_spectra=true`, only current-format v5 per-k records with matching matrix
identity, solver options, resolved backend, finite values, and reusable status
are imported. Early spectra without a recorded matrix identity, and v4 or older
spectra, use `strategy=local_recompute`: their energies never enter the formal
`bands.npz`, adaptive fitting pool, or five-point sampling plan. The migration
still reuses the historical H/S and edge coordinates, and solves only the local
points required by verification and the mass algorithm. Missing optional
spectra produce a warning and the same local-recompute behavior.

Set `reuse_spectra=false` to use only H/S and the historical edge coordinates;
this mode requires neither `bands.npz` nor `hs_blocks_spectra/`. Newly solved
local spectra are saved as trusted v5 records. A successful migration writes
`migration_complete.json`, a migration identity covering the source data,
structure, solver, backend, and verification settings, and final absolute paths
in `bandgap_state.json`. Calculation and validation occur in a temporary sibling
directory and are published only after the whole task returns successfully.
Changing migration inputs or solver settings requires a new output directory;
effective-mass fitting options remain governed by the mass resume identity.

The complete user-facing option reference is maintained in this README and the
tracked input schema in `dpnegf/utils/argcheck.py`.
