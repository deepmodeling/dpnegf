# CNT band gap, wavefunctions and effective mass

This example uses the complete (7,0) zigzag carbon nanotube supercell.
The six periods span 25.56 Å along z. Its 168 carbon atoms contribute
672 electrons, filling 336 bands in a 2184-orbital basis. A normal run uses
DeePTB on CPU to build the real-space Hamiltonian and overlap (H/S) once
and reuses them across k points.

Activate the environment containing DPNEGF and DeePTB. Run the commands
below from `examples/CNT_bandgap/`. The structure `cnt7_0_len6.xyz` and
checkpoint `nnenv.cnt.pth` are included.

## Choose a calculation

Start with a **normal run** if you need a band gap or have changed the
structure, checkpoint or electron filling. If you already have the gap and
saved H/S for the same system, follow the **Yes** branch to reuse them.
The four inputs are alternatives. A normal run can provide everything you need.

```mermaid
flowchart TD
    start{"Reuse saved<br/>gap and H/S?"}
    start -->|No| normal["Normal run<br/>Supply the structure<br/>and checkpoint"]
    start -->|Yes| reuse["Recovery run<br/>Set legacy_path and pick<br/>a new output directory"]
    normal -->|Gap and masses| mass["input_bandgap.json"]
    normal -->|Gap and wavefunctions| wave["input_wavefunction.json"]
    reuse -->|Effective masses| fit["input_effective_mass_only.json"]
    reuse -->|Wavefunctions| states["input_wavefunction_only.json"]
    mass --> search["Build or reuse H/S<br/>Search the k grid"]
    wave --> search
    search --> read["Check gap.json and<br/>the requested outputs<br/>Keep results/ for reuse"]
    fit --> local["Supply the structure<br/>and checkpoint<br/>Verify saved band edges"]
    states --> solve["Choose k points and bands<br/>Restore H/S and occupation"]
    local --> masses["Compute local masses<br/>effective_mass.json"]
    solve --> plots["Solve eigenstates<br/>wavefunctions/manifest.json"]
    classDef inputs fill:#e6f4f1,stroke:#237568,color:#123c34
    class mass,wave,fit,states inputs
```

**Gap only or both outputs.** Start from `input_bandgap.json`. Under
`task_options.output_options`, set `effective_mass` to `false` for the gap alone.
For both outputs, keep `effective_mass` enabled and set `wavefunction` to
`true`. Copy `task_options.wavefunction_options` from `input_wavefunction.json`
to use the same k points and bands as the wavefunction example.

**Check the results.** Look under `OUTPUT/results/` for each requested quantity.

- **Gap** — Check `signed_gap_eV`, `converged` and `gap_status` in `gap.json`.
  If the gap has not converged, revisit the [k grid](#solver-input-core-options)
  and rerun the normal search.
- **Effective masses** — These require a converged `positive_gap` for a periodic
  system. In `effective_mass/effective_mass.json`, check each carrier's
  `converged` flag before using `mass_over_m0`.
- **Wavefunctions** — Use `wavefunctions/manifest.json` to find each k point's
  plots and coefficients. If the saved gap has not converged, choose explicit
  k points instead of `VBM` and `CBM` for recovery.

### Inputs and commands

| Input | Calculation | Example output |
|---|---|---|
| [input_bandgap.json](input_bandgap.json) | [Find the gap and compute five-point effective masses](#run-with-the-cli) | `output_bandgap/` |
| [input_effective_mass_only.json](input_effective_mass_only.json) | [Verify saved band edges and recompute effective masses](#compute-only-effective-mass-from-saved-results) using `output_bandgap/` | `output_effective_mass_only/` |
| [input_wavefunction.json](input_wavefunction.json) | [Find the gap and plot selected eigenstates](#plot-selected-wavefunctions) | `output_wavefunction/` |
| [input_wavefunction_only.json](input_wavefunction_only.json) | [Solve new states](#2-solve-other-states-from-the-saved-matrices) using the saved H/S from `output_wavefunction/` | `output_recovered/` |

Each `_only` input defaults to the results of the row above it. Both skip
inference and the global gap search. For example, to plot states after
running `input_bandgap.json`, set `cache_options.legacy_path` in
`input_wavefunction_only.json` to `"output_bandgap/results"` and run the
[recovery command](#2-solve-other-states-from-the-saved-matrices) directly.
The [Python API](#run-with-the-python-api) uses the same inputs and output
directories.

## Plot selected wavefunctions

### 1. Compute the band gap and wavefunctions

```bash
dpnegf run input_wavefunction.json \
  -i nnenv.cnt.pth -stu cnt7_0_len6.xyz -o output_wavefunction
```

Check `output_wavefunction/results/gap.json` for the gap (about 0.59813 eV)
and convergence. Open
`output_wavefunction/results/wavefunctions/k000/atomic.png` for the band-edge
states. Both VBM and CBM occur at Γ, so the two selectors share one solution.

| Directory | Fractional k | Requested bands |
|---|---|---|
| `k000/` | `[0, 0, 0]` (VBM and CBM) | 335–338 |
| `k001/` | `[0, 0, 0.173]` | 335–338 |

Edit `task_options.wavefunction_options` in either wavefunction input to
select different states. For this CNT, change only the z component of a
fractional k point within [−0.5, 0.5]. The one-based selectors `VB-1`, `VB`,
`CB` and `CB+1` correspond to 335, 336, 337 and 338. Explicit band numbers
also work. Extra points leave the gap search grid unchanged. For a normal
calculation, `output_options.wavefunction` enables this step independently
of `output_options.effective_mass`.

### 2. Solve other states from the saved matrices

```bash
dpnegf run input_wavefunction_only.json -o output_recovered
```

This reads `output_wavefunction/results` and selects `VB`, `CB` and `CB+1`
at the saved edges and `[0, 0, 0.21]`. It skips model inference, the global
gap search and effective mass. The new results go to
`output_recovered/results/wavefunctions/`. Always use a separate destination.

- If your original command used `-o output`, set `cache_options.legacy_path`
  to `"output/results"`. Relative CLI paths start at the working directory.
- A normal run with `cache_options.save` enabled also works if it never
  requested wavefunctions. Keep `gap.json`, `bandgap_state.json` and
  `hs_blocks.npz` together. Editing `gap.json` invalidates its fingerprint.
  For older results without stored coordinates, supply the original
  structure with `-stu cnt7_0_len6.xyz` if it has moved.
- For an unconverged gap, replace `VBM` and `CBM` with explicit k points.
  Recovery checks the original occupation and band edges. See the
  [cache requirements](../../docs/cal_bandgap.md#recover-wavefunctions-from-a-previous-run)
  for older formats.

### Read the atomic weights

Use `manifest.json` inside each `wavefunctions/` directory to find the actual
k points, band indices, energies and degenerate groups. The solver includes
complete groups within `degeneracy_tol` (default 0.00001 eV). At Γ this can
add band 339 to complete the 338–339 pair. Compare the summed plot for a
degenerate group because individual eigenvectors can rotate within it.

| File in each k directory | Contents |
|---|---|
| `atomic.png` | Atom-resolved Mulliken weights. Marker size shows magnitude and color preserves sign. |
| `axial.png` | Weights summed by layer along the tube |
| `atomic_weights.csv` | Zero-based atom index, atomic number, coordinates in Å and a weight column per band |
| `eigenstates.npz` | Energies, weights, geometry, residuals and optional complex orbital coefficients |

Set `wavefunction_options.plot_types` to `["atomic"]` for just the atom view,
`plot` to `false` for data only or `save_coefficients` to `false` to omit the
coefficients. The separate `output_options.plot` switch controls band plots.

Each successful run replaces its complete `wavefunctions/` directory. A
failed solve or write preserves the previous set. Keep personal files
elsewhere as unrelated files prevent replacement.

## Supported systems

`cal_bandgap` supports **finite structures** (HOMO–LUMO gap) and
**one-dimensional periodic structures** with a single periodic axis. Use
a nonmagnetic model without spin–orbit coupling and an even electron count.
Inference requires a float32 checkpoint and runs on CPU. Finite structures
allow only Γ and produce the atomic plot alone.

## Solver input core options

`dpnegf run` parses strict JSON. Omit comments from input files. The
annotated settings below describe `task_options` in `input_bandgap.json`.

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
  "backend": "zhetrf",       // LAPACK ZHETRF or checked SuperLU ("superlu") for inertia counting
  "dense_limit": 1000,       // with method=auto, dimensions <= this use dense, larger use inertia
  "edge_tol": 1e-05,         // energy interval width of the inertia bisection (eV)
  "energy_bounds": [-10.0, 10.0],  // initial energy interval for inertia counts (eV); expands when needed
  "energy_shift": null,      // automatically choose the first shift and warm-start later k points
  "zhetrf_max_n": 4096,
  "zhetrf_max_workspace_mib": 1024,
  "shift_hint_policy": "gap_window",
  "bloch_assembly": "grouped"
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
With `method="dense"`, no inertia backend is used.

To compare backends, change only `task_options.solver_options.backend` to
`"superlu"` in a copy of `input_bandgap.json` and use a separate output
directory. Both backends support `gap_window` and `grouped`. To reproduce the
previous baseline examples with either backend, also set `shift_hint_policy`
to `"midgap"` and `bloch_assembly` to `"direct"`, and use the default resource
limits below.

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
sufficient. `input_bandgap.json` uses 4096 and 1024 as an explicit larger-system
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

The effective-mass inputs select `"sampling_strategy": "five_point"`, while the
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
    "output_bandgap",
    options={"sampling_strategy": "five_point"},
    results_path="output_bandgap/results/effective_mass_five_point",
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

## Run with the CLI

Run the gap search and five-point effective-mass calculation with LAPACK ZHETRF.

```bash
dpnegf run input_bandgap.json \
  -i nnenv.cnt.pth \
  -stu cnt7_0_len6.xyz \
  -o output_bandgap
```

See [backend and resource options](#zhetrf-backend-and-resource-options)
to switch to SuperLU. The files `gap.json` and
`effective_mass/effective_mass.json` in `output_bandgap/results/` report
solver statistics for the two stages separately.

The first run performs the e3 inference and solves the nested k grids.
Effective-mass refinement adds real local solves around the
converged VBM and CBM and therefore increases the runtime. Reruns hit the
two-level cache in the selected output directory (`results/hs_blocks.npz` plus
per-k spectra) and skip both the model build and already solved k points.
If provenance changes (for example after a package-version change), the calculator performs one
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

[run_api.py](run_api.py) loads the same JSON settings as the CLI and resolves
paths relative to the script. You can use the CLI for the first step and
Python for recovery, or vice versa.

Run the bandgap calculation (the default), then recompute effective masses
from `output_bandgap/results/` in a separate directory.

```bash
python run_api.py bandgap
python run_api.py effective_mass_only
```

For wavefunctions, run the following pair.

```bash
python run_api.py wavefunction
python run_api.py wavefunction_only
```

The script prints the actual band indices, degenerate groups and maximum
normalization error for each k point. In `eigenstates.npz`, column `j` of
`atomic_weights` belongs to `band_indices[j]` and sums to one across the
168 atoms. Individual Mulliken weights can be negative.

## Expected effective-mass results

The five-point calculation in `input_bandgap.json` gives the following representative
results. The first column uses fresh inference with the supplied checkpoint
and Torch 2.9.1. The second uses the original frozen H/S reference.

| Quantity | Fresh inference | Frozen H/S reference |
|---|---:|---:|
| Band gap | 0.59812907 eV | 0.59812831 eV |
| VBM | 0.72094585 eV | 0.72094640 eV |
| CBM | 1.31907493 eV | 1.31907471 eV |
| Electron effective mass | 0.18106 m0 | 0.18106 m0 |
| Hole effective mass | 0.12582 m0 | 0.12774 m0 |

Both band edges are located at Gamma. The gap is converged on the 17-point
grid, with unchanged VBM/CBM between the 9- and 17-point grids.

The two highest valence bands are nearly degenerate. Their separation at Gamma
is approximately `4.15e-7 eV` in the fresh calculation and `2.44e-7 eV` in
the frozen reference. The wavefunction plots group both bands under the
default `degeneracy_tol`. Effective mass uses a separate test. The five-point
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

A completed `output_bandgap` can be reused without rebuilding the model or running
the global bandgap search again. Disk restoration requires a verifiable
`matrix_identity` in `gap.json`. Legacy results without this field are rejected;
rerun `cal_bandgap` with the trusted H/S cache before computing effective mass:

```python
from dpnegf.band.effective_mass import EffectiveMassCalculator

calculator = EffectiveMassCalculator.from_bandgap_cache("output_bandgap")
state = calculator.inspect_cache()
print(state.stage, state.ready)  # bandgap_converged True
result = calculator.compute()
```

The standalone calculator first checks the cache stage and bandgap
convergence. It reuses matching per-k spectra, appends only newly required
local spectra to the shared cache, and does not rewrite `gap.json` or the
original band-structure outputs. Its own `state.json` supports continuation
from the last committed local fitting level.

### Compute only effective mass from saved results

Run the [bandgap calculation](#run-with-the-cli) first. Then verify the band
edges from `output_bandgap/results/` and evaluate effective masses in a new
directory.

```bash
dpnegf run input_effective_mass_only.json \
  -i nnenv.cnt.pth -stu cnt7_0_len6.xyz -o output_effective_mass_only
```

To use a historical run instead, set `cache_options.legacy_path` to its
`results/` directory containing `gap.json` and `hs_blocks.npz`. The CLI
requires the checkpoint and structure in `effective_mass_only` mode.
`bands.npz` and per-k spectra are optional for local recomputation.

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
