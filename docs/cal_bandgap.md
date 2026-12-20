# Band gaps and atom-resolved wavefunctions

The `cal_bandgap` task calculates a finite HOMO–LUMO gap or a one-dimensional
periodic band gap. It uses CPU inference and assumes nonmagnetic even-electron
filling. The [CNT example](../examples/CNT_bandgap/README.md) includes complete
inputs for gap searches, effective masses and wavefunctions.

## Select k points and bands

Add these settings to `task_options`, merging the switch into any existing
`output_options`. Wavefunctions are disabled by default.

```json
{
  "output_options": {"wavefunction": true},
  "wavefunction_options": {
    "kpoints": ["VBM", "CBM", [0, 0, 0.173]],
    "bands": ["VB-1", "VB", "CB", "CB+1"],
    "solver": "auto",
    "projection": "mulliken",
    "degeneracy_tol": 1e-5,
    "plot_degenerate_sum": true,
    "save_coefficients": true,
    "plot": true,
    "plot_types": ["atomic", "axial"]
  }
}
```

- `kpoints` defaults to `["VBM", "CBM"]`, using the extrema reported in
  `gap.json`. Check `converged` before interpreting them as global extrema.
  Other selectors are `GAMMA`, `ZONE_BOUNDARY` and fractional triples in
  [-0.5, 0.5] with zero components along nonperiodic directions. Finite
  structures allow only Gamma. Repeated coordinates are deduplicated.
- `bands` defaults to `["VB", "CB"]`. At each selected point, VB is band
  N = occupied_bands and CB is N + 1. Specify offsets as above or use
  one-based integers. The selection is independent of `bands_per_side`.
- `solver` accepts `dense`, `shift-invert` and `auto`. Auto uses dense up to
  `solver_options.dense_limit` and verified shift-invert above it. If a
  sparse solve cannot verify the requested eigenvectors and a dense fallback
  would exceed the limit, the calculation reports an error. Inertia alone
  supplies only energies.
- Extra points reuse the real-space H/S blocks without changing the gap grid
  or effective-mass fits. The wavefunction plot switch
  is independent of the band plot switch.

## Recover wavefunctions from a previous run

Use `wavefunction_only` to select new bands or k points after a normal run.
The original run must have saved the H/S blocks. It can have wavefunctions
disabled. The recovery reads the original occupation and band edges, checks
the matrix contents and solves only the requested eigenstates. It skips
model inference, the gap search and effective masses.

```json
{
  "task_options": {
    "task": "cal_bandgap",
    "cache_options": {
      "mode": "wavefunction_only",
      "legacy_path": "output_wavefunction/results"
    },
    "wavefunction_options": {
      "kpoints": ["VBM", "CBM", [0, 0, 0.21]],
      "bands": ["VB", "CB", "CB+1"]
    }
  }
}
```

Run `dpnegf run input_wavefunction_only.json -o output_recovered` with a
separate output directory. The mode enables wavefunctions automatically.
Use the new input's `solver_options` for the numerical backend and limits.
Relative paths resolve from the working directory.

- Point `legacy_path` at a previous output directory, its `results/`
  directory or `gap.json`. Keep `gap.json`, `bandgap_state.json` and
  `hs_blocks.npz` together when moving results. Use `cache_options.path`
  to locate a relocated H/S file. With a valid state file, per-k spectra
  and `bands.npz` are optional.
- New results store the ordered atomic numbers and positions in `gap.json`.
  Recovery requires a matching `result_fingerprint` in `bandgap_state.json`.
  It checks electron filling, orbital counts and the VBM and CBM coordinates
  against the sampled grid.
- Older results without coordinates need the original structure at its
  recorded path or supplied with `-stu`. If the state file is absent, the
  structure must reproduce the original H/S cache key and `bands.npz` must
  contain a matching bandgap result identity. The checkpoint is optional.
  Supplying `-i` verifies its fingerprint.
- Missing or inconsistent H/S data stops recovery without triggering inference.
  For an unconverged gap, select explicit k points instead of VBM or CBM.
  Finite structures support Gamma only.
- In Python, pass the same `task_options` to `BandGapCalculator` and call
  `compute()`. The returned gap fields describe the source calculation.
  The new manifest records the source directory and matrix identity.

## Read the results

Both modes publish `results/wavefunctions/` after all requested points and
plots succeed. Rerunning replaces the complete set, removing obsolete points
and plots. A failed solve or write leaves the previous set intact. Keep
personal files outside this directory, as unrelated files block replacement.

Open `OUTPUT/results/wavefunctions/manifest.json` to match points to
`k000/`, `k001/` and subsequent directories. Each directory contains

- `eigenstates.npz` with one column per band in `coefficients` (complex
  orbital coefficients, omitted when `save_coefficients` is false) and
  `atomic_weights` (one row per input atom). The archive includes energies,
  band indices, geometry, orbital counts, residuals and JSON metadata.
- `atomic_weights.csv` with zero-based atom indices and coordinates in Å.
- `atomic.png` showing a projected view of the structure. Marker area varies
  with absolute weight and color preserves sign.
- `axial.png` for periodic structures, summing atoms within each layer along
  the periodic lattice vector. Use `"plot_types": ["atomic"]` for just the
  structure view or `"plot": false` for data only.

```python
import numpy as np

with np.load("output_wavefunction/results/wavefunctions/k000/eigenstates.npz") as data:
    print(data["band_indices"], data["eigenvalues_eV"])
    print(data["atomic_weights"].sum(axis=0))
    first_state = data["coefficients"][:, 0]
```

The Python API returns the manifest in `result["wavefunction"]`. Without a
`results_path`, access the arrays in `calculator.wavefunction_states` after
`compute()`. This mode keeps all selected points in memory and skips plotting.

## Interpret the weights

Each eigenvector satisfies Hc = ESc and is normalized in the overlap metric.
The Mulliken weight of an atom sums the real parts of `conj(c) * (S @ c)`
over its orbitals. These signed populations sum to one per state and can be
negative in a nonorthogonal basis. Interpret them as atomic contributions.

The solver includes adjacent levels separated by at most `degeneracy_tol`
in eV until the group is complete. Individual vectors in a degenerate group
can rotate between runs. Compare the summed panels for such groups. The sum
integrates to the number of states in the group. Set `plot_degenerate_sum`
to false to hide these panels while preserving the full groups in the data.
