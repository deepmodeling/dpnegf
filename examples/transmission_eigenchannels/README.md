# Transmission eigenchannels of a (5,5) carbon nanotube

Activate the environment with DeePTB and DPNEGF installed from this revision.
If an older installation rejects the `output` key, update DPNEGF first.
From the repository root, enter the example directory once.

```bash
cd examples/transmission_eigenchannels
```

Run all remaining commands here. The CLI and Python API use the same
[input.json](input.json), [model.json](model.json) and [cnt55.xyz](cnt55.xyz).
Choose one calculation command below, then run `python plot_cli.py`.
Both entry points write to `output/`. Reusing this directory can overwrite
the previous run.

## 1. Compute with the CLI or Python API

**CLI**

```bash
dpnegf run input.json -i model.json
```

The CLI reads `"structure": "cnt55.xyz"` from `input.json` and resolves it
in the current directory. Use `-stu` to override the structure.

**Python API**

```bash
python run_cnt55.py
```

[run_cnt55.py](run_cnt55.py) reads the JSON, validates it with
`normalize_run`, builds the DeePTB model with `build_negf_model` and calls
`NEGF.compute()`. The default input and model are next to the script.
Use `--input` and `-i` to supply other files. The script resolves relative
structure paths against the input JSON directory.

The top-level `dtype` sets the precision of DeePTB inference and Hamiltonian
assembly. This example requests `float64`. For a trained `float32` model,
use `float32` or omit `dtype` to follow the checkpoint. Both paths use
`float64` transport energies and `complex128` Green's functions and channel
coefficients. Double precision in the solver cannot recover precision lost
during inference. Regenerate H/S and self-energy caches after changing
precision, especially for legacy grids built with `espacing`.

To call the same example from a Python session in this directory, use

```python
from run_cnt55 import run_example

out = run_example()
```

The default model has one effective orbital per carbon atom, hopping of
−2.7 eV and nearest-neighbor overlap of 0.1. The structure has 40 atoms
in each lead and 200 in the device. In `input.json`, edit `task_options`
to change the calculation for both entry points.

| Setting | Default behavior |
| --- | --- |
| `energy_grid` | 101 points from −1 to 1 eV relative to the Fermi level |
| `output_options` | Save total transmission, transmission eigenvalues and eigenchannels |
| `trans_eigs_options` | Select the two largest channels for left incidence in original orbital order |

For a single calculation at the Fermi level, replace the entire
`task_options.energy_grid` object with `{"method": "direct", "energies": [0.0]}`.
At this energy both leading eigenvalues should be close to one and the
total transmission close to two.

## 2. Plot saved results

[plot_cli.py](plot_cli.py) reads `output/results/` and generates all three
plots at the default channel energy of 0 eV.

```bash
python plot_cli.py
```

Use `--plots` to select one or more outputs. The script replaces only the
selected files in `output/figures/`.

```bash
python plot_cli.py --plots spectrum
python plot_cli.py --plots mulliken
python plot_cli.py --plots coefficients mulliken --energy 0.2
```

- `spectrum` writes `transmission_eigenvalues.png` and
  `transmission_spectrum.csv` over the full grid. It reads only
  `trans_eigvals` and ignores `--energy`.
- `coefficients` writes `eigenchannels.png` and requires `return_format`
  set to `original`. For one orbital per atom, marker area is proportional to
  $|C_{\mu n}|^2$ and color shows phase relative to the largest coefficient
  in each channel. For multiple orbitals, separate heatmaps show
  $|C_{\mu n}|^2$ and the same relative phase. Columns follow the original
  device atom order and rows give the zero-based orbital index within
  each atom. Missing orbitals and undefined phases are blank.
- `mulliken` writes `mulliken_weights.png` and
  `mulliken_weights.csv`. Each CSV row gives the zero-based device atom
  index, coordinates in Å, the two signed weights and their sum.

The example expects one k point. The two spatial plots use two selected
channels at a saved grid energy (default 0 eV). They share the channel
record and device geometry, including the azimuth and bond list.
In Python, import `plot_results` from `plot_cli` to select plots.

```python
from plot_cli import plot_results

plot_results(plots=["mulliken"])
```

### Keep separate runs

The top-level `"output": "output"` in `input.json` sets the calculation
directory relative to the working directory. Both calculation commands
accept `-o` to override it. If you change the directory, pass it to the
plotter as its positional argument.

```bash
dpnegf run input.json -i model.json -o run_a
python plot_cli.py run_a

python run_cnt55.py -o run_b
python plot_cli.py run_b
```

![Transmission eigenvalues](figures/transmission_eigenvalues.png)

![Complex coefficients at the Fermi energy](figures/eigenchannels.png)

![Atomic Mulliken weights at the Fermi energy](figures/mulliken_weights.png)

The Mulliken panels share a color scale. The upper row shows the tube in
orthographic projection and the lower row unwraps its circumference.
The sum in the right column is invariant under unitary mixing of the pair,
which makes it useful for comparing nearly degenerate channels across runs.

## 3. Read the numerical results

`output/run_config.json` contains the normalized inputs. The main file
`output/results/negf.out.pth` stores spectra and indexes the channel files
under `output/results/trans_eigchannel/`. Load just the energy of interest with

```python
from plot_cli import load_results

out, atoms, channels = load_results()
print(channels["tau_selected"])
print(channels["coefficients"].shape)      # (200, 2)
print(channels["mulliken_weights"].shape)  # (200, 2)
```

For atom $A$ and channel $n$ the signed Mulliken population is

$$
w_{An}=\sum_{\mu\in A}\operatorname{Re}\left[C_{\mu n}^{*}(S_D C)_{\mu n}\right].
$$

DPNEGF applies the device overlap using the diagonal and neighboring
blocks. The incident flux normalization is preserved, so
$\sum_A w_{An}=\operatorname{Re}(C_n^\dagger S_D C_n)$ can differ from one.
The overall channel phase cancels. Relative phases enter through overlap
terms and can produce negative weights, shown with a diverging color scale.
Rows follow original device atom order, including when the coefficients
use block order. Columns follow `selected_indices`.

If you have an older standalone `trans_eigs.pth`, rerun step 1 to generate
the standard result directory for the plotter.
