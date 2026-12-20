# (5,5) CNT transmission eigenchannels

Run from the repository root. The standalone example uses one orbital per
carbon atom, nearest-neighbor hopping of −2.7 eV and overlap of 0.1.

```bash
python -m examples.transmission_eigenchannels.run_cnt55 --output cnt55_eigenchannels
```

This writes the spectrum, the original complex coefficient plot and two
additional files, `mulliken_weights.png` and `mulliken_weights.csv`.
The standalone run saves channels only at the requested `--energy` (default
0 eV). To redraw from `trans_eigs.pth` and `device.xyz`, run

```bash
python -m examples.transmission_eigenchannels.plot_mulliken cnt55_eigenchannels
```

## DPNEGF CLI

```bash
ex=examples/transmission_eigenchannels
python -m dpnegf run "$ex/input.json" -i "$ex/model.json" -stu "$ex/cnt55.xyz" -o cnt55_cli
python -m examples.transmission_eigenchannels.plot_mulliken cnt55_cli --energy 0
```

The CLI saves the selected channels at each sampled energy. The plotter
reads one record from `results/trans_eigchannel/` using the index in
`results/negf.out.pth`. It writes the PNG and CSV to `cnt55_cli/figures/`.
Plotting another energy replaces both files. Old channel files without
weights require a new calculation.

![Atom-resolved Mulliken weights at the Fermi energy](figures/mulliken_weights.png)

The upper row shows an orthographic projection of the tube. The lower row
unwraps the circumference. All panels use one color scale. The right column
sums the two selected channels. This sum is invariant under unitary mixing
of the pair, so it is useful when the individual channels are nearly degenerate.
CSV rows contain the zero-based device atom index, original coordinates in Å,
both weights and their sum. Channel labels start at 1.

## Interpretation and output layout

For atom $A$ and channel $n$ the signed Mulliken population is

$$
w_{An}=\sum_{\mu\in A}\operatorname{Re}\left[C_{\mu n}^{*}(S_D C)_{\mu n}\right].
$$

DPNEGF applies the device overlap in block order using the diagonal and
both neighboring blocks. The incident flux normalization is preserved, so
$\sum_A w_{An}=\operatorname{Re}(C_n^\dagger S_D C_n)$ can differ from one.
The overall channel phase cancels. Relative phases enter through overlap
terms and can produce negative weights, shown with a diverging color scale.
For $S_D=I$ the result reduces to the sum of orbital squared magnitudes on
each atom.

With `output_options.trans_eigchannel` enabled, each channel record includes
`mulliken_weights` of shape `[device atoms, selected channels]`. Rows always
follow original device atom order, including when `return_format` is
`blocks`. Columns follow `selected_indices`. For the standalone file read
`record["eigenchannels"]["mulliken_weights"]`. When constructing a
`TransportContext` directly, supply `orbital_map` and the per-atom orbital
counts `atom_norbs` in original atom order. Without atom metadata the
weights are `None`.
