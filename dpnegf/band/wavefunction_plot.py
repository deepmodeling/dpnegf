"""Headless, atom-resolved plots of signed wavefunction populations."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def _panels(data, metadata, sum_groups):
    weights = data["atomic_weights"]
    ranks = data["band_indices"]
    for i, (rank, energy) in enumerate(zip(ranks, data["eigenvalues_eV"])):
        yield f"Band {rank}    {energy:.6f} eV", weights[:, i]
    if sum_groups:
        for group in metadata["degenerate_groups"]:
            yield f"Sum of bands {group[0]}–{group[-1]}", weights[:, np.isin(ranks, group)].sum(axis=1)


def _project_structure(data, axis):
    """Orthographic view with the periodic direction horizontal and depth-sorted atoms."""
    from ase import Atoms
    from ase.neighborlist import natural_cutoffs, neighbor_list

    xyz = data["positions"]
    atoms = Atoms(numbers=data["atomic_numbers"], positions=xyz)
    # Only draw bonds inside the displayed cell, never across the image boundary.
    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=1.15))
    if axis is None:
        along = np.eye(3)[np.argmax(np.ptp(xyz, axis=0))]
    else:
        vector = data["cell"][axis]
        along = vector / np.linalg.norm(vector)
    up = np.cross(along, np.eye(3)[np.argmin(abs(along))])
    up /= np.linalg.norm(up)
    normal = np.cross(along, up)
    # Tilt the view so front/back atoms in a nanotube are distinguishable.
    vertical = np.cos(0.31) * up + np.sin(0.31) * normal
    depth = np.cross(along, vertical)
    horizontal = np.cos(0.18) * along + np.sin(0.18) * depth
    xy = xyz @ np.column_stack([horizontal, vertical])
    order = np.argsort(xyz @ np.cross(horizontal, vertical))
    bonds = np.stack([xy[i[i < j]], xy[j[i < j]]], axis=1)
    return xy, order, bonds


def axial_weights(positions, vector, weights):
    """Sum equivalent layers along the actual lattice vector, in angstroms."""
    length = np.linalg.norm(vector)
    z = (positions @ (vector / length)) % length
    z[length - z < 1e-5] = 0
    order = np.argsort(z)
    starts = np.r_[0, np.flatnonzero(np.diff(z[order]) > 1e-5) + 1]
    return z[order][starts], np.add.reduceat(weights[order], starts, axis=0)


def plot_wavefunctions(path, data, metadata, options):
    panels = list(_panels(data, metadata, options["plot_degenerate_sum"]))
    columns = min(len(panels), 2)
    rows = (len(panels) + columns - 1) // columns
    axis = metadata["periodic_axis"]
    k = ", ".join(f"{x:.6g}" for x in data["kpoint_fractional"])
    weights = np.column_stack([w for _, w in panels])
    for kind in dict.fromkeys(options["plot_types"]):
        if kind == "axial" and axis is None:
            continue
        fig = Figure(figsize=(6.3 * columns, 2.8 * rows + 1.1), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(rows, columns, squeeze=False).ravel()
        if kind == "atomic":
            xy, order, bonds = _project_structure(data, axis)
            limit = float(np.abs(weights).max())
            signed = weights.min() < 0
            norm = Normalize(-limit if signed else 0, limit)
            cmap = "RdBu_r" if signed else "viridis"
            fig.suptitle(f"Atomic Mulliken weights     k = ({k})", fontsize=15)
        else:
            z, layers = axial_weights(data["positions"], data["cell"][axis], weights)
            fig.suptitle(f"Axial Mulliken weights     k = ({k})", fontsize=15)
        for i, (title, w) in enumerate(panels):
            ax = axes[i]
            ax.set_title(title, fontsize=11)
            if kind == "atomic":
                ax.add_collection(LineCollection(bonds, colors="#acb9c4", linewidths=1.1))
                size = min(250, 1500 / np.sqrt(len(w)))
                scatter = ax.scatter(
                    *xy[order].T, c=w[order], norm=norm, cmap=cmap,
                    s=size * (0.16 + np.abs(w[order]) / limit),
                    edgecolors="white", linewidths=0.45, zorder=2,
                )
                ax.set_aspect("equal", adjustable="datalim")
                ax.margins(0.08)
                ax.set_axis_off()
            else:
                ax.plot(z, layers[:, i], "o-", color="#006e78", markersize=4)
                ax.axhline(0, color="#8996a0", linewidth=0.7)
                ax.set(xlabel="Axial position (Å)", ylabel="Layer weight",
                       xlim=(0, np.linalg.norm(data["cell"][axis])),
                       ylim=(min(0, layers.min()) - 0.05 * layers.max(), 1.08 * layers.max()))
                ax.grid(axis="y", alpha=0.25)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
        for ax in axes[len(panels):]:
            ax.set_visible(False)
        if kind == "atomic":
            fig.colorbar(scatter, ax=axes.tolist(), orientation="horizontal", fraction=0.06,
                         aspect=45, pad=0.04, label="Mulliken weight per atom")
        fig.savefig(path / f"{kind}.png", dpi=180)
        fig.clear()
