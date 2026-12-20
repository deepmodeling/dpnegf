"""Plot signed atomic Mulliken weights from run_cnt55 or dpnegf run output."""
import argparse
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.io import read
from ase.neighborlist import neighbor_list
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def plot_mulliken(output, atoms, channels):
    """Use a common scale for the two selected CNT channels and their sum."""
    weights = channels.get('mulliken_weights')
    if weights is None:
        raise ValueError('Missing mulliken_weights. Rerun the example with a known atom mapping.')
    if weights.shape != (len(atoms), 2):
        raise ValueError('The CNT plot requires two channels and one weight per device atom')
    w = weights.detach().cpu().numpy()
    w = np.column_stack((w, w.sum(axis=1)))
    indices = channels['selected_indices'].tolist()
    titles = [f'Channel {i + 1}     τ = {float(tau):.8f}'
              for i, tau in zip(indices, channels['tau_selected'])]
    titles.append('Sum of both channels')
    energy = float(channels['energy'])
    xyz = atoms.positions.copy()
    xyz[:, :2] -= xyz[:, :2].mean(axis=0)
    x, y, z = xyz.T
    theta = np.mod(np.arctan2(y, x), 2 * np.pi)
    # XYZ coordinate rounding must not move a row of atoms across the seam.
    theta[2 * np.pi - theta < 1e-7] = 0.
    surface = np.column_stack((z, theta / np.pi))

    # Orthographic view of the tube, tilted to separate front and back atoms.
    up = np.sin(.31) * x + np.cos(.31) * y
    depth = np.cos(.31) * x - np.sin(.31) * y
    view = np.column_stack((np.cos(.22) * z + np.sin(.22) * depth, up))
    order = np.argsort(np.cos(.22) * depth - np.sin(.22) * z)
    finite = atoms.copy()
    finite.pbc = False
    i, j = neighbor_list('ij', finite, 1.6)
    pairs = np.column_stack((i[i < j], j[i < j]))
    # Omit edges crossing the cut in the unwrapped cylinder.
    unwrapped = pairs[np.abs(theta[pairs[:, 0]] - theta[pairs[:, 1]]) < np.pi]

    limit = np.abs(w).max() or 1.
    signed = w.min() < 0
    norm = Normalize(-limit if signed else 0., limit)
    cmap = 'RdBu_r' if signed else 'viridis'
    fig = Figure(figsize=(15, 6.6), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, height_ratios=[.7, 1.])
    fig.suptitle(f'(5,5) CNT    ·    {channels["incoming"]} incidence    ·    '
                 f'E − E$_F$ = {energy:g} eV', fontsize=16)
    for col, title in enumerate(titles):
        top, bottom = axes[:, col]
        top.set_title(title, fontsize=12)
        top.add_collection(LineCollection(view[pairs], colors='#aebdc7', linewidths=.8))
        top.scatter(*view[order].T, c=w[order, col], cmap=cmap, norm=norm,
                    s=58, edgecolors='white', linewidths=.4, zorder=2)
        top.set_aspect('equal', adjustable='datalim')
        top.set_axis_off()
        bottom.add_collection(LineCollection(surface[unwrapped], colors='#ced7df', linewidths=.8))
        dots = bottom.scatter(*surface.T, c=w[:, col], cmap=cmap, norm=norm,
                              s=45, edgecolors='white', linewidths=.4, zorder=2)
        bottom.set(xlabel='z (Å)', ylim=(-.09, 2.06), yticks=np.arange(0, 2.1, .5))
        bottom.spines[['top', 'right']].set_visible(False)
    axes[1, 0].set_ylabel('Azimuth θ/π')
    fig.colorbar(dots, ax=axes.ravel().tolist(), orientation='horizontal',
                 shrink=.65, aspect=55, pad=.05, label='Mulliken weight per atom')
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'mulliken_weights.png', dpi=180)
    header = 'device_atom,x_A,y_A,z_A,' + ','.join(f'channel_{i + 1}' for i in indices) + ',sum'
    np.savetxt(output / 'mulliken_weights.csv',
               np.column_stack((np.arange(len(atoms)), atoms.positions, w)),
               header=header, comments='', delimiter=',', fmt=['%d'] + ['%.16g'] * 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Output directory of run_cnt55 or dpnegf run')
    parser.add_argument('--energy', type=float, help='Channel energy in eV (CLI default 0)')
    args = parser.parse_args()
    standalone = args.output / 'trans_eigs.pth'
    if standalone.exists():
        channels = torch.load(standalone, map_location='cpu', weights_only=False)['eigenchannels']
        if args.energy is not None and not np.isclose(float(channels['energy']), args.energy,
                                                     atol=1e-7, rtol=0):
            parser.error('Requested energy differs from the saved run_cnt55 channel energy')
        atoms = read(args.output / 'device.xyz')
        output = args.output
    else:
        from examples.transmission_eigenchannels.plot_cli import load_channel

        results = args.output / 'results'
        out = torch.load(results / 'negf.out.pth', map_location='cpu', weights_only=False)
        channels = load_channel(results, out, args.energy or 0.)
        mapping = channels['orbital_mapping']
        if mapping['status'] != 'known':
            parser.error('Regenerate the H/S cache with a known atom mapping')
        atoms = Atoms(numbers=mapping['atomic_numbers'], positions=mapping['positions'])
        output = args.output / 'figures'
    plot_mulliken(output, atoms, channels)
    print('Saved', output / 'mulliken_weights.png', 'and', output / 'mulliken_weights.csv')


if __name__ == '__main__':
    main()
