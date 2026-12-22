"""Plot CNT transmission eigenvalues, complex coefficients and Mulliken weights."""
import argparse
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection

DEFAULT_OUTPUT = Path('output')


def load_channel(results, out, energy):
    """Read one channel record without loading the other energy files."""
    entries = out.get('trans_eigchannel', {}).get(str(out['k'][0]))
    if not entries:
        raise ValueError('Channel plots require output_options.trans_eigchannel')
    entry = min(entries, key=lambda item: abs(float(item['energy']) - energy))
    if not np.isclose(float(entry['energy']), energy, atol=1e-7, rtol=0):
        raise ValueError(f'Channel energy {energy} eV is absent from the saved grid')
    return torch.load(results / entry['path'], map_location='cpu', weights_only=False)


def load_results(output=DEFAULT_OUTPUT, energy=0.):
    """Load the single-k index and, unless energy is None, one channel record and its atoms."""
    results = Path(output) / 'results'
    out = torch.load(results / 'negf.out.pth', map_location='cpu', weights_only=False)
    if len(out['k']) != 1:
        raise ValueError('This example plot expects exactly one k point')
    if energy is None:
        return out, None, None
    channels = load_channel(results, out, energy)
    mapping = channels['orbital_mapping']
    if mapping['status'] != 'known':
        raise ValueError('Regenerate the H/S cache with a known atom mapping')
    atoms = Atoms(numbers=mapping['atomic_numbers'], positions=mapping['positions'])
    return out, atoms, channels


class TubeGeometry:
    """Shared device coordinates, azimuths and finite-tube bonds."""

    def __init__(self, atoms):
        self.positions = atoms.positions.copy()
        self.xyz = self.positions.copy()
        self.xyz[:, :2] -= self.xyz[:, :2].mean(axis=0)
        self.theta = np.mod(np.arctan2(self.xyz[:, 1], self.xyz[:, 0]), 2 * np.pi)
        # Keep XYZ rounding from moving a row of atoms across the seam.
        self.theta[2 * np.pi - self.theta < 1e-7] = 0.
        finite = atoms.copy()
        finite.pbc = False
        i, j = neighbor_list('ij', finite, 1.6)
        self.pairs = np.column_stack((i[i < j], j[i < j]))


def _figure(size):
    fig = Figure(figsize=size, layout='constrained')
    FigureCanvasAgg(fig)
    return fig


def plot_spectrum(output, records):
    """Write the two largest eigenvalues and total transmission over the full grid."""
    spectrum = []
    for record in records:
        tau = record['tau_all'].numpy()
        top = np.pad(tau[:2], (0, max(0, 2 - len(tau))))
        spectrum.append([float(record['energy']), *top, float(record['T_spectral']),
                         float(record['T_caroli_raw'])])
    spectrum = np.asarray(spectrum)
    np.savetxt(output / 'transmission_spectrum.csv', spectrum, delimiter=',',
               header='energy_minus_EF_eV,tau_1,tau_2,T_spectral,T_caroli_raw', comments='')

    fig = _figure((7.5, 4.5))
    ax = fig.subplots()
    ax.plot(spectrum[:, 0], spectrum[:, 1], lw=2.5, marker='o' if len(spectrum) == 1 else None,
            label=r'$\tau_1$ (largest)')
    ax.plot(spectrum[:, 0], spectrum[:, 2], '--', marker='o', markersize=4,
            markevery=max(1, len(spectrum) // 16), lw=1.5,
            label=r'$\tau_2$ (second largest)')
    ax.axvline(0, color='0.4', ls=':', label=r'$E_F$')
    ax.set(xlabel=r'$E-E_F$ (eV)', ylabel='Transmission eigenvalue',
           ylim=(-.03, 1.08), title='CNT transmission eigenvalues')
    ax.grid(alpha=.25)
    ax.legend(loc='lower center')
    fig.savefig(output / 'transmission_eigenvalues.png', dpi=180)


def _plot_orbital_coefficients(output, display, counts, channels):
    """Keep each orbital's phase separate in the original device atom order."""
    atoms = np.repeat(np.arange(len(counts)), counts)
    orbitals = np.arange(len(atoms)) - (np.cumsum(counts) - counts)[atoms]
    grid = np.full((max(counts), len(counts), 2), np.nan, dtype=display.dtype)
    grid[orbitals, atoms] = display
    weight = np.abs(grid)**2
    phase = np.where(weight > 0, np.angle(grid), np.nan)
    fig = _figure((13, 9))
    axes = fig.subplots(4, 1, sharex=True)
    limit = np.nanmax(weight) or 1.
    for col, index in enumerate(channels['selected_indices'].tolist()):
        upper, lower = axes[2 * col:2 * col + 2]
        magnitude = upper.imshow(weight[:, :, col], vmin=0, vmax=limit, cmap='viridis',
                                 origin='lower', aspect='auto', interpolation='nearest')
        angle = lower.imshow(phase[:, :, col], vmin=-np.pi, vmax=np.pi, cmap='twilight',
                             origin='lower', aspect='auto', interpolation='nearest')
        upper.set_title(f'Channel {index + 1}    τ = {float(channels["tau_selected"][col]):.8f}')
        fig.colorbar(magnitude, ax=upper, label='|C|²')
        fig.colorbar(angle, ax=lower, label='Phase (rad)', ticks=[-np.pi, 0, np.pi])
    for ax in axes:
        ax.set_ylabel('Local orbital')
        ax.locator_params(axis='y', integer=True, nbins=6)
    axes[-1].set_xlabel('Device atom index (original order)')
    fig.suptitle(f'CNT    ·    {channels["incoming"]} incidence    ·    '
                 f'E − E$_F$ = {float(channels["energy"]):g} eV')
    fig.savefig(output / 'eigenchannels.png', dpi=180)


def plot_coefficients(output, tube, channels):
    """Show orbital coefficient magnitudes and relative phases for two channels."""
    if channels['basis_order'] != 'original' or channels['coefficients'].shape[1] != 2:
        raise ValueError('The coefficient plot requires two channels in original orbital order')
    coefficients = channels['coefficients'].detach().cpu().numpy()
    # Fix only a display phase; the saved complex coefficients stay untouched.
    references = np.argmax(np.abs(coefficients), axis=0)
    display = coefficients * np.exp(-1j * np.angle(coefficients[references, np.arange(2)]))
    if len(coefficients) != len(tube.positions):
        counts = np.asarray(channels['orbital_mapping']['atom_norbs'])
        if (counts.shape != (len(tube.positions),) or np.any(counts <= 0)
                or counts.sum() != len(coefficients)):
            raise ValueError('Orbital counts must cover all device atoms and coefficients')
        return _plot_orbital_coefficients(output, display, counts, channels)

    xyz = tube.xyz
    bonds = xyz[tube.pairs]
    weight = np.abs(display)**2
    sizes = 95 * weight / (weight.max() or 1.)
    fig = _figure((12, 8))
    norm = Normalize(-np.pi, np.pi)
    for channel, index in enumerate(channels['selected_indices'].tolist()):
        phase = np.angle(display[:, channel])
        ax = fig.add_subplot(2, 2, channel + 1, projection='3d')
        ax.add_collection3d(Line3DCollection(bonds[:, :, [2, 0, 1]], colors='0.7', linewidths=.5))
        dots = ax.scatter(xyz[:, 2], xyz[:, 0], xyz[:, 1], s=sizes[:, channel],
                          c=phase, cmap='twilight', norm=norm, depthshade=False)
        ax.set(xlabel=r'$z$ ($\AA$)', ylabel=r'$x$ ($\AA$)', zlabel=r'$y$ ($\AA$)',
               title=f'Channel {index + 1}: tau = {float(channels["tau_selected"][channel]):.8f}')
        ax.set_box_aspect((max(np.ptp(xyz[:, 2]), 1), np.ptp(xyz[:, 0]), np.ptp(xyz[:, 1])))
        ax.view_init(elev=22, azim=-65)
        ax = fig.add_subplot(2, 2, channel + 3)
        ax.scatter(xyz[:, 2], tube.theta / np.pi, s=sizes[:, channel], c=phase,
                   cmap='twilight', norm=norm)
        ax.set(xlabel=r'$z$ ($\AA$)', ylabel=r'Azimuth $\theta/\pi$',
               ylim=(-.08, 2.08), title='Unwrapped cylindrical surface')
        ax.grid(alpha=.2)
    colorbar = fig.colorbar(dots, ax=fig.axes, shrink=.65, pad=.11)
    colorbar.set_label('LCAO coefficient phase (rad)')
    colorbar.set_ticks([-np.pi, 0, np.pi], labels=[r'$-\pi$', '0', r'$\pi$'])
    energy = float(channels['energy'])
    fig.suptitle(f'CNT, {channels["incoming"]} incidence, E - E_F = {energy:g} eV\n'
                 'Marker area: |C|^2 (common scale); color: phase (display gauge)\n'
                 'Nonorthogonal LCAO weights; degenerate channels may rotate', fontsize=12)
    fig.savefig(output / 'eigenchannels.png', dpi=180)


def plot_mulliken(output, tube, channels):
    """Use a common scale for the two selected CNT channels and their sum."""
    weights = channels.get('mulliken_weights')
    if weights is None:
        raise ValueError('Missing mulliken_weights. Rerun the example with a known atom mapping.')
    if weights.shape != (len(tube.positions), 2):
        raise ValueError('The CNT plot requires two channels and one weight per device atom')
    w = weights.detach().cpu().numpy()
    w = np.column_stack((w, w.sum(axis=1)))
    indices = channels['selected_indices'].tolist()
    titles = [f'Channel {i + 1}     τ = {float(tau):.8f}'
              for i, tau in zip(indices, channels['tau_selected'])]
    titles.append('Sum of both channels')
    energy = float(channels['energy'])
    x, y, z = tube.xyz.T
    theta, pairs = tube.theta, tube.pairs
    surface = np.column_stack((z, theta / np.pi))

    # Orthographic view of the tube, tilted to separate front and back atoms.
    up = np.sin(.31) * x + np.cos(.31) * y
    depth = np.cos(.31) * x - np.sin(.31) * y
    view = np.column_stack((np.cos(.22) * z + np.sin(.22) * depth, up))
    order = np.argsort(np.cos(.22) * depth - np.sin(.22) * z)
    # Omit edges crossing the cut in the unwrapped cylinder.
    unwrapped = pairs[np.abs(theta[pairs[:, 0]] - theta[pairs[:, 1]]) < np.pi]

    limit = np.abs(w).max() or 1.
    signed = w.min() < 0
    norm = Normalize(-limit if signed else 0., limit)
    cmap = 'RdBu_r' if signed else 'viridis'
    fig = _figure((15, 6.6))
    axes = fig.subplots(2, 3, height_ratios=[.7, 1.])
    fig.suptitle(f'CNT    ·    {channels["incoming"]} incidence    ·    '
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
    fig.savefig(output / 'mulliken_weights.png', dpi=180)
    header = 'device_atom,x_A,y_A,z_A,' + ','.join(f'channel_{i + 1}' for i in indices) + ',sum'
    np.savetxt(output / 'mulliken_weights.csv',
               np.column_stack((np.arange(len(tube.positions)), tube.positions, w)),
               header=header, comments='', delimiter=',', fmt=['%d'] + ['%.16g'] * 6)


CHANNEL_PLOTS = {'coefficients': plot_coefficients, 'mulliken': plot_mulliken}
PLOT_TYPES = ('spectrum', *CHANNEL_PLOTS)


def plot_results(output=DEFAULT_OUTPUT, energy=0., plots=PLOT_TYPES):
    """Render the requested figures, sharing the selected channel and geometry."""
    selected = [name for name in CHANNEL_PLOTS if name in plots]
    out, atoms, channels = load_results(output, energy if selected else None)
    figures = Path(output) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    if 'spectrum' in plots:
        records = out.get('trans_eigvals', {}).get(str(out['k'][0]))
        if not records:
            raise ValueError('The spectrum requires output_options.trans_eigvals')
        plot_spectrum(figures, records)
    if selected:
        tube = TubeGeometry(atoms)
        for name in selected:
            CHANNEL_PLOTS[name](figures, tube, channels)
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?', default=DEFAULT_OUTPUT,
                        help='Output directory of run_cnt55 or dpnegf run (default output/)')
    parser.add_argument('--energy', type=float, default=0., help='Channel energy in eV (default 0)')
    parser.add_argument('--plots', nargs='+', choices=PLOT_TYPES, default=PLOT_TYPES,
                        help='Select one or more plots (default all)')
    args = parser.parse_args()
    try:
        figures = plot_results(args.output, args.energy, args.plots)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print('Saved plots to', figures)


if __name__ == '__main__':
    main()
