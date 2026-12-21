"""Independent periodic pi-model reference for the CNT transmission tests."""
import numpy as np
import torch
from ase.build import nanotube
from ase.neighborlist import neighbor_list

from dpnegf.negf.surface_green import selfEnergy
from dpnegf.negf.trans_eigs import TransportContext


def cnt_model(overlap=.1):
    """Periodic pi model; half filling has E_F=0 eV (no onsite terms)."""
    unit = nanotube(5, 5, length=1, bond=1.42)
    unit.center(vacuum=10, axis=(0, 1))
    i, j, shifts = neighbor_list('ijS', unit, 1.6)
    n = len(unit)
    h0 = torch.zeros(n, n, dtype=torch.complex128)
    h1 = torch.zeros_like(h0)
    s0 = torch.eye(n, dtype=h0.dtype)
    s1 = torch.zeros_like(h0)
    for a, b, shift in zip(i, j, shifts):
        if shift[2] == 0:
            h0[a, b], s0[a, b] = -2.7, overlap
        elif shift[2] == 1:
            h1[a, b], s1[a, b] = -2.7, overlap
    return unit, h0, h1, s0, s1


def count_band_crossings(model, energy):
    """Independent generalized Bloch-band check of the propagating modes."""
    _, h0, h1, s0, s1 = model
    # Confirm this energy is inside two bands by counting crossings of the
    # periodic generalized eigenvalues, independently of transmission SVD.
    bands = []
    for k in np.linspace(-np.pi, np.pi, 1001):
        phase = np.exp(1j * k)
        H, S = h0 + phase * h1 + phase.conjugate() * h1.mH, s0 + phase * s1 + phase.conjugate() * s1.mH
        L = torch.linalg.cholesky(S)
        ortho = torch.linalg.solve_triangular(L, H, upper=False)
        ortho = torch.linalg.solve_triangular(L, ortho.mH, upper=False).mH
        bands.append(torch.linalg.eigvalsh(ortho))
    bands = torch.stack(bands)
    if abs(energy) < .02:
        # Sorted bands touch at the Dirac point; a finite k mesh misses that
        # zero-width crossing at E_F. Check both nearby energy surfaces instead.
        counts = [int(((bands[:-1] < e) & (bands[1:] >= e)).sum()) for e in (-.02, .02)]
        if counts[0] != counts[1]:
            raise ValueError('Inconsistent mode count on the two sides of the Dirac point')
        return counts[0]
    return int(((bands[:-1] < energy) & (bands[1:] >= energy)).sum())


def context_from_model(model, nblocks, energy, eta_lead=1e-5, eta_device=1e-8):
    unit, h0, h1, s0, s1 = model
    n = len(unit)
    # surface_green(h01) is the surface extending toward the positive index.
    right, _ = selfEnergy(h0, h1, s0, s1, energy, hDL=h1, sDL=s1,
                          etaLead=eta_lead, numba_jit=False)
    left, _ = selfEnergy(h0, h1.mH.resolve_conj(), s0, s1.mH.resolve_conj(), energy,
                         hDL=h1.mH.resolve_conj(), sDL=s1.mH.resolve_conj(),
                         etaLead=eta_lead, numba_jit=False)
    context = TransportContext(energy, [h0] * nblocks, [s0] * nblocks,
                               [h1] * (nblocks - 1), [h1.mH] * (nblocks - 1),
                               [s1] * (nblocks - 1), [s1.mH] * (nblocks - 1),
                               left, right, eta_device=eta_device, eta_lead=eta_lead, kpoint=[0., 0., 0.],
                               # Repeated unit atoms and H/S blocks share this explicit order.
                               orbital_map=torch.arange(n * nblocks), atom_norbs=[1] * (n * nblocks))
    return context, unit.repeat((1, 1, nblocks))


def cnt_context(nblocks=10, energy=.2, overlap=.1):
    """Identical periodic device and leads; hopping -2.7 eV, nearest neighbors."""
    model = cnt_model(overlap)
    crossings = count_band_crossings(model, energy)
    if crossings != 2:
        raise ValueError(f'Chosen energy has {crossings} positive band crossings; expected two')
    return context_from_model(model, nblocks, energy)
