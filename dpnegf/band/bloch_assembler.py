"""Reusable sparse Bloch matrix assembly."""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
from scipy import sparse

from dpnegf.band.spectrum import assemble_sparse_blocks


class BlochAssembler:
    """Preassemble real-space blocks by translation."""

    def __init__(self, blocks, atom_norbs):
        norbs = [int(value) for value in atom_norbs]
        if not norbs or any(value <= 0 for value in norbs):
            raise ValueError("Invalid atomic orbital counts.")
        offsets = np.r_[0, np.cumsum(norbs, dtype=np.int64)]
        self.dimension = int(offsets[-1])
        zero_blocks = {}
        groups = defaultdict(list)
        for key, block in blocks.items():
            try:
                i, j, x, y, z = map(int, key.split("_"))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid block key {key}.") from exc
            if not (0 <= i < len(norbs) and 0 <= j < len(norbs)):
                raise ValueError(f"Invalid atom index {key}.")
            array = np.asarray(block, dtype=np.complex128)
            expected_shape = (norbs[i], norbs[j])
            if array.shape != expected_shape:
                raise ValueError(f"Invalid shape {array.shape} for block {key}.")
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite block {key}.")
            shift = (x, y, z)
            if shift == (0, 0, 0):
                zero_blocks[key] = array
                continue
            rows, columns = np.indices(array.shape)
            rows = (rows + offsets[i]).ravel()
            columns = (columns + offsets[j]).ravel()
            groups[shift].append((rows, columns, array.ravel()))
        self.base = assemble_sparse_blocks(zero_blocks, norbs, np.zeros(3))
        self.terms = []
        for shift, chunks in groups.items():
            rows, columns, values = (
                np.concatenate(items) for items in zip(*chunks)
            )
            matrix = sparse.coo_matrix(
                (values, (rows, columns)), shape=self.base.shape,
                dtype=np.complex128,
            ).tocsr()
            matrix.sum_duplicates()
            matrix.eliminate_zeros()
            matrix.sort_indices()
            adjoint = matrix.getH().tocsr()
            adjoint.sort_indices()
            self.terms.append((shift, matrix, adjoint))

    def assemble(self, kpoint):
        kpoint = np.asarray(kpoint, dtype=float)
        if kpoint.shape != (3,) or not np.isfinite(kpoint).all():
            raise ValueError("Invalid fractional k point.")
        result = self.base.copy()
        for shift, matrix, adjoint in self.terms:
            phase = np.exp(-2j * np.pi * np.dot(kpoint, shift))
            result = result + phase * matrix + phase.conjugate() * adjoint
        result.sum_duplicates()
        result.eliminate_zeros()
        result.sort_indices()
        return result


class BlochMatrixPair:
    def __init__(self, h_blocks, s_blocks, atom_norbs, mode="direct", runtime=None):
        self.h_blocks = h_blocks
        self.s_blocks = s_blocks
        self.atom_norbs = [int(value) for value in atom_norbs]
        self.dimension = sum(self.atom_norbs)
        if mode not in {"direct", "grouped"}:
            raise ValueError("Invalid Bloch assembly mode.")
        self.mode = mode
        self.runtime = runtime
        self.h_assembler = None
        self.s_assembler = None

    def _prepare(self):
        if self.mode != "grouped":
            return 0.0
        started = time.perf_counter()
        if self.h_assembler is None:
            self.h_assembler = BlochAssembler(self.h_blocks, self.atom_norbs)
        if self.s_blocks is not None and self.s_assembler is None:
            self.s_assembler = BlochAssembler(self.s_blocks, self.atom_norbs)
        return time.perf_counter() - started

    def assemble(self, kpoint):
        started = time.perf_counter()
        initialization_seconds = self._prepare()
        if self.mode == "grouped":
            hamiltonian = self.h_assembler.assemble(kpoint)
            if self.s_assembler is None:
                overlap = sparse.eye(
                    self.dimension, dtype=np.complex128, format="csr",
                )
            else:
                overlap = self.s_assembler.assemble(kpoint)
        else:
            hamiltonian = assemble_sparse_blocks(
                self.h_blocks, self.atom_norbs, kpoint,
            )
            if self.s_blocks is None:
                overlap = sparse.eye(
                    self.dimension, dtype=np.complex128, format="csr",
                )
            else:
                overlap = assemble_sparse_blocks(
                    self.s_blocks, self.atom_norbs, kpoint,
                )
        if self.runtime is not None:
            self.runtime.stats.assembly_initialization_seconds += initialization_seconds
            self.runtime.stats.assembly_seconds += (
                time.perf_counter() - started - initialization_seconds
            )
        return hamiltonian, overlap
