import numpy as np
import pytest
from scipy import sparse

import dpnegf.band.bloch_assembler as assembler_module
from dpnegf.band.bloch_assembler import BlochAssembler, BlochMatrixPair
from dpnegf.band.spectrum import assemble_sparse_blocks


@pytest.mark.parametrize("seed", range(12))
def test_grouped_equals_direct(seed):
    rng = np.random.default_rng(seed)
    norbs = [1, 3, 2]
    blocks = {}
    translations = [(0, 0, 0), (0, 0, 1), (0, 0, -1), (2, 1, 0), (-1, 0, 0)]
    pairs = [(0, 0), (1, 1), (2, 2), (0, 2), (1, 0), (1, 2)]
    for shift in translations:
        for i, j in pairs:
            shape = (norbs[i], norbs[j])
            key = "_".join(map(str, (i, j, *shift)))
            blocks[key] = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    assembler = BlochAssembler(blocks, norbs)
    for kpoint in [np.zeros(3), np.array([0.0, 0.0, 0.5]), rng.random(3)]:
        actual = assembler.assemble(kpoint).toarray()
        expected = assemble_sparse_blocks(blocks, norbs, kpoint).toarray()
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-13, atol=1e-13)
        periodic = assembler.assemble(kpoint + [0.0, 0.0, 1.0]).toarray()
        np.testing.assert_allclose(actual, periodic, rtol=1e-13, atol=1e-13)


def test_zero_translation_only():
    blocks = {"0_0_0_0_0": np.array([[1.0, 0.2], [0.3, 2.0]])}
    assembler = BlochAssembler(blocks, [2])
    first = assembler.assemble([0.0, 0.0, 0.0])
    second = assembler.assemble([0.0, 0.0, 0.31])
    np.testing.assert_allclose(first.toarray(), second.toarray())
    np.testing.assert_allclose(first.toarray(), [[1.0, 0.25], [0.25, 2.0]])


def test_one_dimensional_chain():
    epsilon = 1.3
    hopping = -0.25
    blocks = {
        "0_0_0_0_0": np.array([[epsilon]]),
        "0_0_0_0_1": np.array([[hopping]]),
    }
    assembler = BlochAssembler(blocks, [1])
    for k in np.linspace(0.0, 0.5, 31):
        matrix = assembler.assemble([0.0, 0.0, k])
        expected = epsilon + 2.0 * hopping * np.cos(2.0 * np.pi * k)
        assert matrix[0, 0].real == pytest.approx(expected, abs=1e-13)
        assert abs(matrix[0, 0].imag) < 1e-13


def test_returned_matrix_is_independent():
    blocks = {"0_0_0_0_0": np.array([[1.0]]), "0_0_0_0_1": np.array([[0.2]])}
    assembler = BlochAssembler(blocks, [1])
    first = assembler.assemble([0.0, 0.0, 0.1])
    first.data[:] = 12345.0
    second = assembler.assemble([0.0, 0.0, 0.1])
    expected = 1.0 + 0.4 * np.cos(2.0 * np.pi * 0.1)
    assert second[0, 0].real == pytest.approx(expected)


def test_unit_overlap_without_s_blocks():
    pair = BlochMatrixPair({"0_0_0_0_0": np.eye(3)}, None, [3], mode="grouped")
    hamiltonian, overlap = pair.assemble([0.1, 0.2, 0.3])
    assert hamiltonian.shape == (3, 3)
    assert isinstance(overlap, sparse.csr_matrix)
    assert overlap.dtype == np.complex128
    np.testing.assert_array_equal(overlap.toarray(), np.eye(3))


@pytest.mark.parametrize(
    "blocks, norbs",
    [
        ({"1_0_0_0_0": np.ones((1, 1))}, [1]),
        ({"0_0_0_0_0": np.ones((2, 1))}, [1]),
        ({"0_0_0_0_0": np.array([[np.nan]])}, [1]),
        ({"0_0_0_0_0": np.array([[np.inf]])}, [1]),
        ({"bad-key": np.ones((1, 1))}, [1]),
        ({"0_0_0_0_0": np.ones((1, 1))}, []),
        ({"0_0_0_0_0": np.ones((1, 1))}, [0]),
    ],
)
def test_invalid_blocks(blocks, norbs):
    with pytest.raises(ValueError):
        BlochAssembler(blocks, norbs)


@pytest.mark.parametrize("kpoint", [[0.0, 0.0], [0.0, 0.0, np.nan], [0.0, 0.0, np.inf]])
def test_invalid_kpoint(kpoint):
    assembler = BlochAssembler({"0_0_0_0_0": np.ones((1, 1))}, [1])
    with pytest.raises(ValueError):
        assembler.assemble(kpoint)


def test_pair_initializes_each_assembler_once(monkeypatch):
    calls = []
    original = BlochAssembler.__init__

    def recording(self, blocks, atom_norbs):
        calls.append(id(blocks))
        original(self, blocks, atom_norbs)

    monkeypatch.setattr(assembler_module.BlochAssembler, "__init__", recording)
    h = {"0_0_0_0_0": np.array([[1.0]]), "0_0_0_0_1": np.array([[0.2]])}
    s = {"0_0_0_0_0": np.array([[1.0]])}
    pair = BlochMatrixPair(h, s, [1], mode="grouped")
    for k in np.linspace(0.0, 0.5, 20):
        pair.assemble([0.0, 0.0, k])
    assert len(calls) == 2
    calls.clear()
    without_overlap = BlochMatrixPair(h, None, [1], mode="grouped")
    for k in np.linspace(0.0, 0.5, 20):
        without_overlap.assemble([0.0, 0.0, k])
    assert len(calls) == 1
    calls.clear()
    unused = BlochMatrixPair(h, s, [1], mode="grouped")
    assert unused.h_assembler is None
    assert unused.s_assembler is None
    assert calls == []
