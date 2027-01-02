"""Hypergraph product codes, checked against SurfaceCode and the qec package."""

from hashlib import sha256
from itertools import product

import numpy as np
import pytest
from ldpc import mod2

from epic import HGP, PauliChar, SurfaceCode

HAMMING = np.array(
    [[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]]
)
RING = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]])
# Start of the SHA-256 of each seed matrix taken from a paper (see HGP.seed_source).
PUBLISHED = {
    (225, 9, 6): "d6a4bc4eee00b428",
    (400, 16, 6): "7f62eca89e81f61d",
    (625, 25, 8): "3fc2f1c5888d619b",
    (900, 36, 10): "7cd062dde2668479",
    (1225, 49, 6): "1fefc5c0c1d8ed2b",
    (1600, 64, 8): "28561e2b6feddf01",
    (2500, 100, 8): "144fb7e6bd8e8eb9",
}


def _rank(matrix):
    return mod2.rank(matrix.astype(np.uint8))


def _checks(code):
    """Hx and Hz of a code."""
    pcm, _, checks = code.tanner_graph.parity_check_matrix
    is_x = np.array([c.check_type == PauliChar.X for c in checks])
    return pcm.toarray()[is_x, : code.n], pcm.toarray()[~is_x, code.n :]


def _assert_valid(code):
    """Commuting checks, and k logical qubits with properly paired operators."""
    hx, hz = _checks(code)
    column = {v.id: i for i, v in enumerate(code.tanner_graph.parity_check_matrix[1])}
    lx, lz = np.zeros((2, code.k, code.n), dtype=int)
    for row, qubit in enumerate(code.logical_qubits):
        lx[row, [column[v.id] for v in qubit.logical_x.target_nodes]] = 1
        lz[row, [column[v.id] for v in qubit.logical_z.target_nodes]] = 1
    assert not (hx @ hz.T % 2).any()
    assert not (hz @ lx.T % 2).any() and not (hx @ lz.T % 2).any()
    assert (lx @ lz.T % 2 == np.eye(code.k)).all()
    assert code.k == code.n - _rank(hx) - _rank(hz)


def test_repetition_product_is_the_surface_code():
    hgp = HGP.from_parameters(13, 1, 3)
    surface = SurfaceCode.from_distance(3, system=(0, 0))

    def edges(code):
        return {
            (e.check_node.coordinates, e.variable_node.coordinates, e.pauli_checked)
            for e in code.tanner_graph.edges
        }

    assert edges(hgp) == edges(surface)
    assert (hgp.n, hgp.k, hgp.d) == (surface.n, surface.k, surface.d)


def test_hamming_product_matches_qec():
    # qec 0.3.3 cannot be imported with ldpc 3.
    reference_codes = pytest.importorskip(
        "qec.code_constructions", exc_type=ImportError
    )

    code = HGP.from_parameters(58, 16, 3)
    reference = reference_codes.HypergraphProductCode(HAMMING, HAMMING)
    hx, hz = _checks(code)
    assert (hx == reference.x_stabilizer_matrix.toarray()).all()
    assert (hz == reference.z_stabilizer_matrix.toarray()).all()
    assert code.d == reference.compute_exact_code_distance()


@pytest.mark.parametrize("n, k, d", HGP.available_parameters())
def test_shipped_seeds_give_the_stated_parameters(n, k, d):
    h, h2 = HGP.load_seeds(n, k, d)
    rows, bits = h.shape
    # With twice the same full-rank seed, k and d follow from the seed alone.
    assert (h == h2).all() and _rank(h) == rows
    assert (bits**2 + rows**2, (bits - rows) ** 2) == (n, k)
    messages = np.array(list(product((0, 1), repeat=bits - rows)))[1:]
    codewords = messages @ mod2.nullspace(h.astype(np.uint8)).toarray() % 2
    assert codewords.sum(axis=1).min() == d


# The larger codes are built the same way, but take seconds.
@pytest.mark.parametrize(
    "n, k, d", [p for p in HGP.available_parameters() if p[0] <= 625]
)
def test_shipped_code_is_valid(n, k, d):
    code = HGP.from_parameters(n, k, d)
    assert (code.n, code.k, code.d) == (n, k, d)
    _assert_valid(code)


def test_published_seeds_are_unchanged():
    for parameters, digest in PUBLISHED.items():
        h, _ = HGP.load_seeds(*parameters)
        assert sha256(h.astype(np.uint8).tobytes()).hexdigest().startswith(digest)


@pytest.mark.parametrize(
    "h1, h2, expected",
    [
        (RING, RING, (18, 2, 3)),  # toric code: logical qubits in both sectors
        (HAMMING.T, RING[:2].T, (27, 4, 3)),  # only in the second sector
        # h1^T is not trivial, but its sector is empty because h2 has full rank.
        (np.vstack([HAMMING, np.zeros(7, dtype=int)]), HAMMING, (61, 16, 3)),
    ],
)
def test_from_seeds(h1, h2, expected):
    code = HGP.from_seeds(h1, h2)
    assert (code.n, code.k, code.d) == expected
    _assert_valid(code)


@pytest.mark.parametrize(
    "parameters, max_check_weight, n, weight",
    [
        ((13, 1, 3), None, 9, 4),  # the rotated surface code
        ((58, 16, 3), None, 49, 12),
        ((58, 16, 3), 9, 52, 9),
        ((225, 9, 6), None, 207, 12),
    ],
)
def test_reduced_code(parameters, max_check_weight, n, weight):
    code = HGP.from_parameters(
        *parameters, reduced=True, max_check_weight=max_check_weight
    )
    assert (code.n, code.k, code.d) == (n, *parameters[1:])
    assert max(h.sum(axis=1).max() for h in _checks(code)) == weight
    nodes = code.tanner_graph.variable_nodes | code.tanner_graph.check_nodes
    assert len({node.coordinates for node in nodes}) == len(nodes)
    _assert_valid(code)


def test_distance_is_given_and_not_computed():
    # No logical operator of the basis has the minimum weight for this code.
    seeds = HGP.load_seeds(625, 25, 8)
    assert HGP.from_seeds(*seeds).d == 10
    assert HGP.from_seeds(*seeds, distance=8).d == 8


@pytest.mark.parametrize("distance", [0, 4, 1.5])
def test_invalid_distance(distance):
    with pytest.raises(ValueError, match="integer between 1 and 3"):
        HGP.from_seeds(HAMMING, distance=distance)


def test_numpy_distance_becomes_an_int():
    assert type(HGP.from_seeds(HAMMING, distance=np.int64(3)).d) is int


def test_logical_basis_on_random_seeds():
    rng = np.random.default_rng(0)
    for _ in range(20):
        # Wider than tall, so that there is always a logical qubit.
        h1, h2 = (
            rng.integers(0, 2, size=(4, bits)) for bits in rng.integers(5, 8, size=2)
        )
        _assert_valid(HGP.from_seeds(h1, h2))


def test_invalid_input():
    with pytest.raises(ValueError, match="No seeds"):
        HGP.from_parameters(400, 16, 7)
    with pytest.raises(ValueError, match="no logical qubit"):
        HGP.from_seeds(np.eye(3, dtype=int))
    with pytest.raises(ValueError, match="binary"):
        HGP.from_seeds(2 * HAMMING)
    with pytest.raises(ValueError, match="2D"):
        HGP.from_seeds(HAMMING[0])
    with pytest.raises(ValueError, match="full rank"):
        HGP.from_seeds(RING, reduced=True)
    with pytest.raises(ValueError, match="already has checks of weight 7"):
        HGP.from_seeds(HAMMING, reduced=True, max_check_weight=6)
    with pytest.raises(ValueError, match="only applies"):
        HGP.from_seeds(HAMMING, max_check_weight=12)


def test_system_coordinate_and_name():
    code = HGP.from_parameters(13, 1, 3, code_name="patch", system_coordinate=(1, 2))
    nodes = code.tanner_graph.variable_nodes | code.tanner_graph.check_nodes
    assert {n.coordinates[2:] for n in nodes} == {(1, 2)}
    assert code.logical_qubits[0].name == "patch_lq_0"
