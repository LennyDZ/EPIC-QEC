"""Tests for the linear algebra shared by the Pauli product measurements."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from epic import CheckNode, PauliChar, TannerEdge, TannerGraph, VariableNode
from epic.core.qec_object import LogicalOperator
from epic.modules.qec_gadgets.pauli_product_measurement.ppm import PPM

Z = PauliChar.Z


def test_corrections_share_one_reference_check():
    """Correct two logical Xs that each violate one new check.

    The new Z checks c0, c1, c2 form a line, linked by the ancilla qubits a0 and a1:

        c0 --a0-- c1 --a1-- c2
                  |         |
                  d1        d2

    X on d1 violates c1 only, and X on d2 violates c2 only. An ancilla qubit touches two
    checks, so neither has a correction alone. Both are linked to the reference, c0:

        X on d1: a0             X on d2: a0, a1

    Together they give a1, which links c1 to c2: the correction of X on both d1 and d2.
    """
    d1, d2, a0, a1 = (VariableNode(tag=tag) for tag in ("d1", "d2", "a0", "a1"))
    c0, c1, c2 = (CheckNode(tag=tag, check_type=Z) for tag in ("c0", "c1", "c2"))
    edges = {
        TannerEdge(variable_node=v, check_node=c, pauli_checked=Z)
        for c, v in [(c0, a0), (c1, d1), (c1, a0), (c1, a1), (c2, d2), (c2, a1)]
    }
    merged = TannerGraph(
        variable_nodes={d1, d2, a0, a1}, check_nodes={c0, c1, c2}, edges=edges
    )
    ancilla = TannerGraph(variable_nodes={a0, a1}, check_nodes={c0, c1, c2})
    logical_xs = [
        LogicalOperator(logical_type=PauliChar.X, target_nodes=(d,)) for d in (d1, d2)
    ]

    corrections = PPM._find_corrections(merged, ancilla, logical_xs)

    assert corrections == [{a0}, {a0, a1}]
    assert corrections[0] ^ corrections[1] == {a1}


def test_linear_system_needs_peeling_and_elimination():
    """Solve a system for two right sides at once, then one without a solution.

    The last row has a single unknown, so it is peeled. The other rows then form a cycle
    with two unknowns each, which is left to the Gaussian elimination. Each unknown is in
    two rows, so a right side of odd weight has no solution.
    """
    matrix = csr_matrix([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 0, 1]])
    rhs = np.array([[1, 0], [0, 1], [0, 1], [1, 0]])

    solution = PPM._solve_linear_system_gf2(matrix, rhs)

    assert np.array_equal(matrix @ solution % 2, rhs)
    with pytest.raises(ValueError, match="No GF"):
        PPM._solve_linear_system_gf2(matrix, np.array([[1], [0], [0], [0]]))
