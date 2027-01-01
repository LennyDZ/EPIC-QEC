# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The correction that extends a logical operator onto the ancilla of a measurement."""

from epic import CheckNode, PauliChar, TannerEdge, TannerGraph, VariableNode
from epic.core.qec_object import LogicalOperator
from epic.modules.qec_gadgets.pauli_product_measurement.ppm import PPM

Z = PauliChar.Z


def test_correction_satisfies_the_checks_solved_first():
    """A check with one ancilla qubit fixes that qubit for all the other checks.

    The logical X on d1 and d2 violates the last two of these Z checks:

        c0: a0              satisfied, so a0 is not in the correction
        c1: d1, a0, a1      violated
        c2: d2, a1          violated, so a1 is in the correction

    Forgetting c0 and c2 when solving c1 would add a0.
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
    logical_x = LogicalOperator(logical_type=PauliChar.X, target_nodes=(d1, d2))

    assert PPM._find_correction(merged, ancilla, logical_x) == {a1}
