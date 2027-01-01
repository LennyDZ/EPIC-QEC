# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The correction that extends a logical operator onto the ancilla of a measurement."""

from epic import CheckNode, PauliChar, TannerEdge, TannerGraph, VariableNode
from epic.core.qec_object import LogicalOperator
from epic.modules.qec_gadgets.pauli_product_measurement.ppm import PPM


def test_correction_satisfies_the_checks_solved_first():
    """A check with one ancilla qubit fixes that qubit for all the other checks.

    The logical X on ``data`` violates the second of these Z checks:

        alone:  a0                 even, so a0 is not in the correction
        both:   data, a0, a1       violated, so exactly one of a0 and a1 is

    Only a1 satisfies both. Forgetting the first check gives a0 instead.
    """
    data, a0, a1 = (VariableNode(tag=tag) for tag in ("data", "a0", "a1"))
    alone, both = (CheckNode(tag=t, check_type=PauliChar.Z) for t in ("alone", "both"))
    edges = {
        TannerEdge(variable_node=v, check_node=c, pauli_checked=PauliChar.Z)
        for c, v in [(alone, a0), (both, data), (both, a0), (both, a1)]
    }
    merged = TannerGraph(
        variable_nodes={data, a0, a1}, check_nodes={alone, both}, edges=edges
    )
    ancilla = TannerGraph(variable_nodes={a0, a1})
    logical_x = LogicalOperator(logical_type=PauliChar.X, target_nodes=(data,))

    assert PPM._find_correction(merged, ancilla, [logical_x]) == {a1}
