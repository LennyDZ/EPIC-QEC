"""Bit-flip and phase-flip repetition codes."""

import pytest

from epic import PauliChar, RepetitionCode

X, Z = PauliChar.X, PauliChar.Z


@pytest.mark.parametrize("check_type", [X, Z])
@pytest.mark.parametrize("d", [2, 5])
def test_layout_and_logical_operators(d, check_type):
    code = RepetitionCode.from_distance(d, check_type, system_coordinate=(1, 2))
    assert (code.n, code.k, code.d) == (d, 1, d)

    # The check at 2i + 1 acts on the data qubits at 2i and 2i + 2.
    edges = {
        (e.check_node.coordinates, e.variable_node.coordinates, e.pauli_checked)
        for e in code.tanner_graph.edges
    }
    assert edges == {
        ((2 * i + 1, 0, 1, 2), (2 * j, 0, 1, 2), check_type)
        for i in range(d - 1)
        for j in (i, i + 1)
    }
    assert {c.check_type for c in code.tanner_graph.check_nodes} == {check_type}

    qubit = code.logical_qubits[0]
    weights = (qubit.logical_x.operator.weight, qubit.logical_z.operator.weight)
    assert weights == ((d, 1) if check_type == Z else (1, d))


def test_invalid_input():
    with pytest.raises(ValueError, match="distance >= 2"):
        RepetitionCode.from_distance(1)
    with pytest.raises(ValueError, match="type X or Z"):
        RepetitionCode.from_distance(3, PauliChar.Y)
