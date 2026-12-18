"""Reproducible mode: node ordering, qubit allocation, Stim export, and the opt-out."""

import numpy as np
import pytest

from epic.core.compilation.compiled_experiment import (
    _canonical_order,
    _canonical_targets,
)
from epic.core.compilation.quantum_memory import QuantumMemory
from epic.core.data_structure import PhysicalQubit, QProgOperation, VariableNode
from epic.core.reproducibility import is_reproducible, reproducible, sorted_nodes
from epic.modules.stabilizers_codes.css_code import CSSCode

H_STEANE = np.array(
    [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]],
    dtype=np.uint8,
)


def test_mode_defaults_on_and_can_be_switched_off():
    assert is_reproducible()
    with reproducible(False):
        assert not is_reproducible()
    assert is_reproducible()


def test_sorted_nodes_follows_creation_order_not_tags():
    # Identical tags (e.g. two patches with the same name): creation order still decides.
    nodes = [VariableNode(tag="same") for _ in range(50)]
    assert sorted_nodes(set(nodes)) == nodes


def test_sorted_nodes_is_a_no_op_when_mode_is_off():
    nodes = {VariableNode(tag=str(i)) for i in range(5)}
    with reproducible(False):
        assert sorted_nodes(nodes) is nodes


def test_parity_check_matrix_keeps_input_order():
    code = CSSCode.from_css_pcm(
        code_name="steane",
        hx=H_STEANE,
        hz=H_STEANE,
        logical_qubits=[([1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0])],
    )
    pcm, var_nodes, check_nodes = code.tanner_graph.parity_check_matrix
    assert [v.tag for v in var_nodes] == [f"v_{i}_steane" for i in range(7)]
    n = len(var_nodes)
    x_part = pcm[:, :n].toarray()
    assert (x_part[: len(H_STEANE)] == H_STEANE).all()  # X checks first, row by row


def test_lowest_index_first_after_freeing():
    memory = QuantumMemory(size_limit=5)
    first = memory.get_ancilla_qubits(5, requestor_id=None)
    assert [q.integer_index for q in first] == [0, 1, 2, 3, 4]
    memory._add_free([first[3], first[1]])
    assert [
        q.integer_index for q in memory.get_ancilla_qubits(2, requestor_id=None)
    ] == [1, 3]


def test_allocation_without_reproducible_mode_still_allocates_every_qubit():
    with reproducible(False):
        memory = QuantumMemory(size_limit=6)
        taken = memory.get_ancilla_qubits(6, requestor_id=None)
    assert sorted(q.integer_index for q in taken) == list(range(6))


def test_two_qubit_targets_with_repeated_qubits_are_left_alone():
    # CX 1 2 0 1 applies its pairs in sequence: reordering would change the circuit.
    assert _canonical_targets("CX", [1, 2, 0, 1]) == [1, 2, 0, 1]
    assert _canonical_targets("CX", [3, 4, 0, 1]) == [0, 1, 3, 4]
    assert _canonical_targets("CX", [1, 2, 3]) == [
        1,
        2,
        3,
    ]  # malformed: left for Stim to reject
    assert _canonical_targets("MZ", [5, 2]) == [5, 2]  # measurement order defines rec[]
    assert _canonical_targets("H", [5, 2, 9]) == [2, 5, 9]


def test_overlapping_same_time_operations_keep_their_order():
    q = PhysicalQubit(integer_index=0)
    reset = QProgOperation(name="RZ", length=0, targets=[q])
    hadamard = QProgOperation(name="H", length=1, targets=[q])
    ordered = _canonical_order([(reset, 0), (hadamard, 0)])
    assert [op.name for op, _ in ordered] == ["RZ", "H"]


def test_disjoint_same_time_operations_are_sorted():
    a, b = PhysicalQubit(integer_index=0), PhysicalQubit(integer_index=1)
    ops = [
        (QProgOperation(name="H", length=1, targets=[b]), 0),
        (QProgOperation(name="H", length=1, targets=[a]), 0),
    ]
    assert [op.targets[0].integer_index for op, _ in _canonical_order(ops)] == [0, 1]
