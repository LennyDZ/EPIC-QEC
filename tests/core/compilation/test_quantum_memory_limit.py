from epic.core.compilation.quantum_memory import QuantumMemory


def test_size_limited_memory_free_qubits_are_existing_qubits():
    memory = QuantumMemory(size_limit=4)
    assert memory._free_qubits == memory._existing_qubits
    assert sorted(q.integer_index for q in memory._free_qubits) == [0, 1, 2, 3]


def test_ancillas_are_taken_lowest_index_first():
    memory = QuantumMemory(size_limit=6)
    assert [
        q.integer_index for q in memory.get_ancilla_qubits(3, requestor_id=None)
    ] == [0, 1, 2]
