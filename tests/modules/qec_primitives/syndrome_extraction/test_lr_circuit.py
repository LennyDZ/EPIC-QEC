import numpy as np
import pytest
import stim
from scipy.sparse import csr_matrix

pytest.importorskip("lr_circuits", reason="LRCircuit needs the lr-circuits package (uv sync --group lr)")

from epic import (
    AllocCode,
    FreeCode,
    HomologicalMeasurement,
    InitCode,
    PauliString,
    QECCompiler,
    QProgOperation,
    QuantumProgram,
    ReadoutCode,
    StimLikeNoiseModel,
)
from epic.core.compilation.measurement_record import MeasurementRecord
from epic.core.data_structure import CheckNode, PauliChar, PauliEigenState, TannerGraph
from epic.core.data_structure.physical_qubit import PhysicalQubit
from epic.core.qec_object import DetectorGraphPort
from epic.core.qec_primitives.interfaces import ExtractSyndrome
from epic.modules.qec_primitives.syndrome_extraction.lr_circuit import LRCircuit, _default_split
from epic.modules.stabilizers_codes.css_code import CSSCode
from epic.modules.stabilizers_codes.rotated_surface_code import RotatedSurfaceCode


def test_lr_circuit_builds_quantum_program_from_lr_code() -> None:
    hx = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=int)
    hz = np.array([[1, 1, 1, 1]], dtype=int)
    target = TannerGraph.from_pcm(csr_matrix(hx), csr_matrix(hz), code_name="lr_test")

    data_qubits = {
        node: PhysicalQubit(integer_index=i)
        for i, node in enumerate(sorted(target.variable_nodes, key=lambda n: n.tag))
    }
    ancilla_qubits = {
        node: PhysicalQubit(integer_index=len(data_qubits) + i)
        for i, node in enumerate(sorted(target.check_nodes, key=lambda n: n.tag))
    }

    instruction = ExtractSyndrome(
        target=target,
        rounds=1,
        physical_data_qubits=data_qubits,
        physical_ancilla_qubits=ancilla_qubits,
        tag="lr_test",
    )

    implementation = LRCircuit()
    program, measurements, detectors, new_graph_port = implementation.compile(
        instruction=instruction,
        record=MeasurementRecord().view(),
        det_graph_port=DetectorGraphPort(),
        parent_gadget_id=instruction.id,
    )

    # The default split is computed per compile, not stored on the implementation.
    assert implementation.split is None
    assert program.operations
    assert any(op.name == "MZ" for op, _ in program.operations)
    assert len(measurements) == len(target.check_nodes) * instruction.rounds
    assert len(detectors) >= 0
    assert all(node in new_graph_port for node in target.check_nodes | target.variable_nodes)



def _assert_cx_follow_tanner_edges(ordered_ops, instruction: ExtractSyndrome) -> None:
    """Every CX must connect a check node to a variable node that is one of its Tanner-graph neighbours,
    and each edge must get exactly one CX per round."""
    target = instruction.target
    node_to_qubit = {**instruction.physical_data_qubits, **instruction.physical_ancilla_qubits}
    qubit_to_node = {qubit.integer_index: node for node, qubit in node_to_qubit.items()}
    cx_ops = [op for op in ordered_ops if op.name == "CX"]
    assert cx_ops
    edge_counts = {}
    for op in cx_ops:
        qubits = [q.integer_index for q in op.targets]
        assert len(qubits) == 2
        control_node = qubit_to_node[qubits[0]]
        target_node = qubit_to_node[qubits[1]]
        check_node, var_node = (
            (control_node, target_node)
            if isinstance(control_node, CheckNode)
            else (target_node, control_node)
        )
        assert isinstance(check_node, CheckNode)
        assert not isinstance(var_node, CheckNode)
        assert var_node in target.get_neighbourhood(check_node)
        edge_counts[(check_node, var_node)] = edge_counts.get((check_node, var_node), 0) + 1
    assert set(edge_counts.values()) == {instruction.rounds}
    assert len(edge_counts) == sum(len(target.get_neighbourhood(c)) for c in target.check_nodes)


def _make_syndrome_extraction_instruction(target: TannerGraph, rounds: int, tag: str) -> ExtractSyndrome:
    data_qubits = {
        node: PhysicalQubit(integer_index=i)
        for i, node in enumerate(sorted(target.variable_nodes, key=lambda n: n.tag))
    }
    ancilla_qubits = {
        node: PhysicalQubit(integer_index=len(data_qubits) + i)
        for i, node in enumerate(sorted(target.check_nodes, key=lambda n: n.tag))
    }
    return ExtractSyndrome(
        target=target,
        rounds=rounds,
        physical_data_qubits=data_qubits,
        physical_ancilla_qubits=ancilla_qubits,
        tag=tag,
    )


def test_lr_circuit_is_coherent_for_rotated_surface_code_distance_3() -> None:
    code = RotatedSurfaceCode.from_distance(distance=3, code_name="rsc3")
    target = code.tanner_graph
    rounds = 2
    instruction = _make_syndrome_extraction_instruction(target, rounds=rounds, tag="rsc3")

    implementation = LRCircuit()
    program, _, _, _ = implementation.compile(
        instruction=instruction,
        record=MeasurementRecord().view(),
        det_graph_port=DetectorGraphPort(),
        parent_gadget_id=instruction.id,
    )

    node_to_qubit = {**instruction.physical_data_qubits, **instruction.physical_ancilla_qubits}

    ordered_ops = [op for op, _ in sorted(program.operations, key=lambda x: x[1])]

    _assert_cx_follow_tanner_edges(ordered_ops, instruction)

    # X-check ancillas must be Hadamard-conjugated around the CNOT layers (pipelined once between rounds).
    x_check_qubits = {
        node_to_qubit[node].integer_index
        for node in target.check_nodes
        if node.check_type == PauliChar.X
    }
    h_ops = [op for op in ordered_ops if op.name == "H"]
    assert h_ops
    for op in h_ops:
        assert {q.integer_index for q in op.targets} == x_check_qubits

    # Any CX touching an X-check qubit must be sandwiched between an earlier and a later H on that qubit.
    x_check_cx_indices = [
        i
        for i, op in enumerate(ordered_ops)
        if op.name == "CX"
        and x_check_qubits & {q.integer_index for q in op.targets}
    ]
    assert x_check_cx_indices
    h_indices = [i for i, op in enumerate(ordered_ops) if op.name == "H"]
    assert min(h_indices) < min(x_check_cx_indices)
    assert max(h_indices) > max(x_check_cx_indices)


def test_lr_circuit_maps_qubits_back_when_lr_circuits_swaps_sides() -> None:
    # With split 3, left Hz and right Hx are matchings, so LR_colouring swaps the two halves
    # and the circuit indexes data qubits in [right | left] column order.
    hx = np.array([[1, 0, 1, 1, 0, 0]], dtype=int)
    hz = np.array([[0, 1, 0, 0, 0, 1], [1, 0, 0, 1, 1, 0]], dtype=int)
    _, data_columns = LRCircuit._build_lr_circuit(hx, hz, split=3, rounds=1, save_name="swap")
    assert data_columns == [3, 4, 5, 0, 1, 2]

    target = TannerGraph.from_pcm(csr_matrix(hx), csr_matrix(hz), code_name="swap")
    instruction = _make_syndrome_extraction_instruction(target, rounds=2, tag="swap")
    # The default split never swaps (it has no usable split for this code), so set it explicitly.
    implementation = LRCircuit()
    implementation.split = 3
    program, _, _, _ = implementation.compile(
        instruction=instruction,
        record=MeasurementRecord().view(),
        det_graph_port=DetectorGraphPort(),
        parent_gadget_id=instruction.id,
    )
    ordered_ops = [op for op, _ in sorted(program.operations, key=lambda x: x[1])]
    _assert_cx_follow_tanner_edges(ordered_ops, instruction)


def test_lr_circuit_rejects_x_basis_ancilla_reset() -> None:
    code = RotatedSurfaceCode.from_distance(distance=3, code_name="rsc3")
    instruction = _make_syndrome_extraction_instruction(code.tanner_graph, rounds=1, tag="rsc3")
    instruction = instruction.model_copy(update={"ancilla_reset_state": PauliEigenState.X_plus})
    with pytest.raises(ValueError, match="ancilla reset state"):
        LRCircuit().compile(
            instruction=instruction,
            record=MeasurementRecord().view(),
            det_graph_port=DetectorGraphPort(),
            parent_gadget_id=instruction.id,
        )


H_STEANE = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
L_STEANE = [1, 1, 1, 0, 0, 0, 0]
LR_CONFIG = {
    "objective_distance": 3,
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.syndrome_extraction.lr_circuit.LRCircuit",
    },
}


def _steane_memory_circuit() -> stim.Circuit:
    # A fresh code each time, so every Tanner node gets a new id.
    code = CSSCode.from_css_pcm(code_name="steane", hx=H_STEANE, hz=H_STEANE, logical_qubits=[(L_STEANE, L_STEANE)])
    prog = [
        AllocCode(target_code=code, code_varname="patch", logical_qubits_varnames=["q"]),
        InitCode(targets=["patch"], initial_state=PauliEigenState.Z_plus, tag="init"),
        ReadoutCode(targets=["patch"], tag="ro"),
    ]
    ce = QECCompiler(LR_CONFIG).compile(prog)
    observable = next(o.tag for o in ce.observables if o.tag.startswith("readout_ro"))
    nm = StimLikeNoiseModel.from_stim_like_probabilities(
        after_clifford_depolarization=1e-3, after_reset_flip_probability=1e-3, before_measure_flip_probability=1e-3
    )
    return stim.Circuit(ce.to_stim_program([[observable]], nm))


def test_lr_circuit_steane_memory_is_deterministic_and_reproducible() -> None:
    circuits = [_steane_memory_circuit() for _ in range(3)]
    assert circuits[0].num_detectors > 0
    assert circuits[0].num_observables == 1
    circuits[0].detector_error_model(decompose_errors=False)  # raises on a non-deterministic detector
    assert len({str(c) for c in circuits}) == 1


def test_default_split_moves_off_halfway_when_lr_circuits_cannot_use_it() -> None:
    # Steane columns reordered so the first three are weight-1: at split 3 the left half of
    # Hz is a matching (one colour), which lr_circuits cannot build a circuit for.
    h = H_STEANE[:, [0, 1, 3, 2, 4, 5, 6]].astype(int)
    assert _default_split(h, h) == 4
    # Halfway is kept when it works.
    assert _default_split(H_STEANE.astype(int), H_STEANE.astype(int)) == 3
    with pytest.raises(ValueError, match="no left/right split"):
        _default_split(np.array([[1, 1]]), np.array([[1, 1]]))


def test_lr_circuit_compiles_homological_measurement_quantum_program() -> None:
    # A QuantumProgram with an MZZ homological measurement between two Steane patches. The
    # merged Tanner graph's halfway split is unusable by lr_circuits, so this also covers
    # the default-split fallback.
    def steane(name: str) -> CSSCode:
        return CSSCode.from_css_pcm(code_name=name, hx=H_STEANE, hz=H_STEANE, logical_qubits=[(L_STEANE, L_STEANE)])

    program = QuantumProgram(name="lr_homological_mzz")
    control = program.add_qubit(AllocCode(target_code=steane("control"), code_varname="control_patch", logical_qubits_varnames=["control"]))
    ancilla = program.add_qubit(AllocCode(target_code=steane("ancilla"), code_varname="ancilla_patch", logical_qubits_varnames=["ancilla"]))
    program.add_operations([
        QProgOperation(name="init_control", length=1, targets=[control],
                       implementation=InitCode(targets=["control_patch"], initial_state=PauliEigenState.Z_plus)),
        QProgOperation(name="init_ancilla", length=1, targets=[ancilla],
                       implementation=InitCode(targets=["ancilla_patch"], initial_state=PauliEigenState.Z_plus)),
        QProgOperation(name="MZZ", length=1, targets=[control, ancilla],
                       implementation=HomologicalMeasurement(targets=["control", "ancilla"],
                                                             product_to_measure=PauliString(string=(PauliChar.Z, PauliChar.Z)), tag="MZZ")),
        QProgOperation(name="readout_control", length=1, targets=[control], implementation=ReadoutCode(targets=["control_patch"], tag="control")),
        QProgOperation(name="readout_ancilla", length=1, targets=[ancilla], implementation=ReadoutCode(targets=["ancilla_patch"], tag="ancilla")),
        QProgOperation(name="free_control", length=0, targets=[control], implementation=FreeCode(code_varname="control_patch")),
        QProgOperation(name="free_ancilla", length=0, targets=[ancilla], implementation=FreeCode(code_varname="ancilla_patch")),
    ])

    compiled = QECCompiler(LR_CONFIG).compile(program)
    observables = [[o.tag] for o in compiled.observables if o.tag.startswith("readout_")]
    assert len(observables) == 2
    nm = StimLikeNoiseModel.from_stim_like_probabilities(
        after_clifford_depolarization=1e-3, after_reset_flip_probability=1e-3, before_measure_flip_probability=1e-3
    )
    circuit = stim.Circuit(compiled.to_stim_program(observables, nm))
    assert circuit.num_detectors > 0
    circuit.detector_error_model(decompose_errors=False)  # raises on a non-deterministic detector or observable
