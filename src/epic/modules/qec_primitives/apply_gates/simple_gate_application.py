from typing import List, Set, Tuple, Union, cast
from uuid import UUID
import warnings
from debug.warnings import EmptyInputWarning
from epic.core.compilation.measurement_record import MeasurementRecordView
from epic.core.data_structure import TannerNode, VariableNode, QuantumProgram, QProgOperation, node_sort_key
from epic.core.qec_object import Detector, Measurement, DetectorGraphPort, NodeKnowledge

from epic.core.qec_object.detector import QubitPortState
from epic.core.qec_primitives.interfaces import ApplyGate, PrimitiveImplementation


class SimpleGateApplication(PrimitiveImplementation[ApplyGate]):
    """Simple gate compilation that emits direct circuit instructions."""

    @staticmethod
    def _sanitize_target_nodes(
        target_nodes: Union[Set[TannerNode], Set[Tuple[TannerNode, ...]]],
    ) -> List[Tuple[VariableNode, ...]]:
        """Normalize targets to a sorted list of unique tuples and validate homogeneous tuple sizes."""
        if not target_nodes:
            warnings.warn(EmptyInputWarning())
            return []

        first = next(iter(target_nodes))

        if isinstance(first, tuple):
            sanitized_targets = set(
                cast(Tuple[VariableNode, ...], group) for group in target_nodes
            )

            tuple_lengths = {len(group) for group in sanitized_targets}
            if 0 in tuple_lengths:
                raise ValueError("target_nodes cannot contain empty tuples.")
            if len(tuple_lengths) != 1:
                raise ValueError(
                    "target_nodes must contain tuples with the same length."
                )

            return SimpleGateApplication._sorted_groups(sanitized_targets)

        if any(isinstance(item, tuple) for item in target_nodes):
            raise ValueError(
                "target_nodes must be either a set of VariableNode or a set of tuple[VariableNode, ...]."
            )

        return SimpleGateApplication._sorted_groups(
            {(cast(VariableNode, node),) for node in target_nodes}
        )

    @staticmethod
    def _sorted_groups(
        groups: Set[Tuple[VariableNode, ...]],
    ) -> List[Tuple[VariableNode, ...]]:
        # Sets of nodes iterate in a random (UUID-hash) order; sort for reproducible circuits.
        return sorted(groups, key=lambda group: tuple(node_sort_key(n) for n in group))

    def compile(
        self,
        instruction: ApplyGate,
        record: MeasurementRecordView,
        det_graph_port: DetectorGraphPort,
        parent_gadget_id: UUID,
    ) -> Tuple[QuantumProgram, List[Measurement], List[Detector], DetectorGraphPort]:

        if any(g in {"M", "MZ", "MX"} for g in instruction.gates):
            raise ValueError(
                "ApplyGate cannot compile measurement gates like M, MX, or MZ."
            )
        sanitized_targets = self._sanitize_target_nodes(instruction.target_nodes)

        if not sanitized_targets:
            return QuantumProgram(), [], [], DetectorGraphPort()
        if len(instruction.gates) == 0:
            new_dg_port = DetectorGraphPort()
            for n in sanitized_targets:
                for node in n:
                    new_dg_port[node] = QubitPortState(knowledge=NodeKnowledge.UNKNOWN)
            return QuantumProgram(), [], [], new_dg_port
        stim_instructions: List[str] = []
        new_dg_port = DetectorGraphPort()

        gate_to_knowledge = {
            "RZ": NodeKnowledge.RZ,
            "RX": NodeKnowledge.RX,
        }

        mem = {
            **instruction.physical_data_qubits,
            **instruction.physical_ancilla_qubits,
        }

        program = QuantumProgram(name=f"simple_gate_application_{instruction.tag}")
        qubits = dict()
        for t in sanitized_targets:
            for node in t:
                program.add_qubit(mem[node])

        for t in sanitized_targets:
            for node in t:
                if instruction.gates[-1] in gate_to_knowledge:
                    new_dg_port[node] = QubitPortState(
                        knowledge=gate_to_knowledge[instruction.gates[-1]]
                    )
                elif instruction.break_detector_graph:
                    new_dg_port[node] = QubitPortState(knowledge=NodeKnowledge.UNKNOWN)

        for gate in instruction.gates:
            program.add_operation(
                QProgOperation(
                    name=gate,
                    length=1,
                    targets=[mem[node] for t in sanitized_targets for node in t],
                )
            )

        return program, [], [], new_dg_port
