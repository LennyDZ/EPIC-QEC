from typing import Dict, List, Set, Tuple
from uuid import UUID

from epic.core.compilation.measurement_record import (
    MeasurementRecordView,
)
from epic.core.data_structure import (
    PauliChar,
    CheckNode,
    PauliEigenState,
    TannerNode,
    VariableNode,
    QuantumProgram,
    QProgOperation,
)
from epic.core.qec_object import (
    Detector,
    Measurement,
    DetectorGraphPort,
    QubitPortState,
    NodeKnowledge,
)
from epic.core.qec_primitives.interfaces import ExtractSyndrome, PrimitiveImplementation

# Direction from a check to a data qubit: the signs of the coordinate differences.
Direction = Tuple[int, int]
N, S, E, W = (0, 1), (0, -1), (1, 0), (-1, 0)
NE, SE, NW, SW = (1, 1), (1, -1), (-1, 1), (-1, -1)

# Order in which a check of each type interacts with its data qubits, one per layer.
ROTATED_SCHEDULE: Dict[PauliChar, Tuple[Direction, ...]] = {
    PauliChar.Z: (SE, NE, SW, NW),
    PauliChar.X: (SE, SW, NE, NW),
}
UNROTATED_SCHEDULE: Dict[PauliChar, Tuple[Direction, ...]] = {
    PauliChar.Z: (W, S, N, E),
    PauliChar.X: (W, N, S, E),
}


class RSCSyndromeExtraction(PrimitiveImplementation[ExtractSyndrome]):
    """Syndrome extraction for surface codes, rotated or not, in four CNOT layers.

    The X and Z checks are measured together, so four layers are the minimum for checks
    of weight four. The schedule follows from the node coordinates: the data qubits are
    diagonal to their checks in the rotated code (NE, SE, NW, SW), and next to them along
    the axes in the unrotated one (N, S, E, W).

    In the unrotated code, 16 of the 24 x 24 pairs of orders give a valid circuit, and
    all of them keep the code distance. The one used here had the lowest logical error
    rate, summed over the X and Z memories, under uniform depolarizing noise.

    ``RepetitionCode`` has the layout of one row of the unrotated code, and is measured
    in two layers. Any other layout is rejected.
    """

    @staticmethod
    def _neighbours_by_direction(
        check: CheckNode, neighbours: Set[VariableNode]
    ) -> Dict[Direction, VariableNode]:
        """The data qubits of a check, by their direction from it."""
        by_direction: Dict[Direction, VariableNode] = {}
        for n in neighbours:
            if any(len(node.coordinates or ()) != 4 for node in (n, check)):
                raise ValueError(
                    "Nodes must have 4D coordinates (x, y, system_x, system_y) for "
                    "the surface code schedule."
                )
            # Between two patches, the position of the patches gives the direction.
            offset = [n.coordinates[i] - check.coordinates[i] for i in range(4)]
            dx, dy = (offset[axis + 2] or offset[axis] for axis in (0, 1))
            direction = ((dx > 0) - (dx < 0), (dy > 0) - (dy < 0))
            if direction in by_direction:
                raise ValueError(
                    f"Check {check.tag} has two data qubits in the direction "
                    f"{direction}: this is not the layout of a surface code."
                )
            by_direction[direction] = n
        return by_direction

    @staticmethod
    def _select_schedule(
        directions: Set[Direction],
    ) -> Dict[PauliChar, Tuple[Direction, ...]]:
        for schedule in (ROTATED_SCHEDULE, UNROTATED_SCHEDULE):
            if directions <= set(schedule[PauliChar.Z]):
                return schedule
        raise ValueError(
            "The data qubits must be either all diagonal to their checks (rotated "
            "surface code) or all along the axes (unrotated surface code)."
        )

    def compile(
        self,
        instruction: ExtractSyndrome,
        record: MeasurementRecordView,
        det_graph_port: DetectorGraphPort,
        parent_gadget_id: UUID,
    ) -> Tuple[QuantumProgram, List[Measurement], List[Detector], DetectorGraphPort]:

        check_nodes = instruction.target.check_nodes
        program = QuantumProgram(name=f"RSC_syndrome_extraction_{instruction.tag}")

        measurements: Dict[TannerNode, List[Measurement]] = {}
        measurements_ordered: List[Measurement] = []
        detectors: List[Detector] = []

        if len(check_nodes) == 0:
            return program, [], [], DetectorGraphPort()

        if len(check_nodes) > len(instruction.physical_ancilla_qubits):
            raise ValueError(f"""
                Not enough physical ancilla qubits provided for syndrome extraction.
                Required: {len(check_nodes)}, Provided: {len(instruction.physical_ancilla_qubits)}
                This schedule expect 1 ancilla per check node.
                """)

        checks_qubits = {
            check: instruction.physical_ancilla_qubits[check] for check in check_nodes
        }
        data_qubits = instruction.physical_data_qubits

        node_to_qubit = {**checks_qubits, **data_qubits}

        for q in node_to_qubit.values():
            program.add_qubit(q)
        tick_on_all_qb = QProgOperation(
            name="tick", length=0, targets=node_to_qubit.values()
        )

        # RESET ANCILLA

        reset_ancilla_instructions: List[QProgOperation] = []
        match instruction.ancilla_reset_state:
            case PauliEigenState.Z_plus:
                for check in check_nodes:
                    reset_ancilla_instructions.append(
                        QProgOperation(
                            name="RZ",
                            length=1,
                            targets=[node_to_qubit[check]],
                        )
                    )
            case PauliEigenState.X_plus:
                for check in check_nodes:
                    reset_ancilla_instructions.append(
                        QProgOperation(
                            name="RX",
                            length=1,
                            targets=[node_to_qubit[check]],
                        )
                    )
            case _:
                raise ValueError(
                    f"Unsupported ancilla reset state: {instruction.ancilla_reset_state}"
                )

        program.add_operations(reset_ancilla_instructions)

        # SYNDROME EXTRACTION CIRCUIT
        single_round_instructions: List[QProgOperation] = []
        node_measured = list(check_nodes)
        x_checks = [c for c in node_measured if c.check_type == PauliChar.X]

        neighbours = {}
        for check in node_measured:
            if check.check_type not in (PauliChar.X, PauliChar.Z):
                raise ValueError(
                    f"Unsupported check type: {check.check_type} in surface code"
                )
            neighbours[check] = self._neighbours_by_direction(
                check, instruction.target.get_neighbourhood(check)  # type: ignore
            )
        schedule = self._select_schedule(
            {d for by_d in neighbours.values() for d in by_d}
        )

        # (control, target) pairs of each layer.
        cnot_layers: List[List[Tuple[TannerNode, TannerNode]]] = [[], [], [], []]
        for check in node_measured:
            for layer, direction in zip(cnot_layers, schedule[check.check_type]):
                data = neighbours[check].get(direction)
                if data is None:
                    continue  # Check on the boundary
                is_x = check.check_type == PauliChar.X
                layer.append((check, data) if is_x else (data, check))

        single_round_instructions.append(tick_on_all_qb)
        for xc in x_checks:
            single_round_instructions.append(
                QProgOperation(
                    name="H",
                    length=1,
                    targets={node_to_qubit[xc]},
                )
            )
        single_round_instructions.append(tick_on_all_qb)
        for layer in cnot_layers:
            for con, tar in layer:
                single_round_instructions.append(
                    QProgOperation(
                        name="CX",
                        length=1,
                        targets=[node_to_qubit[con], node_to_qubit[tar]],
                    )
                )
            single_round_instructions.append(tick_on_all_qb)
        for xc in x_checks:
            single_round_instructions.append(
                QProgOperation(
                    name="H",
                    length=1,
                    targets=[node_to_qubit[xc]],
                )
            )
        single_round_instructions.append(tick_on_all_qb)

        for r in range(instruction.rounds):
            instr = single_round_instructions.copy()

            for m in node_measured:
                measurement = Measurement(
                    node_id=m.id,
                    parent_gadget_id=parent_gadget_id,
                    parent_primitive_id=instruction.id,
                    tag=f"{instruction.tag}_synd_{m.tag}_r{r}",
                )
                instr.append(
                    QProgOperation(
                        name="MRZ",
                        length=1,
                        targets=[node_to_qubit[m]],
                        measurement_id=measurement.id,
                    )
                )

                measurements.setdefault(m, []).append(measurement)
                measurements_ordered.append(measurement)
            program.add_operations(instr)

        for check in check_nodes:
            # Initial round detector
            detector_zero = instruction._detector_round_zero(
                record,
                check,
                instruction.target.get_neighbourhood(check),  # type: ignore
                det_graph_port,
                measurements[check][0],
                tag=f"{instruction.tag}_det_{check.tag}_r0",
            )
            if detector_zero is not None:
                detectors.append(detector_zero)
            # Detectors between rounds
            for r in range(1, instruction.rounds):
                previous_measurement = measurements[check][r - 1]
                current_measurement = measurements[check][r]
                detector = Detector(
                    measurements=[previous_measurement, current_measurement],
                    tag=f"{instruction.tag}_det_{check.tag}_r{r-1}_{r}",
                )
                detectors.append(detector)

        # Set next graph port state to STABLE for all nodes involved in the syndrome extraction
        new_graph_port = DetectorGraphPort()
        for node in instruction.target.check_nodes | instruction.target.variable_nodes:
            new_graph_port[node] = QubitPortState(
                knowledge=NodeKnowledge.STABLE,
                connected_nodes=instruction.target.get_neighbourhood(node),
            )

        return program, measurements_ordered, detectors, new_graph_port
