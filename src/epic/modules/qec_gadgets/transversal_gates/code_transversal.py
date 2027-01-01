from typing import Dict, List, Tuple
from uuid import UUID

from pydantic import Field

from epic.core.compilation.measurement_record import MeasurementRecordView
from epic.core.compilation.quantum_memory import QuantumMemory
from epic.core.data_structure import PauliChar, PhysicalQubit
from epic.core.data_structure.tanner_node import CheckNode
from epic.core.language import CodeGadget
from epic.core.qec_object import LogicalOperatorUpdate, Observable, StabilizerCode
from epic.core.qec_primitives.interfaces.apply_gate import ApplyGate
from epic.core.qec_primitives.interfaces.extract_syndrome import ExtractSyndrome
from epic.core.qec_primitives.interfaces.qec_primitive import QECPrimitive
from epic.core.reproducibility import sorted_nodes


class TransversalCNOT(CodeGadget):
    """Logical CNOT between every pair of logical qubits of two copies of a CSS code.

    ``targets`` is ``[control, target]``. Qubit j of the control patch controls a CNOT
    on qubit j of the target patch, then both patches go through ``objective_distance``
    rounds of syndrome extraction. Both must be built the same way: same checks and
    same logical operators, in the same order.
    """

    tag: str = Field(default="transversal_cnot", frozen=True)

    def compile(
        self,
        resolved_targets: List[StabilizerCode],
        record: MeasurementRecordView,
        quantum_memory: QuantumMemory,
        timestep: int,
        objective_distance: int,
    ) -> Tuple[
        Dict[UUID, LogicalOperatorUpdate],
        List[Observable],
        List[QECPrimitive],
        List[PhysicalQubit],
    ]:
        if len(resolved_targets) != 2:
            raise ValueError("TransversalCNOT needs two codes: [control, target].")
        control, target = resolved_targets
        control_pcm, control_qubits, control_checks = (
            control.tanner_graph.parity_check_matrix
        )
        target_pcm, target_qubits, target_checks = (
            target.tanner_graph.parity_check_matrix
        )
        if (
            control_pcm.shape != target_pcm.shape
            or (control_pcm != target_pcm).nnz > 0
            or len(control.logical_qubits) != len(target.logical_qubits)
        ):
            raise ValueError(
                f"TransversalCNOT needs two copies of one code, but {control.name} "
                f"and {target.name} have different checks or logical qubits."
            )

        # X spreads from control to target and Z from target to control. So X_c measured
        # after the gate is X_c X_t from before it, and Z_t is Z_c Z_t. The frame
        # corrections of the logical operators combine in the same way.
        partner = dict(zip(control_qubits, target_qubits))
        updates: Dict[UUID, LogicalOperatorUpdate] = {}
        for lq_c, lq_t in zip(control.logical_qubits, target.logical_qubits):
            for op_c, op_t in (
                (lq_c.logical_x, lq_t.logical_x),
                (lq_c.logical_z, lq_t.logical_z),
            ):
                if {partner[q] for q in op_c.target_nodes} != set(op_t.target_nodes):
                    raise ValueError(
                        f"TransversalCNOT needs the same logical operators on both "
                        f"codes, but {lq_c.name} and {lq_t.name} differ."
                    )
            updates[lq_c.logical_x.id] = LogicalOperatorUpdate(
                new_correction=set(lq_t.logical_x.frame_correction_history)
            )
            updates[lq_t.logical_z.id] = LogicalOperatorUpdate(
                new_correction=set(lq_c.logical_z.frame_correction_history)
            )

        detector_map: Dict[CheckNode, Tuple[CheckNode, ...]] = {}
        for check_c, check_t in zip(control_checks, target_checks):
            if check_c.check_type == PauliChar.X:
                detector_map[check_c] = (check_c, check_t)
                detector_map[check_t] = (check_t,)
            else:
                detector_map[check_c] = (check_c,)
                detector_map[check_t] = (check_c, check_t)

        both = control.tanner_graph | target.tanner_graph
        data_qubits = quantum_memory.node_allocation_snapshot(both.variable_nodes)
        ancillas = quantum_memory.get_ancilla_qubits(len(both.check_nodes), self.id)
        cnots = ApplyGate(
            target=both,
            target_nodes=set(partner.items()),  # type: ignore[arg-type]
            physical_data_qubits=data_qubits,
            physical_ancilla_qubits={},
            gates=["CNOT"],
            tag=f"transversal_cnot_{self.tag}",
        )
        syndrome = ExtractSyndrome(
            target=both,
            physical_data_qubits=data_qubits,
            physical_ancilla_qubits=dict(zip(sorted_nodes(both.check_nodes), ancillas)),  # type: ignore[arg-type]
            rounds=objective_distance,
            detector_graph_map=detector_map,
            tag=f"extract_syndrome_{self.tag}",
        )
        return updates, [], [cnots, syndrome], [*data_qubits.values(), *ancillas]
