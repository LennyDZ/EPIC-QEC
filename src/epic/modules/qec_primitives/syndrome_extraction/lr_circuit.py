import contextlib
import io
import random
import tempfile
from typing import Dict, Iterator, List, Tuple
from uuid import UUID

import numpy as np
from lr_circuits import LRCode
from lr_circuits.utils.residual_utils import (
    sequential_evaluate_residual_dists_without_MP,
)

from epic.core.compilation.measurement_record import MeasurementRecordView
from epic.core.data_structure import (
    PauliEigenState,
    QProgOperation,
    QuantumProgram,
    TannerNode,
)
from epic.core.qec_object import (
    Detector,
    DetectorGraphPort,
    Measurement,
    NodeKnowledge,
    QubitPortState,
)
from epic.core.qec_primitives.interfaces import ExtractSyndrome, PrimitiveImplementation
from epic.core.reproducibility import is_reproducible

# Opcodes emitted by lr_circuits.construct_cnot_circuit, mapped to their stim-style equivalent.
_OPCODE_TO_GATE = {"R": "RZ", "M": "MZ", "H": "H", "CNOT": "CX"}

# BP+OSD search used to estimate the residual distance of each partial check
# (the settings of the package's documented workflow).
_RESIDUAL_ATTEMPTS = 100
_RESIDUAL_BPOSD_PARAMS = {
    "error_rate": 0.01,
    "bp_method": "ms",
    "max_iter": 200,
    "osd_method": "osd_cs",
    "osd_order": 3,
    "ms_scaling_factor": 0,
}
_RESIDUAL_MAX_WORKERS = 10
_RESIDUAL_BATCH_SIZE = 10
# Number of colour permutations sampled when choosing the CNOT order.
_MAX_COLOUR_PERMUTATIONS = 1000
# Seed for the package's random searches in reproducible mode.
_REPRODUCIBLE_SEED = 0


@contextlib.contextmanager
def _seeded_global_rngs(seed: int) -> Iterator[None]:
    """Seed Python's and NumPy's global RNGs for the block, then restore their state.

    lr_circuits draws from these global RNGs (colour-permutation sampling, random
    logicals in the BP+OSD search); restoring them leaves the caller's streams untouched.
    """
    python_state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _max_degree(block: np.ndarray) -> int:
    """Largest row or column weight of a 0/1 block, i.e. the number of colours of its
    bipartite (check, qubit) graph."""
    if block.size == 0:
        return 0
    return int(max(block.sum(axis=0).max(), block.sum(axis=1).max()))


def _lr_circuit_can_use_split(Hx: np.ndarray, Hz: np.ndarray, split: int) -> bool:
    """Whether lr_circuits builds a circuit for ``split`` without swapping the halves.

    Each half must be touched by both check types, and the left half of Hz needs at
    least two colours (construct_cnot_circuit's first block requires it).
    """
    left_x, right_x = _max_degree(Hx[:, :split]), _max_degree(Hx[:, split:])
    left_z, right_z = _max_degree(Hz[:, :split]), _max_degree(Hz[:, split:])
    return min(left_x, right_x, left_z, right_z) >= 1 and left_z >= 2


def _default_split(Hx: np.ndarray, Hz: np.ndarray) -> int:
    """Half of the data qubits on the left if lr_circuits can use that split, else the
    nearest split it can use.

    Columns follow node creation order, so for a merged Tanner graph (e.g. during a
    homological measurement) the halfway column can fall where one side is too thin.
    """
    num_data = Hx.shape[1]
    half = max(1, num_data // 2)
    for split in sorted(range(1, num_data), key=lambda s: (abs(s - half), s)):
        if _lr_circuit_can_use_split(Hx, Hz, split):
            return split
    raise ValueError(
        f"LRCircuit found no left/right split of the {num_data} data qubits that lr_circuits "
        "can use: each half must be touched by both X and Z checks, and the Z checks on the "
        "left half must need at least two CNOT colours."
    )


class LRCircuit(PrimitiveImplementation[ExtractSyndrome]):
    """Syndrome extraction using the LR-circuits package.

    This runs the package's LR-circuit workflow (edge colouring, residual distances,
    CNOT order), converts the generated bare circuit into a QuantumProgram, creates
    measurements from the generated ancilla measurements, and forms detectors following
    the same pattern as the RSC syndrome-extraction primitive.

    In reproducible mode (the default, see ``epic.core.reproducibility``) the package's
    random searches are seeded and the residual distances are estimated in this process,
    so compiling the same program twice gives the same circuit. With reproducible mode
    off, they run in a pool of worker processes: faster on large codes, but the chosen
    CNOT order may change between runs.

    Requires the ``lr-circuits`` package (``uv sync --group lr``).

    References:
        [1] Armands Strikis and Dan E. Browne and Michael E. Beverland (2026).
            High-performance syndrome extraction circuits for quantum codes
            https://arxiv.org/abs/2603.05481
    """

    # Number of data qubits (parity-check columns) on the left side. None: half of them,
    # or the nearest split lr_circuits can build a circuit for (see _default_split).
    split: int | None = None

    def compile(
        self,
        instruction: ExtractSyndrome,
        record: MeasurementRecordView,
        det_graph_port: DetectorGraphPort,
        parent_gadget_id: UUID,
    ) -> Tuple[QuantumProgram, List[Measurement], List[Detector], DetectorGraphPort]:

        target = instruction.target
        program = QuantumProgram(name=f"LR_syndrome_extraction_{instruction.tag}")
        if len(target.check_nodes) == 0:
            return program, [], [], DetectorGraphPort()

        if instruction.ancilla_reset_state != PauliEigenState.Z_plus:
            # The LR circuit resets every ancilla in Z and conjugates the X-check ancillas with H.
            raise ValueError(
                f"Unsupported ancilla reset state for LRCircuit: {instruction.ancilla_reset_state}"
            )

        pcm, var_nodes, check_nodes = target.parity_check_matrix

        num_vars = pcm.shape[1] // 2
        x_part = pcm[:, :num_vars]
        z_part = pcm[:, num_vars:]
        # CSS codes have no check acting with both X and Z on the same row (i.e. no Y checks).
        if x_part.multiply(z_part).count_nonzero() > 0:
            raise ValueError(
                "LRCircuit requires a CSS Tanner graph: some check nodes mix X and Z Pauli terms."
            )

        Hx = np.asarray(x_part.toarray(), dtype=int)
        Hz = np.asarray(z_part.toarray(), dtype=int)
        # Rows are shared across both halves; drop the all-zero rows introduced by the other Pauli type's checks.
        x_mask = Hx.any(axis=1)
        z_mask = Hz.any(axis=1)
        Hx = Hx[x_mask]
        Hz = Hz[z_mask]
        x_check_nodes = [node for node, keep in zip(check_nodes, x_mask) if keep]
        z_check_nodes = [node for node, keep in zip(check_nodes, z_mask) if keep]

        # Local, so that compiling one code never changes the split used for the next.
        split = self.split if self.split is not None else _default_split(Hx, Hz)
        circuit, data_columns = self._build_lr_circuit(
            Hx,
            Hz,
            split,
            instruction.rounds,
            save_name=f"epic_{instruction.tag or instruction.id}",
        )

        # Qubit index in the raw circuit: data qubits (in the circuit's column order),
        # then Z-check ancillas (rows of Hz), then X-check ancillas (rows of Hx).
        index_to_node: List[TannerNode] = [
            *(var_nodes[column] for column in data_columns),
            *z_check_nodes,
            *x_check_nodes,
        ]
        node_to_qubit = {
            **instruction.physical_data_qubits,
            **instruction.physical_ancilla_qubits,
        }

        for qubit in node_to_qubit.values():
            program.add_qubit(qubit)
        tick_on_all_qb = QProgOperation(
            name="tick", length=0, targets=list(node_to_qubit.values())
        )

        measurements_by_node: Dict[TannerNode, List[Measurement]] = {}
        measurements_ordered: List[Measurement] = []
        detectors: List[Detector] = []

        for instr in circuit:
            # instr is a string, first word is the operation, rest are the qubit indices
            parts = instr.split()
            if not parts:
                continue
            op, indices = parts[0], parts[1:]

            if op == "TICK":
                program.add_operation(tick_on_all_qb)
                continue

            nodes = [index_to_node[int(idx)] for idx in indices]
            qubits = [node_to_qubit[node] for node in nodes]
            gate = _OPCODE_TO_GATE[op]

            if op == "M":
                # Split simultaneous measurements so each ancilla gets its own Measurement record.
                for node, qubit in zip(nodes, qubits):
                    measurement = Measurement(
                        node_id=node.id,
                        parent_gadget_id=parent_gadget_id,
                        parent_primitive_id=instruction.id,
                        tag=f"{instruction.tag}_synd_{node.tag}_r{len(measurements_by_node.get(node, []))}",
                    )
                    program.add_operation(
                        QProgOperation(
                            name=gate,
                            length=1,
                            targets=[qubit],
                            measurement_id=measurement.id,
                        )
                    )
                    measurements_by_node.setdefault(node, []).append(measurement)
                    measurements_ordered.append(measurement)
            else:
                program.add_operation(
                    QProgOperation(name=gate, length=1, targets=qubits)
                )

        for check in check_nodes:
            # Initial round detector
            detector_zero = instruction._detector_round_zero(
                record,
                check,
                instruction.target.get_neighbourhood(check),  # type: ignore
                det_graph_port,
                measurements_by_node[check][0],
                tag=f"{instruction.tag}_det_{check.tag}_r0",
            )
            if detector_zero is not None:
                detectors.append(detector_zero)
            # Detectors between rounds
            for r in range(1, instruction.rounds):
                previous_measurement = measurements_by_node[check][r - 1]
                current_measurement = measurements_by_node[check][r]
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

    @staticmethod
    def _build_lr_circuit(
        Hx: np.ndarray, Hz: np.ndarray, split: int, rounds: int, save_name: str
    ) -> Tuple[List[str], List[int]]:
        """Run the LR-circuits workflow on ``Hx``/``Hz``.

        Returns the bare circuit as instruction strings, and for each data-qubit index
        of that circuit, the column of ``Hx``/``Hz`` it stands for.
        """
        reproducible = is_reproducible()
        code = LRCode(Hx, Hz, split, save_name)
        # lr_circuits writes intermediate colourings/residuals/CNOT orders to "output/..."
        # relative to the current working directory and prints its progress; keep both
        # out of the caller's way.
        with contextlib.ExitStack() as stack:
            scratch_dir = stack.enter_context(tempfile.TemporaryDirectory())
            stack.enter_context(contextlib.chdir(scratch_dir))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if reproducible:
                stack.enter_context(_seeded_global_rngs(_REPRODUCIBLE_SEED))

            code.LR_colouring(ancilla_optimised_colouring=False)
            code.find_LR_residuals()
            if reproducible:
                # LRCode.evaluate_residual_dists draws its random logicals in worker
                # processes, whose RNGs cannot be seeded from here. The sequential
                # version (same estimate, same result format) draws them from the
                # global NumPy RNG seeded above.
                code.x_res_dist_dict = sequential_evaluate_residual_dists_without_MP(
                    code.x_residuals, "X", code.Hz, code.Lz,
                    _RESIDUAL_ATTEMPTS, _RESIDUAL_BPOSD_PARAMS,
                )
                code.z_res_dist_dict = sequential_evaluate_residual_dists_without_MP(
                    code.z_residuals, "Z", code.Hx, code.Lx,
                    _RESIDUAL_ATTEMPTS, _RESIDUAL_BPOSD_PARAMS,
                )
            else:
                code.evaluate_residual_dists(
                    _RESIDUAL_ATTEMPTS,
                    _RESIDUAL_BPOSD_PARAMS,
                    max_workers=_RESIDUAL_MAX_WORKERS,
                    batch_size=_RESIDUAL_BATCH_SIZE,
                )
            # A single candidate order is kept, so the package's optional
            # filter_orders_with_extended_distance step could not change the choice.
            code.find_CNOT_orders(_MAX_COLOUR_PERMUTATIONS, number_of_orders=1)
            circuit = code.construct_circuit_simple(rounds=rounds)

        num_data = Hx.shape[1]
        if code.swap_sides:
            # LR_colouring swapped the left and right halves (code.Hx = [right | left]),
            # and the circuit indexes data qubits by the columns of the swapped matrices.
            original_split = num_data - code.split
            data_columns = [*range(original_split, num_data), *range(original_split)]
        else:
            data_columns = list(range(num_data))
        if not (
            np.array_equal(code.Hx, Hx[:, data_columns])
            and np.array_equal(code.Hz, Hz[:, data_columns])
        ):
            raise RuntimeError(
                "lr_circuits reordered the parity-check columns in an unexpected way."
            )
        return circuit, data_columns
