from collections import defaultdict
from itertools import count
from typing import Dict, Iterable, List, Set, Tuple
from uuid import UUID

from epic.core.compilation.measurement_record import MeasurementRecordView
from epic.core.data_structure import (
    PauliChar,
    PauliEigenState,
    PhysicalQubit,
    QProgOperation,
    QuantumProgram,
    TannerEdge,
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

# An edge of a seed code: (coordinate of the check, coordinate of the bit).
_SeedEdge = Tuple[int, int]


class HGPExtraction(PrimitiveImplementation[ExtractSyndrome]):
    """Syndrome extraction for ``HGP`` codes that keeps the distance of the code.

    It uses one ancilla per check and the coordinates that ``HGP`` gives to its nodes.

    **Full codes** use the cardinal circuit [1] in its balanced form [2]. The X and Z
    checks are measured together in D1 + D2 layers of CNOTs per round, where D is the
    largest degree in the Tanner graph of a seed (rounded up to an even number). No
    circuit is shorter if some check of each seed has this weight. Any order of the
    CNOTs keeps the distance of these codes [3].

    **Reduced codes** have checks that spread over several columns (X) or rows (Z) of
    the grid, so the order matters. Here each X check visits its qubits one column at a
    time, and each Z check one row at a time. The distance d is kept because:

    - An undetected logical X error defines, for some codeword c of the first seed, a
      non-zero codeword w of the second one: w_b is the parity of the error on the
      qubits (a, b) with a in c. So w has weight at least d(h2) >= d.
    - A fault on the ancilla of an X check spreads to the columns still to be visited.
      On a complete column, the check acts as a row of h1, which is orthogonal to c. So
      only the unfinished column can contribute to w: each fault changes at most one
      bit of w, and d faults are needed. The same holds for Z with rows.

    [4] proves this for checks merged two by two, with a similar order. The layers are
    filled greedily, which is short but not always optimal.

    Other CSS Tanner graphs (merged codes during a logical measurement, for example) are
    accepted and follow the second rule, without a guarantee on the distance.

    References:
        [1] M. A. Tremblay, N. Delfosse and M. E. Beverland, "Constant-overhead quantum
            error correction with thin planar connectivity", Phys. Rev. Lett. 129,
            050504 (2022), arXiv:2109.14609.
        [2] M. Kang et al., "QUITS: A modular Qldpc code circUIT Simulator", Quantum 9,
            1931 (2025), arXiv:2504.02673.
        [3] A. G. Manes and J. Claes, "Distance-preserving stabilizer measurements in
            hypergraph product codes", Quantum 9, 1618 (2025), arXiv:2308.15520.
        [4] A. Pabla, Y.-X. Wang and Y. Hong, "Spatial overhead reduction for 2D
            hypergraph product codes" (2026), arXiv:2605.11318.
    """

    @staticmethod
    def _color_seed(edges: Iterable[_SeedEdge]) -> Tuple[Dict[_SeedEdge, int], int]:
        """Colour the edges of a bipartite graph with as many colours as its degree."""
        # partner[node][color] is the neighbour of the node through that color.
        partner: Dict[Tuple[str, int], Dict[int, Tuple[str, int]]] = defaultdict(dict)
        for check, bit in sorted(edges):
            u, v = ("check", check), ("bit", bit)
            free_u = next(c for c in count() if c not in partner[u])
            free_v = next(c for c in count() if c not in partner[v])
            # Free free_u at v, by swapping both colours on the path that starts there.
            path, node, color = [], v, free_u
            while color in partner[node]:
                path.append((node, partner[node][color], color))
                node = partner[node][color]
                color = free_u + free_v - color
            for a, b, color in path:
                partner[a].pop(color, None)
                partner[b].pop(color, None)
            for a, b, color in path:
                partner[a][free_u + free_v - color] = b
                partner[b][free_u + free_v - color] = a
            partner[u][free_u], partner[v][free_u] = v, u
        colors = {
            (node[1], neighbour[1]): color
            for node, neighbours in partner.items()
            if node[0] == "check"
            for color, neighbour in neighbours.items()
        }
        return colors, 1 + max(colors.values())

    @classmethod
    def _cardinal_layers(cls, edges: List[TannerEdge]) -> List[List[TannerEdge]] | None:
        """Layers of the balanced cardinal circuit, or None if this is not a full HGP."""
        nodes = {n for e in edges for n in (e.check_node, e.variable_node)}
        if len({n.coordinates and n.coordinates[2:] for n in nodes}) != 1 or any(
            n.coordinates is None or len(n.coordinates) < 2 for n in nodes
        ):
            return None

        # Each edge must be an edge of one seed times a node of the other one. It goes
        # from a check to a bit of that seed; for the second sector, the qubit has the
        # place of a check.
        seed_edges: Tuple[Set[_SeedEdge], Set[_SeedEdge]] = (set(), set())
        origin: Dict[TannerEdge, Tuple[int, _SeedEdge]] = {}
        for edge in edges:
            check, qubit = edge.check_node.coordinates, edge.variable_node.coordinates
            moved = [axis for axis in (0, 1) if check[axis] != qubit[axis]]
            if len(moved) != 1:
                return None
            axis = moved[0]
            is_x = edge.pauli_checked == PauliChar.X
            pair = (check[axis], qubit[axis])
            seed_edge = pair if is_x == (axis == 0) else pair[::-1]
            seed_edges[axis].add(seed_edge)
            origin[edge] = (axis, seed_edge)
        sides = [({c for c, _ in s}, {b for _, b in s}) for s in seed_edges]
        sizes = [len(checks | bits) for checks, bits in sides]
        if (
            any(not s or checks & bits for s, (checks, bits) in zip(seed_edges, sides))
            or len({n.coordinates for n in nodes}) != len(nodes)
            or len(nodes) != sizes[0] * sizes[1]
            or len(edges)
            != len(seed_edges[0]) * sizes[1] + len(seed_edges[1]) * sizes[0]
        ):
            return None

        # The colours of each seed are split in two halves. The X checks do the first
        # half of seed 1, then seed 2, then the second half of seed 1. The Z checks
        # swap the halves. Any X and Z checks that share two qubits then act on both of
        # them in the same order, so both are measured correctly.
        colorings = [cls._color_seed(s) for s in seed_edges]
        half = [(degree + 1) // 2 for _, degree in colorings]
        start = ((0, half[0] + 2 * half[1]), (half[0], half[0] + half[1]))
        layers: List[List[TannerEdge]] = [[] for _ in range(2 * sum(half))]
        for edge, (axis, seed_edge) in origin.items():
            part, position = divmod(colorings[axis][0][seed_edge], half[axis])
            if edge.pauli_checked == PauliChar.Z:
                part = 1 - part
            layers[start[axis][part] + position].append(edge)
        return [layer for layer in layers if layer]

    @staticmethod
    def _line(edge: TannerEdge) -> object:
        """Column of the qubit for an X check, row for a Z check."""
        coordinates = edge.variable_node.coordinates
        if coordinates is None:
            return edge.variable_node.id
        kept = 1 if edge.pauli_checked == PauliChar.X else 0
        return (coordinates[kept : kept + 1], coordinates[2:])

    @classmethod
    def _line_layers(
        cls, edges: List[TannerEdge], index: Dict[TannerNode, int]
    ) -> List[List[TannerEdge]]:
        """Fill the layers one by one; each check finishes a line before the next one.

        All the X checks on a qubit act before the Z checks on it, so that both are
        measured correctly.
        """
        lines: Dict[TannerNode, Dict[object, List[TannerEdge]]] = defaultdict(dict)
        checks_left: Dict[TannerNode, int] = defaultdict(int)
        x_left: Dict[TannerNode, int] = defaultdict(int)
        qubits_left: Dict[TannerNode, int] = defaultdict(int)
        for edge in edges:
            lines[edge.check_node].setdefault(cls._line(edge), []).append(edge)
            qubits_left[edge.check_node] += 1
            checks_left[edge.variable_node] += 1
            x_left[edge.variable_node] += edge.pauli_checked == PauliChar.X

        current: Dict[TannerNode, object] = {}
        layers: List[List[TannerEdge]] = []
        while lines:
            layer: List[TannerEdge] = []
            busy: Set[TannerNode] = set()
            # The checks with the most work left choose first.
            for check in sorted(lines, key=lambda c: (-qubits_left[c], index[c])):
                options = lines[check]
                if current.get(check) in options:
                    options = {current[check]: options[current[check]]}
                candidates = [
                    (-checks_left[edge.variable_node], index[edge.variable_node], edge)
                    for line in options.values()
                    for edge in line
                    if edge.variable_node not in busy
                    and (
                        edge.pauli_checked == PauliChar.X
                        or x_left[edge.variable_node] == 0
                    )
                ]
                if candidates:
                    edge = min(candidates, key=lambda c: c[:2])[2]
                    layer.append(edge)
                    busy.add(edge.variable_node)
            for edge in layer:
                check, line = edge.check_node, cls._line(edge)
                current[check] = line
                lines[check][line].remove(edge)
                if not lines[check][line]:
                    del lines[check][line]
                if not lines[check]:
                    del lines[check]
                qubits_left[check] -= 1
                checks_left[edge.variable_node] -= 1
                x_left[edge.variable_node] -= edge.pauli_checked == PauliChar.X
            layers.append(layer)
        return layers

    def compile(
        self,
        instruction: ExtractSyndrome,
        record: MeasurementRecordView,
        det_graph_port: DetectorGraphPort,
        parent_gadget_id: UUID,
    ) -> Tuple[QuantumProgram, List[Measurement], List[Detector], DetectorGraphPort]:
        target = instruction.target
        if instruction.ancilla_reset_state != PauliEigenState.Z_plus:
            raise ValueError(
                "HGPExtraction resets its ancillas in Z_plus, not in "
                f"{instruction.ancilla_reset_state}."
            )
        missing = target.check_nodes - instruction.physical_ancilla_qubits.keys()
        if missing:
            raise ValueError(
                f"HGPExtraction needs one ancilla per check: {len(missing)} missing."
            )
        for edge in target.edges:
            if edge.pauli_checked != edge.check_node.check_type or (
                edge.pauli_checked not in (PauliChar.X, PauliChar.Z)
            ):
                raise ValueError(
                    f"HGPExtraction needs a CSS Tanner graph, but {edge} is not X or Z."
                )

        node_to_qubit: Dict[TannerNode, PhysicalQubit] = {
            **{c: instruction.physical_ancilla_qubits[c] for c in target.check_nodes},
            **instruction.physical_data_qubits,
        }
        index = {node: qubit.integer_index for node, qubit in node_to_qubit.items()}
        # Tanner graphs are sets, with an order that changes from run to run.
        checks = sorted(target.check_nodes, key=index.__getitem__)
        edges = sorted(
            target.edges, key=lambda e: (index[e.check_node], index[e.variable_node])
        )
        layers = self._cardinal_layers(edges) or self._line_layers(edges, index)

        program = QuantumProgram(name=f"HGP_syndrome_extraction_{instruction.tag}")
        for qubit in node_to_qubit.values():
            program.add_qubit(qubit)
        tick = QProgOperation(
            name="tick", length=0, targets=list(node_to_qubit.values())
        )

        def gates(name: str, targets: Iterable[List[TannerNode]]) -> None:
            program.add_operations(
                QProgOperation(
                    name=name, length=1, targets=[node_to_qubit[n] for n in nodes]
                )
                for nodes in targets
            )

        x_checks = [[c] for c in checks if c.check_type == PauliChar.X]
        measurements: Dict[TannerNode, List[Measurement]] = {c: [] for c in checks}
        gates("RZ", [[c] for c in checks])
        for r in range(instruction.rounds):
            gates("H", x_checks)
            program.add_operation(tick)
            for layer in layers:
                gates(
                    "CX",
                    [
                        (
                            [e.check_node, e.variable_node]
                            if e.pauli_checked == PauliChar.X
                            else [e.variable_node, e.check_node]
                        )
                        for e in layer
                    ],
                )
                program.add_operation(tick)
            gates("H", x_checks)
            program.add_operation(tick)
            for check in checks:
                measurement = Measurement(
                    node_id=check.id,
                    parent_gadget_id=parent_gadget_id,
                    parent_primitive_id=instruction.id,
                    tag=f"{instruction.tag}_synd_{check.tag}_r{r}",
                )
                measurements[check].append(measurement)
                program.add_operation(
                    QProgOperation(
                        name="MRZ",
                        length=1,
                        targets=[node_to_qubit[check]],
                        measurement_id=measurement.id,
                    )
                )

        detectors: List[Detector] = []
        for check in checks:
            first = instruction._detector_round_zero(
                record,
                check,
                target.get_neighbourhood(check),  # type: ignore
                det_graph_port,
                measurements[check][0],
                tag=f"{instruction.tag}_det_{check.tag}_r0",
            )
            if first is not None:
                detectors.append(first)
            detectors += [
                Detector(
                    measurements=measurements[check][r - 1 : r + 1],
                    tag=f"{instruction.tag}_det_{check.tag}_r{r-1}_{r}",
                )
                for r in range(1, instruction.rounds)
            ]

        port = DetectorGraphPort()
        for node in target.check_nodes | target.variable_nodes:
            port[node] = QubitPortState(
                knowledge=NodeKnowledge.STABLE,
                connected_nodes=target.get_neighbourhood(node),
            )
        in_time_order = [m for group in zip(*measurements.values()) for m in group]
        return program, in_time_order, detectors, port
