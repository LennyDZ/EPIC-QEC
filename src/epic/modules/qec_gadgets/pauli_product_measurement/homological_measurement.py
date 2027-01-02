from typing import Any, Dict, List, Set, Tuple, cast
from uuid import UUID
from functools import reduce
from operator import or_

import sympy as sp
import xgi
import numpy as np
import ldpc.mod2 as m2a

from pydantic import Field

from epic.core.data_structure.physical_qubit import PhysicalQubit
from epic.core.compilation.quantum_memory import QuantumMemory
from epic.core.reproducibility import is_reproducible, sorted_nodes
from epic.core.data_structure import (
    PauliChar,
    VariableNode,
    TannerGraph,
    CheckNode,
    TannerEdge,
)
from epic.core.qec_object import (
    LogicalOperator,
    LogicalOperatorUpdate,
    LogicalQubit,
    Measurement,
    Observable,
    StabilizerCode,
)
from epic.core.qec_primitives.interfaces.apply_gate import ApplyGate
from epic.core.qec_primitives.interfaces.extract_syndrome import ExtractSyndrome
from epic.core.qec_primitives.interfaces.readout import Readout
from epic.modules.qec_gadgets.pauli_product_measurement.ppm import PPM
from epic.modules.stabilizers_codes.css_code import CSSCode


class HomologicalMeasurement(PPM):
    """
    Pauli product measurement on any qldpc code.

    Ref: DOI: 10.1103/PhysRevX.15.021088

    It measures the product of any number of logical operators, all X or all Z.

    The ancilla system is built with a random search (``delta0``, Algorithm 2 of
    the paper), so the gadget takes a ``seed``:

    - ``seed=<int>``: always use this seed. Different seeds give different (valid)
      ancilla systems, and the same seed gives the same one on every run.
    - ``seed=None`` (default): seed 0 in reproducible mode (the compiler default),
      fresh OS entropy when the compiler runs with ``{"reproducible": False}``.

    Example: ``HomologicalMeasurement(targets=["q0", "anc"], product_to_measure=..., seed=7)``.
    See docs/reproducibility.md.
    """

    tag: str = Field(default="homological_measurement", frozen=True)
    seed: int | None = Field(
        default=None,
        frozen=True,
        description=(
            "Seed for the random search of delta0. None: 0 in reproducible mode, "
            "fresh entropy otherwise."
        ),
    )

    def _rng(self) -> np.random.Generator:
        """Random generator for the ancilla-system search (see the class docstring)."""
        if self.seed is not None:
            return np.random.default_rng(self.seed)
        return np.random.default_rng(0 if is_reproducible() else None)

    @staticmethod
    def _greedy_to_cheeger_of_one(matrix: np.ndarray) -> np.ndarray:
        """
        Greedy Algorithm to add edges to achieve Cheeger constant of 1.
        Ref; Algorithm 1 in the paper

        Args:
            matrix: The input matrix an hypergraph adjacency matrix.

        Returns:
            The modified matrix with additional edges added to achieve a Cheeger constant of 1.
        """
        output_graph = matrix.copy()  # just to be safe
        xgi_graph = xgi.convert.from_incidence_matrix(output_graph.T, nodelabels=range(output_graph.shape[1]), edgelabels=range(output_graph.shape[0]))  # type: ignore

        def boundary_size(main_graph: xgi.Hypergraph, subset_nodes: tuple) -> float:
            count = 0
            for e in main_graph.edges.members():
                if len(e & set(subset_nodes)) == 1:
                    count += 1
            return count

        def cheeger_constant(graph: xgi.Hypergraph) -> Tuple[float, tuple]:
            subset = xgi.utils.powerset(graph.nodes, max_size=graph.num_nodes // 2)
            sparsest_cut = min(subset, key=lambda s: boundary_size(graph, s) / len(s))
            return boundary_size(graph, sparsest_cut) / len(sparsest_cut), sparsest_cut

        def min_deg_vertices(graph: xgi.Hypergraph, vertices: tuple) -> list:
            min_deg = min(graph.degree(v) for v in vertices)
            min_deg_vertices = [v for v in vertices if graph.degree(v) == min_deg]

            return min_deg_vertices

        cheeger_cst, sparsest_cut = cheeger_constant(xgi_graph)

        while cheeger_cst < 1:
            # Add an edge to it to increase cheeger:
            h_star = float("-inf")
            new_edge = None
            for v1 in min_deg_vertices(xgi_graph, sparsest_cut):
                for v2 in min_deg_vertices(
                    xgi_graph, tuple(set(xgi_graph.nodes) - set(sparsest_cut))
                ):
                    xgi_graph.add_edges_from({"tmp_edge": [v1, v2]})
                    new_cst, _ = cheeger_constant(xgi_graph)
                    if new_cst > h_star:
                        h_star = new_cst
                        new_edge = (v1, v2)
                    xgi_graph.remove_edges_from(["tmp_edge"])
            if new_edge is not None:
                xgi_graph.add_edge(new_edge, idx=xgi_graph.num_edges)
                cheeger_cst, sparsest_cut = cheeger_constant(xgi_graph)
            else:
                raise RuntimeError(
                    "Failed to find an edge to increase Cheeger constant."
                )

        im, nodes, edges = xgi.to_incidence_matrix(xgi_graph, index=True)

        node_to_row = {label: idx for idx, label in cast(Dict[int, int], nodes).items()}
        edge_to_col = {label: idx for idx, label in cast(Dict[int, int], edges).items()}

        original_node_labels = list(range(output_graph.shape[1]))
        original_edge_labels = list(range(output_graph.shape[0]))

        node_label_set = set(node_to_row)
        edge_label_set = set(edge_to_col)

        ordered_node_labels = original_node_labels + sorted(
            node_label_set - set(original_node_labels)
        )
        ordered_edge_labels = original_edge_labels + sorted(
            edge_label_set - set(original_edge_labels)
        )

        reordered = cast(Any, im).toarray()[
            [node_to_row[label] for label in ordered_node_labels],
            :,
        ][:, [edge_to_col[label] for label in ordered_edge_labels]]

        return reordered.T  # type: ignore

    @staticmethod
    def _random_search_for_low_weight_delta_zero(
        delta1: np.ndarray,
        H_d: np.ndarray,
        f0: np.ndarray,
        num_random_samples: int = 100,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """
        Random search algorithm to find a low-weight delta zero matrix.
        Ref; Algorithm 2 in the paper

        Args:
            delta1: The delta1 matrix.
            H_d: The H_d matrix.
            f0: The f0 matrix.
            num_random_samples: The number of random samples to try.
            rng: Random generator (from ``HomologicalMeasurement._rng``); defaults
                to a generator seeded with 0.

        Returns:
            The modified delta1 matrix with low-weight delta zero.
        """
        if rng is None:
            rng = np.random.default_rng(0)
        # V of Algorithm 2: its rows span {v^T f0 | v in ker(H_d^T)}. Such a v is a set of
        # dual checks that multiply to the identity on the codes. In the merged code they
        # multiply to the ancilla cycle v^T f0, so this cycle is a stabilizer whatever
        # delta0 is, and delta0 only has to add the cycles that are not in V.
        # V = 0 if the checks are independent.
        v_in_ker = m2a.nullspace(H_d.T).toarray()  # type: ignore
        mV, pivot_cols = (v_in_ker @ f0 % 2).astype(np.uint8), []
        if len(mV) > 0:  # ldpc 2 does not take a matrix without rows
            mV, _, _, pivot_cols = m2a.row_echelon(mV, full=True)

        # define W over GF(2) so that ker(W) = im(delta1)
        mW = m2a.nullspace(delta1.T).toarray()  # type: ignore
        if len(mW) == 0:  # the ancilla has no cycle
            return mW.astype(np.int8)

        if not np.allclose(mW @ delta1 % 2, 0):
            raise ValueError("mW @ delta1 % 2 != 0")

        # Normalize W (row echelon + zero row removal) before trying row-mixing.
        mW = m2a.row_echelon(mW, full=True)[0]
        mW = mW[~np.all(mW == 0, axis=1)]
        mW_base = mW.copy()

        # Row-mixing optimization: keep it only if it preserves ker(W) = im(delta1).
        mW_mixed = mW_base.copy()
        for row_index in range(mW_mixed.shape[0]):
            for pivot_row_index, pivot_col in enumerate(pivot_cols):
                if mW_mixed[row_index, pivot_col]:  # type: ignore
                    mW_mixed[row_index] = (mW_mixed[row_index] + mV[pivot_row_index]) % 2  # type: ignore

        mW_mixed = m2a.row_echelon(mW_mixed, full=True)[0]
        mW_mixed = mW_mixed[~np.all(mW_mixed == 0, axis=1)]

        if np.allclose(mW_mixed @ delta1 % 2, 0):
            mW = mW_mixed
        else:
            mW = mW_base

        if len(mW) == 0:  # every cycle is already a product of checks
            return mW.astype(np.int8)

        def rnd_invertible_matrix(rows, cols, max_attempts=100):
            for _ in range(max_attempts):
                m = rng.integers(0, 2, size=(rows, cols))
                if m2a.rank(m) == m.shape[0]:  # Check if the matrix is invertible
                    return m
            raise RuntimeError(
                "Failed to generate an invertible matrix after max_attempts"
            )

        delta0 = mW
        d0_row, d0_col = delta0.shape

        def _is_in_kernel(candidate: np.ndarray) -> bool:
            return not np.any((delta1.T @ candidate.T) % 2)

        for i in range(num_random_samples):
            mA = rnd_invertible_matrix(mW.shape[0], mW.shape[0])

            mB = rng.integers(0, 2, size=(mW.shape[0], mV.shape[0]))

            prod_1 = (mA @ mW) % 2
            prod_2 = (mB @ mV) % 2
            d0_max_row_w = max(np.sum(delta0, axis=1))
            if prod_2.any():
                cand = (prod_1 + prod_2) % 2
                if max(np.sum(cand, axis=1)) < d0_max_row_w and _is_in_kernel(cand):
                    delta0 = cand
            if max(np.sum(prod_1, axis=1)) < d0_max_row_w:
                if _is_in_kernel(prod_1):
                    delta0 = prod_1

        if np.any((delta1.T @ delta0.T) % 2):
            raise ValueError("Invalid delta0: not in kernel of delta1^T.")

        return delta0.astype(np.int8)  # type: ignore

    # @staticmethod
    # def _build_from_cellulation(
    #     delta1_star: np.ndarray, f0_star: np.ndarray, H_d: np.ndarray, max_cycle_weight: int = 10
    # ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    #     """
    #     Build the cone code from a cellulation
    #     """
    #     for row in delta1:
    #         new_rows = ...
    #         new_zero_row = np.zeros_like(row)
    #         d1 = ...
    #         f0 = ...

    #     d1 = HomologicalMeasurement._greedy_to_cheeger_of_one(d1)
    #     d0 = HomologicalMeasurement._random_search_for_low_weight_delta_zero(d1, H_d, f0)

    #     for row in d0:
    #         if np.sum(row) > limit:
    #             #Add new edges (rows of ∂1, along with
    #             # corresponding zero-columns of f0) within the
    #             # cycle defined by c to break it into smaller
    #             # cycles. This results in replacing the high
    #             # weight row c with multiple lower weight rows
    #             # corresponding to the new cycles.

    #     return d0, d1, f0

    @staticmethod
    def _build_cone_code(
        codes: Set[StabilizerCode],
        logical_operators: List[LogicalOperator],
        ptype: PauliChar,
        rng: np.random.Generator | None = None,
    ) -> Tuple[TannerGraph, Set[TannerEdge]]:
        """
        Build the cone code Tanner graph and the connecting edges.

        The cone code is a Tanner graph that includes the ancilla variable nodes and check nodes, as well as the edges connecting them to the original codes' Tanner graphs.

        # The comment section numbers refer to the steps in the paper's construction (algorithm 3)

        Args:
            codes: List of CSS codes involved in the measurement.
            logical_qubits: List of logical qubits corresponding to the codes.
            ptype: The type of Pauli operator being measured (X or Z).
        Returns:
            A tuple containing the ancilla Tanner graph and the connecting edges.
        """

        # Transform Tanner graph in PCM
        base_system: TannerGraph = reduce(or_, [code.tanner_graph for code in codes])
        indexed_var_nodes = {
            node: idx for idx, node in enumerate(sorted_nodes(base_system.variable_nodes))  # type: ignore
        }

        d_checks = [node for node in sorted_nodes(base_system.check_nodes) if node.check_type == ptype.dual()]  # type: ignore
        checks = [node for node in sorted_nodes(base_system.check_nodes) if node.check_type == ptype]  # type: ignore

        indexed_dual_check_nodes = {
            node: idx for idx, node in enumerate(d_checks)  # type: ignore
        }

        indexed_other_check_nodes = {
            node: idx for idx, node in enumerate(checks)  # type: ignore
        }

        h_d = np.zeros(
            (len(indexed_dual_check_nodes), len(indexed_var_nodes)), dtype=np.int8
        )
        h_o = np.zeros(
            (len(indexed_other_check_nodes), len(indexed_var_nodes)), dtype=np.int8
        )

        for e in base_system.edges:
            if e.check_node in indexed_dual_check_nodes:
                h_d[
                    indexed_dual_check_nodes[e.check_node],
                    indexed_var_nodes[e.variable_node],
                ] = 1
            elif e.check_node in indexed_other_check_nodes:
                h_o[
                    indexed_other_check_nodes[e.check_node],
                    indexed_var_nodes[e.variable_node],
                ] = 1

        nz = h_d.shape[0]
        n = len(base_system.variable_nodes)  # type: ignore

        # Build f1, f0* and delta1* by removing columns and rows according to eq.49
        # Support of the product: a qubit shared by two of the operators cancels out.
        idx_in_supp = set()
        for lop in logical_operators:
            for tn in lop.target_nodes:
                if tn in indexed_var_nodes:
                    idx_in_supp ^= {indexed_var_nodes[tn]}

        eq49_matrix = np.block([[h_d, np.eye(nz)], [np.eye(n), np.zeros((n, nz))]])

        # Remove columns among the first n that are not in the support
        cols_to_remove = [i for i in range(n) if i not in idx_in_supp]
        eq49_matrix = np.delete(eq49_matrix, cols_to_remove, axis=1)

        # Remove rows among the first m that are 0 in the first n columns
        rows_to_remove = []
        for i in range(len(indexed_dual_check_nodes)):
            if not any(eq49_matrix[i, j] for j in range(n - len(cols_to_remove))):
                rows_to_remove.append(i)
        eq49_matrix = np.delete(eq49_matrix, rows_to_remove, axis=0)

        # 1: Extract the f1, f0* and delta1* matrices
        support_width = len(idx_in_supp)
        surviving_check_rows = len(indexed_dual_check_nodes) - len(rows_to_remove)
        f1 = eq49_matrix[-n:, :support_width]
        f0_star_T = eq49_matrix[:surviving_check_rows, support_width:]
        f0_star = f0_star_T.T
        delta1_star = eq49_matrix[:surviving_check_rows, :support_width]

        # 2: algorithm 1
        delta1 = HomologicalMeasurement._greedy_to_cheeger_of_one(delta1_star)

        # 3: add zeros columns to f0* to match the dimensions of the cone code
        # delta1 has shape (new_num_checks, support_width); the Cheeger algorithm
        # may have added extra checks (rows) beyond delta1_star.shape[0], each of
        # which corresponds to a new ancilla variable node (column of f0).
        h, w = delta1.shape
        num_new_cols = h - delta1_star.shape[0]

        f0 = np.hstack([f0_star, np.zeros((f0_star.shape[0], num_new_cols))])

        # 4
        delta0 = HomologicalMeasurement._random_search_for_low_weight_delta_zero(
            delta1, h_d, f0, rng=rng
        )

        # 8 - 18: Cellulation if sparsity not good enough
        # if bad_sparsity:
        #     delta1, delta0, f0 = HomologicalMeasurement._build_from_cellulation(
        #         delta1_star, f0_star
        #     )

        # Format back to Tanner graph objects.
        # If all existing nodes carry 4D coordinates (x, y, sys_x, sys_y), assign the
        # ancilla nodes to a new system row so the TannerGraphVisualizer 4D layout keeps
        # each sub-system in its own subplot.
        _all_existing = list(base_system.variable_nodes) + list(base_system.check_nodes)
        _coord_dims = {
            len(n.coordinates) for n in _all_existing if n.coordinates is not None
        }
        if len(_coord_dims) == 1 and next(iter(_coord_dims)) == 4:
            _existing_systems = {
                (n.coordinates[2], n.coordinates[3])
                for n in _all_existing
                if n.coordinates is not None
            }
            _anc_sys = (0, max(s[1] for s in _existing_systems) + 1)
            _anc_coords_var: list[tuple[int, ...] | None] = [
                (i, 0) + _anc_sys for i in range(f0.shape[1])
            ]
            _anc_coords_c: list[tuple[int, ...] | None] = [
                (i, -1) + _anc_sys for i in range(delta1.shape[1])
            ]
            _anc_coords_dc: list[tuple[int, ...] | None] = [
                (i, 1) + _anc_sys for i in range(delta0.shape[0])
            ]
        else:
            _anc_coords_var = [None] * f0.shape[1]
            _anc_coords_c = [None] * delta1.shape[1]
            _anc_coords_dc = [None] * delta0.shape[0]

        # f0 columns correspond to new nodes
        new_var_nodes = [
            VariableNode(tag=f"av_{i}", coordinates=_anc_coords_var[i])
            for i in range(f0.shape[1])
        ]
        # new checks of the ptype to measure are rows of delta1.T (or f1 transpose)
        new_c_nodes = [
            CheckNode(
                tag=f"asc{ptype.value}_{i}",
                check_type=ptype,
                coordinates=_anc_coords_c[i],
            )
            for i in range(delta1.shape[1])
        ]
        # new checks of the dual type are rows of delta0
        new_dual_c_nodes = [
            CheckNode(
                tag=f"ascd_{ptype.dual().value}_{i}",
                check_type=ptype.dual(),
                coordinates=_anc_coords_dc[i],
            )
            for i in range(delta0.shape[0])
        ]

        # edges in the ancilla system are given by delta1.T and delta0
        ancilla_edges = set()
        for row, col in np.argwhere(delta1.T == 1):
            ancilla_edges.add(
                TannerEdge(
                    variable_node=new_var_nodes[col],
                    check_node=new_c_nodes[row],
                    pauli_checked=ptype,
                )
            )
        for row, col in np.argwhere(delta0 == 1):
            ancilla_edges.add(
                TannerEdge(
                    variable_node=new_var_nodes[col],
                    check_node=new_dual_c_nodes[row],
                    pauli_checked=ptype.dual(),
                )
            )
        ancilla_system = TannerGraph(
            variable_nodes=set(new_var_nodes),
            check_nodes=set(new_c_nodes) | set(new_dual_c_nodes),
            edges=ancilla_edges,
        )

        # edges connecting existing tanner to ancilla system are given by f0 and f1.T
        connecting_edges = set()
        for row, col in np.argwhere(f1.T == 1):
            connecting_edges.add(
                TannerEdge(
                    variable_node=next(k for k, v in indexed_var_nodes.items() if v == col),  # type: ignore
                    check_node=new_c_nodes[row],  # type: ignore
                    pauli_checked=ptype,
                )
            )
        for row, col in np.argwhere(f0 == 1):
            connecting_edges.add(
                TannerEdge(
                    variable_node=new_var_nodes[col],  # type: ignore
                    check_node=next(k for k, v in indexed_dual_check_nodes.items() if v == row),  # type: ignore
                    pauli_checked=ptype.dual(),
                )
            )

        return ancilla_system, connecting_edges

    def compile(
        self,
        resolved_targets: List[Tuple[LogicalQubit, StabilizerCode]],
        record,
        quantum_memory: QuantumMemory,
        timestep,
        objective_distance: int,
    ):

        codes = [code for _, code in resolved_targets]
        logical_qubits = [lq for lq, _ in resolved_targets]
        qubits_used: List[PhysicalQubit] = []

        if not all(isinstance(c, CSSCode) for c in codes):
            raise ValueError("All target codes must be CSS codes.")

        if self.product_to_measure.weight != len(resolved_targets):
            raise ValueError(
                "The weight of the product to measure must match the number of targets."
            )

        # For now only allow product of Xs or product of Zs. No mixed products.
        ptype = self.product_to_measure.string[0]
        if not all(p == ptype for p in self.product_to_measure.string):
            raise ValueError(
                "All factors in the product to measure must be the same Pauli type."
            )

        lop_involved = [
            lq.logical_x if ptype == PauliChar.X else lq.logical_z
            for lq in logical_qubits
        ]

        ancilla_system, connecting_edges = self._build_cone_code(
            codes, lop_involved, ptype, rng=self._rng()  # type: ignore
        )

        cone_system = ancilla_system.connect_to(
            reduce(or_, [code.tanner_graph for code in codes]), connecting_edges
        )

        qubits_for_ancilla_system = quantum_memory.get_ancilla_qubits(
            n=len(ancilla_system.variable_nodes), requestor_id=self.id
        )
        qubits_used.extend(qubits_for_ancilla_system)

        ancilla_sys_data_qubits = {
            v: q
            for v, q in zip(sorted_nodes(ancilla_system.variable_nodes), qubits_for_ancilla_system)
        }

        qubits_for_merged_system_checks = quantum_memory.get_ancilla_qubits(
            n=len(cone_system.check_nodes), requestor_id=self.id
        )
        qubits_used.extend(qubits_for_merged_system_checks)

        checks_qubits = {
            c: q
            for c, q in zip(sorted_nodes(cone_system.check_nodes), qubits_for_merged_system_checks)
        }

        init_ancilla = ApplyGate(
            target=ancilla_system,
            target_nodes=ancilla_system.variable_nodes,  # type: ignore
            physical_data_qubits=ancilla_sys_data_qubits,
            physical_ancilla_qubits=checks_qubits,  # type: ignore
            gates=(
                ["RX"] if ptype == PauliChar.Z else ["RZ"]
            ),  # Init in dual of the merge type.
            tag=f"hm_init_ancilla_{self.tag or 'untagged'}",
        )

        # Steps 2 and 3 of the paper's protocol (Sec. III): measure once the new ptype
        # checks, whose product is the outcome, and all the dual checks, which the merge
        # extends. The codes' own ptype checks do not change and wait for step 4.
        # Step 4 (cone_syndrome) repeats all the checks: the outcome is then measured
        # objective_distance + 1 times, which helps when measurements are noisy.
        ptype_anc_syd = ExtractSyndrome(
            target=TannerGraph(
                variable_nodes=cone_system.variable_nodes,
                check_nodes=set(
                    [c for c in ancilla_system.check_nodes if c.check_type == ptype]
                    + [
                        c
                        for c in cone_system.check_nodes
                        if c.check_type == ptype.dual()
                    ]
                ),
                edges={
                    e
                    for e in cone_system.edges
                    if e.check_node in ancilla_system.check_nodes
                    and e.check_node.check_type == ptype
                }
                | {
                    e
                    for e in cone_system.edges
                    if e.check_node.check_type == ptype.dual()
                },
            ),  # type: ignore
            rounds=1,
            physical_data_qubits=quantum_memory.node_allocation_snapshot(
                cone_system.variable_nodes  # type: ignore
            )
            | ancilla_sys_data_qubits,
            physical_ancilla_qubits=checks_qubits,  # type: ignore
            tag=f"hm_1st_syndrome_{self.tag}",
        )

        cone_syndrome = ExtractSyndrome(
            target=cone_system,
            rounds=objective_distance,
            physical_data_qubits=quantum_memory.node_allocation_snapshot(
                cone_system.variable_nodes  # type: ignore
            )
            | ancilla_sys_data_qubits,
            physical_ancilla_qubits=checks_qubits,  # type: ignore
            tag=f"hm_syndrome_{self.tag}",
        )

        qubits_used.extend(
            quantum_memory.node_allocation_snapshot(cone_system.variable_nodes).values()
        )

        ancilla_readout = Readout(
            target=ancilla_system,
            physical_data_qubits=ancilla_sys_data_qubits,
            physical_ancilla_qubits={k: v for k, v in checks_qubits.items() if isinstance(k, CheckNode) and k in ancilla_system.check_nodes},  # type: ignore
            readout_basis=ptype.dual(),
            tag=f"hm_ancilla_{self.tag}",
        )

        split_syndrome = [
            ExtractSyndrome(
                target=code.tanner_graph,
                rounds=objective_distance,
                tag=f"hm_split_syndrome_{code.name}",
                physical_data_qubits=quantum_memory.node_allocation_snapshot(
                    code.tanner_graph.variable_nodes  # type: ignore
                ),
                physical_ancilla_qubits=checks_qubits,  # type: ignore
            )
            for code in codes
        ]

        primitives = [
            init_ancilla,
            ptype_anc_syd,
            cone_syndrome,
            ancilla_readout,
        ] + split_syndrome

        observable = [
            Observable(
                logical_operators_involved=lop_involved,
                measurements={
                    Measurement(
                        n.id,
                        parent_gadget_id=self.id,
                        parent_primitive_id=ptype_anc_syd.id,
                    )
                    for n in ancilla_system.check_nodes
                    if n.check_type == ptype  # type: ignore
                },
                tag=f"hm_PP_{self.tag}",
            )
        ]

        # The logical operators of the other type each need their own correction. This
        # includes logical qubits that are not measured: they can cross the product too.
        dual_lops = [
            lq.logical_z if ptype == PauliChar.X else lq.logical_x
            for lq in {q.id: q for code in codes for q in code.logical_qubits}.values()
        ]
        corrections = self._find_corrections(cone_system, ancilla_system, dual_lops)
        lop_updates = {
            lop.id: LogicalOperatorUpdate(
                new_correction={
                    Measurement(
                        n.id,
                        parent_gadget_id=self.id,
                        parent_primitive_id=ancilla_readout.id,
                    )
                    for n in correction
                },
            )
            for lop, correction in zip(dual_lops, corrections)
        }

        return (
            lop_updates,
            observable,
            primitives,
            qubits_used,
        )
