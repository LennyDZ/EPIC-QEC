from typing import List, Sequence, Set
import ldpc.mod2 as m2a
import numpy as np
from scipy.sparse import csr_matrix

from epic.core.data_structure.pauli import PauliString
from epic.core.data_structure.tanner_graph import TannerGraph
from epic.core.data_structure.tanner_node import TannerNode
from epic.core.language.qec_gadget import LogicGadget
from epic.core.qec_object.logical_operator import LogicalOperator


class PPM(LogicGadget):
    product_to_measure: PauliString

    @staticmethod
    def _solve_linear_system_gf2(matrix: csr_matrix, rhs: np.ndarray) -> np.ndarray:
        """
        Solve ``matrix @ x = rhs`` over GF(2), for each column of ``rhs``.

        1. Peeling, in linear time: a row with a single unknown fixes it. The unknown is
           moved to the right side, which can leave other rows with a single unknown.
        2. One Gaussian elimination for the rows and unknowns that are left.
        """
        rhs = rhs % 2
        solution = np.zeros((matrix.shape[1], rhs.shape[1]), dtype=rhs.dtype)
        unknowns_of_row = [set(row) for row in matrix.tolil().rows]
        rows_of_unknown = matrix.T.tolil().rows

        to_peel = [i for i, row in enumerate(unknowns_of_row) if len(row) == 1]
        while to_peel:
            row = to_peel.pop()
            if len(unknowns_of_row[row]) == 0:  # fixed by another row in the meantime
                continue
            (unknown,) = unknowns_of_row[row]
            solution[unknown] = rhs[row]
            for i in rows_of_unknown[unknown]:
                rhs[i] ^= solution[unknown]
                unknowns_of_row[i].remove(unknown)
                if len(unknowns_of_row[i]) == 1:
                    to_peel.append(i)

        # A row without unknowns is kept if its right side is 1: it has no solution.
        rows = [i for i, row in enumerate(unknowns_of_row) if row or rhs[i].any()]
        if len(rows) == 0:
            return solution
        unknowns = sorted(set().union(*unknowns_of_row))
        core = matrix[rows][:, unknowns].toarray()
        rref, _, _, pivot_cols = m2a.row_echelon(
            np.column_stack((core, rhs[rows])).astype(np.uint8), full=True
        )
        if any(col >= len(unknowns) for col in pivot_cols):
            raise ValueError("No GF(2) solution exists for the ancilla correction.")
        for row, col in enumerate(pivot_cols):
            solution[unknowns[col]] = rref[row, len(unknowns) :]

        return solution

    @staticmethod
    def _find_corrections(
        merged_code: TannerGraph,
        ancilla_system: TannerGraph,
        logical_operators: Sequence[LogicalOperator],
    ) -> List[Set[TannerNode]]:
        """
        Find the ancilla qubits whose readout corrects each logical operator.

        A logical operator can anticommute with some of the new checks. It survives the
        measurement once it is extended on ancilla qubits, such that the union of its
        support and these qubits is a logical operator of the merged code. The parity of
        their readout is then its correction.

        Each ancilla qubit touches an even number of new checks, so this only works if the
        operator violates an even number of them. If the number is odd, the operator
        anticommutes with the measured product and does not survive, but its product with
        another such operator does. One more violated check, the reference, then makes the
        number even. It must be the same for all these operators: it cancels out of their
        products, so a product has the right correction when each operator has its own.

        All operators give the same linear system with another right side, so they are
        solved together.

        Args:
            merged_code: Tanner graph of the codes and the ancilla system.
            ancilla_system: The ancilla qubits and the new checks.
            logical_operators: Operators of the type that is not measured (all X or all Z).

        Returns:
            One set of ancilla qubits per logical operator, in the same order.
        """
        types = {lop.logical_type for lop in logical_operators}
        if len(types) != 1:
            raise ValueError("The logical operators must all have the same type.")
        measurement_type = types.pop().dual()

        pcm, qubits, checks = merged_code.parity_check_matrix
        mid = len(qubits)
        h = pcm[:, :mid] if measurement_type == "X" else pcm[:, mid:]
        in_ancilla = np.array([q in ancilla_system.variable_nodes for q in qubits])
        ancilla_qubits = [q for q in qubits if q in ancilla_system.variable_nodes]

        # violated[i, j] = 1 if operator j anticommutes with check i
        supports = [set(lop.target_nodes) for lop in logical_operators]
        operators = np.array([[q in support for support in supports] for q in qubits])
        violated = (h @ operators.astype(int)) % 2

        reference = next(
            i
            for i, check in enumerate(checks)
            if check in ancilla_system.check_nodes
            and check.check_type == measurement_type
        )
        violated[reference] ^= violated.sum(axis=0) % 2

        solution = PPM._solve_linear_system_gf2(h[:, in_ancilla], violated)
        return [{ancilla_qubits[i] for i in np.flatnonzero(y)} for y in solution.T]
