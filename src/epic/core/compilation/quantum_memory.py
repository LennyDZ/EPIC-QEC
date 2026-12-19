import heapq
from collections.abc import Iterable, Sequence
from types import MappingProxyType
from typing import Set
from uuid import UUID

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from ..data_structure import VariableNode, PhysicalQubit
from ..reproducibility import is_reproducible


class QuantumMemory(BaseModel):
    """Track slot allocation for physical qubits during compilation."""

    size_limit: int = Field(
        description="Total number of qubits in the quantum memory. -1 indicates unbounded memory that can grow as needed.",
        default=-1,
    )
    size: int = Field(
        description="Current number of qubits in the quantum memory. -1 indicates unbounded memory that can grow as needed.",
        default=0,
    )

    @model_validator(mode="after")
    def validate_size(self):
        if self.size_limit == -1:
            return self
        self.size = self.size_limit
        # Same objects in both pools: PhysicalQubit equality is by UUID.
        qubits = [PhysicalQubit(integer_index=i) for i in range(self.size_limit)]
        self._create_qubits(qubits)
        return self

    _existing_qubits: set[PhysicalQubit] = PrivateAttr(default_factory=set)
    _free_qubits: set[PhysicalQubit] = PrivateAttr(default_factory=set)

    _node_allocation: dict[VariableNode, PhysicalQubit] = PrivateAttr(
        default_factory=dict
    )
    _physical_qubit_allocation: dict[PhysicalQubit, VariableNode] = PrivateAttr(
        default_factory=dict
    )

    _qubits_locked: dict[PhysicalQubit, UUID] = PrivateAttr(default_factory=dict)

    # Free pool: the set gives O(1) membership/add/remove. In reproducible mode a
    # lazy min-heap of indices also gives the lowest free index in O(log n);
    # entries for qubits that were taken in the meantime are skipped on pop.
    _qubit_by_index: dict[int, PhysicalQubit] = PrivateAttr(default_factory=dict)
    _free_heap: list[int] = PrivateAttr(default_factory=list)

    def _create_qubits(self, qubits: Iterable[PhysicalQubit]) -> None:
        """Register new physical qubits as existing and free."""
        qubits = list(qubits)
        self._existing_qubits.update(qubits)
        for q in qubits:
            self._qubit_by_index[q.integer_index] = q
        self._add_free(qubits)

    def _add_free(self, qubits: Iterable[PhysicalQubit]) -> None:
        """Return qubits to the free pool."""
        for q in qubits:
            self._free_qubits.add(q)
            if is_reproducible():
                heapq.heappush(self._free_heap, q.integer_index)

    @property
    def slots(self) -> tuple[PhysicalQubit, ...]:
        """Return all slot indices that have been created so far."""
        return tuple(self._existing_qubits)

    @property
    def free_slots(self) -> tuple[PhysicalQubit, ...]:
        """Return the currently unallocated physical qubits."""
        return tuple(self._free_qubits)

    def node_allocation_snapshot(
        self, subset_keys: Set[VariableNode]
    ) -> MappingProxyType[VariableNode, PhysicalQubit]:
        """Return a snapshot of the current data qubits allocation for the requested subset of variable nodes."""

        subset = {
            k: self._node_allocation[k]
            for k in subset_keys
            if k in self._node_allocation
        }

        return MappingProxyType(subset)

    def is_allocated(self, variable_node: VariableNode) -> bool:
        """Return whether a variable node currently has a slot assignment."""
        return variable_node in self._node_allocation

    def get_physical_qubit(self, variable_node: VariableNode) -> PhysicalQubit:
        """Return the physical qubit assigned to a data node."""
        return self._node_allocation[variable_node]

    def swap_data_qubits(
        self, first: VariableNode, second: VariableNode
    ) -> None:
        """Swap the physical assignments of two allocated data nodes."""
        if first not in self._node_allocation:
            raise RuntimeError(
                f"Tried to swap data node {first.tag} that is not currently allocated."
            )
        if second not in self._node_allocation:
            raise RuntimeError(
                f"Tried to swap data node {second.tag} that is not currently allocated."
            )

        self._node_allocation[first], self._node_allocation[second] = (
            self._node_allocation[second],
            self._node_allocation[first],
        )

    def _pop_free_qubit(self) -> PhysicalQubit:
        """Take a free qubit.

        Reproducible mode: the lowest free index, O(log n) amortized via the heap.
        Otherwise: any free qubit, O(1) (``set.pop``, order depends on hashing).
        """
        if not is_reproducible():
            return self._free_qubits.pop()
        if not self._free_qubits:
            raise RuntimeError("No free physical qubit left.")

        # The heap can disagree with the set in two ways, both caused by
        # switching reproducible mode off and on again on the same memory:
        # - a heap entry whose qubit is no longer free (it was taken with
        #   set.pop() in fast mode): we skip it;
        # - a free qubit with no heap entry (it was freed in fast mode, where
        #   nothing is pushed): if the heap runs out before we find a free
        #   qubit, we rebuild it from the set.
        # After a rebuild every free qubit is in the heap, so the loop ends.
        while True:
            if not self._free_heap:
                self._free_heap = sorted(q.integer_index for q in self._free_qubits)
            qubit = self._qubit_by_index[heapq.heappop(self._free_heap)]
            if qubit in self._free_qubits:
                self._free_qubits.remove(qubit)
                return qubit

    def allocate_qubits_to_node(
        self, nodes: VariableNode | Sequence[VariableNode]
    ) -> list[PhysicalQubit]:
        """Allocate one or more qubits to data nodes and return their assigned slots."""

        if isinstance(nodes, VariableNode):
            nodes = [nodes]

        if len(self._free_qubits) < len(nodes):
            if self.size_limit != -1:
                raise RuntimeError(
                    f"Not enough free qubits to allocate {len(nodes)} qubits. Only {len(self._free_qubits)} free qubits available."
                )
            new_slots = len(nodes) - len(self._free_qubits)
            new_qubits = [PhysicalQubit(integer_index=i) for i in range(self.size, self.size + new_slots)]
            self._create_qubits(new_qubits)
            self.size += new_slots

        for qid in nodes:
            slot = self._pop_free_qubit()
            self._node_allocation[qid] = slot
            self._physical_qubit_allocation[slot] = qid
        return [self._node_allocation[qid] for qid in nodes]

    def free_nodes(self, nodes: VariableNode | Sequence[VariableNode]) -> None:
        """Release one or more qubits and return their slots to the free pool."""
        if isinstance(nodes, VariableNode):
            nodes = [nodes]
        for qid in nodes:
            if qid not in self._node_allocation:
                raise RuntimeError(
                    f"Tried to free a data node {qid.tag} that is not currently allocated."
                )
            pqb = self._node_allocation.pop(qid)
            self._physical_qubit_allocation.pop(pqb)
            self._add_free([pqb])
        return None

    def get_ancilla_qubits(self, n: int, requestor_id: UUID) -> list[PhysicalQubit]:
        """Lock n ancilla qubits for ancilla use by a specific compiler pass."""
        if len(self._free_qubits) < n:
            if self.size_limit == -1:
                new_slots = n - len(self._free_qubits)
                new_qubits = [PhysicalQubit(integer_index=i) for i in range(self.size, self.size + new_slots)]
                self._create_qubits(new_qubits)
                self.size += new_slots
            else:
                raise RuntimeError(
                    f"Not enough free qubits to lock {n} ancilla qubits. Only {len(self._free_qubits)} free qubits available."
                )

        locked_qubits = list()
        for _ in range(n):
            q = self._pop_free_qubit()
            locked_qubits.append(q)

        return locked_qubits

    def lock_qubits(
        self, qubits: Sequence[PhysicalQubit], requestor_id: UUID
    ) -> None:
        """Lock the given qubits for data use by a specific compiler pass."""
        for q in qubits:
            if q not in self._existing_qubits:
                raise RuntimeError(
                    f"Physical qubit {q} does not exist."
                )
            if q in self._qubits_locked:
                raise RuntimeError(
                    f"Physical qubit {q} is already locked."
                )
            self._qubits_locked[q] = requestor_id


    def unlock_qubits(
        self, qubits: Sequence[PhysicalQubit], owner_id: UUID
    ) -> None:
        """Unlock the given qubits for data use by a specific compiler pass."""
        if not isinstance(qubits, Sequence):
            return None
        for q in qubits:
            if q not in self._existing_qubits:
                raise RuntimeError(
                    f"Physical qubit {q} does not exist."
                )
            if q not in self._qubits_locked:
                raise RuntimeError(
                    f"gadget : {owner_id} tried to unlock physical qubit {q} that is not currently locked."
                )
            if self._qubits_locked.get(q) != owner_id:
                raise RuntimeError(
                    f"Physical qubit {q} is not locked by requestor {owner_id} (it is used by another gadget)."
                )
            del self._qubits_locked[q]

            if q not in self._physical_qubit_allocation:
                self._add_free([q])