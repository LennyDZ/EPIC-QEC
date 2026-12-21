# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Give physical qubits positions, as a quantum memory with a layout would.

No quantum memory sets ``PhysicalQubit.position`` yet, so a real compile never
gives the trace any positions, and the device view can't be tested with them.
``place_qubits`` stands in for such a memory. Through pytest's ``monkeypatch``
fixture it replaces ``QuantumMemory._create_qubits``, the one method where the
memory creates its physical qubits, with a version that gives qubit ``i`` the
position ``where(i)``. The rest of the memory and of the compiler runs
unchanged, and ``monkeypatch`` puts the original method back when the test
ends.
"""

import dataclasses
from typing import Callable

from epic.core.compilation.quantum_memory import QuantumMemory


def place_qubits(monkeypatch, where: Callable[[int], tuple[float, ...]]) -> None:
    """Make every ``QuantumMemory`` create qubit ``i`` at ``where(i)``."""
    create = QuantumMemory._create_qubits

    def placed(self, qubits):
        create(
            self,
            [dataclasses.replace(q, position=where(q.integer_index)) for q in qubits],
        )

    monkeypatch.setattr(QuantumMemory, "_create_qubits", placed)


def grid(columns: int = 8, pitch: float = 1.0) -> Callable[[int], tuple[float, ...]]:
    """Qubit ``i`` at column ``i % columns``, row ``i // columns`` (y up)."""
    return lambda i: (pitch * (i % columns), -pitch * (i // columns))
