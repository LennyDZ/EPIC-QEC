# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""How big a compiled program is: circuit and program metrics for an export.

:func:`circuit_metrics` reads a Stim circuit; :func:`program_metrics` reads the
compilation trace and the program's ``AllocCode`` gadgets. Both return plain
JSON-serializable dicts, written to ``manifest.json`` under ``summary``.
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Iterable

from .spec import CodeParameters

if TYPE_CHECKING:
    import stim

    from epic.core.data_structure import QuantumProgram
    from epic.core.language import QECGadget

    from .trace import CompilationTrace


def circuit_metrics(circuit: "stim.Circuit") -> dict[str, Any]:
    """Size of a (noiseless) Stim circuit.

    A *gate* is one application of an instruction: ``CX 0 1 2 3`` is two
    gates, ``M 0 1 2`` three. Annotations (``DETECTOR``, ``TICK``, ...) and
    noise channels are not gates. ``single_qubit_gates`` and
    ``two_qubit_gates`` count unitary gates; ``measurements`` and ``resets``
    overlap (``MR`` is both). ``depth`` counts the ``TICK``-separated layers
    that hold at least one gate; ``spacetime_volume`` is
    ``physical_qubits * depth``.
    """
    import stim

    counts: Counter[str] = Counter()
    single = two = measurements = resets = 0
    qubits: set[int] = set()
    depth = 0
    layer_has_gate = False
    for instruction in circuit.flattened():
        name = instruction.name
        if name == "TICK":
            depth += layer_has_gate
            layer_has_gate = False
            continue
        data = stim.gate_data(name)
        is_gate = data.is_unitary or data.produces_measurements or data.is_reset
        if not is_gate:  # annotations and noise channels
            continue
        applications = len(instruction.target_groups())
        if applications == 0:
            continue
        layer_has_gate = True
        counts[name] += applications
        qubits.update(
            t.qubit_value
            for t in instruction.targets_copy()
            if t.qubit_value is not None
        )
        if data.is_unitary and data.is_two_qubit_gate:
            two += applications
        elif data.is_unitary and data.is_single_qubit_gate:
            single += applications
        if data.produces_measurements:
            measurements += applications
        if data.is_reset:
            resets += applications
    depth += layer_has_gate
    return {
        "physical_qubits": len(qubits),
        "depth": depth,
        "gates": sum(counts.values()),
        "single_qubit_gates": single,
        "two_qubit_gates": two,
        "measurements": measurements,
        "resets": resets,
        "gate_counts": dict(sorted(counts.items())),
        "spacetime_volume": len(qubits) * depth,
        "detectors": circuit.num_detectors,
        "observables": circuit.num_observables,
    }


def program_gadgets(
    program: "QuantumProgram | Iterable[QECGadget]",
) -> list["QECGadget"]:
    """The gadgets of a program, in program order."""
    from epic.core.data_structure import QuantumProgram

    if not isinstance(program, QuantumProgram):
        return list(program)
    gadgets: list["QECGadget"] = []
    for operation, _ in program.operations:
        implementation = operation.implementation
        if isinstance(implementation, list):
            gadgets.extend(implementation)
        elif implementation is not None:
            gadgets.append(implementation)
    return gadgets


def allocated_codes(gadgets: Iterable["QECGadget"]) -> list[dict[str, Any]]:
    """``{"name", family, n, k, d}`` of every ``AllocCode`` in ``gadgets``, in order."""
    from epic.core.language import AllocCode

    return [
        {
            "name": g.code_varname,
            **CodeParameters.of(g.target_code).model_dump(exclude={"construction"}),
        }
        for g in gadgets
        if isinstance(g, AllocCode)
    ]


def program_metrics(
    trace: "CompilationTrace", codes: list[dict[str, Any]]
) -> dict[str, Any]:
    """Size of the logical program: qubits, operations, depth, codes, primitives."""
    gadget_types = Counter(g.type for op in trace.program for g in op.gadgets)
    primitive_types = Counter(p.type for p in trace.primitives)
    return {
        "logical_qubits": len(trace.program_qubits),
        "operations": len(trace.program),
        "operations_by_type": dict(sorted(gadget_types.items())),
        "depth": max((op.start + op.length for op in trace.program), default=0),
        "primitives": len(trace.primitives),
        "primitives_by_type": dict(sorted(primitive_types.items())),
        "codes": codes,
    }
