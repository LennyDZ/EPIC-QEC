# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""A step-by-step record of a compilation, for visualization and export.

The compiler can record, while it runs, which primitive emitted which circuit
operation and which program operation (gadget) each primitive came from. The
result is a :class:`CompilationTrace`: a plain, JSON-serializable description
of the experiment, organized in *frames*.

One frame is one time step of the compiled circuit, i.e. one layer between two
``TICK`` lines of the Stim output. A frame lists every gate applied in that
layer, and for each gate the primitive that emitted it. Several primitives can
be active in the same frame (two patches initialized in parallel, for
example), so the frame also lists the active primitives and the program
operations they belong to. That is the link a viewer needs to go from a step of
the program to the frames that implement it, and back.

Layout: every Tanner node that appears in a primitive is a ``TraceNode`` with
2D canvas coordinates (``xy``), computed once by
:func:`epic.export.layout.layout_nodes`. A gate's qubits are
resolved to the node they stand for in that primitive (``TraceOp.n``), so a
viewer can draw a gate without knowing anything about physical-qubit reuse.

Schema (``schema_version`` = ``"epic.trace/1"``)::

    program_name, program_qubits
    program[i]      one program operation: name, start, length, targets,
                    gadgets, primitives (indices), frames [first, last] or null
    primitives[j]   one compiled primitive: type, tag, gadget, program_op,
                    graph (index into graphs), qubits {physical index: node},
                    frames [first, last], lane (color slot, distinct among
                    primitives that overlap in time)
    nodes[k]        one Tanner node: id, tag, kind (data/check), pauli,
                    coords (as given by the code), group, xy, panel,
                    alive [[first, last], ...] (frames in which it holds a
                    qubit, see TraceNode)
    graphs[g]       a primitive's target Tanner graph: nodes, edges [data, check, pauli]
    panels[p]       a layout panel (one code system / plane / coordinate-free group)
    frames[f]       t (circuit time), tick (number of TICKs before this layer
                    in the Stim output), ops [{g: gate, q: qubits, n: nodes,
                    p: primitive, m: measurement tag}], primitives, program_ops
    stabilizers[s]  check c with its support in primitive p's graph, holding
                    from frame first to frame last (see TraceStabilizer):
                    the stabilizers in effect, as surgery extends and
                    restores them
    qubits[q]       physical qubit q (its Stim index): roles [{node, first,
                    last}] (which node it stands for, when) and track
                    [{frame, coords}] (where it is from which frame on, as
                    the quantum memory places it; absent without positions)

The models below document every field (their attribute docstrings);
:func:`trace_json_schema` turns them into a JSON Schema, which every export
ships as ``visualization/trace.schema.json``. ``docs/trace_format.md`` is the
specification for readers outside EPIC: what each field means, the versioning
rule, and how to draw a frame from the data alone.

Recording is off by default and costs nothing then; see
``QECCompiler.compile(..., record_trace=True)``.
"""

from __future__ import annotations

import bisect
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping, Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from epic.core.data_structure import (
    CheckNode,
    PhysicalQubit,
    QProgOperation,
    QuantumProgram,
    TannerGraph,
    TannerNode,
)
from epic.core.reproducibility import nodes_in_creation_order

if TYPE_CHECKING:
    from epic.core.compilation import CompiledExperiment
    from epic.core.language import QECGadget
    from epic.core.qec_object import StabilizerCode
    from epic.core.qec_primitives.interfaces import QECPrimitive

TRACE_SCHEMA_VERSION = "epic.trace/1"

#: Stim gates with a control and a target.
CONTROLLED_GATES = frozenset({"CX", "CNOT", "CY", "ZCX", "ZCY", "XCZ", "YCZ"})
#: Stim gates that couple two qubits. A primitive starts measuring a check at
#: its first such gate on the check's qubit (earlier gates on it, resets for
#: instance, can be scheduled long before).
TWO_QUBIT_GATES = CONTROLLED_GATES | frozenset(
    {
        "CZ",
        "SWAP",
        "ISWAP",
        "ISWAP_DAG",
        "SQRT_XX",
        "SQRT_XX_DAG",
        "SQRT_YY",
        "SQRT_YY_DAG",
        "SQRT_ZZ",
        "SQRT_ZZ_DAG",
        "XCX",
        "XCY",
        "YCX",
        "YCY",
        "ZCZ",
        "CXSWAP",
        "SWAPCX",
        "CZSWAP",
        "MXX",
        "MYY",
        "MZZ",
    }
)
#: Stim single-qubit measurements. Measuring a data qubit ends the stabilizers
#: it supports.
MEASUREMENT_GATES = frozenset({"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"})


class _TraceModel(BaseModel):
    """Base of the trace models: attribute docstrings become field descriptions.

    They are the field descriptions of the JSON Schema (:func:`trace_json_schema`),
    which an export ships next to ``trace.json``.
    """

    model_config = ConfigDict(use_attribute_docstrings=True)


class TraceNode(_TraceModel):
    """A Tanner node (a data qubit or a check), placed on the 2D canvas.

    A node stands for the role a physical qubit plays, not the qubit itself:
    the same physical qubit can be several nodes over time, and a gate is
    drawn on its nodes (``TraceOp.n``).
    """

    id: str
    """Unique id: a UUID, or ``qubit-<q>`` for a physical qubit ``q`` that no
    primitive maps to a node (group ``unassigned qubits``)."""
    tag: str
    """Name of the node in its code or gadget, for labels and tooltips."""
    kind: Literal["data", "check"]
    """``data``: a data (variable) node. ``check``: a check node."""
    pauli: str | None = None
    """Type of a check: ``X``, ``Y`` or ``Z``. Absent for data nodes and for
    checks without a single type."""
    coords: list[float] | None = None
    """Coordinates as the code gives them (2, 3 or 4 numbers), absent for codes
    without coordinates. Informative only: draw at ``xy``."""
    group: str = ""
    """What the node belongs to: the variable name of the code it was allocated
    as (``<name> (2)``, ``(3)``... for a different code allocated under a name
    used before), or the tag of the gadget that owns it (a merge region, the
    ancilla system of a homological measurement)."""
    xy: tuple[float, float] = (0.0, 0.0)
    """Position on the canvas in layout units (a renderer picks the scale);
    origin at the top left, ``y`` pointing down. Lies inside panel ``panel``;
    no two nodes share a position."""
    panel: int = -1
    """Index into ``panels`` of the panel holding the node (-1: not placed)."""
    alive: list[tuple[int, int]] | None = None
    """Frame spans ``[first, last]`` (inclusive, sorted, disjoint) in which the
    node holds a qubit, one per allocation:

    - a code's nodes (data and checks) from the first gate on the code after
      its ``AllocCode`` to its last gate before its ``FreeCode``, or to the
      last frame if it is never freed;
    - a gadget's own nodes (the ancilla system of a homological measurement,
      a lattice-surgery merge region, ...) from the first gate on the node to
      the last one, the measurement that frees its qubit.

    Both spans also cover the stabilizers the node is part of, so an edge
    never ends on a node that is not drawn. Absent (traces written before this
    field existed): every frame."""


class TraceGraph(_TraceModel):
    """A primitive's target Tanner graph, by node index."""

    nodes: list[int]
    """Indices into ``nodes`` of the graph's nodes, sorted."""
    edges: list[tuple[int, int, str | None]]
    """Edges ``[data, check, pauli]``, sorted: check node ``check`` acts on data
    node ``data`` with Pauli ``pauli`` (``X``, ``Y`` or ``Z``; null if the
    graph does not say)."""


class TraceGadget(_TraceModel):
    """A gadget of a program operation."""

    id: str
    """Unique id (a UUID); ``primitives[j].gadget_id`` refers to it."""
    type: str
    """Gadget class (``AllocCode``, ``InitCode``, ``HomologicalMeasurement``, ...)."""
    tag: str
    """Gadget tag, as written in the program."""


class TraceProgramOp(_TraceModel):
    """One operation of the input program (usually one gadget)."""

    index: int
    """Position in ``program``."""
    name: str
    """Name in the program; untagged operations go by their gadget class."""
    start: int
    """Start, in steps of the program's own schedule (not circuit time)."""
    length: int
    """Length, in steps of the program's own schedule."""
    targets: list[str]
    """Names (entries of ``program_qubits``) of the program qubits it acts on."""
    gadgets: list[TraceGadget] = Field(default_factory=list)
    """The gadgets it compiles to."""
    primitives: list[int] = Field(default_factory=list)
    """Indices into ``primitives`` of the primitives compiled from it, in order."""
    frames: tuple[int, int] | None = None
    """First and last frame with a gate of this operation (inclusive). Absent
    for operations without gates, such as ``AllocCode`` and ``FreeCode``."""


class TracePrimitive(_TraceModel):
    """One compiled primitive: a block of circuit emitted for one gadget."""

    index: int
    """Position in ``primitives`` (compilation order)."""
    id: str
    """Unique id (a UUID)."""
    type: str
    """Primitive class (``ExtractSyndrome``, ``ApplyGate``, ``Readout``, ...)."""
    tag: str
    """Primitive tag."""
    gadget_id: str
    """Id of the gadget it was compiled from (``program[i].gadgets[].id``)."""
    gadget_tag: str
    """Tag of that gadget."""
    program_op: int | None = None
    """Index into ``program`` of the operation it belongs to; absent if none."""
    graph: int
    """Index into ``graphs`` of the Tanner graph it acts on: the checks it
    measures and their support, as this primitive sees them."""
    qubits: dict[int, int]
    """``{physical qubit: node index}``: the node each of its qubits stands for
    (in JSON the keys are decimal strings). Limited to qubits of its graph's
    nodes and qubits its gates touch."""
    frames: tuple[int, int] | None = None
    """First and last frame with a gate of it (inclusive); absent if it emits
    no gate."""
    lane: int = 0
    """Color slot. Primitives whose ``frames`` overlap get different lanes;
    longer primitives get lower lanes. A renderer maps lanes onto its own
    palette (the reference renderer cycles six colors)."""


class TraceOp(_TraceModel):
    """One gate of the compiled circuit (short keys: there are many of them)."""

    g: str
    """Stim gate name (``CX``, ``H``, ``R``, ``M``, ``MR``, ``MX``, ...)."""
    q: list[int]
    """Physical qubit targets, in Stim order (consecutive pairs for two-qubit
    gates, control first for controlled gates)."""
    n: list[int]
    """Index into ``nodes`` for each entry of ``q``: the node that qubit stands
    for in this gate's primitive."""
    p: int
    """Index into ``primitives`` of the primitive that emitted it; -1: none."""
    m: str | None = None
    """Measurement tag, for a measurement whose record entry has one."""


class TraceStabilizer(_TraceModel):
    """A check as one primitive measures it, and the frames it holds for.

    The support of check ``c`` is its edges in the graph of primitive ``p``
    (``graphs[primitives[p].graph]``), so it can change from one primitive
    to the next: lattice surgery extends boundary checks for the merged code
    and the split restores them. This version holds from ``first``, the frame
    of ``p``'s first two-qubit gate on ``c``, to ``last``: the frame before
    another primitive starts measuring ``c``, or the frame in which one of
    its data qubits is measured, whichever comes first; if neither happens,
    the frame of ``p``'s last gate on ``c``.
    """

    p: int
    """Index into ``primitives`` of the primitive measuring the check."""
    c: int
    """Index into ``nodes`` of the check node."""
    first: int
    """First frame in which this version holds."""
    last: int
    """Last frame in which this version holds (inclusive)."""


class TraceRole(_TraceModel):
    """What a physical qubit stands for during a span of frames."""

    node: int
    """Index into ``nodes`` of the node the qubit stands for."""
    first: int
    """Frame of the qubit's first gate as that node."""
    last: int
    """Frame of its last gate as that node (inclusive)."""


class TracePosition(_TraceModel):
    """Where a physical qubit is, from one frame on."""

    frame: int
    """First frame in which the qubit is at ``coords``."""
    coords: list[float]
    """Position as the quantum memory gives it (``PhysicalQubit.position``),
    in the memory's own units and with as many numbers as it uses; renderers
    draw the first two, ``y`` pointing up."""


class TraceQubit(_TraceModel):
    """One physical qubit: what it stands for over time, and where it is.

    Nodes are what a gate acts on in the code; physical qubits are the
    hardware that stands for them. One physical qubit can stand for several
    nodes over time (it is freed and reallocated). Physical qubits may also
    move: on some devices, such as trapped ions, qubits are moved during the
    computation, and a future memory may place them under rules on their
    positions. ``track`` records that.
    """

    index: int
    """Stim index of the qubit, as in ``frames[].ops[].q``: ``qubits[q]``
    describes qubit ``q``."""
    roles: list[TraceRole] = Field(default_factory=list)
    """The nodes the qubit stands for, in time order: one entry per run of
    gates acting on it as the same node, from the first of those gates to the
    last. Between two entries the qubit has no gate (free, or idle). Empty for
    a qubit no gate acts on."""
    track: list[TracePosition] | None = None
    """Where the qubit is, in time order: at ``coords`` from ``frame`` until
    the next entry's frame, and at the first entry's position before it. A
    second entry is a move, seen at the first gate after it. Absent when the
    quantum memory gives no positions (the default memory gives none)."""


class TraceFrame(_TraceModel):
    """One time step (one TICK layer) of the compiled circuit."""

    index: int
    """Position in ``frames``."""
    t: int
    """Circuit time of the layer in the compiler's schedule: increasing from one
    frame to the next, not necessarily by 1."""
    tick: int
    """Number of ``TICK`` lines before this layer in the Stim circuit (noisy or
    not), to find the layer in the ``.stim`` file."""
    ops: list[TraceOp]
    """The gates of this layer, in Stim order."""
    primitives: list[int]
    """Indices into ``primitives`` of those with a gate in this frame, sorted."""
    program_ops: list[int]
    """Indices into ``program`` of their operations, sorted."""


class TracePanel(_TraceModel):
    """A rectangular region of the canvas holding one group of nodes."""

    title: str
    """Caption (a code, a system of a code, a plane...)."""
    x: float
    """Left edge, in layout units."""
    y: float
    """Top edge, in layout units (``y`` points down)."""
    w: float
    """Width, in layout units."""
    h: float
    """Height, in layout units."""


class CompilationTrace(_TraceModel):
    """Frame-by-frame record of a compiled experiment: ``trace.json``.

    Every reference between objects is an index into one of the top-level
    arrays, and every object's ``index`` field, where it has one, is its
    position in its array. See ``docs/trace_format.md`` for the format.
    """

    schema_version: str = Field(
        default=TRACE_SCHEMA_VERSION,
        json_schema_extra={"const": TRACE_SCHEMA_VERSION},
    )
    """Format version, ``epic.trace/<major>``: it changes only when a reader of
    the previous version could misread a file of the new one."""
    program_name: str = ""
    """Name of the input program."""
    program_qubits: list[str] = Field(default_factory=list)
    """Names of the program's (logical) qubits: those its operations act on, in
    order of first use, then the others, sorted."""
    program: list[TraceProgramOp] = Field(default_factory=list)
    """The program's operations, in program order."""
    primitives: list[TracePrimitive] = Field(default_factory=list)
    """The compiled primitives, in compilation order."""
    nodes: list[TraceNode] = Field(default_factory=list)
    """Every Tanner node a gate or a graph refers to, placed on the canvas."""
    graphs: list[TraceGraph] = Field(default_factory=list)
    """The primitives' Tanner graphs, each distinct graph once."""
    panels: list[TracePanel] = Field(default_factory=list)
    """Regions of the canvas: one per code system, plane or coordinate-free
    group of nodes."""
    frames: list[TraceFrame] = Field(default_factory=list)
    """One per time step of the circuit with at least one gate, in time order."""
    stabilizers: list[TraceStabilizer] = Field(default_factory=list)
    """Which version of each check holds when, sorted by ``first``, then
    ``c``, then ``p``."""
    qubits: list[TraceQubit] = Field(default_factory=list)
    """Every physical qubit, by Stim index (``qubits[q]`` is qubit ``q``): the
    nodes it stands for over time, and its position if the quantum memory
    gives one. Empty in traces written before this field existed."""

    def to_json(self, indent: int | None = None) -> str:
        """Serialize to JSON (``None`` fields are dropped to keep it small)."""
        return self.model_dump_json(indent=indent, exclude_none=True)

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, version: str) -> str:
        if version != TRACE_SCHEMA_VERSION:
            raise ValueError(
                f"trace format {version!r} is not supported, "
                f"this version of EPIC reads {TRACE_SCHEMA_VERSION!r}"
            )
        return version

    @classmethod
    def from_json(cls, text: str | bytes) -> "CompilationTrace":
        """Read a trace; unknown fields are ignored, other format versions refused."""
        return cls.model_validate_json(text)

    def frames_of_program_op(self, index: int) -> list[int]:
        """Frame indices in which program operation ``index`` has a gate."""
        return [f.index for f in self.frames if index in f.program_ops]

    def stabilizers_at(self, frame: int) -> list[TraceStabilizer]:
        """The stabilizers that hold in ``frame``."""
        return [s for s in self.stabilizers if s.first <= frame <= s.last]

    def has_positions(self) -> bool:
        """Whether any qubit has a recorded position (``TraceQubit.track``)."""
        return any(q.track for q in self.qubits)

    def position_at(self, qubit: int, frame: int) -> list[float] | None:
        """Where ``qubit`` is in ``frame`` (None: no position recorded)."""
        track = self.qubits[qubit].track if qubit < len(self.qubits) else None
        if not track:
            return None
        position = track[0].coords
        for entry in track:
            if entry.frame > frame:
                break
            position = entry.coords
        return position

    def node_of_qubit_at(self, qubit: int, frame: int) -> int | None:
        """The node ``qubit`` stands for in ``frame`` (None: between its roles)."""
        if qubit >= len(self.qubits):
            return None
        for role in self.qubits[qubit].roles:
            if role.first <= frame <= role.last:
                return role.node
        return None

    def edges_at(self, frame: int) -> list[tuple[int, int, str | None]]:
        """Tanner edges ``(data, check, pauli)`` of the stabilizers holding in ``frame``."""
        edges = []
        for stabilizer in self.stabilizers_at(frame):
            graph = self.graphs[self.primitives[stabilizer.p].graph]
            edges.extend(e for e in graph.edges if e[1] == stabilizer.c)
        return edges


def trace_json_schema() -> dict[str, Any]:
    """JSON Schema (draft 2020-12) of ``trace.json``, for readers outside EPIC.

    Generated from the models above; their attribute docstrings are the field
    descriptions. It describes what :meth:`CompilationTrace.from_json`
    accepts: fields with a default may be absent (``to_json`` drops ``None``
    values).
    """
    schema = CompilationTrace.model_json_schema(mode="validation")
    schema["properties"]["schema_version"]["const"] = TRACE_SCHEMA_VERSION
    # JSON object keys are strings: the physical qubit indices are decimal.
    qubits = schema["$defs"]["TracePrimitive"]["properties"]["qubits"]
    qubits["propertyNames"] = {"pattern": "^(0|[1-9][0-9]*)$"}
    _markdown_descriptions(schema)
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"EPIC compilation trace ({TRACE_SCHEMA_VERSION})",
        **{k: v for k, v in schema.items() if k != "title"},
    }


def _markdown_descriptions(schema: Any) -> None:
    """Turn the reST literals (````x````) of every description into Markdown (```x```)."""
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "description" and isinstance(value, str):
                schema[key] = value.replace("``", "`")
            else:
                _markdown_descriptions(value)
    elif isinstance(schema, list):
        for item in schema:
            _markdown_descriptions(item)


def _qubit_name(qubit: Any) -> str:
    if isinstance(qubit, PhysicalQubit):
        return f"q{qubit.integer_index}"
    name = getattr(qubit, "name", None)
    return str(name) if name is not None else str(qubit)


def _gadgets_of(operation: QProgOperation) -> list["QECGadget"]:
    implementation = operation.implementation
    if implementation is None:
        return []
    if isinstance(implementation, list):
        return list(implementation)
    return [implementation]


class TraceRecorder:
    """Collects a :class:`CompilationTrace` while ``QECCompiler`` runs.

    The compiler calls :meth:`set_program` once, :meth:`on_code_allocated` for
    each ``AllocCode``, :meth:`on_code_freed` for each ``FreeCode`` and
    :meth:`on_primitive` after each primitive's instructions were appended to
    the output program, then :meth:`build`.
    """

    def __init__(self) -> None:
        self._program_ops: list[TraceProgramOp] = []
        self._op_index_by_identity: dict[int, int] = {}
        self._program_name = ""
        self._program_qubits: list[str] = []
        self._nodes: list[TraceNode] = []
        self._node_index: dict[UUID, int] = {}
        self._node_group: dict[UUID, str] = {}
        self._allocations: dict[str, int] = {}  # code name -> codes allocated under it
        self._graphs: list[TraceGraph] = []
        self._graph_index: dict[tuple, int] = {}
        self._primitives: list[TracePrimitive] = []
        # Output-program operation index -> primitive index.
        self._op_owner: dict[int, int] = {}
        # Code lives (one per AllocCode): node group and whether it was freed;
        # the lives in progress, by group and by code name; and, per
        # primitive, the lives in progress when it was compiled.
        self._life_group: list[str] = []
        self._life_freed: list[bool] = []
        self._open_life: dict[str, int] = {}
        self._group_of_code: dict[str, str] = {}
        self._lives_at: list[dict[str, int]] = []

    # -- recording -----------------------------------------------------------

    def set_program(self, program: QuantumProgram) -> None:
        """Record the input program (call before compiling it)."""
        self._program_name = program.name
        seen: dict[str, None] = {}
        for index, (operation, start) in enumerate(program.operations):
            self._op_index_by_identity[id(operation)] = index
            targets = [_qubit_name(t) for t in operation.targets]
            for name in targets:
                seen.setdefault(name, None)
            gadgets = _gadgets_of(operation)
            self._program_ops.append(
                TraceProgramOp(
                    index=index,
                    # Untagged operations (FreeCode, say) go by their gadget type.
                    name=operation.name
                    or (type(gadgets[0]).__name__ if gadgets else "operation"),
                    start=start,
                    length=operation.length,
                    targets=targets,
                    gadgets=[
                        TraceGadget(id=str(g.id), type=type(g).__name__, tag=g.tag)
                        for g in gadgets
                    ],
                )
            )
        # Qubits that no operation touches still get a row, after the others.
        for qubit in sorted(program.qubits, key=_qubit_name):
            seen.setdefault(_qubit_name(qubit), None)
        self._program_qubits = list(seen)

    def program_op_index(self, operation: QProgOperation) -> int | None:
        return self._op_index_by_identity.get(id(operation))

    def on_code_allocated(self, code_varname: str, code: "StabilizerCode") -> None:
        """Name the nodes of an allocated code after its variable name.

        A code allocated again (after ``FreeCode``) keeps its nodes, so the
        trace draws it where it was. A different code allocated under a name
        used before gets the group ``"<name> (2)"`` (``(3)``...), so the
        layout never mistakes it for the first one, even at the same
        coordinates. Each call starts a life of the code, which
        :meth:`on_code_freed` ends (see ``TraceNode.alive``).
        """
        graph = code.tanner_graph
        nodes = list(graph.variable_nodes) + list(graph.check_nodes)
        if nodes and all(node.id in self._node_group for node in nodes):
            group = self._node_group[nodes[0].id]
        else:
            count = self._allocations.get(code_varname, 0) + 1
            self._allocations[code_varname] = count
            group = code_varname if count == 1 else f"{code_varname} ({count})"
            for node in nodes:
                self._node_group.setdefault(node.id, group)
        self._group_of_code[code_varname] = group
        self._open_life[group] = len(self._life_group)
        self._life_group.append(group)
        self._life_freed.append(False)

    def on_code_freed(self, code_varname: str) -> None:
        """End the life of the code allocated as ``code_varname``."""
        group = self._group_of_code.pop(code_varname, None)
        life = self._open_life.pop(group, None) if group is not None else None
        if life is not None:
            self._life_freed[life] = True

    def on_primitive(
        self,
        primitive: "QECPrimitive",
        gadget: "QECGadget",
        program_operation: QProgOperation | None,
        output_ops: Iterable[int],
    ) -> None:
        """Record one compiled primitive and the output operations it added."""
        group = gadget.tag or type(gadget).__name__
        graph_index = self._add_graph(primitive.target, group)

        qubits: dict[int, int] = {}
        mappings: Sequence[Mapping[Any, PhysicalQubit]] = (
            primitive.physical_data_qubits,
            primitive.physical_ancilla_qubits,
        )
        for mapping in mappings:
            for node in nodes_in_creation_order(mapping.keys()):
                qubit = mapping[node]
                node_index = self._add_node(node, group)
                qubits.setdefault(qubit.integer_index, node_index)

        index = len(self._primitives)
        self._primitives.append(
            TracePrimitive(
                index=index,
                id=str(primitive.id),
                type=type(primitive).__name__,
                tag=primitive.tag,
                gadget_id=str(gadget.id),
                gadget_tag=gadget.tag,
                program_op=(
                    self.program_op_index(program_operation)
                    if program_operation is not None
                    else None
                ),
                graph=graph_index,
                qubits=qubits,
            )
        )
        self._lives_at.append(dict(self._open_life))
        for op_index in output_ops:
            self._op_owner[op_index] = index

    def _add_node(self, node: TannerNode, group: str) -> int:
        existing = self._node_index.get(node.id)
        if existing is not None:
            return existing
        pauli = None
        if isinstance(node, CheckNode) and node.check_type is not None:
            pauli = node.check_type.value
        index = len(self._nodes)
        self._nodes.append(
            TraceNode(
                id=str(node.id),
                tag=node.tag,
                kind="check" if isinstance(node, CheckNode) else "data",
                pauli=pauli,
                coords=list(node.coordinates) if node.coordinates is not None else None,
                group=self._node_group.get(node.id, group),
            )
        )
        self._node_index[node.id] = index
        return index

    def _add_graph(self, graph: TannerGraph, group: str) -> int:
        nodes = [
            self._add_node(n, group)
            for n in nodes_in_creation_order(
                list(graph.variable_nodes) + list(graph.check_nodes)
            )
        ]
        edges = sorted(
            (
                self._node_index[e.variable_node.id],
                self._node_index[e.check_node.id],
                e.pauli_checked.value if e.pauli_checked is not None else None,
            )
            for e in graph.edges
        )
        key = (tuple(sorted(nodes)), tuple(edges))
        existing = self._graph_index.get(key)
        if existing is not None:
            return existing
        self._graphs.append(TraceGraph(nodes=sorted(nodes), edges=edges))
        self._graph_index[key] = len(self._graphs) - 1
        return len(self._graphs) - 1

    # -- building ------------------------------------------------------------

    def build(self, compiled: "CompiledExperiment") -> CompilationTrace:
        """Turn the recorded data and the compiled program into a trace."""
        from .layout import layout_nodes

        operations = compiled.program.operations
        measurement_by_id = compiled.record.by_measurement_id

        # A gate is drawn on the nodes its own primitive maps its qubits to:
        # physical qubits are freed and reallocated, so one qubit stands for
        # different nodes over time (a check of one patch, then of another,
        # then an ancilla of a gadget...). For a gate no primitive claims, use
        # the node of the last primitive emitted before it that maps the qubit
        # (or of the first one, for a gate emitted before any). Emission order,
        # not start time, is the right clock: the scheduler places each gate
        # after the earlier gates on its qubits, while primitives on other
        # qubits can start earlier. Qubits never mapped to a node get a node of
        # their own, in an "unassigned qubits" group.
        first_op: dict[int, int] = {}
        for op_index, owner in self._op_owner.items():
            first_op[owner] = min(op_index, first_op.get(owner, op_index))
        timeline: dict[int, list[tuple[int, int]]] = {}
        for owner, primitive in enumerate(self._primitives):
            if owner not in first_op:
                continue
            for qubit, node in primitive.qubits.items():
                timeline.setdefault(qubit, []).append((first_op[owner], node))
        for entries in timeline.values():
            entries.sort(key=lambda entry: entry[0])
        unassigned: dict[int, int] = {}

        def node_of(qubit: int, primitive: TracePrimitive | None, op_index: int) -> int:
            if primitive is not None and qubit in primitive.qubits:
                return primitive.qubits[qubit]
            entries = timeline.get(qubit)
            if entries:
                position = bisect.bisect_right([i for i, _ in entries], op_index)
                return entries[max(position - 1, 0)][1]
            if qubit not in unassigned:
                unassigned[qubit] = len(self._nodes)
                self._nodes.append(
                    TraceNode(
                        id=f"qubit-{qubit}",
                        tag=f"q{qubit}",
                        kind="data",
                        group="unassigned qubits",
                    )
                )
            return unassigned[qubit]

        # Frames: one per distinct start time that has at least one gate.
        # ``tick`` counts the TICK lines CompiledExperiment.to_stim_program
        # writes before that layer (it emits one whenever the start time
        # changes, starting from 0).
        all_starts = sorted({start for _, start in operations})
        tick_of_start: dict[int, int] = {}
        ticks, previous = 0, 0
        for start in all_starts:
            if start != previous:
                ticks += 1
                previous = start
            tick_of_start[start] = ticks

        ops_by_start: dict[int, list[TraceOp]] = {}
        # Positions the gates' qubits carry: (start, op index, qubit, coords).
        placed: list[tuple[int, int, int, tuple[float, ...]]] = []
        for op_index, (operation, start) in enumerate(operations):
            if operation.name == "tick":
                continue
            owner = self._op_owner.get(op_index)
            primitive = self._primitives[owner] if owner is not None else None
            targets = [t for t in operation.targets if isinstance(t, PhysicalQubit)]
            qubits = [t.integer_index for t in targets]
            placed.extend(
                (start, op_index, t.integer_index, tuple(t.position))
                for t in targets
                if t.position
            )
            measurement = None
            if operation.measurement_id is not None:
                found = measurement_by_id.get(operation.measurement_id)
                measurement = found.tag if found is not None and found.tag else None
            ops_by_start.setdefault(start, []).append(
                TraceOp(
                    g=operation.name,
                    q=qubits,
                    n=[node_of(q, primitive, op_index) for q in qubits],
                    p=owner if owner is not None else -1,
                    m=measurement,
                )
            )

        frames: list[TraceFrame] = []
        for frame_index, start in enumerate(sorted(ops_by_start)):
            ops = ops_by_start[start]
            primitive_ids = sorted({op.p for op in ops if op.p >= 0})
            program_ops = sorted(
                {
                    self._primitives[p].program_op
                    for p in primitive_ids
                    if self._primitives[p].program_op is not None
                }  # type: ignore[misc]
            )
            frames.append(
                TraceFrame(
                    index=frame_index,
                    t=start,
                    tick=tick_of_start[start],
                    ops=ops,
                    primitives=primitive_ids,
                    program_ops=program_ops,  # type: ignore[arg-type]
                )
            )

        # A primitive's qubit map lists what it was given; keep the qubits it
        # acts on: those of its target graph and those its gates touch.
        touched: dict[int, set[int]] = {}
        for ops in ops_by_start.values():
            for op in ops:
                if op.p >= 0:
                    touched.setdefault(op.p, set()).update(op.q)
        for primitive in self._primitives:
            graph_nodes = set(self._graphs[primitive.graph].nodes)
            used = touched.get(primitive.index, set())
            primitive.qubits = {
                q: n
                for q, n in sorted(primitive.qubits.items())
                if n in graph_nodes or q in used
            }

        # Frame spans of primitives and program operations.
        for frame in frames:
            for p in frame.primitives:
                primitive = self._primitives[p]
                first = primitive.frames[0] if primitive.frames else frame.index
                primitive.frames = (first, frame.index)
        for primitive in self._primitives:
            if primitive.program_op is None:
                continue
            program_op = self._program_ops[primitive.program_op]
            program_op.primitives.append(primitive.index)
            if primitive.frames is None:
                continue
            if program_op.frames is None:
                program_op.frames = primitive.frames
            else:
                program_op.frames = (
                    min(program_op.frames[0], primitive.frames[0]),
                    max(program_op.frames[1], primitive.frames[1]),
                )

        _assign_lanes(self._primitives)
        frame_of_start = {frame.t: frame.index for frame in frames}
        qubits = _qubit_records(
            frames, [(frame_of_start[s], i, q, c) for s, i, q, c in placed]
        )
        panels = layout_nodes(self._nodes)
        stabilizers = _stabilizer_timeline(frames, self._primitives, self._graphs)
        self._set_lifetimes(frames, stabilizers)

        return CompilationTrace(
            program_name=self._program_name,
            program_qubits=self._program_qubits,
            program=self._program_ops,
            primitives=self._primitives,
            nodes=self._nodes,
            graphs=self._graphs,
            panels=panels,
            frames=frames,
            stabilizers=stabilizers,
            qubits=qubits,
        )

    def _set_lifetimes(
        self, frames: list[TraceFrame], stabilizers: list[TraceStabilizer]
    ) -> None:
        """Set every node's ``alive`` frames (see :class:`TraceNode`).

        A node is in use in the frames of the gates on it and of the
        stabilizers it is part of. Those uses are grouped by life: a code's
        nodes share the life of the code (the ``AllocCode`` in progress when
        the primitive using them was compiled), so a patch appears and
        disappears as a whole and stays while it idles between gadgets. Any
        other node (a gadget's ancilla system) lives from its first use to
        its last within one program operation. A node never used is never
        alive.
        """
        last_frame = len(frames) - 1
        support: dict[tuple[int, int], list[int]] = {}
        for g, graph in enumerate(self._graphs):
            for data, check, _ in graph.edges:
                support.setdefault((g, check), []).append(data)

        spans: dict[tuple, list[int]] = {}

        def use(primitive: int, node: int, frame: int) -> None:
            if primitive < 0:
                key: tuple = ("node", node, None)
            else:
                life = self._lives_at[primitive].get(self._nodes[node].group)
                if life is not None:
                    key = ("code", life)
                else:
                    key = ("node", node, self._primitives[primitive].program_op)
            span = spans.get(key)
            if span is None:
                spans[key] = [frame, frame]
            else:
                span[0] = min(span[0], frame)
                span[1] = max(span[1], frame)

        for frame in frames:
            for op in frame.ops:
                for node in op.n:
                    use(op.p, node, frame.index)
        for stabilizer in stabilizers:
            graph = self._primitives[stabilizer.p].graph
            for node in (stabilizer.c, *support.get((graph, stabilizer.c), ())):
                use(stabilizer.p, node, stabilizer.first)
                use(stabilizer.p, node, stabilizer.last)

        members: dict[str, list[int]] = {}
        for index, node in enumerate(self._nodes):
            members.setdefault(node.group, []).append(index)
        intervals: dict[int, list[tuple[int, int]]] = {}
        for key, (first, last) in spans.items():
            if key[0] == "code":
                if not self._life_freed[key[1]]:
                    last = last_frame
                for node in members.get(self._life_group[key[1]], ()):
                    intervals.setdefault(node, []).append((first, last))
            else:
                intervals.setdefault(key[1], []).append((first, last))
        for index, node in enumerate(self._nodes):
            node.alive = merge_spans(intervals.get(index, []))


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort frame spans and merge those that overlap or touch."""
    merged: list[tuple[int, int]] = []
    for first, last in sorted(spans):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def _qubit_records(
    frames: list[TraceFrame],
    placed: list[tuple[int, int, int, tuple[float, ...]]],
) -> list[TraceQubit]:
    """What each physical qubit stands for over time, and where it is.

    ``placed`` lists the positions the gates' qubits carry, as ``(frame, op
    index, qubit, coords)``. A qubit's position is read from every gate on it
    (``PhysicalQubit.position``), so a memory that moves a qubit (gives it a
    new position) shows the move at the qubit's first gate after it.
    """
    count = 1 + max((q for f in frames for op in f.ops for q in op.q), default=-1)
    qubits = [TraceQubit(index=q) for q in range(count)]
    for frame in frames:
        for op in frame.ops:
            for q, n in zip(op.q, op.n):
                roles = qubits[q].roles
                if roles and roles[-1].node == n:
                    roles[-1].last = frame.index
                else:
                    roles.append(TraceRole(node=n, first=frame.index, last=frame.index))
    for frame, _, q, coords in sorted(placed):
        track = qubits[q].track
        if track is None:
            track = qubits[q].track = []
        if track and track[-1].coords == list(coords):
            continue
        if track and track[-1].frame == frame:
            track[-1].coords = list(coords)  # two positions in one step: keep the last
        else:
            track.append(TracePosition(frame=frame, coords=list(coords)))
    return qubits


def _stabilizer_timeline(
    frames: list[TraceFrame],
    primitives: list[TracePrimitive],
    graphs: list[TraceGraph],
) -> list[TraceStabilizer]:
    """When each primitive's version of each check holds (see TraceStabilizer)."""
    support: dict[tuple[int, int], set[int]] = {}
    for primitive in primitives:
        for data, check, _ in graphs[primitive.graph].edges:
            support.setdefault((primitive.index, check), set()).add(data)

    first: dict[tuple[int, int], int] = {}
    last: dict[tuple[int, int], int] = {}
    measured: dict[int, list[int]] = {}  # data node -> frames measuring it
    for frame in frames:
        for op in frame.ops:
            gate = op.g.upper()
            if gate in MEASUREMENT_GATES:
                for node in op.n:
                    measured.setdefault(node, []).append(frame.index)
            if op.p < 0:
                continue
            two_qubit = gate in TWO_QUBIT_GATES
            for node in op.n:
                key = (op.p, node)
                if key not in support:
                    continue
                if two_qubit:
                    first.setdefault(key, frame.index)
                last[key] = frame.index

    starts: dict[int, list[tuple[int, int]]] = {}
    for (p, check), start in first.items():
        starts.setdefault(check, []).append((start, p))
    stabilizers: list[TraceStabilizer] = []
    for check, versions in starts.items():
        versions.sort()
        for i, (start, p) in enumerate(versions):
            last_gate = last[(p, check)]
            measured_out = min(
                (
                    f
                    for data in support[(p, check)]
                    for f in measured.get(data, ())
                    if f >= last_gate
                ),
                default=None,
            )
            if i + 1 < len(versions):
                end = versions[i + 1][0] - 1
                if measured_out is not None:
                    end = min(end, measured_out)
            elif measured_out is not None:
                end = measured_out
            else:
                end = last_gate
            if end >= start:
                stabilizers.append(TraceStabilizer(p=p, c=check, first=start, last=end))
    stabilizers.sort(key=lambda s: (s.first, s.c, s.p))
    return stabilizers


def _assign_lanes(primitives: list[TracePrimitive]) -> None:
    """Give each primitive the lowest color slot not used by an overlapping one.

    Longest primitives pick first, so the ones that stay on screen longest get
    the first (most distinguishable) slots; a one-frame primitive that briefly
    overlaps them takes a later slot. O(n^2) for n primitives.
    """
    timed = sorted(
        (p for p in primitives if p.frames is not None),
        key=lambda p: (p.frames[0] - p.frames[1], p.frames[0], p.index),  # type: ignore[index]
    )
    placed: list[TracePrimitive] = []
    for primitive in timed:
        first, last = primitive.frames  # type: ignore[misc]
        used = {
            other.lane
            for other in placed
            if other.frames[0] <= last and first <= other.frames[1]  # type: ignore[index]
        }
        lane = 0
        while lane in used:
            lane += 1
        primitive.lane = lane
        placed.append(primitive)
