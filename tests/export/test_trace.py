# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""CompilationTrace: frames match the compiled circuit and link back to the program."""

import copy
import json

import pytest

from epic import (
    AllocCode,
    FreeCode,
    InitCode,
    PauliEigenState,
    QECCompiler,
    ReadoutCode,
    RotatedSurfaceCode,
)
from epic.export.trace import (
    CompilationTrace,
    TraceRecorder,
    TRACE_SCHEMA_VERSION,
    TWO_QUBIT_GATES,
    trace_json_schema,
    TraceFrame,
    TraceOp,
    _qubit_records,
)
from tests.fixtures.qubit_positions import grid, place_qubits
from tests.fixtures.rsc_cnot import (
    RSC_CNOT_CONFIG,
    RSC_CNOT_OBSERVABLES,
    rsc_cnot_program,
)


@pytest.fixture(scope="module")
def compiled():
    return QECCompiler(RSC_CNOT_CONFIG).compile(rsc_cnot_program(), record_trace=True)


@pytest.fixture(scope="module")
def trace(compiled) -> CompilationTrace:
    assert compiled.trace is not None
    return compiled.trace


def _stim_layers(stim_text: str) -> list[list[str]]:
    """Gate names of each TICK-separated layer of a noiseless Stim program."""
    layers: list[list[str]] = [[]]
    for line in stim_text.splitlines():
        name = line.split(" ", 1)[0]
        if name == "TICK":
            layers.append([])
        elif name and not name.startswith(("DETECTOR", "OBSERVABLE_INCLUDE", "#")):
            layers[-1].append(name)
    return layers


def test_trace_is_off_by_default():
    compiled = QECCompiler(RSC_CNOT_CONFIG).compile(rsc_cnot_program())
    assert compiled.trace is None


def test_recording_does_not_change_the_circuit(compiled):
    plain = QECCompiler(RSC_CNOT_CONFIG).compile(rsc_cnot_program())
    assert compiled.to_stim_program(RSC_CNOT_OBSERVABLES) == plain.to_stim_program(
        RSC_CNOT_OBSERVABLES
    )


def test_every_gate_is_in_one_frame_and_owned_by_a_primitive(compiled, trace):
    gates = [op for op, _ in compiled.program.operations if op.name != "tick"]
    in_frames = [op for frame in trace.frames for op in frame.ops]
    assert len(in_frames) == len(gates)
    assert all(op.p >= 0 for op in in_frames)
    assert all(len(op.n) == len(op.q) for op in in_frames)
    starts = sorted(
        {start for op, start in compiled.program.operations if op.name != "tick"}
    )
    assert [frame.t for frame in trace.frames] == starts
    assert [frame.index for frame in trace.frames] == list(range(len(trace.frames)))


def test_frame_tick_points_at_its_layer_in_the_stim_output(compiled, trace):
    layers = _stim_layers(compiled.to_stim_program(RSC_CNOT_OBSERVABLES))
    for frame in trace.frames:
        assert sorted(layers[frame.tick]) == sorted(op.g for op in frame.ops)


def test_program_operations_link_to_frames_and_primitives(trace):
    by_name = {op.name: op for op in trace.program}
    # AllocCode emits no gate: no frame.
    assert [op.frames for op in trace.program if op.name == "AllocCode"] == [None] * 3
    # The three patches are initialized in parallel, from the first step.
    assert {
        by_name[n].frames[0] for n in ("init_ancilla", "init_control", "init_target")
    } == {0}
    # MZZ comes before MXX, and the logical readouts end the program.
    assert by_name["MZZ_ac"].frames[0] < by_name["MXX_ct"].frames[0]
    assert by_name["LZ_target"].frames[1] == len(trace.frames) - 1
    for op in trace.program:
        for p in op.primitives:
            assert trace.primitives[p].program_op == op.index
        if op.frames is not None:
            first, last = op.frames
            assert trace.frames_of_program_op(op.index)[0] == first
            assert trace.frames_of_program_op(op.index)[-1] == last
    for frame in trace.frames:
        for p in frame.primitives:
            assert trace.primitives[p].program_op in frame.program_ops


def test_overlapping_primitives_get_different_lanes(trace):
    for frame in trace.frames:
        lanes = [trace.primitives[p].lane for p in frame.primitives]
        assert len(lanes) == len(set(lanes))


def test_primitive_qubits_resolve_to_their_nodes(trace):
    for frame in trace.frames:
        for op in frame.ops:
            primitive = trace.primitives[op.p]
            for qubit, node in zip(op.q, op.n):
                assert primitive.qubits[qubit] == node


def test_reused_physical_qubits_are_drawn_on_the_node_of_their_time(trace):
    # Check ancillas are freed after each syndrome extraction and reallocated:
    # in this program some physical qubits serve several Tanner nodes.
    nodes_of_qubit: dict[int, set[int]] = {}
    for frame in trace.frames:
        for op in frame.ops:
            for qubit, node in zip(op.q, op.n):
                nodes_of_qubit.setdefault(qubit, set()).add(node)
    assert any(len(nodes) > 1 for nodes in nodes_of_qubit.values())


def test_unclaimed_gates_use_the_node_their_qubit_has_at_that_time(monkeypatch):
    # Build the trace twice from the same recording: once as recorded, once
    # forgetting which primitive emitted every gate but each primitive's
    # first. The fallback must put every gate on the same nodes.
    original_build = TraceRecorder.build
    builds: list[CompilationTrace] = []

    def build(self, compiled):
        builds.append(original_build(copy.deepcopy(self), compiled))
        first: dict[int, int] = {}
        for op_index, owner in sorted(self._op_owner.items()):
            first.setdefault(owner, op_index)
        self._op_owner = {i: o for i, o in self._op_owner.items() if first[o] == i}
        builds.append(original_build(self, compiled))
        return builds[-1]

    monkeypatch.setattr(TraceRecorder, "build", build)
    QECCompiler(RSC_CNOT_CONFIG).compile(rsc_cnot_program(), record_trace=True)
    claimed, unclaimed = builds

    assert any(op.p == -1 for frame in unclaimed.frames for op in frame.ops)
    assert [(op.q, op.n) for frame in unclaimed.frames for op in frame.ops] == [
        (op.q, op.n) for frame in claimed.frames for op in frame.ops
    ]


def test_layout_places_every_node_in_its_panel_without_overlap(trace):
    seen = set()
    for node in trace.nodes:
        panel = trace.panels[node.panel]
        x, y = node.xy
        assert panel.x <= x <= panel.x + panel.w
        assert panel.y <= y <= panel.y + panel.h
        assert node.xy not in seen
        seen.add(node.xy)
    for i, a in enumerate(trace.panels):
        for b in trace.panels[i + 1 :]:
            assert (
                a.x + a.w <= b.x
                or b.x + b.w <= a.x
                or a.y + a.h <= b.y
                or b.y + b.h <= a.y
            )


def test_json_round_trip(trace):
    assert CompilationTrace.from_json(trace.to_json()) == trace


def test_absent_optional_fields_round_trip(trace):
    # to_json drops None values: every field that can be None needs a default.
    edited = copy.deepcopy(trace)
    edited.primitives[0].program_op = None
    edited.primitives[0].frames = None
    edited.program[0].frames = None
    assert CompilationTrace.from_json(edited.to_json()) == edited


def test_unknown_fields_are_ignored_and_other_versions_refused(trace):
    data = json.loads(trace.to_json())
    data["added_in_a_later_minor_change"] = [1, 2, 3]
    assert CompilationTrace.from_json(json.dumps(data)) == trace
    data["schema_version"] = "epic.trace/2"
    with pytest.raises(ValueError, match="epic.trace/2"):
        CompilationTrace.from_json(json.dumps(data))


def _properties(schema: dict) -> list[tuple[str, dict]]:
    """(model.field, field schema) for every field of every model of the schema."""
    models = {"CompilationTrace": schema, **schema["$defs"]}
    return [
        (f"{model}.{name}", field)
        for model, definition in models.items()
        for name, field in definition["properties"].items()
    ]


def test_the_schema_describes_every_field():
    schema = trace_json_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["schema_version"]["const"] == TRACE_SCHEMA_VERSION
    undescribed = [
        name for name, field in _properties(schema) if not field.get("description")
    ]
    assert undescribed == []
    # Descriptions are Markdown, for readers outside Python.
    assert not any("``" in field["description"] for _, field in _properties(schema))
    json.dumps(schema)


def test_traces_follow_the_schema(trace):
    jsonschema = pytest.importorskip("jsonschema")
    schema = trace_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(json.loads(trace.to_json()), schema)
    broken = json.loads(trace.to_json())
    broken["frames"][0]["ops"][0]["n"] = "not a list"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(broken, schema)


def _two_qubit_frames(trace) -> dict[tuple[int, int], list[int]]:
    """(primitive, node) -> frames where that primitive has a 2-qubit gate on it."""
    frames: dict[tuple[int, int], list[int]] = {}
    for frame in trace.frames:
        for op in frame.ops:
            if op.g.upper() in TWO_QUBIT_GATES:
                for node in op.n:
                    frames.setdefault((op.p, node), []).append(frame.index)
    return frames


def test_a_stabilizer_starts_at_its_primitives_first_two_qubit_gate(trace):
    two_qubit = _two_qubit_frames(trace)
    assert trace.stabilizers
    for s in trace.stabilizers:
        assert s.first <= s.last
        assert s.first == two_qubit[(s.p, s.c)][0]
    # Only resets before the first CNOT: nothing holds yet.
    first_cnot = min(f for frames in two_qubit.values() for f in frames)
    assert first_cnot > 0
    assert all(not trace.stabilizers_at(k) for k in range(first_cnot))


def test_a_check_has_one_version_at_a_time(trace):
    versions: dict[int, list[tuple[int, int]]] = {}
    for s in trace.stabilizers:
        versions.setdefault(s.c, []).append((s.first, s.last))
    for spans in versions.values():
        spans.sort()
        for (_, last), (first, _) in zip(spans, spans[1:]):
            assert last < first


def test_surgery_extends_checks_and_the_split_restores_them(trace):
    def support(s):
        graph = trace.graphs[trace.primitives[s.p].graph]
        return frozenset(d for d, c, _ in graph.edges if c == s.c)

    by_check: dict[int, list] = {}
    for s in sorted(trace.stabilizers, key=lambda s: s.first):
        by_check.setdefault(s.c, []).append(support(s))
    # Some boundary check grows for a merge and shrinks back at the split.
    assert any(
        before == after != merged
        for supports in by_check.values()
        for before, merged, after in zip(supports, supports[1:], supports[2:])
    )
    # The merge-region checks are gone at the end; only the patches' remain.
    last = trace.frames[-1].index
    assert trace.stabilizers_at(last)
    assert all(
        "merged" not in trace.primitives[s.p].tag for s in trace.stabilizers_at(last)
    )


def test_measuring_a_patch_ends_its_stabilizers(trace):
    readout = next(p for p in trace.primitives if p.tag == "readout_LZ_control")
    end = readout.frames[1]
    control_checks = {
        i
        for i, n in enumerate(trace.nodes)
        if n.group == "control_patch" and n.kind == "check"
    }
    assert any(s.c in control_checks for s in trace.stabilizers_at(end))
    assert not any(s.c in control_checks for s in trace.stabilizers_at(end + 1))


def test_edges_at_follow_the_stabilizers(trace):
    k = trace.stabilizers[len(trace.stabilizers) // 2].first
    checks = {s.c for s in trace.stabilizers_at(k)}
    edges = trace.edges_at(k)
    assert edges and {c for _, c, _ in edges} == checks


def _patch(name: str = "p"):
    return RotatedSurfaceCode.from_distance(
        distance=3, system_coordinate=(0, 0), code_name=name
    )


def test_a_code_allocated_again_keeps_its_nodes_and_a_new_one_gets_its_own_group():
    first, second = _patch(), _patch()
    recorder = TraceRecorder()
    recorder.on_code_allocated("patch", first)
    recorder.on_code_allocated("patch", first)  # freed, then allocated again
    recorder.on_code_allocated("patch", second)  # another code, same name
    groups = recorder._node_group
    first_nodes = list(first.tanner_graph.variable_nodes)
    second_nodes = list(second.tanner_graph.variable_nodes)
    assert {groups[n.id] for n in first_nodes} == {"patch"}
    assert {groups[n.id] for n in second_nodes} == {"patch (2)"}


def test_freed_and_new_codes_at_the_same_place_get_separate_panels():
    program = [
        AllocCode(
            target_code=_patch(), code_varname="patch", logical_qubits_varnames=["a"]
        ),
        InitCode(targets=["patch"], initial_state=PauliEigenState.Z_plus, tag="init_a"),
        ReadoutCode(targets=["patch"], tag="read_a"),
        FreeCode(code_varname="patch"),
        AllocCode(
            target_code=_patch("q"),
            code_varname="patch2",
            logical_qubits_varnames=["b"],
        ),
        InitCode(
            targets=["patch2"], initial_state=PauliEigenState.Z_plus, tag="init_b"
        ),
        ReadoutCode(targets=["patch2"], tag="read_b"),
    ]
    trace = QECCompiler(RSC_CNOT_CONFIG).compile(program, record_trace=True).trace
    assert [p.title for p in trace.panels] == [
        "patch  ·  system (0, 0)",
        "patch2  ·  system (0, 0)",
    ]
    assert len({n.xy for n in trace.nodes}) == len(trace.nodes)
    assert [op.name for op in trace.program][3] == "FreeCode"
    assert all(op.name for op in trace.program)


def _alive_over(trace, node: int, first: int, last: int) -> bool:
    return any(a <= first and last <= b for a, b in trace.nodes[node].alive)


def test_gates_and_stabilizers_are_on_nodes_alive_then(trace):
    for frame in trace.frames:
        for op in frame.ops:
            for node in op.n:
                assert _alive_over(trace, node, frame.index, frame.index)
    for s in trace.stabilizers:
        graph = trace.graphs[trace.primitives[s.p].graph]
        for node in {s.c} | {d for d, c, _ in graph.edges if c == s.c}:
            assert _alive_over(trace, node, s.first, s.last)


def test_a_merge_region_lives_from_its_first_gate_to_its_last(trace):
    for tag in ("MZZ_ac", "MXX_ct"):
        surgery = next(op for op in trace.program if op.name == tag)
        nodes = [i for i, n in enumerate(trace.nodes) if n.group == tag]
        assert nodes
        for node in nodes:
            gates = [f.index for f in trace.frames for op in f.ops if node in op.n]
            [(first, last)] = trace.nodes[node].alive
            assert first == min(gates) > 0
            assert max(gates) <= last < trace.frames[-1].index
            assert surgery.frames[0] <= first and last <= surgery.frames[1]


def test_a_code_never_freed_lives_from_its_first_gate_to_the_end(trace):
    end = trace.frames[-1].index
    for group in ("ancilla_patch", "control_patch", "target_patch"):
        nodes = [i for i, n in enumerate(trace.nodes) if n.group == group]
        first = min(
            f.index for f in trace.frames for op in f.ops if set(op.n) & set(nodes)
        )
        assert {tuple(map(tuple, trace.nodes[i].alive)) for i in nodes} == {
            ((first, end),)
        }


# -- physical qubits ----------------------------------------------------------


def test_qubits_record_which_node_each_qubit_stands_for(trace):
    assert [q.index for q in trace.qubits] == list(range(len(trace.qubits)))
    gated = {q for frame in trace.frames for op in frame.ops for q in op.q}
    assert len(trace.qubits) == 1 + max(gated)
    for frame in trace.frames:
        for op in frame.ops:
            for q, n in zip(op.q, op.n):
                assert trace.node_of_qubit_at(q, frame.index) == n
    for qubit in trace.qubits:
        spans = [(role.first, role.last) for role in qubit.roles]
        assert all(a <= b for a, b in spans)
        assert all(s[1] < t[0] for s, t in zip(spans, spans[1:]))
    # Reuse shows: a qubit measures a check of one patch, then of another.
    assert any(
        len({trace.nodes[role.node].group for role in qubit.roles}) > 1
        for qubit in trace.qubits
    )
    # The default memory gives no positions.
    assert not trace.has_positions()
    assert trace.position_at(0, 0) is None


def test_qubit_positions_come_from_the_memory(monkeypatch):
    where = grid(columns=8, pitch=2.5)
    place_qubits(monkeypatch, where)
    trace = (
        QECCompiler(RSC_CNOT_CONFIG)
        .compile(rsc_cnot_program(), record_trace=True)
        .trace
    )
    assert trace.has_positions()
    last = len(trace.frames) - 1
    for qubit in trace.qubits:
        if not qubit.roles:
            continue
        assert [(e.frame, e.coords) for e in qubit.track] == [
            (qubit.roles[0].first, list(where(qubit.index)))
        ]
        assert trace.position_at(qubit.index, last) == list(where(qubit.index))
    assert CompilationTrace.from_json(trace.to_json()) == trace


def _step(index: int, *ops: TraceOp) -> TraceFrame:
    return TraceFrame(
        index=index, t=index, tick=index, ops=list(ops), primitives=[], program_ops=[]
    )


def test_a_qubit_that_moves_gets_a_new_track_entry():
    frames = [_step(k, TraceOp(g="H", q=[0], n=[0], p=-1)) for k in range(4)]
    seen = [
        (0, 0, 0, (0.0, 0.0)),
        (1, 1, 0, (0.0, 0.0)),  # same place: no new entry
        (2, 2, 0, (1.0, 0.0)),  # moved
        (3, 3, 0, (1.0, 0.0)),
    ]
    (qubit,) = _qubit_records(frames, seen)
    assert [(e.frame, e.coords) for e in qubit.track] == [
        (0, [0.0, 0.0]),
        (2, [1.0, 0.0]),
    ]
    assert [(r.node, r.first, r.last) for r in qubit.roles] == [(0, 0, 3)]
    trace = CompilationTrace(frames=frames, qubits=[qubit])
    assert trace.position_at(0, 1) == [0.0, 0.0]
    assert trace.position_at(0, 3) == [1.0, 0.0]
