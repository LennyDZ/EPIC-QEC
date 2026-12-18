# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Codes freed with FreeCode: their names and physical qubits can be reused."""

import pytest
import stim

from epic import (
    AllocCode,
    FreeCode,
    InitCode,
    PauliEigenState,
    QECCompiler,
    ReadoutCode,
    RotatedSurfaceCode,
)
from tests.fixtures.rsc_cnot import RSC_CNOT_CONFIG

PATCH_QUBITS = 17  # d=3 rotated surface code: 9 data + 8 checks


def _patch(name: str = "p") -> RotatedSurfaceCode:
    return RotatedSurfaceCode.from_distance(
        distance=3, system_coordinate=(0, 0), code_name=name
    )


def _alloc(code, name: str, logical: str) -> AllocCode:
    return AllocCode(
        target_code=code, code_varname=name, logical_qubits_varnames=[logical]
    )


def _use(name: str, tag: str) -> list:
    return [
        InitCode(
            targets=[name], initial_state=PauliEigenState.Z_plus, tag=f"init_{tag}"
        ),
        ReadoutCode(targets=[name], tag=f"read_{tag}"),
    ]


def _life(code, name: str, logical: str, tag: str) -> list:
    return [_alloc(code, name, logical), *_use(name, tag), FreeCode(code_varname=name)]


def _circuit(compiled) -> stim.Circuit:
    """The noiseless circuit, checked to have deterministic detectors and observables."""
    observables = [[obs.tag] for obs in compiled.observables]
    circuit = stim.Circuit(compiled.to_stim_program(observables))
    circuit.detector_error_model()  # raises on a random detector or observable
    samples = circuit.compile_detector_sampler().sample(64, append_observables=True)
    assert not samples.any()
    return circuit


def _frames_of(trace, op_indices) -> list[int]:
    ops = [trace.program[i] for i in op_indices]
    return [f for op in ops if op.frames for f in op.frames]


@pytest.mark.parametrize(
    "second_code, second_name",
    [("same", "patch"), ("new", "patch"), ("same", "patch2"), ("new", "patch2")],
)
def test_a_code_allocated_after_a_free_reuses_its_qubits(second_code, second_name):
    first = _patch("p")
    second = first if second_code == "same" else _patch("q")
    program = _life(first, "patch", "a", "1") + _life(second, second_name, "b", "2")
    compiled = QECCompiler(RSC_CNOT_CONFIG).compile(program, record_trace=True)

    assert _circuit(compiled).num_qubits == PATCH_QUBITS
    # Everything done to the second code comes after the first code's readout.
    trace = compiled.trace
    assert max(_frames_of(trace, [1, 2])) < min(_frames_of(trace, [5, 6]))


def test_the_same_code_object_is_drawn_in_place_and_a_new_one_apart():
    first, second = _patch("p"), _patch("q")
    program = (
        _life(first, "patch", "a", "1")
        + _life(second, "patch", "a", "2")
        + _life(first, "patch", "a", "3")
    )
    compiled = QECCompiler(RSC_CNOT_CONFIG).compile(program, record_trace=True)

    assert _circuit(compiled).num_qubits == PATCH_QUBITS
    assert [panel.title for panel in compiled.trace.panels] == [
        "patch  ·  system (0, 0)",
        "patch (2)  ·  system (0, 0)",
    ]
    assert len(compiled.trace.nodes) == 2 * PATCH_QUBITS


def test_an_allocation_written_before_a_free_runs_alongside():
    program = [
        _alloc(_patch("p"), "patch", "a"),
        _alloc(_patch("q"), "patch2", "b"),
        *_use("patch", "1"),
        *_use("patch2", "2"),
        FreeCode(code_varname="patch"),
        FreeCode(code_varname="patch2"),
    ]
    parsed = QECCompiler.parse_to_program(program)
    starts = {op.name: start for op, start in parsed.operations}
    assert starts["init_1"] == starts["init_2"]

    compiled = QECCompiler(RSC_CNOT_CONFIG).compile(program)
    assert _circuit(compiled).num_qubits == 2 * PATCH_QUBITS


def test_an_allocation_waits_for_every_free_written_before_it():
    program = [
        _alloc(_patch("p"), "patch", "a"),
        _alloc(_patch("q"), "patch2", "b"),
        *_use("patch", "1"),
        FreeCode(code_varname="patch"),
        *_use("patch2", "2"),
        *_use("patch2", "3"),  # patch2 is still busy when patch3 is allocated
        _alloc(_patch("r"), "patch3", "c"),
    ]
    parsed = QECCompiler.parse_to_program(program)
    ops = [(op.name, start, start + op.length) for op, start in parsed.operations]
    free_end = next(end for name, _, end in ops if name == "FreeCode")
    patch2_end = next(end for name, _, end in ops if name == "read_3")
    patch3_start = [start for name, start, _ in ops if name == "AllocCode"][-1]
    assert free_end <= patch3_start < patch2_end


def test_allocating_a_name_in_use_is_refused():
    with pytest.raises(ValueError, match="'patch' is already allocated"):
        QECCompiler.parse_to_program(
            [_alloc(_patch("p"), "patch", "a"), _alloc(_patch("q"), "patch", "b")]
        )
    with pytest.raises(ValueError, match="'a' is already allocated"):
        QECCompiler.parse_to_program(
            [_alloc(_patch("p"), "patch", "a"), _alloc(_patch("q"), "patch2", "a")]
        )


def test_one_code_object_cannot_be_allocated_twice_at_once():
    code = _patch("p")
    program = [
        _alloc(code, "patch", "a"),
        _alloc(code, "patch2", "b"),
        *_use("patch", "1"),
        *_use("patch2", "2"),
    ]
    with pytest.raises(ValueError, match="already allocated under another name"):
        QECCompiler(RSC_CNOT_CONFIG).compile(program)


def test_a_code_is_drawn_only_while_allocated():
    first, second = _patch("p"), _patch("q")
    program = (
        _life(first, "patch", "a", "1")
        + _life(second, "patch", "a", "2")
        + _life(first, "patch", "a", "3")
    )
    trace = QECCompiler(RSC_CNOT_CONFIG).compile(program, record_trace=True).trace

    spans: dict[str, set] = {}
    for node in trace.nodes:
        spans.setdefault(node.group, set()).add(tuple(map(tuple, node.alive)))
    frames = {op.name: op.frames for op in trace.program}
    assert spans == {
        # The same code, allocated twice: drawn for each life, not in between.
        "patch": {
            (
                (frames["init_1"][0], frames["read_1"][1]),
                (frames["init_3"][0], frames["read_3"][1]),
            )
        },
        "patch (2)": {((frames["init_2"][0], frames["read_2"][1]),)},
    }
