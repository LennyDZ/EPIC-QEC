# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""SVG and HTML renderings of a CompilationTrace."""

import re
import xml.etree.ElementTree as ET

import pytest

from epic import FreeCode, QECCompiler
from epic.export.animation import (
    render_animation_svg,
    render_frame_svg,
    render_program_svg,
    render_viewer_html,
)
from epic.export.trace import TracePosition
from tests.fixtures.rsc_cnot import RSC_CNOT_CONFIG, rsc_cnot_program


@pytest.fixture(scope="module")
def trace():
    compiler = QECCompiler(RSC_CNOT_CONFIG)
    return compiler.compile(rsc_cnot_program(), record_trace=True).trace


@pytest.fixture(scope="module")
def placed_trace(trace):
    """The same trace with its physical qubits on a grid; qubit 0 moves at frame 40."""
    placed = trace.model_copy(deep=True)
    for q in placed.qubits:
        q.track = [TracePosition(frame=0, coords=[q.index % 8, q.index // 8])]
    placed.qubits[0].track.append(TracePosition(frame=40, coords=[-1, 0]))
    return placed


def _elements(svg: str, tag: str, css_class: str) -> list[ET.Element]:
    """Elements of a drawing by tag and class. Fails if the SVG is malformed."""
    found = ET.fromstring(svg).iterfind(f".//{{*}}{tag}")
    return [e for e in found if css_class in e.get("class", "").split()]


def test_animation_has_one_group_per_frame(trace):
    groups = _elements(render_animation_svg(trace), "g", "f")
    assert [(g.get("id"), g.get("data-tick")) for g in groups] == [
        (f"f{frame.index}", str(frame.tick)) for frame in trace.frames
    ]


def test_frame_svg_shows_one_frame_without_animation(trace):
    svg = render_frame_svg(trace, 5)
    assert [g.get("id") for g in _elements(svg, "g", "f")] == ["f5"]
    assert "@keyframes" not in svg


def test_compile_writes_the_animation_as_svg_only(tmp_path):
    compiler = QECCompiler(RSC_CNOT_CONFIG)
    with pytest.raises(ValueError, match=".svg"):
        compiler.compile(rsc_cnot_program(), visual_output_path=tmp_path / "cnot.pdf")
    path = tmp_path / "anim" / "cnot.svg"
    compiled = compiler.compile(rsc_cnot_program(), visual_output_path=path)
    assert path.read_text() == render_animation_svg(compiled.trace)


def test_program_without_gates_renders_an_empty_animation():
    alloc = rsc_cnot_program()[0]
    program = [alloc, FreeCode(code_varname=alloc.code_varname)]
    trace = QECCompiler(RSC_CNOT_CONFIG).compile(program, record_trace=True).trace
    assert trace.frames == []
    for svg in (render_animation_svg(trace), render_program_svg(trace)):
        ET.fromstring(svg)


def test_stabilizers_are_drawn_while_they_hold(trace):
    paths = _elements(render_animation_svg(trace), "path", "st")
    assert {(int(p.get("data-a")), int(p.get("data-b"))) for p in paths} == {
        (s.first, s.last) for s in trace.stabilizers
    }
    # A static frame draws exactly the edges in effect then.
    paths = _elements(render_frame_svg(trace, 70), "path", "st")
    assert sum(p.get("d").count("M") for p in paths) == len(trace.edges_at(70)) > 0


def test_a_merge_region_is_drawn_only_while_allocated(trace):
    region = next(n for n in trace.nodes if n.group == "MZZ_ac")
    [(first, last)] = region.alive
    assert 0 < first <= last < len(trace.frames) - 1
    groups = _elements(render_animation_svg(trace), "g", "st")
    assert (str(first), str(last)) in {(g.get("data-a"), g.get("data-b")) for g in groups}


def test_code_view_can_label_nodes_with_their_physical_qubit(trace):
    svg = render_frame_svg(trace, 70, qubit_labels=True)
    standing = {
        f"q{q.index}" for q in trace.qubits for r in q.roles if r.first <= 70 <= r.last
    }
    assert {t.text for t in _elements(svg, "text", "ql")} == standing


def test_device_view_shows_a_move_when_the_qubit_arrives(placed_trace):
    groups = _elements(render_animation_svg(placed_trace, view="device"), "g", "f")
    moving = [g.get("id") for g in groups if g.find(".//*[@class='mv']") is not None]
    assert moving == ["df40"]


def test_viewer_has_a_device_view_only_with_positions(trace, placed_trace):
    assert 'data-pick="device"' not in render_viewer_html(trace)
    html = render_viewer_html(placed_trace)
    assert 'data-pick="device"' in html
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids))  # both views share the page
