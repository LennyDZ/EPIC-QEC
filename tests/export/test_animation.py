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
    write_frame_svgs,
)
from epic.export.trace import TracePosition
from tests.fixtures.qubit_positions import grid, place_qubits
from tests.fixtures.rsc_cnot import RSC_CNOT_CONFIG, rsc_cnot_program

SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture(scope="module")
def trace():
    return (
        QECCompiler(RSC_CNOT_CONFIG)
        .compile(rsc_cnot_program(), record_trace=True)
        .trace
    )


def _frames(svg_text: str) -> list[ET.Element]:
    root = ET.fromstring(svg_text)
    return [g for g in root.iter(f"{SVG}g") if g.get("class") == "f"]


def test_animation_has_one_linked_group_per_frame(trace):
    frames = _frames(render_animation_svg(trace))
    assert [g.get("id") for g in frames] == [f"f{i}" for i in range(len(trace.frames))]
    for group, frame in zip(frames, trace.frames):
        assert group.get("data-t") == str(frame.t)
        assert group.get("data-tick") == str(frame.tick)
        assert group.get("data-ops") == " ".join(map(str, frame.program_ops))
        assert group.get("data-prims") == " ".join(map(str, frame.primitives))
        assert "animation-delay" in group.get("style")


def test_every_href_points_at_a_definition(trace):
    root = ET.fromstring(render_animation_svg(trace))
    ids = {el.get("id") for el in root.iter() if el.get("id")}
    hrefs = {el.get("href")[1:] for el in root.iter(f"{SVG}use")}
    assert hrefs <= ids


def test_frame_svg_is_static_and_shows_one_frame(trace):
    svg = render_frame_svg(trace, 5)
    assert [g.get("id") for g in _frames(svg)] == ["f5"]
    assert "@keyframes" not in svg


def test_write_frame_svgs_writes_one_file_per_frame(trace, tmp_path):
    paths = write_frame_svgs(trace, tmp_path)
    assert len(paths) == len(trace.frames)
    ET.parse(paths[-1])


def test_program_svg_and_viewer(trace):
    ET.fromstring(render_program_svg(trace))
    html = render_viewer_html(trace)
    assert html.count('class="f"') == len(trace.frames)
    assert "MZZ_ac" in html and "const PROGRAM" in html


def test_visual_output_path_must_be_an_svg(tmp_path):
    with pytest.raises(ValueError, match=".svg"):
        QECCompiler(RSC_CNOT_CONFIG).compile(
            rsc_cnot_program(), visual_output_path=tmp_path / "cnot.pdf"
        )
    assert not (tmp_path / "cnot.pdf").exists()


def test_compile_writes_the_animation_to_visual_output_path(tmp_path):
    path = tmp_path / "anim" / "cnot.svg"
    compiled = QECCompiler(RSC_CNOT_CONFIG).compile(
        rsc_cnot_program(), visual_output_path=path
    )
    assert compiled.trace is not None
    assert len(_frames(path.read_text())) == len(compiled.trace.frames)


def test_program_without_gates_renders_an_empty_animation():
    alloc = rsc_cnot_program()[0]
    program = [alloc, FreeCode(code_varname=alloc.code_varname)]
    trace = QECCompiler(RSC_CNOT_CONFIG).compile(program, record_trace=True).trace
    assert trace.frames == []
    for svg in (render_animation_svg(trace, hold=0.0), render_program_svg(trace)):
        ET.fromstring(svg)


def _stabilizer_paths(svg_text: str) -> list[ET.Element]:
    root = ET.fromstring(svg_text)
    return [
        p for p in root.iter(f"{SVG}path") if "st" in (p.get("class") or "").split()
    ]


def test_animation_draws_stabilizers_over_the_frames_they_hold(trace):
    paths = _stabilizer_paths(render_animation_svg(trace))
    spans = {(int(p.get("data-a")), int(p.get("data-b"))) for p in paths}
    assert spans == {(s.first, s.last) for s in trace.stabilizers}
    for path in paths:
        length = int(path.get("data-b")) - int(path.get("data-a")) + 1
        assert f"s{length}" in path.get("class").split()


def test_frame_svg_draws_only_the_stabilizers_holding_then(trace):
    assert not _stabilizer_paths(render_frame_svg(trace, 0))
    k = trace.stabilizers[len(trace.stabilizers) // 2].first
    paths = _stabilizer_paths(render_frame_svg(trace, k))
    assert paths
    for path in paths:
        assert int(path.get("data-a")) <= k <= int(path.get("data-b"))
    drawn = sum(path.get("d").count("M") for path in paths)
    assert drawn == len(trace.edges_at(k))


def test_one_step_operations_stay_visible_in_the_program_map(trace):
    from epic.export.animation import SHORT_BOX

    short = [op for op in trace.program if op.frames and op.frames[0] == op.frames[1]]
    assert short  # the readouts
    for svg in (render_program_svg(trace), render_animation_svg(trace)):
        root = ET.fromstring(svg)
        texts = {t.text for t in root.iter(f"{SVG}text")}
        for op in short:
            assert op.name in texts
        marked = [el for el in root.iter() if "pk" in (el.get("class") or "").split()]
        assert marked
    root = ET.fromstring(render_program_svg(trace))
    for rect in root.iter(f"{SVG}rect"):
        if "pk" in (rect.get("class") or "").split():
            assert float(rect.get("width")) >= SHORT_BOX


def test_program_map_labels_of_a_row_do_not_overlap():
    from epic.export.animation import _place_label

    taken: list[tuple[float, float]] = []
    bounds = (0.0, 500.0)
    # Two long boxes starting at the same step: the second name moves right.
    first = _place_label("init_main_patch", (10, 200), False, bounds, 6.0, taken)
    second = _place_label("MZZ_ca", (10, 400), False, bounds, 6.0, taken)
    assert first == (14, "start")
    assert second is not None and second[0] >= 14 + 6.0 * len("init_main_patch")
    # A marker at the right edge is named before it.
    third = _place_label("readout", (493, 7), True, bounds, 6.0, taken)
    assert third == (490, "end")
    # No room left: no label.
    assert _place_label("x" * 100, (10, 20), False, bounds, 6.0, taken) is None


def test_one_and_two_step_operations_are_markers_at_any_width():
    from epic.export.animation import _map_box

    def x_of(frame):
        return 20.0 * frame  # wide steps: even one step is wider than SHORT_BOX

    assert _map_box(21, 21, x_of, 0, 2000)[2]
    assert _map_box(20, 21, x_of, 0, 2000)[2]
    assert not _map_box(0, 21, x_of, 0, 2000)[2]


def _texts(svg_text: str) -> set[str]:
    return {t.text for t in ET.fromstring(svg_text).iter(f"{SVG}text")}


def _drawn_data_qubits(svg_text: str) -> int:
    """Data-qubit dots of the canvas (the legend's sample left out)."""
    return sum(
        p.get("d").count("h0")
        for p in ET.fromstring(svg_text).iter(f"{SVG}path")
        if p.get("class") == "dv" and p.get("d") != "M5 0h0"
    )


def test_a_merge_region_is_drawn_only_while_allocated(trace):
    region = [i for i, n in enumerate(trace.nodes) if n.group == "MZZ_ac"]
    [(first, last)] = trace.nodes[region[0]].alive
    assert first > 0 and last + 1 < len(trace.frames)

    for k in (0, first - 1, first, last, last + 1):
        alive = sum(
            1
            for n in trace.nodes
            if n.kind == "data" and any(a <= k <= b for a, b in n.alive)
        )
        assert _drawn_data_qubits(render_frame_svg(trace, k)) == alive
    region_data = sum(1 for i in region if trace.nodes[i].kind == "data")
    before = _drawn_data_qubits(render_frame_svg(trace, first - 1))
    assert _drawn_data_qubits(render_frame_svg(trace, first)) >= before + region_data

    # Animated: the region's nodes sit in a group timed to its life.
    root = ET.fromstring(render_animation_svg(trace))
    timed = [
        g
        for g in root.iter(f"{SVG}g")
        if "st" in (g.get("class") or "").split()
        and (g.get("data-a"), g.get("data-b")) == (str(first), str(last))
    ]
    assert any(p.get("class") == "dv" for g in timed for p in g.iter(f"{SVG}path"))
    assert f"s{last - first + 1}" in timed[0].get("class").split()


def test_a_panel_is_drawn_while_one_of_its_nodes_is(trace):
    # Give the merge region a panel of its own (as codes without coordinates
    # get), and check that the panel comes and goes with it.
    from epic.export.trace import TracePanel

    trace = trace.model_copy(deep=True)
    trace.panels.append(TracePanel(title="region only", x=0, y=0, w=1, h=1))
    region = [n for n in trace.nodes if n.group == "MZZ_ac"]
    for node in region:
        node.panel = len(trace.panels) - 1
    [(first, last)] = region[0].alive
    for k, shown in (
        (first - 1, False),
        (first, True),
        (last, True),
        (last + 1, False),
    ):
        assert ("region only" in _texts(render_frame_svg(trace, k))) is shown


# -- physical qubits: labels in the code view, and the device view ------------


@pytest.fixture(scope="module")
def placed_trace():
    """The CNOT with qubits on a grid (as a memory with a layout would place
    them), and qubit 0 moving left of the grid at frame 40."""
    patch = pytest.MonkeyPatch()
    place_qubits(patch, grid(columns=8, pitch=2.5))
    try:
        trace = (
            QECCompiler(RSC_CNOT_CONFIG)
            .compile(rsc_cnot_program(), record_trace=True)
            .trace
        )
    finally:
        patch.undo()
    trace.qubits[0].track.append(TracePosition(frame=40, coords=[-2.5, 0.0]))
    return trace


def _ids(svg_text: str) -> set[str]:
    return {el.get("id") for el in ET.fromstring(svg_text).iter() if el.get("id")}


def _numbers(root: ET.Element) -> dict[str, tuple[str, str]]:
    """Qubit index labels of the device view: index -> (x, y) of its site."""
    return {
        t.text: (t.get("x"), t.get("y"))
        for t in root.iter(f"{SVG}text")
        if t.text and t.text.isdigit()
    }


def test_code_view_labels_each_node_with_its_qubit(trace):
    hidden = ET.fromstring(render_animation_svg(trace))
    assert "qlabels" not in hidden.get("class")
    labels = [t.text for t in hidden.iter(f"{SVG}text") if t.get("class") == "ql"]
    assert len(labels) == sum(len(q.roles) for q in trace.qubits)
    shown = ET.fromstring(render_frame_svg(trace, 70, qubit_labels=True))
    assert "qlabels" in shown.get("class")
    in_frame = {t.text for t in shown.iter(f"{SVG}text") if t.get("class") == "ql"}
    assert in_frame == {
        f"q{q.index}"
        for q in trace.qubits
        for role in q.roles
        if role.first <= 70 <= role.last
    }


def test_device_view_without_positions_lays_qubits_out_in_index_order(trace):
    svg = render_animation_svg(trace, view="device")
    root = ET.fromstring(svg)
    assert root.get("data-view") == "device"
    assert "index order" in svg
    assert [g.get("id") for g in _frames(svg)] == [
        f"df{i}" for i in range(len(trace.frames))
    ]
    hrefs = {el.get("href")[1:] for el in root.iter(f"{SVG}use")}
    assert hrefs <= _ids(svg)
    # Its ids differ from the code view's, so both fit in one page.
    assert not _ids(svg) & _ids(render_animation_svg(trace))
    used = [str(q.index) for q in trace.qubits if q.roles]
    assert sorted(_numbers(root), key=int) == used


def test_device_view_draws_gates_between_qubit_positions(placed_trace):
    k, op = next(
        (frame.index, op)
        for frame in placed_trace.frames
        for op in frame.ops
        if op.g == "CX" and 0 not in op.q
    )
    svg = render_frame_svg(placed_trace, k, view="device")
    assert "where the quantum memory places them" in svg
    at = _numbers(ET.fromstring(svg))
    (ax, ay), (bx, by) = at[str(op.q[0])], at[str(op.q[1])]
    assert f"M{ax} {ay}L{bx} {by}" in svg


def test_device_view_shows_a_move(placed_trace):
    svg = render_animation_svg(placed_trace, view="device")
    with_moves = [
        g.get("id")
        for g in _frames(svg)
        if any(p.get("class") == "mv" for p in g.iter(f"{SVG}path"))
    ]
    assert with_moves == ["df40"]

    def x_of_qubit_0(k: int) -> float:
        root = ET.fromstring(render_frame_svg(placed_trace, k, view="device"))
        return float(_numbers(root)["0"][0])

    assert x_of_qubit_0(41) < x_of_qubit_0(39)  # moved left of the grid


def test_viewer_offers_qubit_labels_and_the_device_view_with_positions(
    trace, placed_trace
):
    plain = render_viewer_html(trace)
    assert plain.count('class="epic-anim') == 1
    assert 'id="v-qubits"' in plain and 'data-pick="device"' not in plain
    placed = render_viewer_html(placed_trace)
    assert placed.count('class="epic-anim') == 2
    assert 'data-pick="device"' in placed
    ids = re.findall(r'\bid="([^"]+)"', placed)
    assert len(ids) == len(set(ids))


def test_unknown_view_is_refused(trace):
    with pytest.raises(ValueError, match="view"):
        render_animation_svg(trace, view="hardware")
