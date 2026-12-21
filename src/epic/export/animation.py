# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Render a :class:`~epic.export.trace.CompilationTrace` as SVG.

No Matplotlib needed: the SVG is written as text.

- :func:`render_animation_svg` - one self-contained, animated SVG. The static
  part (panels, Tanner nodes, the program map) is drawn once; each frame
  is a small ``<g class="f">`` holding only what changes (gates, the active
  primitives' qubits, captions, the program-map cursor). Stabilizer edges,
  and the nodes and panels of codes and ancilla systems that are allocated
  for part of the run only (``TraceNode.alive``), hold over several frames,
  so they are elements of their own
  (``class="st" data-a="<first frame>" data-b="<last frame>"``). CSS
  shows one frame at a time, so the file plays in any browser, also inside
  ``<img>``. Each frame group carries ``id="f<k>"`` and ``data-t``,
  ``data-tick``, ``data-prims`` and ``data-ops`` (program operation indices),
  so a page that inlines the SVG can drive it: add the class ``manual`` to the
  ``<svg>``, and ``on`` to the frame to show and to the ``st`` elements whose
  ``[data-a, data-b]`` contains it.
- :func:`render_frame_svg` / :func:`write_frame_svgs` - standalone, static SVG
  of one frame / of every frame (one file each).
- :func:`render_program_svg` - the program map alone: program qubits as rows,
  program operations as boxes over the circuit time steps (frames) they span.
- :func:`render_viewer_html` - a single HTML file with the animation, a slider
  and the list of program operations; clicking an operation jumps to its
  frames. A starting point for a richer (e.g. React) viewer.

Two views (``view=`` in the animation and frame renderers):

- ``"code"`` (default): Tanner nodes on their panels, gates drawn on the nodes
  their qubits stand for. Each node also carries its physical qubit
  (``q<index>``) while the qubit stands for it, shown when the ``<svg>`` has
  the class ``qlabels`` (``qubit_labels=True``, or the viewer's toggle).
- ``"device"``: the physical qubits where the quantum memory places them
  (:attr:`~epic.export.trace.TraceQubit.track`), or in index order without
  positions; what each qubit stands for over time, gates between qubits, and
  a dashed line for each move. Its ids start with ``d``.

Reading a frame: circles are data qubits, squares are checks (red X, blue Z),
drawn while allocated: a code from its first gate to its free, a gadget's
ancilla system from its first gate to the measurement that frees it.
Gray lines are the stabilizers that hold at this step: each check with the
support it has in the primitive that last started measuring it, so checks
grow when lattice surgery merges patches and shrink back at the split, and
disappear once their data qubits are measured. Each active primitive has a
color; the qubits it works on at this step (those its gates touch and the
checks it is measuring, with their data qubits) get a halo of that color,
and its gates of this time step are drawn in its color: a line with a dot (control) and a ring (target) for CX, a
labelled ring for single-qubit gates (H, R reset, M measurement, MR, ...).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Sequence
from xml.sax.saxutils import escape

from .trace import (
    CONTROLLED_GATES,
    TWO_QUBIT_GATES,
    merge_spans,
)

if TYPE_CHECKING:
    from .trace import CompilationTrace, TraceFrame, TraceOp

SCALE = 22.0  # pixels per layout unit
MARGIN = 16
MIN_WIDTH = 640
DENSE_GRAPH_EDGES = 150
QUBIT_SPACING = 28.0  # device view: pixels between the two closest qubits (at SCALE)
MAX_STAGE_WIDTH = 1400.0  # device view: widest stage, in pixels
STAGE_PAD = 18.0  # device view: room around the qubits, in pixels
FONT = "system-ui,-apple-system,'Segoe UI',sans-serif"

# Primitive colors (categorical slots of the dataviz reference palette, minus
# blue and red, which mark Z and X checks). Light / dark mode values.
# Checked with the palette validator: the first three are distinguishable from
# each other everywhere on the canvas (all pairs, normal and color-blind
# vision, light and dark); with all six, neighbours in this order still are.
# They are not all distinguishable from the check colors, so primitives are
# drawn as halos, rings and lines, never as filled squares like the checks.
LANE_COLORS = [
    ("#f47230", "#e76624"),  # orange
    ("#00b894", "#00a888"),  # aqua
    ("#6a4ce2", "#9887ef"),  # violet
    ("#f2a600", "#d28e05"),  # yellow
    ("#ee7fac", "#e24d8b"),  # magenta
    ("#008a17", "#0aac23"),  # green
]

_GLYPH_LABELS = {
    "H": "H",
    "R": "R",
    "RZ": "R",
    "RX": "Rx",
    "RY": "Ry",
    "M": "M",
    "MZ": "M",
    "MX": "Mx",
    "MY": "My",
    "MR": "MR",
    "MRZ": "MR",
    "MRX": "MRx",
    "MRY": "MRy",
    "S_DAG": "S†",
    "SQRT_X": "√X",
    "SQRT_X_DAG": "√X†",
    "SQRT_Y": "√Y",
    "SQRT_Y_DAG": "√Y†",
    "SQRT_Z": "√Z",
    "SQRT_Z_DAG": "√Z†",
}


def _is_two_qubit(gate: str, nodes: Sequence[int]) -> bool:
    return gate.upper() in TWO_QUBIT_GATES and len(nodes) >= 2


def _glyph_label(gate: str) -> str:
    gate = gate.upper()
    return _GLYPH_LABELS.get(gate, gate[:3])


SHORT_BOX = 7.0  # pixels: the narrowest program-map box
SHORT_STEPS = 2  # an operation of at most this many steps is a marker


def _map_box(
    first: int, last: int, x_of: "Callable[[float], float]", lo: float, hi: float
) -> tuple[float, float, bool]:
    """Left edge and width of the program-map box of frames ``first..last``.

    An operation of one or two steps (a readout, a transversal gate) is a
    marker: drawn dark and named beside it, so it stands out from the long
    operation it often shares a step with. A box narrower than ``SHORT_BOX``
    pixels would be a sliver: it gets ``SHORT_BOX`` pixels, centred on its
    steps and kept within ``[lo, hi]``, and is a marker too. The last value
    says whether the box is a marker.
    """
    a = x_of(first) + 0.5
    b = x_of(last + 1) - 0.5
    if b - a >= SHORT_BOX:
        return a, b - a, last - first + 1 <= SHORT_STEPS
    a = min(max((a + b) / 2 - SHORT_BOX / 2, lo), hi - SHORT_BOX)
    return a, SHORT_BOX, True


def _place_label(
    name: str,
    box: tuple[float, float],
    short: bool,
    bounds: tuple[float, float],
    char_width: float,
    taken: list[tuple[float, float]],
) -> tuple[float, str] | None:
    """Where to write an operation's name on one program-map row.

    Inside its box (``box`` = left edge, width) when it fits, moved past the
    labels already written there if needed; for a short (widened) box, after
    it or else before it. Never over another label of the row (``taken``,
    their x-spans, which this updates) or outside ``bounds``. Returns
    ``(x, text-anchor)``, or ``None`` when there is no room.
    """
    a, width = box
    text = char_width * len(name)
    candidates = [
        (x, "start", x, x + text)
        for x in [a + 4] + sorted(h + 6 for _, h in taken if a <= h < a + width)
        if x + text <= a + width - 2
    ]
    if short:
        after = a + width + 3
        candidates += [
            (after, "start", after, after + text),
            (a - 3, "end", a - 3 - text, a - 3),
        ]
    for x, anchor, lo, hi in candidates:
        if lo < bounds[0] or hi > bounds[1]:
            continue
        if all(hi + 3 <= l or lo >= h + 3 for l, h in taken):
            taken.append((lo, hi))
            return x, anchor
    return None


def _num(value: float) -> str:
    rounded = round(value, 1)
    return str(int(rounded)) if rounded == int(rounded) else str(rounded)


def _style(
    duration: float,
    frame_count: int,
    hold: float,
    animate: bool,
    lengths: Iterable[int] = (),
    prefix: str = "",
) -> str:
    lanes_light = "".join(
        f".l{i}{{color:{light}}}" for i, (light, _) in enumerate(LANE_COLORS)
    )
    lanes_dark = "".join(
        f".l{i}{{color:{dark}}}" for i, (_, dark) in enumerate(LANE_COLORS)
    )
    css = (
        ":root,svg{--bg:#fff;--ink:#191919;--ink2:#666;--line:#c2c2c2;"
        "--panel:#f9f9f9;--edge-on:#6b6b6b;--map:#e7e7e7;"
        "--x:#ec4647;--z:#257de0;--y:#6a4ce2;--n:#9c9c9c}"
        f"{lanes_light}"
        "@media (prefers-color-scheme:dark){:root,svg{--bg:#191919;--ink:#efefef;"
        "--ink2:#9c9c9c;--line:#474747;--panel:#0b0b0b;"
        "--edge-on:#a8a8a8;--map:#303030;--x:#eb6263;--z:#338ced;--y:#9887ef;"
        f"--n:#666}}{lanes_dark}}}"
        "text{font-family:" + FONT + ";fill:var(--ink);font-size:11px}"
        ".s{fill:var(--ink2);font-size:10px}.b{font-weight:600;font-size:12px}"
        ".t{paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}"
        ".bg{fill:var(--bg)}.pn{fill:var(--panel);stroke:var(--line);stroke-width:1}"
        ".e1{stroke:var(--edge-on);stroke-width:1.2;fill:none}"
        ".e2{stroke:var(--edge-on);stroke-width:.8;fill:none;opacity:.35}"
        ".dv{stroke:var(--ink);stroke-width:11;stroke-linecap:round;fill:none}"
        ".dw{stroke:var(--bg);stroke-width:7.5;stroke-linecap:round;fill:none}"
        ".cX{fill:var(--x)}.cZ{fill:var(--z)}.cY{fill:var(--y)}.cN{fill:var(--n)}"
        ".hl{stroke:currentColor;stroke-width:22;stroke-linecap:round;fill:none;opacity:.28}"
        ".gl{stroke:currentColor;stroke-width:2.5;fill:none}"
        ".gd{stroke:currentColor;stroke-width:7;stroke-linecap:round;fill:none}"
        ".gr{fill:var(--bg);stroke:currentColor;stroke-width:2}"
        ".gt{font-size:7px;font-weight:600;text-anchor:middle;dominant-baseline:central}"
        ".sw{fill:currentColor}.un{color:var(--n)}"
        ".pm{fill:var(--map);stroke:var(--line)}.pk{fill:var(--ink2);stroke:none}"
        ".pa{fill:none;stroke:var(--ink);stroke-width:1.5}"
        ".cur{fill:var(--ink);opacity:.18}"
        ".ql{font-size:7px;fill:var(--ink2);display:none}.qlabels .ql{display:inline}"
        ".qo{stroke:var(--line);stroke-width:13;stroke-linecap:round;fill:none}"
        ".qi{stroke:var(--panel);stroke-width:9;stroke-linecap:round;fill:none}"
        ".mv{stroke:var(--ink2);stroke-width:1.2;stroke-dasharray:3 3;fill:none}"
    )
    if animate:
        total = max(frame_count * duration + hold, 1e-3)
        share = 100.0 * duration / total
        css += (
            f".f{{visibility:hidden;animation:epf {total:.3f}s step-end infinite}}"
            f"@keyframes epf{{0%{{visibility:visible}}{share:.4f}%,100%{{visibility:hidden}}}}"
            # Stabilizer edges hold for several frames: one keyframe rule per
            # length (in frames), each path delayed to its first frame.
            f".st{{visibility:hidden;animation-duration:{total:.3f}s;"
            "animation-timing-function:step-end;animation-iteration-count:infinite}"
        )
        for length in sorted(set(lengths)):
            css += (
                f".s{length}{{animation-name:es{length}}}"
                f"@keyframes es{length}{{0%{{visibility:visible}}"
                f"{share * length:.4f}%,100%{{visibility:hidden}}}}"
            )
        css += (
            "@media (prefers-reduced-motion:reduce){.f,.st{animation:none}"
            f"#{prefix}f0,.st.z{{visibility:visible}}}}"
            ".manual .f,.manual .st{animation:none;visibility:hidden}"
            ".manual .f.on,.manual .st.on{visibility:visible}"
        )
    else:
        css += ".f,.st{visibility:visible}"
    return f"<style>{css}</style>"


class _Canvas:
    """Geometry shared by every renderer: header, stage, legend and program map.

    This is the code view: Tanner nodes on their panels, gates drawn on the
    nodes their qubits stand for. :class:`_DeviceCanvas` draws the physical
    qubits instead. ``prefix`` starts every element id, so two renderings can
    share one HTML page.
    """

    view = "code"

    def __init__(
        self, trace: "CompilationTrace", scale: float = SCALE, prefix: str = ""
    ) -> None:
        self.trace = trace
        self.scale = scale
        self.prefix = prefix
        stage_width, stage_height = self.stage_size()
        self.width = max(MIN_WIDTH, int(stage_width) + 2 * MARGIN)
        most_active = max((len(f.primitives) for f in trace.frames), default=0)
        self.header_height = 44 + 15 * most_active + 22
        self.top = self.header_height
        self.canvas_height = int(stage_height)
        self.legend_y = self.top + self.canvas_height + 22
        self.map_top = self.legend_y + 34
        self.map_label_width = min(
            140, 12 + 6 * max((len(q) for q in trace.program_qubits), default=4)
        )
        self.row_height = 16
        self.map_height = self.row_height * max(1, len(trace.program_qubits)) + 14
        self.height = self.map_top + self.map_height + MARGIN
        frame_count = max(1, len(trace.frames))
        self.map_x0 = MARGIN + self.map_label_width
        self.map_right = self.width - MARGIN
        self.frame_width = (self.map_right - self.map_x0) / frame_count
        self.row_of = {name: i for i, name in enumerate(trace.program_qubits)}
        # Data nodes of each check, per graph; stabilizers per primitive.
        self.support: dict[tuple[int, int], list[int]] = {}
        for g, graph in enumerate(trace.graphs):
            for data, check, _ in graph.edges:
                self.support.setdefault((g, check), []).append(data)
        self.stabilizers_of: dict[int, list] = {}
        for stabilizer in trace.stabilizers:
            self.stabilizers_of.setdefault(stabilizer.p, []).append(stabilizer)
        # Halo paths (point sets) used by the frames, emitted once in <defs>.
        self.halos: dict[frozenset[tuple[str, str]], str] = {}
        labels = sorted(
            {
                _glyph_label(op.g)
                for frame in trace.frames
                for op in frame.ops
                if not _is_two_qubit(op.g, op.n)
            }
        )
        self.glyphs = {label: self.ref(f"k{i}") for i, label in enumerate(labels)}
        # Set by _svg: the frame of a static render (None: animated) and the
        # seconds per frame. Timed elements add their length (in frames) to
        # ``lengths``, for which the CSS needs a keyframe rule.
        self.frame: int | None = None
        self.duration = 0.0
        self.lengths: set[int] = set()
        self.last = max(len(trace.frames) - 1, 0)
        # A panel is drawn while one of its nodes is.
        spans_of_panel: dict[int, list[tuple[int, int]]] = {}
        for i, node in enumerate(trace.nodes):
            spans_of_panel.setdefault(node.panel, []).extend(self.alive(i))
        self.panel_spans = [
            merge_spans(spans_of_panel.get(p, [])) for p in range(len(trace.panels))
        ]

    def ref(self, name: str) -> str:
        """Element id ``name``, with this rendering's prefix."""
        return f"{self.prefix}{name}"

    def stage_size(self) -> tuple[float, float]:
        """Width and height of the stage (the drawing under the header), in pixels."""
        max_x = max((p.x + p.w for p in self.trace.panels), default=0.0)
        max_y = max((p.y + p.h for p in self.trace.panels), default=0.0)
        return max_x * self.scale, max_y * self.scale

    def points(self, op: "TraceOp", frame: "TraceFrame") -> list[tuple[str, str]]:
        """Where each target of ``op`` is drawn in ``frame``."""
        return [self.xy(n) for n in op.n]

    def working_points(
        self, primitive: int, frame: "TraceFrame"
    ) -> set[tuple[str, str]]:
        """Where the qubits ``primitive`` works on in ``frame`` are (its halo)."""
        return {self.xy(n) for n in self.working_nodes(primitive, frame)}

    def frame_extras(self, frame: "TraceFrame") -> str:
        """View-specific marks of one frame (the code view has none)."""
        return ""

    def stage(self, label_nodes: bool) -> list[str]:
        """The code view's stage: panels, stabilizers, nodes and their qubits."""
        return _code_stage(self, label_nodes)

    def legend(self) -> str:
        return _code_legend(self)

    def alive(self, node: int) -> list[tuple[int, int]]:
        """Frames ``[first, last]`` in which ``node`` is drawn."""
        spans = self.trace.nodes[node].alive
        return [(0, self.last)] if spans is None else spans

    def timed(
        self, first: int, last: int, mark_whole_run: bool = False
    ) -> tuple[str, str] | None:
        """Classes and attributes of an element shown in frames ``first``-``last``.

        Returns ``(classes, attributes)`` to put in its tag: the classes end
        with a space and the attributes start with one when not empty. An
        element shown in every frame needs neither, unless
        ``mark_whole_run`` (stabilizer paths always carry their frames). A
        static render keeps the ``st`` class and frames but no timing.
        ``None``: a static render of another frame leaves the element out.
        """
        if self.frame is not None and not first <= self.frame <= last:
            return None
        if not mark_whole_run and first <= 0 and last >= self.last:
            return "", ""
        attributes = f' data-a="{first}" data-b="{last}"'
        if self.frame is not None:
            return "st ", attributes
        length = last - first + 1
        self.lengths.add(length)
        classes = f"st s{length} " + ("z " if first == 0 else "")
        attributes += f' style="animation-delay:{first * self.duration:.3f}s"'
        return classes, attributes

    def halo(self, points: Iterable[tuple[str, str]]) -> str:
        """Id of the halo over ``points`` (registered on first use)."""
        key = frozenset(points)
        if key not in self.halos:
            self.halos[key] = self.ref(f"h{len(self.halos)}")
        return self.halos[key]

    def working_nodes(self, primitive: int, frame: "TraceFrame") -> set[int]:
        """Nodes ``primitive`` works on in ``frame``.

        Those its gates touch in that frame, plus the checks it is measuring
        (its stabilizers that hold then) and their data qubits. Not its whole
        graph: a primitive can reset a fresh ancilla many steps before it
        starts measuring anything.
        """
        nodes = {n for op in frame.ops if op.p == primitive for n in op.n}
        graph = self.trace.primitives[primitive].graph
        for stabilizer in self.stabilizers_of.get(primitive, ()):
            if stabilizer.first <= frame.index <= stabilizer.last:
                nodes.add(stabilizer.c)
                nodes.update(self.support.get((graph, stabilizer.c), ()))
        return nodes

    def xy(self, node: int) -> tuple[str, str]:
        x, y = self.trace.nodes[node].xy
        return _num(MARGIN + x * self.scale), _num(self.top + y * self.scale)

    def map_x(self, frame: float) -> float:
        return self.map_x0 + frame * self.frame_width


def _dots(points: Iterable[tuple[str, str]]) -> str:
    """Zero-length subpaths: with round caps, one dot per point."""
    return "".join(f"M{x} {y}h0" for x, y in points)


def _squares(points: Iterable[tuple[str, str]], size: float = 9.0) -> str:
    """One filled square per point (square caps render unevenly across browsers)."""
    half = size / 2
    side = _num(size)
    return "".join(
        f"M{_num(float(x) - half)} {_num(float(y) - half)}h{side}v{side}h-{side}z"
        for x, y in points
    )


def _marks(
    trace: "CompilationTrace", items: Sequence[tuple[int, tuple[str, str]]]
) -> str:
    """Node marks at the given points: circles for data nodes, squares for checks."""
    out = []
    data = [xy for i, xy in items if trace.nodes[i].kind == "data"]
    if data:
        out.append(f'<path class="dv" d="{_dots(data)}"/>')
        out.append(f'<path class="dw" d="{_dots(data)}"/>')
    for pauli in ("X", "Z", "Y", None):
        checks = [
            xy
            for i, xy in items
            if trace.nodes[i].kind == "check" and trace.nodes[i].pauli == pauli
        ]
        if checks:
            out.append(f'<path class="c{pauli or "N"}" d="{_squares(checks)}"/>')
    return "".join(out)


def _stabilizer_layer(canvas: _Canvas) -> str:
    """Edges of the stabilizers holding in the canvas' frame (``None``: all, animated).

    Each check is drawn with the support it has in the primitive that last
    started measuring it (``CompilationTrace.stabilizers``). Checks that hold
    over the same frames share one path.
    """
    trace = canvas.trace
    frame = canvas.frame
    # Dense graphs (typical of qLDPC codes) are drawn lighter so the gates of
    # the current step stay readable on top of them.
    dense = {
        g: len(graph.edges) > DENSE_GRAPH_EDGES for g, graph in enumerate(trace.graphs)
    }
    groups: dict[tuple[int, int, bool], list[str]] = {}
    for stabilizer in trace.stabilizers:
        if frame is not None and not stabilizer.first <= frame <= stabilizer.last:
            continue
        g = trace.primitives[stabilizer.p].graph
        cx, cy = canvas.xy(stabilizer.c)
        groups.setdefault((stabilizer.first, stabilizer.last, dense[g]), []).extend(
            "M{} {}L{} {}".format(*canvas.xy(data), cx, cy)
            for data in canvas.support.get((g, stabilizer.c), ())
        )
    out = []
    for (first, last, is_dense), segments in groups.items():
        classes, attributes = canvas.timed(first, last, mark_whole_run=True) or ("", "")
        out.append(
            f'<path class="{classes}{"e2" if is_dense else "e1"}"{attributes} '
            f'd="{"".join(segments)}"/>'
        )
    return "".join(out)


def _timed_group(canvas: _Canvas, first: int, last: int, content: str) -> str:
    """``content``, shown in frames ``first``-``last`` only."""
    timing = canvas.timed(first, last)
    if timing is None or not content:
        return ""
    classes, attributes = timing
    if not classes:
        return content
    return f'<g class="{classes.strip()}"{attributes}>{content}</g>'


def _node_marks(canvas: _Canvas, nodes: Sequence[int], label_nodes: bool) -> str:
    """Circles for the data nodes among ``nodes``, squares for the checks."""
    trace = canvas.trace
    out = [_marks(trace, [(i, canvas.xy(i)) for i in nodes])]
    for i in nodes:
        node = trace.nodes[i]
        if label_nodes or node.group == "unassigned qubits":
            x, y = canvas.xy(i)
            out.append(
                f'<text class="s" style="font-size:7px" x="{x}" y="{y}" dx="7" dy="-6">'
                f"{escape(node.tag)}</text>"
            )
    return "".join(out)


def _base(canvas: _Canvas, label_nodes: bool) -> tuple[str, str]:
    """Return (defs, base layer): what every frame shares."""
    trace = canvas.trace
    defs: list[str] = []
    base: list[str] = []

    # Glyphs.
    defs.append(
        f'<g id="{canvas.ref("tg")}"><circle class="gr" r="6"/>'
        '<path class="gl" style="stroke-width:1.5" d="M-6 0h12M0 -6v12"/></g>'
    )
    for label, gid in canvas.glyphs.items():
        defs.append(
            f'<g id="{gid}"><circle class="gr" r="8"/>'
            f'<text class="gt">{escape(label)}</text></g>'
        )

    # Program-map boxes (drawn in the base, outlined in frames).
    for op in trace.program:
        if op.frames is None:
            continue
        rows = sorted({canvas.row_of[t] for t in op.targets if t in canvas.row_of})
        if not rows:
            continue
        a, w, _ = _map_box(*op.frames, canvas.map_x, canvas.map_x0, canvas.map_right)
        rects = "".join(
            f'<rect x="{_num(a)}" y="{canvas.map_top + r * canvas.row_height + 2}" '
            f'width="{_num(w)}" height="{canvas.row_height - 4}" rx="2"/>'
            for r in rows
        )
        defs.append(f'<g id="{canvas.ref(f"po{op.index}")}">{rects}</g>')

    W, H = canvas.width, canvas.height
    base.append(f'<rect class="bg" width="{W}" height="{H}"/>')
    title = trace.program_name or "Compiled program"
    base.append(
        f'<text class="b" x="{MARGIN}" y="20">{escape(title)}'
        f'<tspan class="s" dx="8">{len(trace.frames)} time steps · '
        f"{len(trace.primitives)} primitives · {len(trace.program)} program operations"
        "</tspan></text>"
    )
    base.extend(canvas.stage(label_nodes))
    base.append(canvas.legend())

    # Program map.
    top = canvas.map_top
    base.append(
        f'<text class="s" x="{MARGIN}" y="{top - 6}">Program map '
        "(rows: program qubits, x: circuit time steps)</text>"
    )
    for name, row in canvas.row_of.items():
        y = top + row * canvas.row_height + canvas.row_height / 2 + 3.5
        base.append(f'<text class="s" x="{MARGIN}" y="{_num(y)}">{escape(name)}</text>')
    # Long operations first; short ones (widened) on top, in a darker tone.
    boxes = []
    for op in trace.program:
        if op.frames is None or not any(t in canvas.row_of for t in op.targets):
            continue
        a, w, short = _map_box(
            *op.frames, canvas.map_x, canvas.map_x0, canvas.map_right
        )
        boxes.append((short, op, a, w))
    boxes.sort(key=lambda box: box[0])
    labels = []
    taken: dict[int, list[tuple[float, float]]] = {}
    for short, op, a, w in boxes:
        base.append(
            f'<use href="#{canvas.ref(f"po{op.index}")}" class="pm{" pk" if short else ""}">'
            f"<title>{escape(op.name)} (program op {op.index}, "
            f"steps {op.frames[0] + 1}-{op.frames[1] + 1})</title></use>"
        )
        # One label per operation, on the first of its rows with room.
        for r in sorted({canvas.row_of[t] for t in op.targets if t in canvas.row_of}):
            spot = _place_label(
                op.name,
                (a, w),
                short,
                (canvas.map_x0, canvas.map_right),
                5.5,
                taken.setdefault(r, []),
            )
            if spot is not None:
                x, anchor = spot
                y = top + r * canvas.row_height + canvas.row_height / 2 + 3
                labels.append(
                    f'<text class="s t" style="font-size:9px;text-anchor:{anchor}" '
                    f'x="{_num(x)}" y="{_num(y)}">{escape(op.name)}</text>'
                )
                break
    base.extend(labels)
    return "".join(defs), "".join(base)


def _code_stage(canvas: _Canvas, label_nodes: bool) -> list[str]:
    """Panels, stabilizers, nodes (with their physical qubits) and panel titles."""
    trace = canvas.trace
    base: list[str] = []
    # Panels and nodes are drawn while allocated (TraceNode.alive): a gadget's
    # ancilla system appears with its first gate and goes once measured out.
    for p, panel in enumerate(trace.panels):
        x = MARGIN + panel.x * canvas.scale
        y = canvas.top + panel.y * canvas.scale
        rect = (
            f'<rect class="pn" x="{_num(x)}" y="{_num(y)}" '
            f'width="{_num(panel.w * canvas.scale)}" height="{_num(panel.h * canvas.scale)}" rx="6"/>'
        )
        for first, last in canvas.panel_spans[p]:
            base.append(_timed_group(canvas, first, last, rect))

    base.append(_stabilizer_layer(canvas))

    nodes_of_span: dict[tuple[int, int], list[int]] = {}
    for i in range(len(trace.nodes)):
        for span in canvas.alive(i):
            nodes_of_span.setdefault(span, []).append(i)
    for (first, last), nodes in sorted(nodes_of_span.items()):
        base.append(
            _timed_group(canvas, first, last, _node_marks(canvas, nodes, label_nodes))
        )

    base.extend(_qubit_labels(canvas))

    # Panel titles, above the edges that cross them.
    for p, panel in enumerate(trace.panels):
        x = MARGIN + panel.x * canvas.scale
        y = canvas.top + panel.y * canvas.scale
        title = f'<text class="s t" x="{_num(x + 2)}" y="{_num(y - 5)}">{escape(panel.title)}</text>'
        for first, last in canvas.panel_spans[p]:
            base.append(_timed_group(canvas, first, last, title))

    return base


def _qubit_labels(canvas: _Canvas) -> list[str]:
    """Each node's physical qubit (``q<index>``), while the qubit stands for it.

    Hidden unless the ``<svg>`` has the class ``qlabels``: a viewer toggles it.
    """
    trace = canvas.trace
    by_span: dict[tuple[int, int], list[str]] = {}
    for qubit in trace.qubits:
        for role in qubit.roles:
            x, y = canvas.xy(role.node)
            by_span.setdefault((role.first, role.last), []).append(
                f'<text class="ql" x="{x}" y="{y}" dx="7" dy="11">q{qubit.index}</text>'
            )
    return [
        _timed_group(canvas, first, last, "".join(texts))
        for (first, last), texts in sorted(by_span.items())
    ]


def _code_legend(canvas: _Canvas) -> str:
    ly = canvas.legend_y
    return (
        f'<g transform="translate({MARGIN},{ly})">'
        '<path class="dv" d="M5 0h0"/><path class="dw" d="M5 0h0"/>'
        '<text class="s" x="14" y="3.5">data qubit</text>'
        '<path class="cX" d="M81.5 -4.5h9v9h-9z"/><text class="s" x="95" y="3.5">X check</text>'
        '<path class="cZ" d="M143.5 -4.5h9v9h-9z"/><text class="s" x="157" y="3.5">Z check</text>'
        '<path class="e1" d="M208 0h20"/><text class="s" x="233" y="3.5">stabilizer</text>'
        '<g class="l0"><path class="gl" d="M292 0h22"/><path class="gd" d="M292 0h0"/>'
        f'<use href="#{canvas.ref("tg")}" x="314"/></g><text class="s" x="326" y="3.5">CX</text>'
        '<g class="l0" transform="translate(360,0)"><circle class="gr" r="8"/>'
        '<text class="gt">H</text></g>'
        '<text class="s" x="374" y="3.5">1-qubit gate (H, R, M, MR)</text>'
        '<text class="s" x="528" y="3.5">color = primitive</text>'
        "</g>"
    )


def _closest_distance(points: Iterable[tuple[float, float]]) -> float | None:
    """Distance between the two closest distinct points (None: fewer than two)."""
    ordered = sorted(set(points))
    best: float | None = None
    for i, (x, y) in enumerate(ordered):
        for u, v in ordered[i + 1 :]:
            if best is not None and u - x >= best:
                break
            d = math.hypot(u - x, v - y)
            if best is None or d < best:
                best = d
    return best


class _DeviceCanvas(_Canvas):
    """The device view: physical qubits where the quantum memory places them.

    Each qubit is a ring at its position (``TraceQubit.track``), labelled with
    its Stim index; while it stands for a node (``TraceQubit.roles``) the ring
    holds that node's mark (a circle for a data node, a square for a check).
    Gates are drawn between qubits, and a qubit that moves gets a dashed line
    from its old position in the frame it arrives. Without positions (the
    default memory gives none), qubits are laid out in index order.
    """

    view = "device"

    def __init__(
        self, trace: "CompilationTrace", scale: float = SCALE, prefix: str = "d"
    ) -> None:
        self.trace = trace
        last = max(len(trace.frames) - 1, 0)
        spacing = QUBIT_SPACING * scale / SCALE
        used = [q for q in trace.qubits if q.roles]
        self.positioned = bool(used) and all(q.track for q in used)
        # Each qubit's places, as (first frame, last frame, x, y) in stage pixels.
        self.segments: dict[int, list[tuple[int, int, float, float]]] = {}
        if self.positioned:

            def xy(coords: list[float]) -> tuple[float, float]:
                return coords[0], coords[1] if len(coords) > 1 else 0.0

            places = [xy(e.coords) for q in used for e in q.track or ()]
            x0 = min(x for x, _ in places)
            y1 = max(y for _, y in places)
            width = max(x for x, _ in places) - x0
            height = y1 - min(y for _, y in places)
            pixels = spacing / (_closest_distance(places) or 1.0)
            if width * pixels > MAX_STAGE_WIDTH:
                pixels = MAX_STAGE_WIDTH / width
            for q in used:
                track = q.track or []
                for k, entry in enumerate(track):
                    first = 0 if k == 0 else entry.frame
                    end = track[k + 1].frame - 1 if k + 1 < len(track) else last
                    if end < first:
                        continue
                    x, y = xy(entry.coords)
                    self.segments.setdefault(q.index, []).append(
                        (
                            first,
                            end,
                            STAGE_PAD + (x - x0) * pixels,
                            STAGE_PAD + (y1 - y) * pixels,  # y points up
                        )
                    )
            self.stage_box = (
                width * pixels + 2 * STAGE_PAD,
                height * pixels + 2 * STAGE_PAD,
            )
        else:
            columns = max(1, math.ceil(math.sqrt(len(used))))
            for i, q in enumerate(used):
                self.segments[q.index] = [
                    (
                        0,
                        last,
                        STAGE_PAD + (i % columns) * spacing,
                        STAGE_PAD + (i // columns) * spacing,
                    )
                ]
            rows = max(1, math.ceil(len(used) / columns))
            self.stage_box = (
                (columns - 1) * spacing + 2 * STAGE_PAD,
                (rows - 1) * spacing + 2 * STAGE_PAD,
            )
        # Moves, by the frame the qubit arrives in: (from, to) in stage pixels.
        self.moves: dict[int, list[tuple[tuple[float, float], tuple[float, float]]]] = (
            {}
        )
        for segments in self.segments.values():
            for (_, _, x, y), (first, _, u, v) in zip(segments, segments[1:]):
                self.moves.setdefault(first, []).append(((x, y), (u, v)))
        super().__init__(trace, scale, prefix)

    def stage_size(self) -> tuple[float, float]:
        return self.stage_box

    def place(self, x: float, y: float) -> tuple[str, str]:
        return _num(MARGIN + x), _num(self.top + y)

    def qxy(self, qubit: int, frame: int) -> tuple[str, str]:
        """Where ``qubit`` is drawn in ``frame``."""
        segments = self.segments.get(qubit) or [(0, 0, 0.0, 0.0)]
        x, y = segments[0][2:]
        for first, _, u, v in segments:
            if first > frame:
                break
            x, y = u, v
        return self.place(x, y)

    def points(self, op: "TraceOp", frame: "TraceFrame") -> list[tuple[str, str]]:
        return [self.qxy(q, frame.index) for q in op.q]

    def working_points(
        self, primitive: int, frame: "TraceFrame"
    ) -> set[tuple[str, str]]:
        return {
            self.qxy(q, frame.index)
            for op in frame.ops
            if op.p == primitive
            for q in op.q
        }

    def frame_extras(self, frame: "TraceFrame") -> str:
        moves = self.moves.get(frame.index)
        if not moves:
            return ""
        d = "".join(
            "M{} {}L{} {}".format(*self.place(*a), *self.place(*b)) for a, b in moves
        )
        return f'<path class="mv" d="{d}"/>'

    def stage(self, label_nodes: bool) -> list[str]:
        trace = self.trace
        width, height = self.stage_box
        out = [
            f'<rect class="pn" x="{MARGIN}" y="{self.top}" width="{_num(width)}" '
            f'height="{_num(height)}" rx="6"/>'
        ]
        # Qubit sites and their indices, per place (a qubit that moves has several).
        sites: dict[tuple[int, int], list[tuple[int, tuple[str, str]]]] = {}
        for q, segments in sorted(self.segments.items()):
            for first, last, x, y in segments:
                sites.setdefault((first, last), []).append((q, self.place(x, y)))
        for (first, last), items in sorted(sites.items()):
            points = [xy for _, xy in items]
            content = (
                f'<path class="qo" d="{_dots(points)}"/>'
                f'<path class="qi" d="{_dots(points)}"/>'
                + "".join(
                    f'<text class="s" style="font-size:7px" x="{x}" y="{y}" dx="7" '
                    f'dy="-6">{q}</text>'
                    for q, (x, y) in items
                )
            )
            out.append(_timed_group(self, first, last, content))
        # What each qubit stands for, while it does (and where it is then).
        roles: dict[tuple[int, int], list[tuple[int, tuple[str, str]]]] = {}
        for qubit in trace.qubits:
            for role in qubit.roles:
                for first, last, x, y in self.segments.get(qubit.index, ()):
                    a, b = max(first, role.first), min(last, role.last)
                    if a <= b:
                        roles.setdefault((a, b), []).append(
                            (role.node, self.place(x, y))
                        )
        for (first, last), items in sorted(roles.items()):
            content = _marks(trace, items)
            if label_nodes:
                content += "".join(
                    f'<text class="s" style="font-size:7px" x="{x}" y="{y}" dx="7" '
                    f'dy="11">{escape(trace.nodes[node].tag)}</text>'
                    for node, (x, y) in items
                )
            out.append(_timed_group(self, first, last, content))
        title = (
            "Device: physical qubits where the quantum memory places them"
            if self.positioned
            else "Physical qubits in index order (the quantum memory gives no positions)"
        )
        out.append(
            f'<text class="s t" x="{MARGIN + 2}" y="{_num(self.top - 5)}">{title}</text>'
        )
        return out

    def legend(self) -> str:
        return (
            f'<g transform="translate({MARGIN},{self.legend_y})">'
            '<path class="qo" d="M5 0h0"/><path class="qi" d="M5 0h0"/>'
            '<text class="s" x="14" y="3.5">physical qubit (Stim index)</text>'
            '<path class="dv" d="M160 0h0"/><path class="dw" d="M160 0h0"/>'
            '<text class="s" x="169" y="3.5">as data</text>'
            '<path class="cX" d="M213.5 -4.5h9v9h-9z"/><path class="cZ" d="M226.5 -4.5h9v9h-9z"/>'
            '<text class="s" x="240" y="3.5">as X / Z check</text>'
            '<g class="l0"><path class="gl" d="M320 0h22"/><path class="gd" d="M320 0h0"/>'
            f'<use href="#{self.ref("tg")}" x="342"/></g><text class="s" x="354" y="3.5">CX</text>'
            '<g class="l0" transform="translate(388,0)"><circle class="gr" r="8"/>'
            '<text class="gt">H</text></g>'
            '<text class="s" x="402" y="3.5">1-qubit gate</text>'
            '<path class="mv" d="M472 0h22"/><text class="s" x="499" y="3.5">move</text>'
            '<text class="s" x="540" y="3.5">color = primitive</text>'
            "</g>"
        )


def _frame(canvas: _Canvas, frame: "TraceFrame", delay: float | None) -> str:
    trace = canvas.trace
    total = len(trace.frames)
    attrs = (
        f'class="f" id="{canvas.ref(f"f{frame.index}")}" data-t="{frame.t}" data-tick="{frame.tick}" '
        f'data-prims="{" ".join(map(str, frame.primitives))}" '
        f'data-ops="{" ".join(map(str, frame.program_ops))}"'
    )
    if delay is not None:
        attrs += f' style="animation-delay:{delay:.3f}s"'
    out = [f"<g {attrs}>"]

    lane_of = {p: trace.primitives[p].lane % len(LANE_COLORS) for p in frame.primitives}
    for p in frame.primitives:
        halo = canvas.halo(canvas.working_points(p, frame))
        out.append(f'<use href="#{halo}" class="l{lane_of[p]}"/>')

    by_primitive: dict[int, list] = {}
    for op in frame.ops:
        by_primitive.setdefault(op.p, []).append(op)
    for p, ops in by_primitive.items():
        lines, controls, marks = [], [], []
        for op in ops:
            gate = op.g.upper()
            points = canvas.points(op, frame)
            if _is_two_qubit(gate, op.n):
                for (ax, ay), (bx, by) in zip(points[0::2], points[1::2]):
                    lines.append(f"M{ax} {ay}L{bx} {by}")
                    controls.append(f"M{ax} {ay}h0")
                    if gate in CONTROLLED_GATES:
                        marks.append(
                            f'<use href="#{canvas.ref("tg")}" x="{bx}" y="{by}"/>'
                        )
                    else:
                        controls.append(f"M{bx} {by}h0")
            else:
                gid = canvas.glyphs[_glyph_label(op.g)]
                for x, y in points:
                    marks.append(f'<use href="#{gid}" x="{x}" y="{y}"/>')
        lane = f"l{lane_of[p]}" if p in lane_of else "un"
        group = [f'<g class="{lane}">']
        if lines:
            group.append(f'<path class="gl" d="{"".join(lines)}"/>')
        if controls:
            group.append(f'<path class="gd" d="{"".join(controls)}"/>')
        group.extend(marks)
        group.append("</g>")
        out.append("".join(group))
    out.append(canvas.frame_extras(frame))

    # Captions.
    out.append(
        f'<text class="b" x="{MARGIN}" y="38">Step {frame.index + 1}/{total}'
        f'<tspan class="s" dx="8">circuit time {frame.t} · Stim layer {frame.tick}'
        f" · {len(frame.ops)} instruction{'s' if len(frame.ops) != 1 else ''}</tspan></text>"
    )
    for row, p in enumerate(frame.primitives):
        primitive = trace.primitives[p]
        op_name = (
            trace.program[primitive.program_op].name
            if primitive.program_op is not None
            else primitive.gadget_tag
        )
        y = 56 + 15 * row
        out.append(
            f'<rect class="sw l{lane_of[p]}" x="{MARGIN}" y="{y - 8}" width="10" height="10" rx="2"/>'
            f'<text x="{MARGIN + 16}" y="{y + 1}">{escape(op_name)}'
            f'<tspan class="s" dx="6">{escape(primitive.type)} · {escape(primitive.tag)}</tspan></text>'
        )

    # Program-map cursor and outline of the active program operations.
    x = canvas.map_x(frame.index)
    out.append(
        f'<rect class="cur" x="{_num(x)}" y="{canvas.map_top}" '
        f'width="{_num(max(canvas.frame_width, 1.5))}" height="{canvas.map_height - 14}"/>'
    )
    out.extend(
        f'<use href="#{canvas.ref(f"po{i}")}" class="pa"/>'
        for i in frame.program_ops
        if trace.program[i].frames is not None
    )
    out.append("</g>")
    return "".join(out)


def _svg(
    trace: "CompilationTrace",
    frames: Sequence["TraceFrame"],
    *,
    animate: bool,
    frame_duration: float,
    hold: float,
    scale: float,
    label_nodes: bool,
    view: str = "code",
    qubit_labels: bool = False,
) -> str:
    if view == "code":
        canvas = _Canvas(trace, scale)
    elif view == "device":
        canvas = _DeviceCanvas(trace, scale, prefix="d")
    else:
        raise ValueError(f"view must be 'code' or 'device', got {view!r}.")
    canvas.frame = None if animate else frames[0].index
    canvas.duration = frame_duration
    defs, base = _base(canvas, label_nodes)
    body = "".join(
        _frame(canvas, frame, frame.index * frame_duration if animate else None)
        for frame in frames
    )
    defs += "".join(
        f'<path id="{halo}" class="hl" d="{_dots(sorted(points))}"/>'
        for points, halo in canvas.halos.items()
    )
    classes = "epic-anim qlabels" if qubit_labels else "epic-anim"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" class="{classes}" data-view="{view}" '
        f'viewBox="0 0 {canvas.width} {canvas.height}" width="{canvas.width}" '
        f'height="{canvas.height}" data-frames="{len(trace.frames)}" '
        f'data-frame-duration="{frame_duration}">'
        f"{_style(frame_duration, len(trace.frames), hold, animate, canvas.lengths, canvas.prefix)}"
        f"<defs>{defs}</defs>{base}{body}</svg>"
    )


def render_animation_svg(
    trace: "CompilationTrace",
    frame_duration: float = 0.35,
    hold: float = 1.5,
    scale: float = SCALE,
    label_nodes: bool = False,
    view: str = "code",
    qubit_labels: bool = False,
) -> str:
    """Return the animated SVG of every frame of ``trace``.

    Args:
        trace: The compilation trace (``CompiledExperiment.trace``).
        frame_duration: Seconds per frame.
        hold: Extra seconds on a blank (base only) canvas before looping.
        scale: Pixels per layout unit.
        label_nodes: Write each node's tag next to it (larger file).
        view: ``"code"``: Tanner nodes on their panels, gates drawn on the
            nodes their qubits stand for. ``"device"``: the physical qubits
            where the quantum memory places them (in index order if it gives
            no positions), with what each stands for over time, gates between
            qubits, and moves. Its element ids start with ``d``.
        qubit_labels: Code view: show each node's physical qubit (``q<index>``)
            while the qubit stands for it. The labels are always in the file;
            this sets the ``qlabels`` class on the ``<svg>`` that shows them.
    """
    return _svg(
        trace,
        trace.frames,
        animate=True,
        frame_duration=frame_duration,
        hold=hold,
        scale=scale,
        label_nodes=label_nodes,
        view=view,
        qubit_labels=qubit_labels,
    )


def write_animation_svg(trace: "CompilationTrace", path: str | Path, **options) -> Path:
    """Write :func:`render_animation_svg` to ``path`` and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_animation_svg(trace, **options), encoding="utf-8")
    return path


def render_frame_svg(
    trace: "CompilationTrace",
    index: int,
    scale: float = SCALE,
    label_nodes: bool = False,
    view: str = "code",
    qubit_labels: bool = False,
) -> str:
    """Return a static SVG of frame ``index`` (e.g. for a figure).

    ``view`` and ``qubit_labels`` are as for :func:`render_animation_svg`.
    """
    return _svg(
        trace,
        [trace.frames[index]],
        animate=False,
        frame_duration=0.0,
        hold=0.0,
        scale=scale,
        label_nodes=label_nodes,
        view=view,
        qubit_labels=qubit_labels,
    )


def write_frame_svgs(
    trace: "CompilationTrace",
    directory: str | Path,
    scale: float = SCALE,
    label_nodes: bool = False,
    view: str = "code",
    qubit_labels: bool = False,
) -> list[Path]:
    """Write one static SVG per frame (``frame_0000.svg``, ...) to ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for frame in trace.frames:
        path = directory / f"frame_{frame.index:04d}.svg"
        path.write_text(
            render_frame_svg(
                trace,
                frame.index,
                scale=scale,
                label_nodes=label_nodes,
                view=view,
                qubit_labels=qubit_labels,
            ),
            encoding="utf-8",
        )
        paths.append(path)
    return paths


def render_program_svg(trace: "CompilationTrace", width: int = 900) -> str:
    """Return the program map alone: one box per program operation over its frames."""
    rows = max(1, len(trace.program_qubits))
    label_width = min(
        140, 12 + 6 * max((len(q) for q in trace.program_qubits), default=4)
    )
    row_height = 22
    top = 34
    height = top + rows * row_height + 30
    count = max(1, len(trace.frames))
    x0 = MARGIN + label_width
    step = (width - MARGIN - x0) / count
    row_of = {name: i for i, name in enumerate(trace.program_qubits)}
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">',
        _style(0.0, 0, 0.0, animate=False),
        f'<rect class="bg" width="{width}" height="{height}"/>',
        f'<text class="b" x="{MARGIN}" y="20">{escape(trace.program_name or "Program")}'
        '<tspan class="s" dx="8">program operations over circuit time steps</tspan></text>',
    ]
    for name, row in row_of.items():
        y = top + row * row_height + row_height / 2 + 4
        out.append(f'<text class="s" x="{MARGIN}" y="{_num(y)}">{escape(name)}</text>')
    right = width - MARGIN
    boxes = []
    for op in trace.program:
        if op.frames is None:
            continue
        a, w, short = _map_box(*op.frames, lambda f: x0 + f * step, x0, right)
        boxes.append((short, op, a, w))
    boxes.sort(key=lambda box: box[0])  # short (widened) boxes on top
    labels = []
    taken: dict[int, list[tuple[float, float]]] = {}
    for short, op, a, w in boxes:
        labelled = False
        for r in sorted({row_of[t] for t in op.targets if t in row_of}):
            y = top + r * row_height + 2
            out.append(
                f'<rect class="pm{" pk" if short else ""}" x="{_num(a)}" y="{y}" '
                f'width="{_num(w)}" height="{row_height - 4}" rx="3"><title>{escape(op.name)} '
                f"(steps {op.frames[0] + 1}-{op.frames[1] + 1})</title></rect>"
            )
            if short and labelled:
                continue  # a marker is named once; a long box on every row
            spot = _place_label(
                op.name, (a, w), short, (x0, right), 6.0, taken.setdefault(r, [])
            )
            if spot is not None:
                labelled = True
                labels.append(
                    f'<text class="t" style="font-size:10px;text-anchor:{spot[1]}" '
                    f'x="{_num(spot[0])}" y="{y + row_height / 2 + 1}">{escape(op.name)}</text>'
                )
    out.extend(labels)
    axis_y = top + rows * row_height + 14
    for k in range(0, count, max(1, count // 10)):
        out.append(
            f'<text class="s" x="{_num(x0 + k * step)}" y="{axis_y}">{k + 1}</text>'
        )
    out.append("</svg>")
    return "".join(out)


_VIEWER_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<style>
body{{margin:0;font-family:{font};background:#f9f9f9;color:#191919}}
@media (prefers-color-scheme:dark){{body{{background:#0b0b0b;color:#efefef}}
.v-ops li{{border-color:#303030}}.v-ops li.v-on{{background:#303030}}}}
.v-wrap{{display:flex;gap:16px;padding:16px;align-items:flex-start}}
.v-stage{{flex:1;min-width:0;overflow:auto}}.v-stage svg{{max-width:100%;height:auto}}
.v-side{{width:300px;flex:none}}
.v-bar{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}}
#v-label{{white-space:nowrap}}
.v-bar input[type=range]{{flex:1}}
button{{font:inherit;padding:4px 10px;border-radius:6px;border:1px solid #c2c2c2;background:transparent;color:inherit;cursor:pointer}}
.v-ops{{list-style:none;margin:0;padding:0;max-height:75vh;overflow:auto;font-size:13px}}
.v-ops li{{padding:6px 8px;border-bottom:1px solid #e7e7e7;cursor:pointer}}
.v-ops li.v-on{{background:#e7e7e7;font-weight:600}}
.v-ops li.v-none{{opacity:.5;cursor:default}}
.v-ops small{{display:block;font-weight:400;opacity:.7}}
.v-q{{font-size:13px;display:flex;gap:4px;align-items:center;white-space:nowrap}}
button.v-picked{{background:#e7e7e7;font-weight:600}}
@media (prefers-color-scheme:dark){{button.v-picked{{background:#303030}}}}
</style></head><body>
<div class="v-wrap"><div class="v-stage">
<div class="v-bar"><button id="v-prev" title="Previous step (←)">◀</button>
<button id="v-play" title="Play / pause (space)">Play</button>
<button id="v-next" title="Next step (→)">▶</button>
<input id="v-slider" type="range" min="0" value="0">
<span id="v-label"></span>{controls}</div>
{svg}{device_svg}
</div><div class="v-side"><b>Program</b><ul class="v-ops" id="v-ops"></ul></div></div>
<script>
const PROGRAM = {program};
// One or two renderings (code view, device view), kept on the same step.
const views = Array.from(document.querySelectorAll("svg.epic-anim")).map((svg) => {{
  svg.classList.add("manual");
  return {{ svg, frames: Array.from(svg.querySelectorAll("g.f")), timed: Array.from(svg.querySelectorAll(".st")) }};
}});
const frames = views[0].frames;
const slider = document.getElementById("v-slider");
const label = document.getElementById("v-label");
const list = document.getElementById("v-ops");
const playButton = document.getElementById("v-play");
const delay = 1000 * parseFloat(views[0].svg.dataset.frameDuration || "0.35");
slider.max = frames.length - 1;
let current = 0, timer = null;
const items = PROGRAM.map((op) => {{
  const li = document.createElement("li");
  li.innerHTML = op.name + "<small>" + op.detail + "</small>";
  if (op.frames) li.onclick = () => {{ stop(); show(op.frames[0]); }};
  else li.className = "v-none";
  list.appendChild(li);
  return li;
}});
function show(k) {{
  if (!frames.length) return;
  views.forEach((v) => v.frames[current].classList.remove("on"));
  current = (k + frames.length) % frames.length;
  views.forEach((v) => {{
    v.frames[current].classList.add("on");
    v.timed.forEach((s) => s.classList.toggle("on", +s.dataset.a <= current && current <= +s.dataset.b));
  }});
  const frame = frames[current];
  slider.value = current;
  label.textContent = "step " + (current + 1) + " / " + frames.length;
  const active = new Set((frame.dataset.ops || "").split(" ").filter(Boolean).map(Number));
  items.forEach((li, i) => li.classList.toggle("v-on", active.has(i)));
}}
function stop() {{ clearInterval(timer); timer = null; playButton.textContent = "Play"; }}
function play() {{ timer = setInterval(() => show(current + 1), delay); playButton.textContent = "Pause"; }}
playButton.onclick = () => (timer ? stop() : play());
document.getElementById("v-prev").onclick = () => {{ stop(); show(current - 1); }};
document.getElementById("v-next").onclick = () => {{ stop(); show(current + 1); }};
slider.oninput = () => {{ stop(); show(Number(slider.value)); }};
document.addEventListener("keydown", (e) => {{
  if (e.key === "ArrowRight") {{ stop(); show(current + 1); }}
  else if (e.key === "ArrowLeft") {{ stop(); show(current - 1); }}
  else if (e.key === " ") {{ e.preventDefault(); timer ? stop() : play(); }}
}});
const qubitBox = document.getElementById("v-qubits");
if (qubitBox) {{
  qubitBox.checked = views[0].svg.classList.contains("qlabels");
  qubitBox.onchange = () => views.forEach((v) => v.svg.classList.toggle("qlabels", qubitBox.checked));
}}
const viewButtons = Array.from(document.querySelectorAll("[data-pick]"));
function pick(name) {{
  views.forEach((v) => {{ v.svg.style.display = v.svg.dataset.view === name ? "" : "none"; }});
  viewButtons.forEach((b) => b.classList.toggle("v-picked", b.dataset.pick === name));
  if (qubitBox) qubitBox.parentElement.style.display = name === "code" ? "" : "none";
}}
viewButtons.forEach((b) => {{ b.onclick = () => pick(b.dataset.pick); }});
pick(views[0].svg.dataset.view);
show(0);
</script></body></html>
"""


def render_viewer_html(
    trace: "CompilationTrace", svg: str | None = None, device_svg: str | None = None
) -> str:
    """Return a single-file HTML viewer: animation, slider and program list.

    A "physical qubits" box shows each node's physical qubit in the code view.
    When the trace has qubit positions, the viewer also holds the device view,
    with a Code / Device switch; both stay on the same step.

    Args:
        trace: The compilation trace.
        svg: The code-view animation to embed (defaults to
            :func:`render_animation_svg`).
        device_svg: The device-view animation (defaults to rendering it when
            the trace has positions; without them the viewer has none).
    """
    svg = svg if svg is not None else render_animation_svg(trace)
    if device_svg is None and trace.has_positions():
        device_svg = render_animation_svg(trace, view="device")
    controls = ""
    if device_svg:
        controls += (
            '<span><button data-pick="code">Code</button>'
            '<button data-pick="device">Device</button></span>'
        )
    if trace.qubits:
        controls += (
            '<label class="v-q"><input type="checkbox" id="v-qubits">'
            "physical qubits</label>"
        )
    program = []
    for op in trace.program:
        gadget = op.gadgets[0].type if op.gadgets else ""
        if op.frames is not None:
            detail = f"{gadget} · steps {op.frames[0] + 1}–{op.frames[1] + 1}"
        else:
            detail = f"{gadget} · no circuit instruction"
        program.append(
            {"name": escape(op.name), "detail": escape(detail), "frames": op.frames}
        )
    title = escape(trace.program_name or "Compiled program")
    return _VIEWER_TEMPLATE.format(
        title=title,
        font=FONT,
        svg=svg,
        device_svg=device_svg or "",
        controls=controls,
        program=json.dumps(program).replace("</", "<\\/"),
    )
