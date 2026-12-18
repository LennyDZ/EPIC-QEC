# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Place Tanner nodes on one 2D canvas.

Nodes are split into panels, using the same conventions as
:class:`~epic.core.visualization.tanner_graph_vis.TannerGraphVisualizer`:

- 4D coordinates ``(x, y, sys_x, sys_y)``: one panel per system, panels on a
  grid with ``sys_x`` as the column and ``sys_y`` as the row (``sys_y = 0`` at
  the bottom);
- 3D coordinates ``(x, y, plane)``: one panel per plane;
- 2D coordinates ``(x, y)``: one shared panel;
- no coordinates (e.g. a code built from parity-check matrices): one panel per
  node group (the code variable name, or the gadget that created the nodes),
  laid out as three blocks: X checks | data | Z checks.

Two different nodes are never drawn at the same place: when a gadget gives
its nodes the coordinates of another group's nodes (two homological
measurements reusing system (0, 1), say), its group gets a panel of its own,
next to the first one.

Inside a panel, ``y`` points up, as in the Matplotlib views. Coordinates are in
layout units (one unit is the distance between a data qubit and an adjacent
check in a rotated surface code); renderers scale them.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Hashable

if TYPE_CHECKING:
    from .trace import TraceNode, TracePanel

PANEL_PADDING = 1.2
PANEL_GAP = 2.0
GRID_SPACING = 2.0
SHELF_ASPECT = 1.6  # shelves wrap at this many times the side of a square of all panels


def _fmt(value: Hashable) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _panel_key(node: "TraceNode") -> tuple[Hashable, ...]:
    coords = node.coords
    if coords is not None and len(coords) == 4:
        return ("system", coords[2], coords[3])
    if coords is not None and len(coords) == 3:
        return ("plane", coords[2])
    if coords is not None and len(coords) == 2:
        return ("plane2d",)
    return ("group", node.group)


def _spot(node: "TraceNode") -> tuple[float, float]:
    coords = node.coords or [0.0, 0.0]
    return (round(float(coords[0]), 6), round(float(coords[1]), 6))


def _separate_stacked_groups(
    nodes: list["TraceNode"], by_key: dict[tuple[Hashable, ...], list[int]]
) -> dict[tuple[Hashable, ...], list[int]]:
    """Split panels so that no two nodes are drawn at the same place.

    Gadgets can give their new nodes the coordinates of nodes another gadget
    created earlier: both homological measurements of a program, for
    example, place their ancilla system at the same spot of system (0, 1).
    Those are different Tanner nodes (and, as physical qubits are freed and
    reallocated, possibly different qubits), so they get panels of their own.
    Each node group joins the first panel of its key where none of its
    coordinates is taken, or opens a new one. Keys gain a last element: the
    panel's index within the original key.
    """
    result: dict[tuple[Hashable, ...], list[int]] = {}
    for key, members in by_key.items():
        if key[0] == "group":
            result[key + (0,)] = members
            continue
        by_group: dict[str | None, list[int]] = {}
        for i in members:
            by_group.setdefault(nodes[i].group, []).append(i)
        layers: list[tuple[set[tuple[float, float]], list[int]]] = []
        for group_members in by_group.values():
            spots = {_spot(nodes[i]) for i in group_members}
            for taken, layer_members in layers:
                if not taken & spots:
                    taken |= spots
                    layer_members.extend(group_members)
                    break
            else:
                layers.append((spots, list(group_members)))
        for layer, (_, layer_members) in enumerate(layers):
            result[key + (layer,)] = sorted(layer_members)
    return result


def _grid_block(count: int, rows: int, x0: float) -> list[tuple[float, float]]:
    """Positions for ``count`` nodes, column by column, ``rows`` per column."""
    return [
        (x0 + (i // rows) * GRID_SPACING, -(i % rows) * GRID_SPACING)
        for i in range(count)
    ]


def _coordinate_free_layout(nodes: list["TraceNode"]) -> list[tuple[float, float]]:
    """Three blocks side by side: X checks, data, then Z (and other) checks."""
    x_checks = [i for i, n in enumerate(nodes) if n.kind == "check" and n.pauli == "X"]
    data = [i for i, n in enumerate(nodes) if n.kind == "data"]
    others = [i for i, n in enumerate(nodes) if n.kind == "check" and n.pauli != "X"]
    rows = max(1, math.ceil(math.sqrt(max(len(data), len(x_checks), len(others), 1))))
    positions: list[tuple[float, float]] = [(0.0, 0.0)] * len(nodes)
    x0 = 0.0
    for block in (x_checks, data, others):
        if not block:
            continue
        for i, xy in zip(block, _grid_block(len(block), rows, x0)):
            positions[i] = xy
        x0 += (math.ceil(len(block) / rows) - 1) * GRID_SPACING + 2 * GRID_SPACING
    return positions


def layout_nodes(nodes: list["TraceNode"]) -> list["TracePanel"]:
    """Set ``xy`` and ``panel`` on every node; return the panels.

    The canvas origin is the top-left corner and ``y`` grows downwards (SVG
    convention); every panel lies in the positive quadrant.
    """
    from .trace import TracePanel

    grouped: dict[tuple[Hashable, ...], list[int]] = {}
    for index, node in enumerate(nodes):
        grouped.setdefault(_panel_key(node), []).append(index)
    by_key = _separate_stacked_groups(nodes, grouped)

    # Local (y-up) coordinates and bounding box of each panel.
    local: dict[int, tuple[float, float]] = {}
    boxes: dict[tuple[Hashable, ...], tuple[float, float, float, float]] = {}
    for key, members in by_key.items():
        if key[0] == "group":
            positions = _coordinate_free_layout([nodes[i] for i in members])
            for i, xy in zip(members, positions):
                local[i] = xy
        else:
            for i in members:
                local[i] = _spot(nodes[i])
        xs = [local[i][0] for i in members]
        ys = [local[i][1] for i in members]
        boxes[key] = (min(xs), min(ys), max(xs), max(ys))

    def size(key: tuple[Hashable, ...]) -> tuple[float, float]:
        x0, y0, x1, y1 = boxes[key]
        return (x1 - x0 + 2 * PANEL_PADDING, y1 - y0 + 2 * PANEL_PADDING)

    # Panel origins (top-left, y down).
    origin: dict[tuple[Hashable, ...], tuple[float, float]] = {}

    systems = [k for k in by_key if k[0] == "system"]
    grid_width = grid_height = 0.0
    if systems:
        # A grid cell holds the panels of one system, side by side.
        cells: dict[tuple[Hashable, Hashable], list[tuple[Hashable, ...]]] = {}
        for k in systems:
            cells.setdefault((k[1], k[2]), []).append(k)
        cell_size = {
            cell: (
                sum(size(k)[0] for k in keys) + PANEL_GAP * (len(keys) - 1),
                max(size(k)[1] for k in keys),
            )
            for cell, keys in cells.items()
        }
        columns = sorted({c for c, _ in cells})
        rows = sorted({r for _, r in cells}, reverse=True)  # top row first
        col_width = {
            c: max(w for (cc, _), (w, _) in cell_size.items() if cc == c)
            for c in columns
        }
        row_height = {
            r: max(h for (_, rr), (_, h) in cell_size.items() if rr == r) for r in rows
        }
        col_x: dict[Hashable, float] = {}
        x = 0.0
        for c in columns:
            col_x[c] = x
            x += col_width[c] + PANEL_GAP
        row_y: dict[Hashable, float] = {}
        y = 0.0
        for r in rows:
            row_y[r] = y
            y += row_height[r] + PANEL_GAP
        for (c, r), keys in cells.items():
            x = col_x[c]
            for k in keys:
                origin[k] = (x, row_y[r])
                x += size(k)[0] + PANEL_GAP
        grid_width, grid_height = x - PANEL_GAP, y

    # Everything else on shelves below the grid, in order of first appearance.
    # A panel that would make its shelf wider than the grid, and wider than
    # SHELF_ASPECT times the side of a square holding every panel, starts a
    # new shelf: many coordinate-free patches then still fit a screen.
    rest = [key for key in by_key if key not in origin]
    if rest:
        area = sum(size(k)[0] * size(k)[1] for k in by_key)
        limit = max(
            grid_width,
            max(size(k)[0] for k in rest),
            SHELF_ASPECT * math.sqrt(area),
        )
        x, y, shelf_height = 0.0, grid_height, 0.0
        for key in rest:
            w, h = size(key)
            if x > 0 and x + w > limit:
                x, y, shelf_height = 0.0, y + shelf_height + PANEL_GAP, 0.0
            origin[key] = (x, y)
            x += w + PANEL_GAP
            shelf_height = max(shelf_height, h)

    panels: list[TracePanel] = []
    for panel_index, (key, members) in enumerate(by_key.items()):
        x0, _, _, y1 = boxes[key]
        ox, oy = origin[key]
        w, h = size(key)
        for i in members:
            lx, ly = local[i]
            nodes[i].xy = (
                round(ox + PANEL_PADDING + (lx - x0), 3),
                round(oy + PANEL_PADDING + (y1 - ly), 3),
            )
            nodes[i].panel = panel_index
        groups = list(dict.fromkeys(nodes[i].group for i in members if nodes[i].group))
        title = ", ".join(groups)
        if key[0] == "system":
            where = f"system ({_fmt(key[1])}, {_fmt(key[2])})"
            title = f"{title}  ·  {where}" if title else where
        elif key[0] == "plane":
            where = f"plane {_fmt(key[1])}"
            title = f"{title}  ·  {where}" if title else where
        panels.append(TracePanel(title=title, x=ox, y=oy, w=w, h=h))
    return panels
