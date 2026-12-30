# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""layout_nodes: panels per system, and never two nodes at the same place."""

from epic.export.trace import TraceNode
from epic.export.layout import layout_nodes


def _square(
    group: str, system: tuple[int, int], offset: float = 0.0
) -> list[TraceNode]:
    return [
        TraceNode(
            id=f"{group}-{x}-{y}",
            tag=f"{group}_{x}_{y}",
            kind="data",
            coords=[x + offset, y, *system],
            group=group,
        )
        for x in (0, 2)
        for y in (0, 2)
    ]


def test_groups_at_the_same_coordinates_get_panels_side_by_side():
    # Two gadgets that each place a new ancilla system at the same spot of
    # system (0, 1), and a patch below them.
    nodes = (
        _square("patch", (0, 0))
        + _square("first_gadget", (0, 1))
        + _square("second_gadget", (0, 1))
    )
    panels = layout_nodes(nodes)

    assert len({node.xy for node in nodes}) == len(nodes)
    assert [panel.title for panel in panels] == [
        "patch  ·  system (0, 0)",
        "first_gadget  ·  system (0, 1)",
        "second_gadget  ·  system (0, 1)",
    ]
    _, first, second = panels
    assert first.y == second.y < panels[0].y  # same grid row, above sys_y = 0
    assert first.x + first.w < second.x


def test_groups_that_do_not_overlap_share_their_system_panel():
    # A merge region next to a patch, in the same system: one panel.
    nodes = _square("patch", (0, 0)) + _square("merge", (0, 0), offset=4.0)
    panels = layout_nodes(nodes)

    assert [panel.title for panel in panels] == ["patch, merge  ·  system (0, 0)"]
    assert len({node.xy for node in nodes}) == len(nodes)
