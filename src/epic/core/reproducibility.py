"""Reproducible-compilation mode.

Tanner nodes, physical qubits and gadgets are identified by UUIDs and stored in
Python sets, so iterating over them follows hash order, which changes from run
to run. When the iteration order feeds a choice (which ancilla measures which
check, the order edges are colored in, ...), the compiled circuit changes too,
sometimes including its circuit distance.

In reproducible mode (the default), those few choices iterate in a fixed order,
so compiling the same program twice gives byte-identical Stim output. Turning it
off skips that sorting: compilation is a little faster, but each run may give a
different (equally valid) circuit.

The mode is a context variable, so it reaches deep helpers without threading a
flag through every function. ``QECCompiler`` sets it from its config
(``{"reproducible": False}``); other code can use :func:`reproducible`.

See ``docs/reproducibility.md`` for what is sorted, where, and what it costs.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Collection, Iterable, Iterator, List, Protocol, TypeVar
from uuid import UUID

_REPRODUCIBLE: ContextVar[bool] = ContextVar("epic_reproducible", default=True)


def is_reproducible() -> bool:
    """Return whether reproducible mode is active in the current context."""
    return _REPRODUCIBLE.get()


@contextmanager
def reproducible(enabled: bool = True) -> Iterator[None]:
    """Enable or disable reproducible mode inside a ``with`` block."""
    token = _REPRODUCIBLE.set(enabled)
    try:
        yield
    finally:
        _REPRODUCIBLE.reset(token)


class _HasCreationOrderedId(Protocol):
    """Anything with a creation-ordered ``id``, e.g. a ``TannerNode``."""

    @property
    def id(self) -> UUID: ...


_NodeT = TypeVar("_NodeT", bound=_HasCreationOrderedId)


def nodes_in_creation_order(nodes: Iterable[_NodeT]) -> List[_NodeT]:
    """Return nodes in the order they were created, whatever the mode.

    Node ids store a creation counter in their top bits (see
    ``tanner_node._creation_ordered_uuid``), so sorting by ``id.int`` gives
    creation order. O(k log k) for k nodes, with an integer key. Nodes are
    created in a fixed order by the code constructors (e.g.
    ``CSSCode.from_css_pcm`` creates ``v_0 .. v_{n-1}``, then the checks row by
    row), so this is also the order of the input parity-check matrix.
    """
    return sorted(nodes, key=lambda node: node.id.int)


def sorted_nodes(nodes: Collection[_NodeT]) -> Collection[_NodeT]:
    """Nodes in creation order in reproducible mode, unchanged otherwise.

    Use this wherever iteration order over a set of nodes feeds a choice that
    changes the circuit (zipping nodes with qubits, indexing a matrix, ...).
    With reproducible mode off this returns ``nodes`` itself: no copy, no sort.
    See ``docs/reproducibility.md``.
    """
    if not is_reproducible():
        return nodes
    return nodes_in_creation_order(nodes)
