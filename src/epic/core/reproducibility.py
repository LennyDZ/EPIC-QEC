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
from typing import Iterator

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
