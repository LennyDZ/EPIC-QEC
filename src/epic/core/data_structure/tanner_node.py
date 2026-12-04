import itertools
import secrets
from typing import Collection, Iterable, List, Tuple, TypeVar
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ..reproducibility import is_reproducible
from .pauli import PauliChar

# Creation counter stored in the top 48 bits of every node id (see _creation_ordered_uuid).
_node_counter = itertools.count()


def _creation_ordered_uuid() -> UUID:
    """A unique node id that also records creation order.

    Layout (like UUIDv7, with a counter instead of a timestamp): the top 48 bits
    are a process-wide creation counter, the remaining bits are random (with the
    RFC 9562 version-8 and variant bits set). Ids stay unique, and sorting nodes
    by ``id.int`` gives the order in which they were created. That order does
    not depend on tags or hashing, so it is the same on every run for the same
    program, even for two patches with identical names.
    """
    counter = next(_node_counter) & ((1 << 48) - 1)
    value = (counter << 80) | secrets.randbits(80)
    # Version 8 (bits 76-79) and RFC variant (bits 62-63), set by hand: the
    # UUID(version=...) argument only accepts 1-5 before Python 3.14.
    value = (value & ~(0xF << 76)) | (0x8 << 76)
    value = (value & ~(0x3 << 62)) | (0x2 << 62)
    return UUID(int=value)


class TannerNode(BaseModel):
    """Node in a Tanner graph.

    Attributes:
        id (UUID): Unique identifier of the node.
        tag (str): human readable tag (mostly used for debugging).
        coordinates (Tuple[int, ...]): coordinates of the node (only used for visualisation), default = None.
    """

    model_config = ConfigDict(frozen=True)
    id: UUID = Field(
        description="Unique identifier of the node (creation-ordered, see _creation_ordered_uuid)",
        default_factory=_creation_ordered_uuid,
    )
    tag: str = Field(
        description="Human readable tag (mostly used for debugging)",
        default="",
    )
    coordinates: Tuple[int, ...] | None = Field(
        description="Coordinates of the node in some space (optional, for visualization or geometric codes)",
        default=None,
    )


class VariableNode(TannerNode):
    """Variable node in a Tanner graph."""

    pass


class CheckNode(TannerNode):
    """Check node in a Tanner graph."""

    check_type: PauliChar | None = Field(
        description="Type of the check node (X, Z, Y) or None when unspecified.",
        default=None,
    )

    @property
    def pauli_type(self) -> PauliChar | None:
        """Return the Pauli basis enforced by this check node, if any."""
        return self.check_type


_NodeT = TypeVar("_NodeT", bound=TannerNode)


def nodes_in_creation_order(nodes: Iterable[_NodeT]) -> List[_NodeT]:
    """Return nodes in the order they were created, whatever the mode.

    O(k log k) for k nodes; the key is an integer, so no per-node work beyond
    reading the id. Nodes are created in a fixed order by the code constructors
    (e.g. ``CSSCode.from_css_pcm`` creates ``v_0 .. v_{n-1}``, then the checks
    row by row), so this is also the order of the input parity-check matrix.
    """
    return sorted(nodes, key=lambda node: node.id.int)


def sorted_nodes(nodes: Collection[_NodeT]) -> Collection[_NodeT]:
    """Nodes in creation order in reproducible mode, unchanged otherwise.

    Use this wherever iteration order over a set of nodes feeds a choice that
    changes the circuit (zipping nodes with qubits, indexing a matrix, ...).
    With reproducible mode off this returns ``nodes`` itself: no copy, no sort.
    See ``epic.core.reproducibility`` and ``docs/reproducibility.md``.
    """
    if not is_reproducible():
        return nodes
    return nodes_in_creation_order(nodes)
