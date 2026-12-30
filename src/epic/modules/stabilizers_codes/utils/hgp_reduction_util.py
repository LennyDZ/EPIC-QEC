from itertools import count
from typing import Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .hgp_canonical_basis_util import HGP


def _color_checks(h: np.ndarray) -> np.ndarray:
    """Greedy colouring of the checks (rows): two checks sharing a bit differ."""
    adjacent = h @ h.T > 0
    colors: list[int] = []
    for row in range(len(h)):
        used = {colors[other] for other in np.flatnonzero(adjacent[row, :row])}
        colors.append(next(c for c in count() if c not in used))
    return np.array(colors)


def _planned_removals(h1: np.ndarray, h2: np.ndarray) -> list[Tuple[int, int, bool]]:
    """Qubits (i, j) of the second sector to remove first, and whether to merge X checks.

    The qubits are grouped by the colours of i and j. The X checks of one colour of i,
    or the Z checks of one colour of j, can be merged for one group only: then each
    new check comes from at most two old ones. The best choice is a matching.
    """
    colors_1, colors_2 = _color_checks(h1), _color_checks(h2)
    sizes = np.outer(np.bincount(colors_1), np.bincount(colors_2))
    n1, n2 = sizes.shape
    weights = np.zeros((n1 + n2, n1, n2), dtype=int)
    for i, j in np.ndindex(n1, n2):
        weights[i, i, j] = weights[n1 + j, i, j] = sizes[i, j]
    weights = weights.reshape(n1 + n2, n1 * n2)
    return [
        (i, j, merger < n1)
        for merger, group in zip(*linear_sum_assignment(weights, maximize=True))
        if weights[merger, group] > 0
        for i in np.flatnonzero(colors_1 == group // n2)
        for j in np.flatnonzero(colors_2 == group % n2)
    ]


def _merge_checks(checks: np.ndarray, qubit: int) -> Tuple[np.ndarray, int]:
    """Replace the m checks on ``qubit`` by m - 1 pairwise sums, which avoid it.

    The checks are put on a path, kept light greedily, and each one is replaced by its
    sum with the next one (the last row becomes zero). Also returns the largest weight
    of the new checks.
    """
    rows = [int(r) for r in np.flatnonzero(checks[:, qubit])]
    path = [rows.pop(0)]
    while rows:
        _, at_end, row = min(
            (int((checks[end] ^ checks[r]).sum()), at_end, r)
            for at_end, end in enumerate((path[0], path[-1]))
            for r in rows
        )
        path.insert(len(path) if at_end else 0, row)
        rows.remove(row)
    merged = checks.copy()
    merged[path[:-1]] = checks[path[:-1]] ^ checks[path[1:]]
    merged[path[-1]] = 0
    return merged, int(merged[path].sum(axis=1).max())


def reduce_hgp(
    h1: np.ndarray, h2: np.ndarray, max_check_weight: int | None = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove qubits of the r1 x r2 sector of a hypergraph product code [1].

    A qubit can be removed once no X check (or no Z check) acts on it, which is done by
    replacing the checks on it by their pairwise sums. The dimension, the distance and
    the canonical logical operators do not change, if both seeds have full rank.

    The qubits are first removed as in [1], where at most two checks are merged into
    one. Then the others are removed one by one, as long as the checks stay light
    enough. This second step is not in [1]; the distance is kept for the same reason:
    the n1 x n2 sector is untouched, and a logical X (Z) operator has support on at
    least d(h2) of its columns (d(h1) of its rows).

    [1] A. Pabla, Y.-X. Wang and Y. Hong, "Spatial overhead reduction for 2D hypergraph
    product codes" (2026), arXiv:2605.11318.

    Parameters
    ----------
    h1, h2 : np.ndarray
        Full-rank parity-check matrices of the seeds.
    max_check_weight : int, optional
        Largest weight allowed for the checks. Defaults to 2 (w - 1), the bound of [1],
        with w the largest check weight of the full code.

    Returns
    -------
    hx, hz : np.ndarray
        Parity-check matrices of the reduced code.
    qubits, checks : np.ndarray
        Index in the full code of each qubit, and of each check (X checks, then Z). A
        merged check has the index of one of the checks it comes from.
    """
    hx, hz = (h.astype(np.uint8) for h in HGP(h1, h2))
    full_weight = int(max(hx.sum(axis=1).max(), hz.sum(axis=1).max()))
    if max_check_weight is None:
        max_check_weight = 2 * (full_weight - 1)
    if max_check_weight < full_weight:
        raise ValueError(
            f"The full code already has checks of weight {full_weight}, "
            f"above max_check_weight={max_check_weight}."
        )

    r1, r2 = len(h1), len(h2)
    first = h1.shape[1] * h2.shape[1]
    left = dict.fromkeys(np.ndindex(r1, r2))

    def remove(i: int, j: int, options: Tuple[bool, ...]) -> None:
        nonlocal hx, hz
        qubit = first + i * r2 + j
        merged = {x: _merge_checks(hx if x else hz, qubit) for x in options}
        merge_x = min(options, key=lambda x: merged[x][1])
        new_checks, weight = merged[merge_x]
        if weight > max_check_weight:
            return
        if merge_x:
            hx, hz = new_checks, hz.copy()
            hz[:, qubit] = 0
        else:
            hx, hz = hx.copy(), new_checks
            hx[:, qubit] = 0
        del left[i, j]

    for i, j, merge_x in _planned_removals(h1, h2):
        remove(int(i), int(j), (merge_x,))
    for i, j in list(left):
        remove(i, j, (True, False))

    qubits = np.array(
        [*range(first), *(first + i * r2 + j for i, j in left)], dtype=int
    )
    checks = np.flatnonzero(np.vstack([hx, hz]).any(axis=1))
    hx, hz = (h[h.any(axis=1)][:, qubits] for h in (hx, hz))
    return hx, hz, qubits, checks
