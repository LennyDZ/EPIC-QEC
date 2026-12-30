from importlib.resources import files
from typing import Dict, List, Tuple

import numpy as np
from ldpc import mod2

from .css_code import CSSCode
from .utils.hgp_canonical_basis_util import HGP as hypergraph_product
from .utils.hgp_canonical_basis_util import get_canonical_basis

_SEED_DIRECTORY = files("epic.modules.stabilizers_codes") / "data" / "hgp"


class HGP(CSSCode):
    """Hypergraph product code of two classical codes [1].

    For seeds ``h1`` (r1 x n1) and ``h2`` (r2 x n2), the data qubits form an
    n1 x n2 sector followed by an r1 x r2 sector, and

        Hx = [h1 (x) I | I (x) h2^T],    Hz = [I (x) h2 | h1^T (x) I].

    Nodes are placed on the grid (seed 1, seed 2), with the bits of each seed at even
    coordinates and its checks at odd ones. Two repetition codes give the layout
    of ``SurfaceCode``.

    [1] J.-P. Tillich and G. Zémor, "Quantum LDPC codes with positive rate and minimum
    distance proportional to the square root of the blocklength", IEEE Transactions on
    Information Theory 60(2), 1193-1202 (2014), doi:10.1109/TIT.2013.2292061,
    arXiv:0903.0566.
    """

    @staticmethod
    def _as_seed(matrix: np.ndarray) -> np.ndarray:
        seed = np.asarray(matrix)
        if seed.ndim != 2 or 0 in seed.shape:
            raise ValueError("HGP seeds must be non-empty 2D parity-check matrices.")
        if not np.isin(seed, (0, 1)).all():
            raise ValueError("HGP seeds must be binary.")
        return seed.astype(int)

    @staticmethod
    def _seed_dimension_and_distance(seed: np.ndarray) -> Tuple[int, int | None]:
        """Dimension and exact distance of ``ker(seed)`` (None if it is trivial)."""
        seed = seed.astype(np.uint8)
        dimension = seed.shape[1] - mod2.rank(seed)
        if dimension == 0:
            return 0, None
        return dimension, int(mod2.compute_exact_code_distance(seed))

    @staticmethod
    def _exact_distance(h1: np.ndarray, h2: np.ndarray) -> int:
        """Exact distance of the product.

        A sector contributes only if both of its classical codes are non-trivial:
        the first one gives logicals of weight d(h1) (Z) and d(h2) (X), the second
        one d(h2^T) (Z) and d(h1^T) (X).
        """
        distances: List[int] = []
        for a, b in ((h1, h2), (h1.T, h2.T)):
            k_a, d_a = HGP._seed_dimension_and_distance(a)
            k_b, d_b = HGP._seed_dimension_and_distance(b)
            if k_a > 0 and k_b > 0:
                distances += [d_a, d_b]
        if not distances:
            raise ValueError("The product of these seeds encodes no logical qubit.")
        return min(distances)

    @staticmethod
    def _build_coordinates(
        h1: np.ndarray, h2: np.ndarray, system_coordinate: Tuple[int, int]
    ) -> Tuple[Dict[int, Tuple[int, ...]], Dict[int, Tuple[int, ...]]]:
        """Node coordinates, in the column and row order of Hx and Hz."""
        r1, n1 = h1.shape
        r2, n2 = h2.shape

        def sector(
            rows: int, row_offset: int, cols: int, col_offset: int
        ) -> List[Tuple[int, ...]]:
            return [
                (2 * i + row_offset, 2 * j + col_offset) + system_coordinate
                for i in range(rows)
                for j in range(cols)
            ]

        data = sector(n1, 0, n2, 0) + sector(r1, 1, r2, 1)
        checks = sector(r1, 1, n2, 0) + sector(n1, 0, r2, 1)  # X checks, then Z
        return dict(enumerate(data)), dict(enumerate(checks))

    @classmethod
    def from_seeds(
        cls,
        h1: np.ndarray,
        h2: np.ndarray | None = None,
        code_name: str = "hgp",
        system_coordinate: Tuple[int, int] = (0, 0),
    ) -> "HGP":
        """Construct the hypergraph product of two classical codes.

        The logical qubits are given by the canonical basis: X_i and Z_j anticommute
        only for i = j, and each operator lies in one row or column of one sector.
        These operators are light, but not always of minimum weight.

        Parameters
        ----------
        h1, h2 : np.ndarray
            Binary parity-check matrices of the seeds. ``h2`` defaults to ``h1``.
            The code distance is computed by enumerating the 2^k codewords of each
            seed and of its transpose, so it is slow for seeds of large dimension.
        code_name : str, optional
            Human-readable name for the code.
        system_coordinate : Tuple[int, int], optional
            Position of the patch, appended to the coordinates of all its nodes.
        """
        h1 = cls._as_seed(h1)
        h2 = h1 if h2 is None else cls._as_seed(h2)

        distance = cls._exact_distance(h1, h2)
        hx, hz = hypergraph_product(h1, h2)
        logical_qubits = [
            (x.astype(int).tolist(), z.astype(int).tolist())
            for x, z in get_canonical_basis(h1, h2).values()
        ]
        var_coordinate, check_coordinate = cls._build_coordinates(
            h1, h2, system_coordinate
        )

        code = cls.from_css_pcm(
            code_name=code_name,
            hx=hx,
            hz=hz,
            logical_qubits=logical_qubits,
            var_coordinate=var_coordinate,
            check_coordinate=check_coordinate,
        )
        # from_css_pcm takes the lightest given logical operator, which is only an
        # upper bound on the distance.
        code.d = distance
        return code

    @staticmethod
    def available_parameters() -> List[Tuple[int, int, int]]:
        """The [[n, k, d]] of the codes whose seeds are shipped with the package."""
        return sorted(
            tuple(int(p) for p in f.name.removesuffix(".npz").split("_")[1:])
            for f in _SEED_DIRECTORY.iterdir()
            if f.name.endswith(".npz")
        )

    @staticmethod
    def _load_seed_file(n: int, k: int, d: int) -> Dict[str, np.ndarray]:
        if (n, k, d) not in HGP.available_parameters():
            raise ValueError(
                f"No seeds for [[{n},{k},{d}]]. "
                f"Available parameters: {HGP.available_parameters()}."
            )
        with (_SEED_DIRECTORY / f"hgp_{n}_{k}_{d}.npz").open("rb") as file:
            return dict(np.load(file))

    @staticmethod
    def load_seeds(n: int, k: int, d: int) -> Tuple[np.ndarray, np.ndarray]:
        """Seeds ``(h1, h2)`` of a shipped [[n, k, d]] code."""
        data = HGP._load_seed_file(n, k, d)
        return data["h1"], data["h2"]

    @staticmethod
    def seed_source(n: int, k: int, d: int) -> str:
        """Where the seeds of a shipped [[n, k, d]] code come from, for citation."""
        return str(HGP._load_seed_file(n, k, d)["source"])

    @classmethod
    def from_parameters(
        cls,
        n: int,
        k: int,
        d: int,
        code_name: str = "hgp",
        system_coordinate: Tuple[int, int] = (0, 0),
    ) -> "HGP":
        """Construct a shipped [[n, k, d]] code (see ``available_parameters``)."""
        h1, h2 = cls.load_seeds(n, k, d)
        return cls.from_seeds(
            h1, h2, code_name=code_name, system_coordinate=system_coordinate
        )
