from typing import Tuple

import numpy as np
from ldpc.codes import rep_code

from epic.core.data_structure import PauliChar

from .css_code import CSSCode


class RepetitionCode(CSSCode):
    """Repetition code on a line of ``distance`` data qubits.

    Each check compares two neighbouring data qubits. With Z checks (the default) the
    code detects bit flips: the logical X acts on every data qubit and the logical Z on
    a single one. X checks give the phase-flip code, with X and Z exchanged.

    The code protects against one type of error only. ``d`` is the distance against
    that type; the other type already causes a logical error with a single qubit, so as
    a quantum code this is [[distance, 1, 1]].
    """

    @classmethod
    def from_distance(
        cls,
        distance: int,
        check_type: PauliChar = PauliChar.Z,
        code_name: str = "repetition",
        system_coordinate: Tuple[int, int] = (0, 0),
    ) -> "RepetitionCode":
        """Construct a repetition code of the given distance.

        Parameters
        ----------
        distance : int
            Number of data qubits (>= 2).
        check_type : PauliChar, optional
            ``PauliChar.Z`` for the bit-flip code, ``PauliChar.X`` for the phase-flip
            code.
        code_name : str, optional
            Human-readable name for the code.
        system_coordinate : Tuple[int, int], optional
            Position of the patch, appended to the coordinates of all its nodes.
        """
        if distance < 2:
            raise ValueError("RepetitionCode requires a distance >= 2.")
        if check_type not in (PauliChar.X, PauliChar.Z):
            raise ValueError("RepetitionCode checks must be of type X or Z.")

        checks = rep_code(distance).toarray()
        no_checks = np.zeros((0, distance), dtype=np.uint8)
        all_qubits = [1] * distance
        first_qubit = [1] + [0] * (distance - 1)

        if check_type == PauliChar.Z:
            hx, hz = no_checks, checks
            logical_qubit = (all_qubits, first_qubit)
        else:
            hx, hz = checks, no_checks
            logical_qubit = (first_qubit, all_qubits)

        # Data qubits at even positions of the line, checks at odd ones.
        var_coordinate = {i: (2 * i, 0) + system_coordinate for i in range(distance)}
        check_coordinate = {
            i: (2 * i + 1, 0) + system_coordinate for i in range(distance - 1)
        }

        code = cls.from_css_pcm(
            code_name=code_name,
            hx=hx,
            hz=hz,
            logical_qubits=[logical_qubit],
            var_coordinate=var_coordinate,
            check_coordinate=check_coordinate,
        )
        # from_css_pcm takes the lightest logical operator, here the unprotected one.
        code.d = distance
        return code
