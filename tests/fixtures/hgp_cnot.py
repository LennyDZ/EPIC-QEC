# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""A small CNOT between two hypergraph product patches, with greedily colored CNOTs."""

import numpy as np

from epic import (
    AllocCode,
    InitCode,
    PauliChar,
    PauliEigenState,
    PauliString,
    ReadoutCode,
    RotatedSurfaceCode,
)
from epic.modules.qec_gadgets.pauli_product_measurement.homological_measurement import (
    HomologicalMeasurement,
)
from epic.modules.stabilizers_codes.css_code import CSSCode
from epic.modules.stabilizers_codes.utils.hgp_canonical_basis_util import HGP, get_canonical_basis

HGP_CNOT_CONFIG = {
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.ZXColoringExtraction",
    },
    "objective_distance": 3,
}

HAMMING = np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]])
REPETITION = np.array([[1, 1, 0], [0, 1, 1]])


def _hgp_patch(name: str) -> CSSCode:
    """The [[27, 4, 3]] product of the Hamming and repetition codes."""
    hx, hz = HGP(HAMMING, REPETITION)
    logical_qubits = [
        (x.astype(int).tolist(), z.astype(int).tolist())
        for x, z in get_canonical_basis(HAMMING, REPETITION).values()
    ]
    return CSSCode.from_css_pcm(code_name=name, hx=hx, hz=hz, logical_qubits=logical_qubits)


def hgp_cnot_program() -> list:
    """CNOT from the first logical qubit of one patch to the first of the other."""
    patches = {
        "control": _hgp_patch("control"),
        "target": _hgp_patch("target"),
        "ancilla": RotatedSurfaceCode.from_distance(
            distance=3, code_name="ancilla", system_coordinate=(1, 0)
        ),
    }
    states = {"ancilla": PauliEigenState.X_plus}
    zz = PauliString(string=(PauliChar.Z, PauliChar.Z))
    xx = PauliString(string=(PauliChar.X, PauliChar.X))
    return [
        *(
            AllocCode(
                target_code=code,
                code_varname=name,
                logical_qubits_varnames=[f"{name}_{i}" for i in range(code.k)],
            )
            for name, code in patches.items()
        ),
        *(
            InitCode(
                targets=[name],
                initial_state=states.get(name, PauliEigenState.Z_plus),
                tag=f"init_{name}",
            )
            for name in patches
        ),
        HomologicalMeasurement(
            targets=["control_0", "ancilla_0"], product_to_measure=zz, tag="MZZ"
        ),
        HomologicalMeasurement(
            targets=["target_0", "ancilla_0"], product_to_measure=xx, tag="MXX"
        ),
        *(ReadoutCode(targets=[name], tag=f"LZ_{name}") for name in patches),
    ]
