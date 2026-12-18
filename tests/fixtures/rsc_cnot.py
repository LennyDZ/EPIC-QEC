# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""A small lattice-surgery CNOT (three d=3 rotated surface code patches)."""

from epic import (
    AllocCode,
    InitCode,
    PauliChar,
    PauliEigenState,
    PauliString,
    ReadoutCode,
    RotatedSurfaceCode,
    RSCSurgery,
)

RSC_CNOT_CONFIG = {
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.RSCSyndromeExtraction",
    },
    "objective_distance": 3,
}

RSC_CNOT_OBSERVABLES = [
    ["readout_LZ_control_rsc2_lq_0"],
    [
        "rsc_surgery_MZZ_ac",
        "readout_LZ_ancilla_rsc1_lq_0",
        "readout_LZ_target_rsc3_lq_0",
    ],
]


def rsc_cnot_program(distance: int = 3) -> list:
    code1 = RotatedSurfaceCode.from_distance(
        distance=distance, system_coordinate=(0, 0), code_name="rsc1"
    )
    code2 = RotatedSurfaceCode.from_distance(
        distance=distance, system_coordinate=(0, 1), code_name="rsc2"
    )
    code3 = RotatedSurfaceCode.from_distance(
        distance=distance, system_coordinate=(1, 0), code_name="rsc3"
    )
    zz = PauliString(string=(PauliChar.Z, PauliChar.Z))
    xx = PauliString(string=(PauliChar.X, PauliChar.X))
    return [
        AllocCode(
            target_code=code1,
            code_varname="ancilla_patch",
            logical_qubits_varnames=["ancilla"],
        ),
        AllocCode(
            target_code=code2,
            code_varname="control_patch",
            logical_qubits_varnames=["control"],
        ),
        AllocCode(
            target_code=code3,
            code_varname="target_patch",
            logical_qubits_varnames=["target"],
        ),
        InitCode(
            targets=["ancilla_patch"],
            initial_state=PauliEigenState.Z_plus,
            tag="init_ancilla",
        ),
        InitCode(
            targets=["control_patch"],
            initial_state=PauliEigenState.Z_plus,
            tag="init_control",
        ),
        InitCode(
            targets=["target_patch"],
            initial_state=PauliEigenState.Z_plus,
            tag="init_target",
        ),
        RSCSurgery(targets=["control", "ancilla"], product_to_measure=zz, tag="MZZ_ac"),
        RSCSurgery(targets=["ancilla", "target"], product_to_measure=xx, tag="MXX_ct"),
        ReadoutCode(targets=["control_patch"], tag="LZ_control"),
        ReadoutCode(targets=["ancilla_patch"], tag="LZ_ancilla"),
        ReadoutCode(targets=["target_patch"], tag="LZ_target"),
    ]
