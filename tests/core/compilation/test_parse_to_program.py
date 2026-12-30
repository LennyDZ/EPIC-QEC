"""Regression tests: list-of-gadgets programs must compile and keep circuit distance."""

import collections

import pytest
import stim

from epic import (
    AllocCode,
    InitCode,
    PauliChar,
    PauliEigenState,
    PauliString,
    QECCompiler,
    RSCSurgery,
    ReadoutCode,
    RotatedSurfaceCode,
    StimLikeNoiseModel,
)

CONFIG = {
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.RSCSyndromeExtraction",
    },
}


def _rsc_cnot(d: int, reproducible: bool = True) -> stim.Circuit:
    codes = [
        RotatedSurfaceCode.from_distance(distance=d, system_coordinate=xy)
        for xy in [(0, 0), (0, 1), (1, 0)]
    ]
    prog = [
        AllocCode(
            target_code=codes[0],
            code_varname="ancilla_patch",
            logical_qubits_varnames=["ancilla"],
        ),
        AllocCode(
            target_code=codes[1],
            code_varname="control_patch",
            logical_qubits_varnames=["control"],
        ),
        AllocCode(
            target_code=codes[2],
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
        RSCSurgery(
            targets=["control", "ancilla"],
            product_to_measure=PauliString(string=(PauliChar.Z, PauliChar.Z)),
            tag="MZZ_ac",
        ),
        RSCSurgery(
            targets=["ancilla", "target"],
            product_to_measure=PauliString(string=(PauliChar.X, PauliChar.X)),
            tag="MXX_ct",
        ),
        ReadoutCode(targets=["control_patch"], tag="LZ_control"),
        ReadoutCode(targets=["ancilla_patch"], tag="LZ_ancilla"),
        ReadoutCode(targets=["target_patch"], tag="LZ_target"),
    ]
    ce = QECCompiler(
        {**CONFIG, "objective_distance": d, "reproducible": reproducible}
    ).compile(prog)
    p = 1e-3
    nm = StimLikeNoiseModel.from_stim_like_probabilities(
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
    )
    obs = [
        ["readout_LZ_control_rotated_surface_lq_0"],
        [
            "rsc_surgery_MZZ_ac",
            "readout_LZ_ancilla_rotated_surface_lq_0",
            "readout_LZ_target_rotated_surface_lq_0",
        ],
    ]
    return stim.Circuit(ce.to_stim_program(obs, nm))


def min_weight_le2(circ: stim.Circuit):
    """Exact: return 1 or 2 if an undetectable logical of that weight exists, else None."""
    dem = circ.detector_error_model(
        decompose_errors=False, approximate_disjoint_errors=True
    )
    sig = collections.defaultdict(set)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = frozenset(
            t.val for t in inst.targets_copy() if t.is_relative_detector_id()
        )
        obs = frozenset(
            t.val for t in inst.targets_copy() if t.is_logical_observable_id()
        )
        if not dets and obs:
            return 1
        sig[dets].add(obs)
    return 2 if any(len(o) > 1 for o in sig.values()) else None


@pytest.mark.parametrize("reproducible", [True, False])
@pytest.mark.parametrize("d", [3, 5])
def test_rsc_cnot_list_program_keeps_distance(d, reproducible):
    # Both modes must give a correct circuit; only reproducibility differs.
    circ = _rsc_cnot(d, reproducible)
    assert min_weight_le2(circ) is None
    assert len(circ.shortest_graphlike_error()) == d
