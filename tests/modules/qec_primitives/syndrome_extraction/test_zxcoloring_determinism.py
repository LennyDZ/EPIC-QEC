"""The compiled circuit must not depend on the random UUIDs of Tanner nodes."""
import numpy as np
import stim

from epic import AllocCode, InitCode, PauliEigenState, QECCompiler, ReadoutCode, StimLikeNoiseModel
from epic.modules.stabilizers_codes.css_code import CSSCode

CONFIG = {
    "objective_distance": 3,
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.ZXColoringExtraction",
    },
}

H_STEANE = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
L_STEANE = [1, 1, 1, 0, 0, 0, 0]


def _steane_memory_circuit() -> stim.Circuit:
    # A fresh code each time, so every Tanner node gets a new random UUID.
    code = CSSCode.from_css_pcm(code_name="steane", hx=H_STEANE, hz=H_STEANE, logical_qubits=[(L_STEANE, L_STEANE)])
    prog = [
        AllocCode(target_code=code, code_varname="patch", logical_qubits_varnames=["q"]),
        InitCode(targets=["patch"], initial_state=PauliEigenState.Z_plus, tag="init"),
        ReadoutCode(targets=["patch"], tag="ro"),
    ]
    ce = QECCompiler(CONFIG).compile(prog)
    nm = StimLikeNoiseModel.from_stim_like_probabilities(
        after_clifford_depolarization=1e-3, after_reset_flip_probability=1e-3, before_measure_flip_probability=1e-3
    )
    return stim.Circuit(ce.to_stim_program([], nm))


def test_zxcoloring_schedule_is_reproducible():
    circuits = [str(_steane_memory_circuit()) for _ in range(5)]
    assert len(circuits[0]) > 0
    assert len(set(circuits)) == 1


def test_steane_memory_detectors_are_deterministic():
    circ = _steane_memory_circuit()
    assert circ.num_detectors > 0
    circ.detector_error_model(decompose_errors=True)  # raises on a non-deterministic detector
