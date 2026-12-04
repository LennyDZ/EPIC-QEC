"""HomologicalMeasurement must compile to the same circuit on every run (seeded search, sorted nodes)."""
import numpy as np
from qec.code_constructions import HypergraphProductCode

from epic import (AllocCode, InitCode, PauliChar, PauliEigenState, PauliString, QECCompiler, ReadoutCode,
                  RotatedSurfaceCode, StimLikeNoiseModel)
from epic.modules.qec_gadgets.pauli_product_measurement.homological_measurement import HomologicalMeasurement
from epic.modules.stabilizers_codes.css_code import CSSCode

CONFIG = {
    "objective_distance": 3,
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.ZXColoringExtraction",
    },
}
HAMMING = np.array([[1, 0, 0, 1, 0, 1, 1], [0, 1, 0, 1, 1, 0, 1], [0, 0, 1, 0, 1, 1, 1]])


def _hgp_mzz_circuit() -> str:
    hgp = HypergraphProductCode(HAMMING, HAMMING)
    xl, zl = hgp.compute_logical_basis()
    logicals = [(xl.getrow(i).toarray().ravel().astype(int).tolist(), zl.getrow(i).toarray().ravel().astype(int).tolist())
                for i in range(xl.shape[0])]
    code = CSSCode.from_css_pcm(code_name="hgp", hx=hgp.x_stabilizer_matrix.toarray().astype(np.uint8),
                                hz=hgp.z_stabilizer_matrix.toarray().astype(np.uint8), logical_qubits=logicals)
    anc = RotatedSurfaceCode.from_distance(distance=3, code_name="anc", system_coordinate=(1, 0))
    prog = [
        AllocCode(target_code=code, code_varname="main", logical_qubits_varnames=[f"l{i}" for i in range(len(logicals))]),
        AllocCode(target_code=anc, code_varname="anc_patch", logical_qubits_varnames=["a"]),
        InitCode(targets=["main"], initial_state=PauliEigenState.Z_plus, tag="init_main"),
        InitCode(targets=["anc_patch"], initial_state=PauliEigenState.X_plus, tag="init_anc"),
        HomologicalMeasurement(targets=["l0", "a"], tag="MZZ", product_to_measure=PauliString(string=(PauliChar.Z, PauliChar.Z))),
        ReadoutCode(targets=["main"], tag="ro_main"),
        ReadoutCode(targets=["anc_patch"], tag="ro_anc"),
    ]
    ce = QECCompiler(CONFIG).compile(prog)
    nm = StimLikeNoiseModel.from_stim_like_probabilities(after_clifford_depolarization=1e-3)
    return ce.to_stim_program([], nm)


def test_homological_measurement_is_reproducible():
    first = _hgp_mzz_circuit()
    assert first
    assert _hgp_mzz_circuit() == first
