"""TransversalH used to crash (missing QuantumMemory method, dict + list)."""
import numpy as np

from epic import AllocCode, InitCode, PauliEigenState, QECCompiler
from epic.modules.qec_gadgets.transversal_gates.transversal_h import TransversalH
from epic.modules.stabilizers_codes.css_code import CSSCode

H_STEANE = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
L_STEANE = [1, 1, 1, 0, 0, 0, 0]

CONFIG = {
    "objective_distance": 3,
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.ZXColoringExtraction",
    },
}


def test_transversal_h_compiles_on_steane():
    code = CSSCode.from_css_pcm(code_name="steane", hx=H_STEANE, hz=H_STEANE, logical_qubits=[(L_STEANE, L_STEANE)])
    prog = [
        AllocCode(target_code=code, code_varname="patch", logical_qubits_varnames=["q"]),
        InitCode(targets=["patch"], initial_state=PauliEigenState.Z_plus, tag="init"),
        TransversalH(targets=["patch"], tag="h"),
    ]
    ce = QECCompiler(CONFIG).compile(prog)
    names = [op.name for op, _ in ce.program.operations]
    assert names.count("H") >= 7
