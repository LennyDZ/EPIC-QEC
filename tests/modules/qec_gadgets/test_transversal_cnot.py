# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""TransversalCNOT: logical action, frame corrections, detectors and refused inputs."""
import numpy as np
import pytest
import stim

from epic import (AllocCode, InitCode, PauliChar, PauliEigenState, PauliString, QECCompiler, ReadoutCode,
                  RotatedSurfaceCode, RSCSurgery, StimLikeNoiseModel)
from epic.modules.qec_gadgets.transversal_gates import TransversalCNOT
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
L_STEANE, L_OTHER = [1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]
PLUS = {"Z": PauliEigenState.Z_plus, "X": PauliEigenState.X_plus}
CNOT = TransversalCNOT(targets=["c", "t"], tag="cnot")


def steane(name, logical=L_STEANE):
    return CSSCode.from_css_pcm(code_name=name, hx=H_STEANE, hz=H_STEANE, logical_qubits=[(logical, logical)])


def surface(name, position=(0, 0)):
    return RotatedSurfaceCode.from_distance(distance=3, code_name=name, system_coordinate=position)


def compile_cnot(states, basis, gadgets=(CNOT,), control=None, target=None):
    """Prepare c and t in the + state of ``states``, apply ``gadgets``, read both out in ``basis``."""
    control, target = control or steane("c"), target or steane("t")
    return QECCompiler(CONFIG).compile([
        AllocCode(target_code=control, code_varname="c", logical_qubits_varnames=["qc"]),
        AllocCode(target_code=target, code_varname="t", logical_qubits_varnames=["qt"]),
        InitCode(targets=["c"], initial_state=PLUS[states[0]], tag="init_c"),
        InitCode(targets=["t"], initial_state=PLUS[states[1]], tag="init_t"),
        *gadgets,
        ReadoutCode(targets=["c", "t"], readout_basis=PauliChar[basis], tag="ro"),
    ])


def is_plus_one(compiled, *tags):
    """Whether the product of these observables is +1 in every noiseless shot."""
    circuit = stim.Circuit(compiled.to_stim_program([list(tags)]))
    converter = circuit.compile_m2d_converter(skip_reference_sample=True)
    detectors, parity = converter.convert(
        measurements=circuit.compile_sampler(seed=0).sample(32), separate_observables=True)
    assert not detectors.any()
    return not parity.any()


C, T, M = "readout_ro_c_lq_0", "readout_ro_t_lq_0", "rsc_surgery_m"


@pytest.mark.parametrize("states, basis, plus_one", [
    ("ZZ", "Z", [(C,), (T,), (C, T)]),
    ("XX", "X", [(C,), (T,), (C, T)]),
    ("XZ", "Z", [(C, T)]),  # a Bell pair
    ("XZ", "X", [(C, T)]),
    ("ZX", "Z", [(C,)]),
    ("ZX", "X", [(T,)]),
])
def test_logical_action(states, basis, plus_one):
    compiled = compile_cnot(states, basis)
    assert [tags for tags in [(C,), (T,), (C, T)] if is_plus_one(compiled, *tags)] == plus_one


@pytest.mark.parametrize("pauli, state, basis, tags", [
    ("Z", "XX", "X", (C,)), ("Z", "XX", "Z", (T, M)), ("X", "ZZ", "Z", (T,)), ("X", "ZZ", "X", (C, M)),
])
@pytest.mark.parametrize("measured", [["qc", "qt"], ["qt", "qc"]])
def test_frame_corrections_follow_the_gate(pauli, state, basis, tags, measured):
    """A ZZ or XX measurement makes a Bell pair up to corrections, which the CNOT splits again."""
    product = PauliString(string=(PauliChar[pauli], PauliChar[pauli]))
    measurement = RSCSurgery(targets=measured, tag="m", product_to_measure=product)
    target = surface("t", position=(0, 1) if pauli == "Z" else (1, 0))  # next to c, on the side of the merge
    compiled = compile_cnot(state, basis, [measurement, CNOT], control=surface("c"), target=target)
    assert is_plus_one(compiled, *tags)


def test_distance_and_detectors():
    compiled = compile_cnot("ZZ", "Z", control=surface("c"), target=surface("t"))
    # one detector per check across the gate
    assert sum(d.tag.startswith("det_from_custom_map") for d in compiled.detectors) == 16
    noise = StimLikeNoiseModel.from_stim_like_probabilities(after_clifford_depolarization=1e-3)
    circuit = stim.Circuit(compiled.to_stim_program([[C], [T]], noise))
    assert len(circuit.shortest_graphlike_error(ignore_ungraphlike_errors=True)) == 3


@pytest.mark.parametrize("target", [steane("t", L_OTHER), surface("t")])
def test_refuses_different_codes(target):
    with pytest.raises(ValueError, match="TransversalCNOT needs"):
        compile_cnot("ZZ", "Z", target=target)
