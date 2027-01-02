"""HomologicalMeasurement must compile to the same circuit on every run (seeded search, sorted nodes)."""
import numpy as np
import pytest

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
    # qec 0.3.3 cannot be imported with ldpc 3.
    qec_codes = pytest.importorskip("qec.code_constructions", exc_type=ImportError)
    hgp = qec_codes.HypergraphProductCode(HAMMING, HAMMING)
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


def _steane(name: str) -> CSSCode:
    h = np.array([[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
    l = [1, 1, 1, 0, 0, 0, 0]
    return CSSCode.from_css_pcm(code_name=name, hx=h, hz=h, logical_qubits=[(l, l)])


def _same_named_patches_circuit() -> str:
    # Two patches with the same name: their node tags are identical, so an order
    # based on tags would fall back to random ids (review comment on PR #10).
    a, b = _steane("steane"), _steane("steane")
    prog = [
        AllocCode(target_code=a, code_varname="pa", logical_qubits_varnames=["qa"]),
        AllocCode(target_code=b, code_varname="pb", logical_qubits_varnames=["qb"]),
        InitCode(targets=["pa"], initial_state=PauliEigenState.Z_plus, tag="init_a"),
        InitCode(targets=["pb"], initial_state=PauliEigenState.Z_plus, tag="init_b"),
        HomologicalMeasurement(targets=["qa", "qb"], tag="MZZ", product_to_measure=PauliString(string=(PauliChar.Z, PauliChar.Z))),
        ReadoutCode(targets=["pa"], tag="ro_a"),
        ReadoutCode(targets=["pb"], tag="ro_b"),
    ]
    ce = QECCompiler(CONFIG).compile(prog)
    return ce.to_stim_program([], StimLikeNoiseModel.from_stim_like_probabilities(after_clifford_depolarization=1e-3))


def test_same_named_patches_are_reproducible():
    assert _same_named_patches_circuit() == _same_named_patches_circuit()


def _hm(seed):
    return HomologicalMeasurement(targets=["a", "b"], product_to_measure=PauliString(string=(PauliChar.Z, PauliChar.Z)), seed=seed)


def test_explicit_seed_is_used_in_both_modes():
    from epic.core.reproducibility import reproducible
    with reproducible(False):
        assert _hm(7)._rng().integers(1 << 30) == _hm(7)._rng().integers(1 << 30)
    assert _hm(7)._rng().integers(1 << 30) != _hm(8)._rng().integers(1 << 30)


def test_no_seed_means_seed_zero_in_reproducible_mode_and_entropy_otherwise():
    from epic.core.reproducibility import reproducible
    assert _hm(None)._rng().integers(1 << 30) == np.random.default_rng(0).integers(1 << 30)
    with reproducible(False):
        draws = {int(_hm(None)._rng().integers(1 << 62)) for _ in range(3)}
    assert len(draws) == 3
