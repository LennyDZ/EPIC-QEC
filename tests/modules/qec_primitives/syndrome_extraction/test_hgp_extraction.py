"""HGPExtraction must keep the distance of full and reduced hypergraph product codes."""

import numpy as np
import pytest
import stim

from epic import (
    HGP,
    AllocCode,
    HomologicalMeasurement,
    InitCode,
    PauliChar,
    PauliEigenState,
    PauliString,
    QECCompiler,
    ReadoutCode,
    RotatedSurfaceCode,
    StimLikeNoiseModel,
)
from epic.modules.qec_primitives import HGPExtraction

P = 1e-3
NOISE = StimLikeNoiseModel.from_stim_like_probabilities(
    after_clifford_depolarization=P,
    after_reset_flip_probability=P,
    before_measure_flip_probability=P,
)


def _compile(program, extraction="HGPExtraction"):
    interfaces = "epic.core.qec_primitives.interfaces."
    primitives = "epic.modules.qec_primitives."
    config = {
        "objective_distance": 3,
        "primitives": {
            interfaces + "ApplyGate": primitives + "SimpleGateApplication",
            interfaces + "Readout": primitives + "NaiveReadout",
            interfaces + "ExtractSyndrome": primitives + extraction,
        },
    }
    return QECCompiler(config).compile(program)


def _memory(code, basis, extraction="HGPExtraction"):
    state = PauliEigenState.X_plus if basis == "X" else PauliEigenState.Z_plus
    names = [f"q{i}" for i in range(code.k)]
    program = [
        AllocCode(
            target_code=code, code_varname="patch", logical_qubits_varnames=names
        ),
        InitCode(targets=["patch"], initial_state=state, tag="init"),
        ReadoutCode(targets=["patch"], tag="ro", readout_basis=PauliChar(basis)),
    ]
    observables = [[f"readout_ro_{lq.name}"] for lq in code.logical_qubits]
    return stim.Circuit(
        _compile(program, extraction).to_stim_program(observables, NOISE)
    )


def _has_undetected_fault_below_three(circuit):
    """Whether one or two errors can flip a logical qubit without any detection."""
    flips = {frozenset(): frozenset()}
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            targets = error.targets_copy()
            detectors = frozenset(t for t in targets if t.is_relative_detector_id())
            logicals = frozenset(targets) - detectors
            if flips.setdefault(detectors, logicals) != logicals:
                return True
    return False


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize(
    "code",
    [
        HGP.from_parameters(58, 16, 3),
        HGP.from_parameters(58, 16, 3, reduced=True, max_check_weight=9),
        HGP.from_parameters(58, 16, 3, reduced=True),
        RotatedSurfaceCode.from_distance(distance=3, code_name="rsc"),
    ],
    ids=["full", "n=52", "n=49", "rotated surface code"],
)
def test_distance_three_is_kept(code, basis):
    assert not _has_undetected_fault_below_three(_memory(code, basis))


def test_plain_coloring_loses_the_distance_of_a_reduced_code():
    code = HGP.from_parameters(58, 16, 3, reduced=True)
    assert any(
        _has_undetected_fault_below_three(_memory(code, basis, "ZXColoringExtraction"))
        for basis in "XZ"
    )


@pytest.mark.parametrize("parameters, layers", [((13, 1, 3), 4), ((225, 9, 6), 8)])
def test_full_code_uses_the_shortest_circuit(parameters, layers):
    circuit = _memory(HGP.from_parameters(*parameters), "X")
    moments = str(circuit.without_noise()).split("TICK")
    assert sum("CX" in moment for moment in moments) == 3 * layers


def test_seed_coloring_is_proper_and_optimal():
    rng = np.random.default_rng(0)
    for _ in range(50):
        matrix = rng.integers(0, 2, size=(6, 8))
        matrix[0, 0] = 1
        colors, number = HGPExtraction._color_seed(map(tuple, np.argwhere(matrix)))
        assert len(colors) == matrix.sum()
        assert number == max(matrix.sum(axis=0).max(), matrix.sum(axis=1).max())
        assert len({(check, color) for (check, _), color in colors.items()}) == len(
            colors
        )
        assert len({(bit, color) for (_, bit), color in colors.items()}) == len(colors)


def test_circuit_is_reproducible():
    circuits = {
        str(_memory(HGP.from_parameters(58, 16, 3, reduced=reduced), "X"))
        for reduced in (True, False)
        for _ in range(3)
    }
    assert len(circuits) == 2


def test_merged_codes_are_accepted():
    code = HGP.from_parameters(58, 16, 3, reduced=True)
    ancilla = RotatedSurfaceCode.from_distance(
        distance=3, code_name="ancilla", system_coordinate=(1, 0)
    )
    program = [
        AllocCode(
            target_code=code,
            code_varname="patch",
            logical_qubits_varnames=[f"q{i}" for i in range(code.k)],
        ),
        AllocCode(
            target_code=ancilla, code_varname="anc", logical_qubits_varnames=["a"]
        ),
        InitCode(targets=["patch"], initial_state=PauliEigenState.Z_plus, tag="i1"),
        InitCode(targets=["anc"], initial_state=PauliEigenState.Z_plus, tag="i2"),
        HomologicalMeasurement(
            targets=["q0", "a"],
            tag="MZZ",
            product_to_measure=PauliString(string=(PauliChar.Z, PauliChar.Z)),
        ),
        ReadoutCode(targets=["patch"], tag="ro"),
    ]
    observables = [["hm_PP_MZZ"], ["readout_ro_hgp_lq_0"]]
    circuit = stim.Circuit(_compile(program).to_stim_program(observables, NOISE))
    circuit.detector_error_model()  # raises if a detector or observable is random
