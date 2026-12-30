"""Memory experiments keep the code distance and have the detectors of Stim's circuits."""

import pytest
import stim

from epic import (
    AllocCode,
    InitCode,
    PauliChar,
    PauliEigenState,
    QECCompiler,
    ReadoutCode,
    RepetitionCode,
    RotatedSurfaceCode,
    StimLikeNoiseModel,
    ToricCode,
    UnrotatedSurfaceCode,
)

X, Z = PauliChar.X, PauliChar.Z
INTERFACES = "epic.core.qec_primitives.interfaces"
PRIMITIVES = "epic.modules.qec_primitives"


def _memory_circuit(code, basis, extraction):
    compiler = QECCompiler(
        {
            "objective_distance": code.d,
            "primitives": {
                f"{INTERFACES}.ApplyGate": f"{PRIMITIVES}.SimpleGateApplication",
                f"{INTERFACES}.Readout": f"{PRIMITIVES}.NaiveReadout",
                f"{INTERFACES}.ExtractSyndrome": f"{PRIMITIVES}.{extraction}",
            },
        }
    )
    state = PauliEigenState.X_plus if basis == X else PauliEigenState.Z_plus
    compiled = compiler.compile(
        [
            AllocCode(
                target_code=code,
                code_varname="patch",
                logical_qubits_varnames=[f"q{i}" for i in range(code.k)],
            ),
            InitCode(targets=["patch"], initial_state=state),
            ReadoutCode(targets=["patch"], readout_basis=basis, tag="readout"),
        ]
    )
    noise = StimLikeNoiseModel.from_stim_like_probabilities(
        after_clifford_depolarization=1e-3,
        after_reset_flip_probability=1e-3,
        before_measure_flip_probability=1e-3,
    )
    observables = [[o.tag] for o in compiled.observables]
    return stim.Circuit(compiled.to_stim_program(observables, noise))


@pytest.mark.parametrize(
    "extraction", ["RSCSyndromeExtraction", "ZXColoringExtraction"]
)
@pytest.mark.parametrize("d", [3, 4])
@pytest.mark.parametrize(
    "build, basis, stim_task",
    [
        (UnrotatedSurfaceCode.from_distance, Z, "surface_code:unrotated_memory_z"),
        (UnrotatedSurfaceCode.from_distance, X, "surface_code:unrotated_memory_x"),
        (RepetitionCode.from_distance, Z, "repetition_code:memory"),
        # The phase-flip code protects the X basis.
        (
            lambda d: RepetitionCode.from_distance(d, check_type=X),
            X,
            "repetition_code:memory",
        ),
    ],
)
def test_memory_keeps_distance(build, basis, stim_task, d, extraction):
    circuit = _memory_circuit(build(d), basis, extraction)
    reference = stim.Circuit.generated(stim_task, distance=d, rounds=d)
    assert circuit.num_detectors == reference.num_detectors
    assert len(circuit.shortest_graphlike_error()) == d


@pytest.mark.parametrize(
    "code_class, layers",
    [(RotatedSurfaceCode, 4), (UnrotatedSurfaceCode, 4), (RepetitionCode, 2)],
)
def test_surface_schedule_has_minimum_depth(code_class, layers):
    circuit = _memory_circuit(code_class.from_distance(3), Z, "RSCSyndromeExtraction")
    steps = str(circuit.flattened()).split("TICK")
    assert sum("CX" in step for step in steps) == 3 * layers  # 3 rounds


def test_surface_schedule_rejects_other_layouts():
    # The checks at the edges of the torus have two data qubits on the same side.
    with pytest.raises(ValueError, match="two data qubits in the direction"):
        _memory_circuit(ToricCode.from_distance(3), Z, "RSCSyndromeExtraction")
