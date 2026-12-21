# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The memory experiments of examples/surface_code_memory.py compile as described."""

import pytest
import stim

from epic.export import CodeParameters, Experiment, ExperimentKind
from examples.surface_code_memory import memory_program, memory_spec


@pytest.mark.parametrize("basis", ["Z", "X"])
def test_memory_experiment_has_d_rounds_and_distance_d(basis):
    spec = memory_spec(3, basis)
    experiment = Experiment.compile(spec, memory_program(3, basis))
    assert experiment.spec.kind is ExperimentKind.MEMORY
    assert experiment.spec.code == CodeParameters(
        family="RotatedSurfaceCode", n=9, k=1, d=3
    )
    circuit = stim.Circuit(experiment.circuit())
    # 4 deterministic checks in the first round, 8 in each of the 2 others,
    # 4 more from the final readout.
    assert circuit.num_detectors == 4 + 8 * 2 + 4
    assert circuit.num_observables == 1
    assert experiment.graphlike_distance() == 3
