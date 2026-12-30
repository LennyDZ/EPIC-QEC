# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The time coordinate of the detectors, as window decoders read it."""

import re
from collections import Counter
from dataclasses import replace

import pytest
import stim

from epic import QECCompiler, StimLikeNoiseModel
from examples.surface_code_memory import CONFIG, memory_program
from tests.fixtures.rsc_cnot import RSC_CNOT_CONFIG, rsc_cnot_program

NOISE = StimLikeNoiseModel.from_stim_like_probabilities(
    after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3
)


@pytest.fixture(scope="module")
def memory():
    """Three rounds of a d=3 patch, then its readout."""
    config = {**CONFIG, "objective_distance": 3}
    return QECCompiler(config).compile(memory_program(3, "Z"))


def test_time_is_the_round_that_completes_the_detector(memory):
    circuit = stim.Circuit(memory.to_stim_program([], NOISE))
    coordinates = circuit.get_detector_coordinates()
    assert all(c == [c[0], -1, c[0]] for c in coordinates.values())
    # First round: the Z checks only. Readout: the Z checks again.
    times = {d: c[2] for d, c in coordinates.items()}
    assert Counter(times.values()) == {0: 4, 1: 8, 2: 8, 3: 4}
    # A fault only flips detectors of two consecutive rounds.
    for error in circuit.detector_error_model().flattened():
        if error.type == "error":
            flipped = [times[t.val] for t in error.targets_copy() if t.is_relative_detector_id()]
            assert max(flipped) - min(flipped) <= 1


def test_only_the_coordinates_are_new(memory):
    untimed = memory.model_copy(update={"measurement_rounds": {}})
    text = re.sub(r"DETECTOR\(.*?\)", "DETECTOR", memory.to_stim_program([]))
    assert text == untimed.to_stim_program([])
    assert all(d.coordinates == () for d in memory.detectors)


def test_a_detector_keeps_its_own_coordinates(memory):
    first, *others = memory.detectors
    placed = memory.model_copy(
        update={"detectors": [replace(first, coordinates=(5, 6, 7)), *others]}
    )
    assert placed.to_stim_program([]).count("DETECTOR(5, 6, 7)") == 1


def test_times_start_at_zero_without_gaps(memory):
    rounds = {m: 3 + 2 * r for m, r in memory.measurement_rounds.items()}
    sparse = memory.model_copy(update={"measurement_rounds": rounds})
    assert sparse.detector_times() == memory.detector_times()


def test_patches_in_parallel_share_their_rounds():
    compiled = QECCompiler(RSC_CNOT_CONFIG).compile(rsc_cnot_program(3))
    times = compiled.detector_times()
    init = Counter(times[d.id] for d in compiled.detectors if d.tag.startswith("init"))
    assert init == {0: 3 * 4, 1: 3 * 8, 2: 3 * 8}


def test_qldpc_cuts_windows_from_the_times(memory):
    from qldpc.decoders import SlidingWindowDecoder

    decoder = SlidingWindowDecoder(2, 1, with_lookup=True, max_weight=1)
    dem = stim.Circuit(memory.to_stim_program([], NOISE)).detector_error_model()
    decoder.compile_decoder_for_dem(dem)
    # Detectors to decode and to commit, in the windows on rounds 0-1, 1-2 and 2-3.
    windows = [(len(d), len(c)) for d, c in decoder.windows]
    assert windows == [(12, 4), (16, 8), (12, 12)]


def test_ldpc_reads_the_times(memory):
    window = pytest.importorskip("ldpc.window")
    circuit = stim.Circuit(memory.to_stim_program([]))
    rounds = window.detector_rounds_from_coordinates(circuit, time_coordinate=2)
    assert Counter(rounds.tolist()) == {0: 4, 1: 8, 2: 8, 3: 4}
