# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The decoders of ldpc >= 3 named in a spec (no sinter sampling)."""

import sys

import numpy as np
import pytest
import sinter
import stim

from epic.export import LDPC_DECODERS, DecoderSpec, Experiment, ldpc_decoder
from examples.surface_code_memory import memory_program, memory_spec


@pytest.fixture(scope="module")
def experiment() -> Experiment:
    spec = memory_spec(3, "X", p_values=[1e-3])
    spec.decoders = [
        DecoderSpec(name="pymatching"),
        *(DecoderSpec(name=name) for name in LDPC_DECODERS),
        DecoderSpec(name="ldpc_mine"),
    ]
    return Experiment.compile(spec, memory_program(3, "X"))


def test_sample_builds_the_ldpc_decoders(experiment, monkeypatch):
    pytest.importorskip("ldpc.sinter_decoder", exc_type=ImportError)
    calls = {}
    monkeypatch.setattr(sinter, "collect", lambda **kwargs: calls.update(kwargs) or [])
    mine = object()
    experiment.sample(custom_decoders={"ldpc_mine": mine, "ldpc_bp_osd": mine})
    decoders = calls["custom_decoders"]
    assert set(decoders) == {*LDPC_DECODERS, "ldpc_mine"}
    assert decoders["ldpc_mine"] is decoders["ldpc_bp_osd"] is mine

    # A distance-3 memory corrects every single fault.
    dem = stim.Circuit(experiment.circuit(1e-3)).detector_error_model()
    faults = [e.targets_copy() for e in dem.flattened() if e.type == "error"]
    detectors = np.zeros((len(faults), dem.num_detectors), dtype=bool)
    for shot, targets in zip(detectors, faults):
        shot[[t.val for t in targets if t.is_relative_detector_id()]] = True
    flipped = [any(t.is_logical_observable_id() for t in ts) for ts in faults]
    for name in ("ldpc_vibe", "ldpc_bp_lsd"):
        predicted = (
            decoders[name]
            .compile_decoder_for_dem(dem=dem)
            .decode_shots_bit_packed(
                bit_packed_detection_event_data=np.packbits(
                    detectors, axis=1, bitorder="little"
                )
            )
        )
        assert (predicted[:, 0] == flipped).all(), name


@pytest.mark.parametrize(
    "name, options, split",
    [
        ("ldpc_vibe", {}, True),
        ("ldpc_vibe", {"method": "full"}, False),
        ("ldpc_bp_osd", {"max_iterations": 20}, False),
        ("ldpc_bp_lsd", {"method": "sector_passing"}, True),
    ],
)
def test_circuit_is_given_when_checks_are_split(experiment, name, options, split):
    pytest.importorskip("ldpc.sinter_decoder", exc_type=ImportError)
    spec = DecoderSpec(name=name, options=options)
    decoder = ldpc_decoder(spec, stim.Circuit(experiment.circuit()))
    assert (decoder.configuration().get("circuit") is not None) == split


def test_ldpc_2_gives_a_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "ldpc.sinter_decoder", None)
    with pytest.raises(ImportError, match="ldpc >= 3"):
        ldpc_decoder(DecoderSpec(name="ldpc_vibe"), stim.Circuit())
