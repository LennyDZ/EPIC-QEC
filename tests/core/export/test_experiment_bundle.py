"""Exporting, reloading and indexing experiments (no sinter sampling: stats are made up)."""

import json
import zipfile

import pytest
import sinter

from epic import (
    DecoderSpec,
    Experiment,
    ExperimentSpec,
    ExportedExperiment,
    NoiseSweep,
    list_experiments,
)
from epic.core.compilation.compilation_trace import trace_json_schema
from epic.core.export import DecodingResults
from tests.fixtures.rsc_cnot import (
    RSC_CNOT_CONFIG,
    RSC_CNOT_OBSERVABLES,
    rsc_cnot_program,
)

P_VALUES = [1e-3, 5e-3]


@pytest.fixture(scope="module")
def experiment() -> Experiment:
    spec = ExperimentSpec(
        name="rsc_cnot_d3",
        tags={"code": "rotated_surface", "distance": 3},
        compiler_config=RSC_CNOT_CONFIG,
        observables=RSC_CNOT_OBSERVABLES,
        noise=NoiseSweep(p_values=P_VALUES),
        decoders=[DecoderSpec(name="pymatching")],
    )
    return Experiment.compile(spec, rsc_cnot_program())


def _fake_stats(errors: list[int], shots: int = 1000) -> list[sinter.TaskStats]:
    return [
        sinter.TaskStats(
            strong_id=f"id{i}",
            decoder="pymatching",
            json_metadata={"p": p},
            shots=shots,
            errors=e,
            discards=0,
            seconds=0.1,
        )
        for i, (p, e) in enumerate(zip(P_VALUES, errors))
    ]


def test_noise_sweep_scales_each_knob_with_p():
    sweep = NoiseSweep(p_values=[0.01], knobs={"after_clifford_depolarization": 2.0})
    model = sweep.noise_model(0.01)
    assert model.after_clifford_depolarization == pytest.approx(0.02)
    assert model.before_measure_flip_probability is None
    with pytest.raises(ValueError):
        NoiseSweep(p_values=[0.01], knobs={"not_a_knob": 1.0})
    with pytest.raises(ValueError):
        NoiseSweep(p_values=[])


def test_results_from_stats_give_rates_and_intervals():
    results = DecodingResults.from_stats(_fake_stats([10, 100]))
    (curve,) = results.curves
    assert [q.p for q in curve.points] == P_VALUES
    assert curve.points[0].rate == pytest.approx(0.01)
    assert curve.points[0].rate_low < 0.01 < curve.points[0].rate_high


def test_unsampled_export_round_trips_through_a_zip(experiment, tmp_path):
    path = experiment.export(tmp_path / "rsc_cnot_d3.zip", compute_distance=False)
    names = zipfile.ZipFile(path).namelist()
    assert all(name.startswith("rsc_cnot_d3/") for name in names)

    record = ExportedExperiment.load(path)
    assert record.spec == experiment.spec
    assert record.results is None and record.stats() == []
    assert record.circuit() == experiment.circuit() + "\n"
    assert record.circuit(5e-3) == experiment.circuit(5e-3) + "\n"
    assert record.trace() == experiment.trace
    summary = record.manifest["summary"]
    assert summary["time_steps"] == len(experiment.trace.frames)
    assert summary["sampled"] is False
    assert "visualization/viewer.html" in record.manifest["files"]
    schema = json.loads(record.read_text("visualization/trace.schema.json"))
    assert schema == trace_json_schema()


def test_sampled_export_to_a_directory_keeps_results(experiment, tmp_path):
    experiment.stats = _fake_stats([10, 100])
    try:
        path = experiment.export(tmp_path / "bundle", frames=True)
    finally:
        experiment.stats = []
    record = ExportedExperiment.load(path)
    assert record.results.curves[0].points[1].errors == 100
    assert [s.errors for s in record.stats()] == [10, 100]
    assert record.manifest["summary"]["graphlike_distance"] == 3
    assert (path / "visualization" / "frames" / "frame_0000.svg").is_file()
    assert (path / "results" / "stats.csv").is_file()


def test_tampered_export_fails_verification(experiment, tmp_path):
    path = experiment.export(tmp_path / "bundle", compute_distance=False)
    (path / "circuit" / "noiseless.stim").write_text("H 0\n")
    with pytest.raises(ValueError, match="checksum"):
        ExportedExperiment.load(path)
    assert ExportedExperiment.load(path, verify=False).circuit() == "H 0\n"


def test_list_experiments_indexes_directories_and_zips(experiment, tmp_path):
    experiment.export(tmp_path / "a", compute_distance=False)
    experiment.export(tmp_path / "nested" / "b.zip", compute_distance=False)
    (tmp_path / "not_an_export.zip").write_bytes(b"junk")
    rows = list_experiments(tmp_path)
    assert sorted(row["path"].rsplit("/", 1)[-1] for row in rows) == ["a", "b.zip"]
    assert rows[0]["tags"] == {"code": "rotated_surface", "distance": 3}
    json.dumps(rows)
