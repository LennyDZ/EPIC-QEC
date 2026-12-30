# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Exporting, reloading and indexing experiments (no sinter sampling: stats are made up)."""

import json
import zipfile

import pytest
import sinter

from epic import AllocCode, InitCode, PauliEigenState, ReadoutCode, RotatedSurfaceCode
from epic.export import (
    CodeParameters,
    DecoderSpec,
    DecodingResults,
    Experiment,
    ExperimentKind,
    ExperimentSpec,
    ExportedExperiment,
    NoiseSweep,
    list_experiments,
)
from epic.export.trace import trace_json_schema
from tests.fixtures.qubit_positions import grid, place_qubits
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
        author="EPIC test suite",
        description="Lattice-surgery CNOT over three d=3 rotated surface code patches.",
        kind=ExperimentKind.CLIFFORD,
        custom={"gadget": "CNOT", "schedule": ["MZZ_ac", "MXX_ct"]},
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
    # Accepted by StimLikeNoiseModel but not applied: a sweep must not pretend.
    with pytest.raises(ValueError, match="before_round_data_depolarization"):
        NoiseSweep(p_values=[0.01], knobs={"before_round_data_depolarization": 1.0})


def test_noise_sweep_describes_the_noise_it_applies():
    sweep = NoiseSweep(
        p_values=[0.01],
        knobs={
            "after_clifford_depolarization": 2.0,
            "before_measure_flip_probability": 1.0,
        },
    )
    assert "DEPOLARIZE2(2*p) after CX" in sweep.description
    assert "X_ERROR(p) before M," in sweep.description
    assert "after R," not in sweep.description  # resets are noiseless here
    labelled = NoiseSweep(p_values=[0.01], label="SI1000-like")
    assert labelled.description.startswith("SI1000-like: StimLikeNoiseModel")


def test_noise_description_follows_the_knobs():
    sweep = NoiseSweep(p_values=[0.01])
    changed = sweep.model_copy(update={"knobs": {"after_clifford_depolarization": 2.0}})
    assert "DEPOLARIZE2(2*p)" in changed.description
    assert "X_ERROR" not in changed.description
    # A zero factor is off: no rule, and no zero-probability channel.
    off = NoiseSweep(
        p_values=[0.01],
        knobs={
            "after_reset_flip_probability": 0.0,
            "after_clifford_depolarization": 1.0,
        },
    )
    assert "after R," not in off.description
    assert off.noise_model(0.01).after_reset_flip_probability is None
    assert NoiseSweep(p_values=[0.01], knobs={}).description == "Noiseless."
    # Written to experiment.json, ignored when read back.
    assert "description" in json.loads(sweep.model_dump_json())
    assert NoiseSweep.model_validate_json(changed.model_dump_json()) == changed


def test_spec_requires_a_kind_and_json_custom_fields():
    fields = dict(
        name="x", compiler_config={}, observables=[], noise=NoiseSweep(p_values=[0.01])
    )
    with pytest.raises(ValueError):
        ExperimentSpec(**fields)
    with pytest.raises(ValueError):
        ExperimentSpec(**fields, kind="memory", custom={"rounds": object()})
    spec = ExperimentSpec(**fields, kind="memory", custom={"rounds": 5, "basis": "Z"})
    assert ExperimentSpec.model_validate_json(spec.model_dump_json()) == spec


def test_compile_fills_in_the_code_when_the_program_has_one_kind(experiment):
    assert experiment.spec.code == CodeParameters(
        family="RotatedSurfaceCode", n=9, k=1, d=3
    )
    assert [c["name"] for c in experiment.codes] == [
        "ancilla_patch",
        "control_patch",
        "target_patch",
    ]


def test_a_stated_code_construction_is_kept_and_reported(experiment, tmp_path):
    code = RotatedSurfaceCode.from_distance(3, system_coordinate=(0, 0), code_name="c")
    stated = CodeParameters.of(code, construction="test construction")
    assert stated == CodeParameters(
        family="RotatedSurfaceCode", construction="test construction", n=9, k=1, d=3
    )
    spec = experiment.spec.model_copy(update={"name": "stated_code", "code": stated})
    compiled = Experiment.compile(spec, rsc_cnot_program())
    assert compiled.spec.code == stated
    assert all("construction" not in c for c in compiled.codes)

    record = ExportedExperiment.load(
        compiled.export(tmp_path / "stated.zip", compute_distance=False)
    )
    assert record.spec.code == stated
    readme = record.read_text("README.md")
    assert "- Code: [[9,1,3]] (RotatedSurfaceCode, test construction)" in readme


def test_compile_leaves_the_code_unset_for_mixed_codes():
    small = RotatedSurfaceCode.from_distance(3, system_coordinate=(0, 0), code_name="a")
    large = RotatedSurfaceCode.from_distance(5, system_coordinate=(0, 1), code_name="b")
    program = [
        AllocCode(
            target_code=small, code_varname="small", logical_qubits_varnames=["q0"]
        ),
        AllocCode(
            target_code=large, code_varname="large", logical_qubits_varnames=["q1"]
        ),
        InitCode(targets=["small"], initial_state=PauliEigenState.Z_plus, tag="init_s"),
        InitCode(targets=["large"], initial_state=PauliEigenState.Z_plus, tag="init_l"),
        ReadoutCode(targets=["small"], tag="read_s"),
        ReadoutCode(targets=["large"], tag="read_l"),
    ]
    spec = ExperimentSpec(
        name="mixed",
        kind=ExperimentKind.MEMORY,
        compiler_config=RSC_CNOT_CONFIG,
        observables=[],
        noise=NoiseSweep(p_values=[1e-3]),
    )
    experiment = Experiment.compile(spec, program)
    assert experiment.spec.code is None
    assert [(c["n"], c["d"]) for c in experiment.codes] == [(9, 3), (25, 5)]


def test_summary_measures_the_program_and_the_circuit(experiment):
    import stim

    summary = experiment.summary(compute_distance=False)
    program, circuit = summary["program"], summary["circuit"]
    assert program["logical_qubits"] == 3
    assert program["operations_by_type"] == {
        "AllocCode": 3,
        "InitCode": 3,
        "RSCSurgery": 2,
        "ReadoutCode": 3,
    }
    assert program["primitives"] == len(experiment.trace.primitives)
    assert len(program["codes"]) == 3

    stim_circuit = stim.Circuit(experiment.circuit())
    assert circuit["depth"] == len(experiment.trace.frames)
    assert circuit["gates"] == sum(circuit["gate_counts"].values())
    assert circuit["measurements"] == stim_circuit.num_measurements
    assert circuit["two_qubit_gates"] == circuit["gate_counts"].get("CX", 0)
    assert circuit["physical_qubits"] == stim_circuit.num_qubits
    assert circuit["spacetime_volume"] == circuit["physical_qubits"] * circuit["depth"]
    assert circuit["detectors"] == stim_circuit.num_detectors
    assert summary["sampling"] == {"sampled": False}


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
    assert summary["circuit"]["depth"] == len(experiment.trace.frames)
    assert summary["sampling"]["sampled"] is False
    readme = record.read_text("README.md")
    assert "- Kind: clifford" in readme and "[[9,1,3]]" in readme
    assert "- Author: EPIC test suite" in readme
    assert "DEPOLARIZE2(p)" in readme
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
    assert record.manifest["summary"]["circuit"]["graphlike_distance"] == 3
    assert record.manifest["summary"]["sampling"]["total_shots"] == 2000
    assert (path / "visualization" / "frames" / "frame_0000.svg").is_file()
    assert (path / "results" / "stats.csv").is_file()


def test_tampered_export_fails_verification(experiment, tmp_path):
    path = experiment.export(tmp_path / "bundle", compute_distance=False)
    (path / "circuit" / "noiseless.stim").write_text("H 0\n")
    with pytest.raises(ValueError, match="checksum"):
        ExportedExperiment.load(path)
    assert ExportedExperiment.load(path, verify=False).circuit() == "H 0\n"


def test_exports_of_another_format_version_are_refused(experiment, tmp_path):
    path = experiment.export(tmp_path / "old", compute_distance=False)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["format_version"] = "0.1"
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="format '0.1'"):
        ExportedExperiment.load(path)
    with pytest.warns(UserWarning, match="Skipping"):
        assert list_experiments(tmp_path) == []


def test_list_experiments_indexes_directories_and_zips(experiment, tmp_path):
    experiment.export(tmp_path / "a", compute_distance=False)
    experiment.export(tmp_path / "nested" / "b.zip", compute_distance=False)
    (tmp_path / "not_an_export.zip").write_bytes(b"junk")
    rows = list_experiments(tmp_path)
    assert sorted(row["path"].rsplit("/", 1)[-1] for row in rows) == ["a", "b.zip"]
    assert rows[0]["kind"] == "clifford"
    assert rows[0]["author"] == "EPIC test suite"
    assert rows[0]["code"] == {
        "family": "RotatedSurfaceCode",
        "construction": None,
        "n": 9,
        "k": 1,
        "d": 3,
    }
    assert rows[0]["custom"]["gadget"] == "CNOT"
    assert rows[0]["circuit"]["depth"] > 0
    json.dumps(rows)


def test_device_view_is_exported_when_qubits_have_positions(experiment, monkeypatch):
    assert "visualization/device.svg" not in experiment.files(compute_distance=False)
    place_qubits(monkeypatch, grid())
    spec = experiment.spec.model_copy(update={"name": "placed"})
    files = Experiment.compile(spec, rsc_cnot_program()).files(compute_distance=False)
    assert b'data-view="device"' in files["visualization/device.svg"]
    assert b'data-pick="device"' in files["visualization/viewer.html"]
