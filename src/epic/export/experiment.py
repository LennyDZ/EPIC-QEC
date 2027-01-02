# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Exportable experiments: one program, compiled, sampled and decoded, in one file.

An *experiment* is a compiled program plus everything needed to benchmark it:
what it is (name, author, description, kind, code and its construction,
custom fields), which observables
to track, a noise sweep, the decoders and how many shots to take. It is
described by a serializable :class:`~epic.export.spec.ExperimentSpec`; the
program itself (Python objects) is not serialized, but its compiled form is, as
a Stim circuit and as a step-by-step trace, with metrics of its size
(:mod:`epic.export.metrics`).

Typical use::

    spec = ExperimentSpec(
        name="rsc_cnot_d3",
        description="Lattice-surgery CNOT between two d=3 rotated surface code patches.",
        kind=ExperimentKind.CLIFFORD,
        custom={"gadget": "CNOT", "schedule": "MZZ then MXX"},
        compiler_config=config,
        observables=[["readout_LZ_control_rsc2_lq_0"], [...]],
        noise=NoiseSweep(p_values=[1e-3, 2e-3, 5e-3]),
        decoders=[DecoderSpec(name="pymatching")],
        sampling=SamplingSpec(max_shots=100_000, max_errors=200),
    )
    experiment = Experiment.compile(spec, program)
    experiment.sample()                       # runs sinter
    experiment.export("benchmarks/rsc_cnot_d3.zip")

    record = ExportedExperiment.load("benchmarks/rsc_cnot_d3.zip")
    record.results.curves[0].points            # logical vs physical error rate

Layout of an export (a directory, or the same tree in a ``.zip``)::

    manifest.json                format version, software versions, summary
                                 (program and circuit metrics, sampling totals),
                                 and the size and SHA-256 of every other file
    experiment.json              the ExperimentSpec
    README.md                    human-readable summary
    circuit/noiseless.stim       compiled circuit, detectors and observables
    circuit/noisy/p=<p>.stim     the same with the noise model at each p
    visualization/trace.json     CompilationTrace: program <-> primitives <-> frames
    visualization/trace.schema.json
                                 JSON Schema of trace.json (docs/trace_format.md)
    visualization/animation.svg  one frame per circuit time step
    visualization/device.svg     the physical qubits at their positions, if
                                 the quantum memory gives positions
    visualization/program.svg    program map
    visualization/viewer.html    self-contained player (slider + program list)
    visualization/frames/        optional, one static SVG per frame
    results/stats.csv            raw sinter statistics (sinter CSV format)
    results/logical_error_rate.json   plottable curves, one per decoder
    results/logical_error_rate.svg    the curves, if Matplotlib is installed

A directory of exports is a benchmark library: :func:`list_experiments`
indexes it from the manifests and specs alone.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from pydantic import BaseModel, Field

from epic.core.compilation import CompiledExperiment, QECCompiler
from epic.core.data_structure import QuantumProgram
from .decoders import LDPC_DECODERS, ldpc_decoder
from .metrics import allocated_codes, circuit_metrics, program_gadgets, program_metrics
from .spec import CodeParameters, ExperimentSpec
from .trace import CompilationTrace, trace_json_schema

if TYPE_CHECKING:
    import sinter

    from epic.core.language import QECGadget

FORMAT_NAME = "epic-experiment"
FORMAT_VERSION = "0.2"

# -- results -----------------------------------------------------------------


class ErrorRatePoint(BaseModel):
    """Logical error rate per shot at one physical error rate."""

    p: float
    shots: int
    errors: int
    discards: int
    seconds: float
    rate: float
    rate_low: float
    rate_high: float


class ErrorRateCurve(BaseModel):
    decoder: str
    points: list[ErrorRatePoint]


class DecodingResults(BaseModel):
    """Logical vs physical error rate, one curve per decoder.

    ``rate_low``/``rate_high`` bound the values whose likelihood is within a
    factor ``likelihood_ratio`` of the best fit (``sinter.fit_binomial``).
    """

    x: str = "physical_error_rate"
    y: str = "logical_error_rate_per_shot"
    likelihood_ratio: float = 1000.0
    curves: list[ErrorRateCurve] = Field(default_factory=list)

    @classmethod
    def from_stats(
        cls, stats: Iterable["sinter.TaskStats"], likelihood_ratio: float = 1000.0
    ) -> "DecodingResults":
        import sinter

        by_decoder: dict[str, list[ErrorRatePoint]] = {}
        for stat in stats:
            kept = stat.shots - stat.discards
            if kept > 0:
                fit = sinter.fit_binomial(
                    num_shots=kept,
                    num_hits=stat.errors,
                    max_likelihood_factor=likelihood_ratio,
                )
                rate, low, high = fit.best, fit.low, fit.high
            else:
                rate = low = high = float("nan")
            by_decoder.setdefault(stat.decoder, []).append(
                ErrorRatePoint(
                    p=float(stat.json_metadata["p"]),
                    shots=stat.shots,
                    errors=stat.errors,
                    discards=stat.discards,
                    seconds=stat.seconds,
                    rate=rate,
                    rate_low=low,
                    rate_high=high,
                )
            )
        return cls(
            likelihood_ratio=likelihood_ratio,
            curves=[
                ErrorRateCurve(decoder=name, points=sorted(points, key=lambda q: q.p))
                for name, points in sorted(by_decoder.items())
            ],
        )


# -- experiment --------------------------------------------------------------


def _software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("epic", "stim", "sinter", "pymatching", "ldpc"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


def _p_label(p: float) -> str:
    return f"{p:.6g}"


@dataclass
class Experiment:
    """A compiled experiment, optionally sampled. Build it with :meth:`compile`."""

    spec: ExperimentSpec
    compiled: CompiledExperiment
    codes: list[dict[str, Any]] = field(default_factory=list)
    """Every code the program allocates: name, family, n, k, d."""
    stats: list["sinter.TaskStats"] = field(default_factory=list)
    _circuits: dict[float | None, str] = field(default_factory=dict, repr=False)

    @classmethod
    def compile(
        cls,
        spec: ExperimentSpec,
        program: "QuantumProgram | list[QECGadget]",
    ) -> "Experiment":
        """Compile ``program`` with the spec's compiler config, recording a trace.

        If ``spec.code`` is not set and every code the program allocates has
        the same parameters, the spec gets those (with no ``construction``:
        set ``spec.code`` yourself to record one).
        """
        gadgets = program_gadgets(program)
        codes = allocated_codes(gadgets)
        if spec.code is None:
            distinct = {(c["family"], c["n"], c["k"], c["d"]) for c in codes}
            if len(distinct) == 1:
                family, n, k, d = distinct.pop()
                spec = spec.model_copy(
                    update={"code": CodeParameters(family=family, n=n, k=k, d=d)}
                )
        source = program if isinstance(program, QuantumProgram) else gadgets
        compiled = QECCompiler(spec.compiler_config).compile(source, record_trace=True)
        return cls(spec=spec, compiled=compiled, codes=codes)

    @property
    def trace(self) -> CompilationTrace:
        if self.compiled.trace is None:
            raise ValueError("The experiment was compiled without record_trace=True.")
        return self.compiled.trace

    def circuit(self, p: float | None = None) -> str:
        """Stim circuit text: noiseless if ``p`` is None, else with noise at ``p``."""
        if p not in self._circuits:
            noise = self.spec.noise.noise_model(p) if p is not None else None
            self._circuits[p] = self.compiled.to_stim_program(
                self.spec.observables, noise_model=noise
            )
        return self._circuits[p]

    def graphlike_distance(self) -> int | None:
        """Length of the shortest graphlike logical error (an upper bound on the
        circuit distance), using the noise model at the largest p > 0."""
        import stim

        noisy = [p for p in self.spec.noise.p_values if p > 0]
        if not noisy:
            return None
        circuit = stim.Circuit(self.circuit(max(noisy)))
        try:
            return len(circuit.shortest_graphlike_error(ignore_ungraphlike_errors=True))
        except ValueError:
            return None

    def sample(
        self,
        custom_decoders: Mapping[str, Any] | None = None,
        print_progress: bool = False,
    ) -> list["sinter.TaskStats"]:
        """Run sinter over the noise sweep and every decoder; keep and return the stats.

        The decoders of ldpc >= 3 (``LDPC_DECODERS``) are built from their spec; any
        other decoder sinter does not ship goes in ``custom_decoders``.

        sinter samples in worker processes. In a script (not a notebook), call
        this under ``if __name__ == "__main__":``, or the workers re-run the
        script on start-up and sampling never begins.
        """
        import sinter
        import stim

        tasks = [
            sinter.Task(
                circuit=stim.Circuit(self.circuit(p)),
                json_metadata={"p": p, "experiment": self.spec.name},
            )
            for p in self.spec.noise.p_values
        ]
        decoders = dict(custom_decoders or {})
        for decoder in self.spec.decoders:
            if decoder.name in LDPC_DECODERS and decoder.name not in decoders:
                decoders[decoder.name] = ldpc_decoder(
                    decoder, stim.Circuit(self.circuit())
                )
        sampling = self.spec.sampling
        self.stats = sinter.collect(
            num_workers=sampling.num_workers,
            tasks=tasks,
            decoders=[d.name for d in self.spec.decoders],
            custom_decoders=decoders or None,
            max_shots=sampling.max_shots,
            max_errors=sampling.max_errors,
            print_progress=print_progress,
        )
        return self.stats

    @property
    def results(self) -> DecodingResults | None:
        return DecodingResults.from_stats(self.stats) if self.stats else None

    def summary(self, compute_distance: bool = True) -> dict[str, Any]:
        """Size of the program and its circuit, and of the sampling once done.

        ``circuit`` is :func:`~epic.export.metrics.circuit_metrics` of the
        noiseless circuit, plus ``graphlike_distance`` (the length of the
        shortest graphlike logical error under the noise model at the largest
        p, an upper bound on the circuit distance; None if not computed).
        ``program`` is :func:`~epic.export.metrics.program_metrics`.
        """
        import stim

        circuit = circuit_metrics(stim.Circuit(self.circuit()))
        circuit["graphlike_distance"] = (
            self.graphlike_distance() if compute_distance else None
        )
        sampling: dict[str, Any] = {"sampled": bool(self.stats)}
        if self.stats:
            sampling["total_shots"] = sum(s.shots for s in self.stats)
            sampling["total_errors"] = sum(s.errors for s in self.stats)
            sampling["total_seconds"] = round(sum(s.seconds for s in self.stats), 3)
        return {
            "program": program_metrics(self.trace, self.codes),
            "circuit": circuit,
            "sampling": sampling,
        }

    # -- export --------------------------------------------------------------

    def files(
        self,
        frames: bool = False,
        noisy_circuits: bool = True,
        compute_distance: bool = True,
        extra_files: Mapping[str, str | bytes] | None = None,
    ) -> dict[str, bytes]:
        """Every file of the export, by path (see the module docstring)."""
        from .animation import (
            render_animation_svg,
            render_frame_svg,
            render_program_svg,
            render_viewer_html,
        )

        files: dict[str, bytes] = {}

        def put(path: str, content: str | bytes) -> None:
            files[path] = (
                content.encode("utf-8") if isinstance(content, str) else content
            )

        put("experiment.json", self.spec.model_dump_json(indent=2))
        put("circuit/noiseless.stim", self.circuit() + "\n")
        if noisy_circuits:
            for p in self.spec.noise.p_values:
                put(f"circuit/noisy/p={_p_label(p)}.stim", self.circuit(p) + "\n")

        trace = self.trace
        animation = render_animation_svg(trace)
        put("visualization/trace.json", trace.to_json())
        put(
            "visualization/trace.schema.json", json.dumps(trace_json_schema(), indent=2)
        )
        put("visualization/animation.svg", animation)
        device = None
        if trace.has_positions():
            device = render_animation_svg(trace, view="device")
            put("visualization/device.svg", device)
        put("visualization/program.svg", render_program_svg(trace))
        put("visualization/viewer.html", render_viewer_html(trace, animation, device))
        if frames:
            for frame in trace.frames:
                put(
                    f"visualization/frames/frame_{frame.index:04d}.svg",
                    render_frame_svg(trace, frame.index),
                )

        results = self.results
        if results is not None:
            import sinter

            stats_csv = io.StringIO()
            stats_csv.write(sinter.CSV_HEADER + "\n")
            for stat in self.stats:
                stats_csv.write(stat.to_csv_line() + "\n")
            put("results/stats.csv", stats_csv.getvalue())
            put("results/logical_error_rate.json", results.model_dump_json(indent=2))
            plot = _plot_results(results, title=self.spec.name)
            if plot is not None:
                put("results/logical_error_rate.svg", plot)

        for path, content in (extra_files or {}).items():
            put(path, content)

        summary = self.summary(compute_distance=compute_distance)
        put("README.md", _readme(self.spec, summary, results, sorted(files)))
        manifest = {
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            "name": self.spec.name,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "software": _software_versions(),
            "summary": summary,
            "files": {
                path: {
                    "bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
                for path, content in sorted(files.items())
            },
        }
        put("manifest.json", json.dumps(manifest, indent=2))
        return files

    def export(self, path: str | Path, **options: Any) -> Path:
        """Write the export to ``path``: a ``.zip`` file, or else a directory.

        Options are those of :meth:`files`.
        """
        path = Path(path)
        files = self.files(**options)
        if path.suffix == ".zip":
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(
                path, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                for name in sorted(files):
                    info = zipfile.ZipInfo(
                        f"{path.stem}/{name}", date_time=(1980, 1, 1, 0, 0, 0)
                    )
                    info.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(info, files[name])
        else:
            for name, content in files.items():
                target = path / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        return path


def _plot_results(results: DecodingResults, title: str) -> str | None:
    """Log-log plot of the curves as SVG text, or None without Matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    colors = [
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, curve in enumerate(results.curves):
        points = [q for q in curve.points if q.shots > q.discards and q.p > 0]
        if not points:
            continue
        color = colors[i % len(colors)]
        xs = [q.p for q in points]
        ax.plot(
            xs,
            [q.rate for q in points],
            marker="o",
            markersize=4,
            linewidth=1.5,
            color=color,
            label=curve.decoder,
        )
        ax.fill_between(
            xs,
            [q.rate_low for q in points],
            [q.rate_high for q in points],
            color=color,
            alpha=0.18,
            linewidth=0,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Physical error rate p")
    ax.set_ylabel("Logical error rate per shot")
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(which="major", color="#e7e7e7", linewidth=0.8)
    ax.grid(which="minor", color="#f2f2f2", linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if len(results.curves) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg")
    plt.close(fig)
    return buffer.getvalue()


def _readme(
    spec: ExperimentSpec,
    summary: Mapping[str, Any],
    results: DecodingResults | None,
    paths: Sequence[str],
) -> str:
    program, circuit = summary["program"], summary["circuit"]
    lines = [f"# {spec.name}", ""]
    if spec.description:
        lines += [spec.description, ""]
    if spec.author:
        lines += [f"- Author: {spec.author}"]
    lines += [f"- Kind: {spec.kind.value}"]
    if spec.code is not None:
        about = ", ".join(x for x in (spec.code.family, spec.code.construction) if x)
        lines += [f"- Code: {spec.code}" + (f" ({about})" if about else "")]
    lines += [f"- {key}: {value}" for key, value in spec.custom.items()]
    lines += ["", "## Program", ""]
    lines += [
        f"- Logical qubits: {program['logical_qubits']}",
        f"- Operations: {program['operations']} ("
        + ", ".join(f"{n} {name}" for name, n in program["operations_by_type"].items())
        + ")",
        f"- Depth: {program['depth']} program steps",
        f"- Primitives: {program['primitives']}",
    ]
    lines += [
        f"- Code `{c['name']}`: {CodeParameters.model_validate(c)} ({c['family']})"
        for c in program["codes"]
    ]
    lines += ["", "## Circuit", ""]
    lines += [
        f"- Physical qubits: {circuit['physical_qubits']}",
        f"- Depth: {circuit['depth']} time steps",
        f"- Gates: {circuit['gates']} ({circuit['two_qubit_gates']} two-qubit, "
        f"{circuit['single_qubit_gates']} single-qubit, {circuit['measurements']} "
        f"measurements, {circuit['resets']} resets)",
        f"- Space-time volume: {circuit['spacetime_volume']} qubit-steps",
        f"- Detectors: {circuit['detectors']}, observables: {circuit['observables']}",
    ]
    if circuit.get("graphlike_distance") is not None:
        lines += [f"- Graphlike distance: {circuit['graphlike_distance']}"]
    lines += [
        "",
        "## Noise and decoding",
        "",
        f"- Noise: {spec.noise.description}",
        "- p: " + ", ".join(_p_label(p) for p in spec.noise.p_values),
        "- Decoders: " + ", ".join(d.name for d in spec.decoders),
        f"- Sampling: up to {spec.sampling.max_shots} shots or {spec.sampling.max_errors} errors per point",
        "",
    ]
    if results is not None:
        lines += [
            "| decoder | p | shots | errors | logical error rate |",
            "|---|---|---|---|---|",
        ]
        for curve in results.curves:
            for q in curve.points:
                lines.append(
                    f"| {curve.decoder} | {_p_label(q.p)} | {q.shots} | {q.errors} | {q.rate:.3g} |"
                )
        lines.append("")
    else:
        lines += ["Not sampled yet.", ""]
    lines += [
        "## Files",
        "",
        "Open `visualization/viewer.html` in a browser to step through the circuit.",
        "The animation is drawn from `visualization/trace.json` alone; its format is",
        "described by `visualization/trace.schema.json` (JSON Schema), so other",
        "tools can draw it too.",
        "",
    ]
    lines += [f"- `{p}`" for p in [*paths, "README.md", "manifest.json"]]
    return "\n".join(lines) + "\n"


# -- reading exports ----------------------------------------------------------


class NotAnExportError(ValueError):
    """The path is not an experiment export (no manifest, or another format)."""


class _Source:
    """Read files from an export directory or zip, by path inside the export."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._zip: zipfile.ZipFile | None = None
        self._prefix = ""
        if path.is_file():
            self._zip = zipfile.ZipFile(path)
            manifests = [n for n in self._zip.namelist() if n.endswith("manifest.json")]
            if not manifests:
                raise NotAnExportError(f"{path} has no manifest.json.")
            self._prefix = min(manifests, key=len)[: -len("manifest.json")]

    def read(self, name: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(self._prefix + name)
        return (self.path / name).read_bytes()

    def exists(self, name: str) -> bool:
        if self._zip is not None:
            return (self._prefix + name) in self._zip.namelist()
        return (self.path / name).is_file()


@dataclass
class ExportedExperiment:
    """An export read back from disk (directory or zip)."""

    path: Path
    manifest: dict[str, Any]
    spec: ExperimentSpec
    results: DecodingResults | None
    _source: _Source = field(repr=False)

    @classmethod
    def load(cls, path: str | Path, verify: bool = True) -> "ExportedExperiment":
        """Read an export. With ``verify``, check every file against the manifest."""
        source = _Source(Path(path))
        manifest = json.loads(source.read("manifest.json"))
        if manifest.get("format") != FORMAT_NAME:
            raise NotAnExportError(f"{path} is not an {FORMAT_NAME} export.")
        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"{path} is in {FORMAT_NAME} format "
                f"{manifest.get('format_version')!r}; this version of EPIC reads "
                f"{FORMAT_VERSION!r}. Export the experiment again."
            )
        if verify:
            for name, meta in manifest["files"].items():
                digest = hashlib.sha256(source.read(name)).hexdigest()
                if digest != meta["sha256"]:
                    raise ValueError(f"{name} does not match its manifest checksum.")
        spec = ExperimentSpec.model_validate_json(source.read("experiment.json"))
        results = None
        if source.exists("results/logical_error_rate.json"):
            results = DecodingResults.model_validate_json(
                source.read("results/logical_error_rate.json")
            )
        return cls(Path(path), manifest, spec, results, source)

    def read_text(self, name: str) -> str:
        return self._source.read(name).decode("utf-8")

    def circuit(self, p: float | None = None) -> str:
        """Stim circuit text, noiseless or at one of the exported p values."""
        if p is None:
            return self.read_text("circuit/noiseless.stim")
        return self.read_text(f"circuit/noisy/p={_p_label(p)}.stim")

    def trace(self) -> CompilationTrace:
        return CompilationTrace.from_json(self._source.read("visualization/trace.json"))

    def stats(self) -> list["sinter.TaskStats"]:
        """The raw sinter statistics (empty if the experiment was not sampled)."""
        import sinter

        if not self._source.exists("results/stats.csv"):
            return []
        return sinter.read_stats_from_csv_files(
            io.StringIO(self.read_text("results/stats.csv"))
        )


def list_experiments(root: str | Path) -> list[dict[str, Any]]:
    """Index every export (directory or zip) under ``root``.

    Returns one row per export, read from the manifest and spec only (no
    checksum verification): path, name, author, description, kind, code
    (with its construction), custom, noise (its description), created, and the
    summary (program, circuit, sampling).
    """
    root = Path(root)
    candidates = sorted(
        {p.parent for p in root.rglob("manifest.json")} | set(root.rglob("*.zip"))
    )
    rows = []
    for candidate in candidates:
        try:
            record = ExportedExperiment.load(candidate, verify=False)
        except (NotAnExportError, zipfile.BadZipFile):
            continue  # some other zip
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            warnings.warn(f"Skipping {candidate}: {error}", stacklevel=2)
            continue
        spec = record.spec
        rows.append(
            {
                "path": str(candidate),
                "name": spec.name,
                "author": spec.author,
                "description": spec.description,
                "kind": spec.kind.value,
                "code": spec.code.model_dump() if spec.code else None,
                "custom": spec.custom,
                "noise": spec.noise.description,
                "created": record.manifest.get("created"),
                **record.manifest.get("summary", {}),
            }
        )
    return rows
