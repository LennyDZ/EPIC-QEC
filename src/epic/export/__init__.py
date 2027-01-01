# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Step-by-step traces, their SVG renderings, and experiment export.

Kept apart from :mod:`epic.core` (the compiler loads it only when asked for a
trace), so ``import epic`` stays light:

- :mod:`epic.export.trace` - :class:`CompilationTrace`, the frame-by-frame record
  of a compilation (``QECCompiler.compile(..., record_trace=True)``), and its
  JSON Schema (``docs/trace_format.md``);
- :mod:`epic.export.layout`, :mod:`epic.export.animation` - placing the Tanner
  nodes and rendering the trace as SVG / a single-file HTML viewer;
- :mod:`epic.export.spec`, :mod:`epic.export.metrics`,
  :mod:`epic.export.experiment` - describing, measuring, sampling and exporting
  an experiment for a benchmark library (``docs/experiment_export.md``).
"""

from .animation import (
    render_animation_svg,
    render_frame_svg,
    render_program_svg,
    render_viewer_html,
    write_animation_svg,
    write_frame_svgs,
)
from .decoders import LDPC_DECODERS, ldpc_decoder
from .experiment import (
    DecodingResults,
    ErrorRateCurve,
    ErrorRatePoint,
    Experiment,
    ExportedExperiment,
    list_experiments,
)
from .metrics import circuit_metrics, program_metrics
from .spec import (
    CodeParameters,
    DecoderSpec,
    ExperimentKind,
    ExperimentSpec,
    NoiseSweep,
    SamplingSpec,
)
from .trace import CompilationTrace, TraceRecorder, trace_json_schema

__all__ = [
    "CodeParameters",
    "CompilationTrace",
    "DecoderSpec",
    "DecodingResults",
    "ErrorRateCurve",
    "ErrorRatePoint",
    "Experiment",
    "ExperimentKind",
    "ExperimentSpec",
    "ExportedExperiment",
    "LDPC_DECODERS",
    "NoiseSweep",
    "SamplingSpec",
    "TraceRecorder",
    "circuit_metrics",
    "ldpc_decoder",
    "list_experiments",
    "program_metrics",
    "render_animation_svg",
    "render_frame_svg",
    "render_program_svg",
    "render_viewer_html",
    "trace_json_schema",
    "write_animation_svg",
    "write_frame_svgs",
]
