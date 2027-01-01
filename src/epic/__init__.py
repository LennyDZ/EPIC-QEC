"""Public package facade for epic.

The compiler and its data model. Step-by-step traces, their SVG renderings and
experiment export live in :mod:`epic.export`, imported on its own.
"""

from importlib.metadata import PackageNotFoundError, version

from . import core, modules
from .core.compilation import (
    CompiledExperiment,
    CompilationContext,
    MeasurementRecord,
    QECCompiler,
    QuantumMemory,
)
from .core.data_structure import (
    CheckNode,
    GraphAlgorithm,
    PauliChar,
    PauliEigenState,
    PauliString,
    ProgramQubit,
    QProgOperation,
    QuantumProgram,
    TannerEdge,
    TannerGraph,
    TannerNode,
    VariableNode,
)
from .core.experiment import (
    NoiseApplicationMode,
    NoiseInstruction,
    NoiseModel,
    NoiseSpecification,
    StimLikeNoiseModel,
)
from .core.language import AllocCode, CodeGadget, FreeCode, LogicGadget, QECGadget
from .core.qec_object import (
    Detector,
    LogicalOperator,
    LogicalOperatorUpdate,
    LogicalQubit,
    Measurement,
    Observable,
    StabilizerCode,
)
from .modules import (
    CSSCode,
    HGP,
    HGPExtraction,
    HomologicalMeasurement,
    InitCode,
    NaiveLogicalMeasurement,
    NaiveReadout,
    NullCode,
    RSCSurgery,
    RSCSyndromeExtraction,
    ReadoutCode,
    RotatedSurfaceCode,
    SimpleGateApplication,
    SimpleSyndromeExtraction,
    SurfaceCode,
    ToricCode,
    ZXColoringExtraction,
)

try:
    __version__ = version("epic")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "AllocCode",
    "CSSCode",
    "CheckNode",
    "CodeGadget",
    "CompilationContext",
    "CompiledExperiment",
    "Detector",
    "FreeCode",
    "GraphAlgorithm",
    "HGP",
    "HGPExtraction",
    "HomologicalMeasurement",
    "InitCode",
    "LogicGadget",
    "LogicalOperator",
    "LogicalOperatorUpdate",
    "LogicalQubit",
    "Measurement",
    "MeasurementRecord",
    "NaiveLogicalMeasurement",
    "NaiveReadout",
    "NoiseApplicationMode",
    "NoiseInstruction",
    "NoiseModel",
    "NoiseSpecification",
    "NullCode",
    "Observable",
    "PauliChar",
    "PauliEigenState",
    "PauliString",
    "ProgramQubit",
    "QProgOperation",
    "QECCompiler",
    "QECGadget",
    "QuantumMemory",
    "QuantumProgram",
    "RSCSurgery",
    "RSCSyndromeExtraction",
    "ReadoutCode",
    "RotatedSurfaceCode",
    "SimpleGateApplication",
    "SimpleSyndromeExtraction",
    "StabilizerCode",
    "StimLikeNoiseModel",
    "SurfaceCode",
    "TannerEdge",
    "TannerGraph",
    "TannerNode",
    "ToricCode",
    "VariableNode",
    "ZXColoringExtraction",
    "__version__",
    "core",
    "modules",
]
