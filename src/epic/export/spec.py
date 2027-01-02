# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""What an experiment is: the serializable part of an export (``experiment.json``).

:class:`ExperimentSpec` says what was run and how it is benchmarked: a name, an
author and a description, the kind of experiment, the code it protects its
logical qubits with (``[[n, k, d]]`` and how the code was built), free-form
experiment parameters, the compiler config,
the observables, the noise sweep, the decoders and the shot budget. The program
itself (Python objects) is not serialized; its compiled form is (Stim circuits
and the step-by-step trace, see :mod:`epic.export.experiment`).
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, JsonValue, computed_field, field_validator

from epic.core.experiment import NoiseModel, StimLikeNoiseModel

if TYPE_CHECKING:
    from epic.core.qec_object import StabilizerCode


class ExperimentKind(str, Enum):
    """What an experiment benchmarks."""

    MEMORY = "memory"
    """Keep logical qubits idle for some rounds of syndrome extraction."""
    STABILITY = "stability"
    """Measure a product of stabilizers over many rounds (time-like errors)."""
    CLIFFORD = "clifford"
    """Clifford logic: CNOT, H, S, Pauli product measurements, ..."""
    T_FACTORY = "t_factory"
    """A magic-state (T) factory: distillation or cultivation of T states."""
    CLIFFORD_T = "clifford_t"
    """Clifford gates and T gates together (a universal circuit)."""
    OTHER = "other"
    """None of the above."""


class CodeParameters(BaseModel):
    """``[[n, k, d]]`` of a code, its family, and how it was built."""

    family: str = ""
    """Code family (``RotatedSurfaceCode``, ``CSSCode`` for an HGP code, ...)."""
    construction: str | None = None
    """How the code was built, if it comes from a general construction
    (``"hypergraph product"``, ``"lifted product"``, ``"bivariate bicycle"``,
    ...); None if not stated. A code does not record it, so give it to
    :meth:`of` (``Experiment.compile`` leaves it None when it fills in the code)."""
    n: int
    """Physical (data) qubits."""
    k: int
    """Logical qubits."""
    d: int | None = None
    """Distance; None if unknown."""

    @classmethod
    def of(
        cls, code: "StabilizerCode", construction: str | None = None
    ) -> "CodeParameters":
        """The parameters a code declares (``d = 0`` reads as unknown), and the
        ``construction`` it was built with, if given."""
        return cls(
            family=type(code).__name__,
            construction=construction,
            n=code.n,
            k=code.k,
            d=code.d or None,
        )

    def __str__(self) -> str:
        d = self.d if self.d is not None else "?"
        return f"[[{self.n},{self.k},{d}]]"


# The knobs of StimLikeNoiseModel that it applies (``before_round_data_depolarization``
# is accepted by the model but not applied yet, so a sweep refuses it).
_STIM_LIKE_KNOBS = {
    "after_clifford_depolarization",
    "after_reset_flip_probability",
    "before_measure_flip_probability",
}
_MODES = {
    "AFTER_CLIFFORD": "after",
    "AFTER_RESET": "after",
    "BEFORE_MEASUREMENT": "before",
    "BEFORE_CLIFFORD": "before",
}
# A p small enough that every factor * p is a valid probability: the description
# divides it back out.
_REFERENCE_P = 1e-6


class NoiseSweep(BaseModel):
    """The physical error rates to sample, and the noise model at each of them.

    Each knob of :class:`StimLikeNoiseModel` is set to ``factor * p``; a knob
    left out is off. The default is uniform circuit noise on gates, resets and
    measurements (all three knobs equal to ``p``). Noise is attached to the
    listed gates only: a qubit with no gate in a layer gets none.
    """

    p_values: list[float]
    """Physical error rates p to sample."""
    model: str = "StimLikeNoiseModel"
    """Noise model class."""
    knobs: dict[str, float] = Field(
        default_factory=lambda: {knob: 1.0 for knob in sorted(_STIM_LIKE_KNOBS)}
    )
    """Each knob's probability as a multiple of p (0 or left out: off)."""
    label: str = ""
    """Optional name for the noise model (``"SI1000-like"``), put in front of
    ``description``."""

    @field_validator("p_values")
    @classmethod
    def _check_p_values(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("p_values must not be empty.")
        if any(not 0 <= p <= 1 for p in values):
            raise ValueError("Every p must be in [0, 1].")
        return values

    @field_validator("model")
    @classmethod
    def _check_model(cls, model: str) -> str:
        if model != "StimLikeNoiseModel":
            raise ValueError("Only 'StimLikeNoiseModel' sweeps are supported for now.")
        return model

    @field_validator("knobs")
    @classmethod
    def _check_knobs(cls, knobs: dict[str, float]) -> dict[str, float]:
        unknown = set(knobs) - _STIM_LIKE_KNOBS
        if unknown:
            raise ValueError(
                f"Unsupported noise knobs {sorted(unknown)}; expected some of "
                f"{sorted(_STIM_LIKE_KNOBS)}."
            )
        if any(factor < 0 for factor in knobs.values()):
            raise ValueError("Noise knob factors must be non-negative.")
        return knobs

    @computed_field  # type: ignore[prop-decorator]
    @property
    def description(self) -> str:
        """The noise the model applies, rule by rule, with each probability in
        terms of p. Computed from ``knobs``, so it always matches the circuits;
        written to ``experiment.json`` (and ignored when read back)."""
        text = self._rules()
        return f"{self.label}: {text}" if self.label else text

    def noise_model(self, p: float) -> NoiseModel:
        """The noise model at physical error rate ``p``."""
        return StimLikeNoiseModel.from_stim_like_probabilities(
            **{knob: factor * p for knob, factor in self.knobs.items() if factor > 0}
        )

    def _rules(self) -> str:
        rules = [
            f"{rule.instruction.value}({_times_p(rule.probability / _REFERENCE_P)}) "
            f"{_MODES.get(rule.application_mode.value, rule.application_mode.value)} "
            + ", ".join(rule.target_gates)
            for rule in self.noise_model(_REFERENCE_P).noises
        ]
        if not rules:
            return "Noiseless."
        return (
            f"{self.model}, circuit noise at strength p: "
            + "; ".join(rules)
            + ". Noise is attached to the listed gates only: a qubit with no gate"
            " in a layer gets none."
        )


def _times_p(factor: float) -> str:
    factor = round(factor, 9)
    return "p" if factor == 1 else f"{factor:g}*p"


class DecoderSpec(BaseModel):
    """A sinter decoder, by name.

    Built-in sinter decoders (``"pymatching"``, ``"fusion_blossom"``, ...) work
    as is. ``"ldpc_vibe"``, ``"ldpc_bp_osd"`` and ``"ldpc_bp_lsd"`` are built from
    ``options``, the keywords of the class in ldpc >= 3. Others are passed to
    ``Experiment.sample`` as ``custom_decoders={name: decoder}``; ``options``
    records how that decoder was configured, for the reader of the export.
    """

    name: str = "pymatching"
    options: dict[str, Any] = Field(default_factory=dict)


class SamplingSpec(BaseModel):
    """When sinter stops sampling each (p, decoder) point."""

    max_shots: int = 100_000
    max_errors: int = 100
    num_workers: int = 4


class ExperimentSpec(BaseModel):
    """Everything about an experiment except the program objects themselves."""

    name: str
    """Unique name, usable as a file name (``rsc_memory_d5``)."""
    author: str = ""
    """Who made the experiment: a person, several people or a team (free text)."""
    description: str = ""
    """What the experiment does, in a sentence or two."""
    kind: ExperimentKind
    """What the experiment benchmarks (memory, Clifford logic, T factory, ...)."""
    code: CodeParameters | None = None
    """The code protecting the logical qubits. ``Experiment.compile`` fills it in
    when the program allocates codes with a single ``[[n, k, d]]``; to record
    the construction, set it yourself:
    ``CodeParameters.of(code, construction="hypergraph product")``."""
    custom: dict[str, JsonValue] = Field(default_factory=dict)
    """Experiment-specific fields, free-form: rounds of a memory experiment,
    basis, schedule, distillation protocol, ..."""
    compiler_config: dict[str, Any]
    """The QECCompiler config the program was compiled with."""
    observables: list[list[str]]
    """Observable tags to combine, as for CompiledExperiment.to_stim_program."""
    noise: NoiseSweep
    """The noise model and the physical error rates sampled."""
    decoders: list[DecoderSpec] = Field(default_factory=lambda: [DecoderSpec()])
    sampling: SamplingSpec = Field(default_factory=SamplingSpec)

    @field_validator("name")
    @classmethod
    def _check_name(cls, name: str) -> str:
        if not name or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError("name must be non-empty and usable as a file name.")
        return name
