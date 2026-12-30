from functools import cached_property
from typing import Any, Dict, List, Tuple
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from ..qec_object import Detector, Observable, Measurement
from ..data_structure import PhysicalQubit, QProgOperation, QuantumProgram
from ..experiment import NoiseModel

from .measurement_record import MeasurementRecord

_MEASUREMENT_GATES = {"M", "MX", "MY", "MZ", "MRX", "MRY", "MRZ"}
_SINGLE_QUBIT_GATES = {
    "I", "X", "Y", "Z", "H", "H_XY", "H_XZ", "H_YZ", "S", "S_DAG",
    "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG", "SQRT_Z", "SQRT_Z_DAG",
    "C_XYZ", "C_ZYX", "R", "RX", "RY", "RZ",
}
_TWO_QUBIT_GATES = {
    "CX", "CNOT", "CY", "CZ", "SWAP", "ISWAP", "ISWAP_DAG", "SQRT_XX", "SQRT_XX_DAG",
    "SQRT_YY", "SQRT_YY_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG", "XCX", "XCY", "XCZ",
    "YCX", "YCY", "YCZ", "ZCX", "ZCY", "ZCZ", "CXSWAP", "SWAPCX", "CZSWAP",
}


def _time_coordinates(time: int) -> Tuple[int, int, int]:
    """Stim coordinates of a detector that only has a time, as window decoders read it.

    ldpc (3 or later) reads the time third, as in Stim's ``(x, y, t)``, and qldpc
    first. The -1 is no position: ldpc takes three coordinates with even x and y for a
    check of Stim's rotated surface code, and would read a wrong X/Z type from them.
    """
    return (time, -1, time)


def _canonical_targets(name: str, indices: List[int]) -> List[int]:
    """Qubit indices of one instruction in a canonical order, when that is safe.

    - Single-qubit gates: sorted (gates on different qubits commute; repeats of
      the same gate on one qubit stay in the same relative order).
    - Two-qubit gates: pairs are kept and sorted as pairs, but only if every
      qubit appears once. ``CX 1 2 0 1`` applies its pairs in sequence and
      reordering would change it; an odd count is malformed and left for Stim
      to reject.
    - Measurements (their order defines rec[]) and any other gate: unchanged.
    """
    if name in _SINGLE_QUBIT_GATES:
        return sorted(indices)
    if (
        name in _TWO_QUBIT_GATES
        and len(indices) % 2 == 0
        and len(set(indices)) == len(indices)
    ):
        pairs = sorted(zip(indices[0::2], indices[1::2]))
        return [q for pair in pairs for q in pair]
    return list(indices)


def _canonical_order(
    operations: List[Tuple[QProgOperation, int]],
) -> List[Tuple[QProgOperation, int]]:
    """Operations by start time, with each time step in a canonical order when safe.

    Operations that start at the same time can be reordered only if they act on
    pairwise-disjoint qubits. That holds for operations of length >= 1, but a
    zero-length operation can share its start time with a later one on the same
    qubit (e.g. ``RZ q`` of length 0, then ``H q``): such a time step keeps the
    order in which operations were added. ``tick`` markers are kept (a time step
    may contain only ticks, and TICK lines depend on time steps) but ignored by
    the disjointness check. O(L log L) for L operations.
    """
    buckets: Dict[int, List[QProgOperation]] = {}
    for op, start_time in operations:  # insertion order is kept inside a bucket
        buckets.setdefault(start_time, []).append(op)

    ordered: List[Tuple[QProgOperation, int]] = []
    for start_time in sorted(buckets):
        ticks = [op for op in buckets[start_time] if op.name == "tick"]
        ops = [op for op in buckets[start_time] if op.name != "tick"]
        seen: set[int] = set()
        disjoint = True
        for op in ops:
            qubits = {t.integer_index for t in op.targets}  # type: ignore[union-attr]
            if qubits & seen:
                disjoint = False
                break
            seen |= qubits
        if disjoint:
            ops.sort(
                key=lambda op: (
                    op.name,
                    _canonical_targets(op.name, [t.integer_index for t in op.targets]),  # type: ignore[union-attr]
                )
            )
        ordered.extend((op, start_time) for op in ticks + ops)
    return ordered


class CompiledExperiment(BaseModel):
    """Immutable compiled representation of an experiment ready for Stim export."""

    model_config = ConfigDict(frozen=True)

    record: MeasurementRecord
    program: QuantumProgram
    detectors: list[Detector]
    observables: list[Observable]

    measurement_to_index: Dict[Measurement, int] = {}

    # Syndrome round of each measurement, by measurement id: the time coordinate of
    # the detectors (see detector_times).
    measurement_rounds: Dict[UUID, int] = {}

    # Set by the compiler from its "reproducible" option (see epic.core.reproducibility).
    # When True, to_stim_program writes instructions and detectors in a canonical order.
    reproducible: bool = True

    # Step-by-step record of the compilation, when compiled with record_trace=True:
    # an epic.export.trace.CompilationTrace (typed Any so that core does not import
    # epic.export).
    trace: Any = None

    def _rec_negative_index(self, measurement: Measurement) -> int:
        """Return the Stim ``rec`` offset for a recorded measurement."""
        if measurement not in self.measurement_to_index:
            raise ValueError(
                f"Measurement {measurement.id} used by detector/observable was not found in the measurement record."
            )
        stream_index = self.measurement_to_index[measurement]
        total_measurements = len(self.record.view().measurements())
        # In stim, rec[-1] is the latest measurement and rec[-N] is the earliest in scope.
        rec_offset = total_measurements - stream_index
        return -rec_offset

    def _measurement_to_rec_term(self, measurement: Measurement) -> str:
        """Format a measurement reference as a Stim ``rec[...]`` term."""
        return f"rec[{self._rec_negative_index(measurement)}]"

    def detector_times(self) -> Dict[UUID, int]:
        """Time of each detector, by detector id: the round of its last measurement.

        Times count the rounds that complete a detector, from 0 and without gaps:
        qldpc's SlidingWindowDecoder drops detectors when the first time is not 0.
        """
        rounds = {}
        for d in self.detectors:
            known = [self.measurement_rounds.get(m.id) for m in d.measurements]
            if known and None not in known:
                rounds[d.id] = max(known)
        times = {r: t for t, r in enumerate(sorted(set(rounds.values())))}
        return {detector_id: times[r] for detector_id, r in rounds.items()}

    def _format_detector_line(self, detector: Detector, time: int | None = None) -> str:
        """Build the Stim line for a detector and its measurement references.

        A detector without coordinates of its own gets those of ``time``.
        """
        if self.reproducible:
            measurements = sorted(
                detector.measurements, key=lambda m: self.measurement_to_index.get(m, -1)
            )
        else:
            measurements = detector.measurements
        rec_terms = [self._measurement_to_rec_term(m) for m in measurements]
        coordinates = detector.coordinates
        if not coordinates and time is not None:
            coordinates = _time_coordinates(time)
        if coordinates:
            coords = ", ".join(str(c) for c in coordinates)
            return f"DETECTOR({coords}) {' '.join(rec_terms)} # {detector.tag}"
        return f"DETECTOR {' '.join(rec_terms)} # {detector.tag}"

    def _format_observable_line(
        self, observable: Observable, index: int, verbose: bool = False
    ) -> str:
        """Build the Stim line for an observable include block."""

        measurements = sorted(
            observable.measurements,
            key=lambda m: self.measurement_to_index.get(m, -1),
        )
        rec_terms = [self._measurement_to_rec_term(m) for m in measurements]
        verb = f" # {observable.tag}" if verbose else ""
        if rec_terms:
            return f"OBSERVABLE_INCLUDE({index}) {' '.join(rec_terms)}" + verb
        return f"OBSERVABLE_INCLUDE({index})" + verb

    def to_stim_program(
        self,
        observables: List[List[str]],
        noise_model: NoiseModel | None = None,
        verbose: bool = False,
    ) -> str:

        lines = []

        for op, _ in self.program.operations:
            if op.name != "tick" and not all(isinstance(t, PhysicalQubit) for t in op.targets):
                raise ValueError(f"Operation {op.name} has non-physical qubit targets: {op.targets}. When compiling to stim, it is expected that all qubits refers to physical qubits.")

        if self.reproducible:
            # Canonical order, so the text does not depend on the (random) order in
            # which primitives iterated over Tanner nodes.
            op_by_start_time = _canonical_order(self.program.operations)
        else:
            op_by_start_time = sorted(self.program.operations, key=lambda x: x[1])
        idx = 0
        existing_observable_by_tag = {obs.tag: obs for obs in self.observables}
        m_by_id = self.record.by_measurement_id
        previous_start_time = 0
        for op, start_time in op_by_start_time:
            if start_time != previous_start_time:
                lines.append("TICK")
                previous_start_time = start_time

            if op.name == "tick":
                continue

            targets = [t.integer_index for t in op.targets]  # type: ignore[union-attr]
            if self.reproducible:
                targets = _canonical_targets(op.name, targets)
            lines.append(f"{op.name} {' '.join(str(q) for q in targets)}")
            if op.name in _MEASUREMENT_GATES:
                if not op.measurement_id:
                    raise ValueError(f"Operation {op.name} is missing a measurement_id.")
                self.measurement_to_index[m_by_id[op.measurement_id]] = idx
                idx += 1

        # Emit detectors in measurement order, independent of the order primitives produced them.
        if self.reproducible:
            ordered_detectors = sorted(
                self.detectors,
                key=lambda d: sorted(self.measurement_to_index.get(m, -1) for m in d.measurements),
            )
        else:
            ordered_detectors = self.detectors
        times = self.detector_times()
        for i, detector in enumerate(ordered_detectors):
            pre = f"""# Detector {detector.tag} includes measurements: {[m.tag for m in detector.measurements]}"""
            verb = f" - Det Idx: {i}"
            l = self._format_detector_line(detector, times.get(detector.id))
            if verbose:
                lines.append(pre)
                lines.append(l + verb)
            else:
                lines.append(l)


        stim_observable = []
        for ob in observables:
            new_ob_lops = []
            new_ob_measurements = set()
            new_ob_tag = "+".join(ob)
            for op_included in ob:
                if op_included not in existing_observable_by_tag:
                    raise ValueError(
                        f"Observable with tag {op_included} not found in compiled experiment."
                    )
                existing_ob = existing_observable_by_tag[op_included]
                new_ob_lops.extend(existing_ob.logical_operators_involved)
                new_ob_measurements ^= existing_ob.measurements
            stim_observable.append(
                Observable(
                    tag=new_ob_tag,
                    logical_operators_involved=new_ob_lops,
                    measurements=new_ob_measurements,
                )
            )

        for i, stim_ob in enumerate(stim_observable):
            lines.append(self._format_observable_line(stim_ob, i, verbose=verbose))

        program = "\n".join(lines)

        if noise_model is None:
            return program
        return noise_model.apply_model(program)