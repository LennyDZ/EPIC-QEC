from functools import cached_property
from typing import Dict, List
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from ..qec_object import Detector, Observable, Measurement
from ..data_structure import PhysicalQubit, QuantumProgram
from ..experiment import NoiseModel

from .measurement_record import MeasurementRecord

_MEASUREMENT_GATES = {"M", "MX", "MY", "MZ", "MRX", "MRY", "MRZ"}
_TWO_QUBIT_GATES = {
    "CX", "CNOT", "CY", "CZ", "SWAP", "ISWAP", "ISWAP_DAG", "SQRT_XX", "SQRT_XX_DAG",
    "SQRT_YY", "SQRT_YY_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG", "XCX", "XCY", "XCZ",
    "YCX", "YCY", "YCZ", "ZCX", "ZCY", "ZCZ", "CXSWAP", "SWAPCX", "CZSWAP",
}


def _canonical_targets(name: str, targets: List[PhysicalQubit]) -> List[int]:
    """Qubit indices of one instruction in a canonical order.

    Gates are applied to distinct qubits, so the order inside one instruction does
    not matter except for measurements (it fixes the rec[] order, left as is) and
    two-qubit gates (pairs are kept, and sorted as pairs).
    """
    indices = [t.integer_index for t in targets]
    if name in _MEASUREMENT_GATES:
        return indices
    if name in _TWO_QUBIT_GATES:
        pairs = sorted(zip(indices[0::2], indices[1::2]))
        return [q for pair in pairs for q in pair]
    return sorted(indices)


class CompiledExperiment(BaseModel):
    """Immutable compiled representation of an experiment ready for Stim export."""

    model_config = ConfigDict(frozen=True)

    record: MeasurementRecord
    program: QuantumProgram
    detectors: list[Detector]
    observables: list[Observable]

    measurement_to_index: Dict[Measurement, int] = {}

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

    def _format_detector_line(self, detector: Detector) -> str:
        """Build the Stim line for a detector and its measurement references."""
        measurements = sorted(
            detector.measurements,
            key=lambda m: self.measurement_to_index.get(m, -1),
        )
        rec_terms = [self._measurement_to_rec_term(m) for m in measurements]
        if detector.coordinates:
            coords = ", ".join(str(c) for c in detector.coordinates)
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

        # Operations that start at the same time act on disjoint qubits, so their
        # order is free: sort them so the output does not depend on the (random)
        # order in which primitives iterated over Tanner nodes.
        def _op_key(item):
            op, start_time = item
            targets = [t for t in op.targets if isinstance(t, PhysicalQubit)]
            return (start_time, op.name, _canonical_targets(op.name, targets))

        op_by_start_time = sorted(self.program.operations, key=_op_key)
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

            targets = _canonical_targets(op.name, op.targets)  # type: ignore[arg-type]
            lines.append(f"{op.name} {' '.join(str(q) for q in targets)}")
            if op.name in _MEASUREMENT_GATES:
                if not op.measurement_id:
                    raise ValueError(f"Operation {op.name} is missing a measurement_id.")
                self.measurement_to_index[m_by_id[op.measurement_id]] = idx
                idx += 1

        # Emit detectors in measurement order, independent of the order primitives produced them.
        ordered_detectors = sorted(
            self.detectors,
            key=lambda d: sorted(self.measurement_to_index.get(m, -1) for m in d.measurements),
        )
        for i, detector in enumerate(ordered_detectors):
            pre = f"""# Detector {detector.tag} includes measurements: {[m.tag for m in detector.measurements]}"""
            verb = f" - Det Idx: {i}"
            l = self._format_detector_line(detector)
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