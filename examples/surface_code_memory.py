# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""Memory experiments on rotated surface codes, exported for a benchmark library.

For each distance d and basis (Z: prepare |0>, read out Z; X: prepare |+>,
read out X), one patch is initialized, kept through d rounds of syndrome
extraction (``InitCode`` measures ``objective_distance`` rounds) and read
out. Each experiment is sampled with sinter over a sweep of physical error
rates and exported as one zip (``docs/experiment_export.md``)::

    python examples/surface_code_memory.py                      # d = 3, 5, 7, 9
    python examples/surface_code_memory.py --distances 3 5 --bases Z

The exports go to ``benchmarks/surface_code_memory/`` (git-ignored); index
them with ``epic.export.list_experiments``.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from epic import (
    AllocCode,
    InitCode,
    PauliChar,
    PauliEigenState,
    ReadoutCode,
    RotatedSurfaceCode,
)
from epic.export import (
    DecoderSpec,
    Experiment,
    ExperimentKind,
    ExperimentSpec,
    NoiseSweep,
    SamplingSpec,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "benchmarks" / "surface_code_memory"

CONFIG = {
    "primitives": {
        "epic.core.qec_primitives.interfaces.ApplyGate": "epic.modules.qec_primitives.SimpleGateApplication",
        "epic.core.qec_primitives.interfaces.Readout": "epic.modules.qec_primitives.NaiveReadout",
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.RSCSyndromeExtraction",
    },
}

# Below and around the threshold of this noise model (about 0.7%).
P_VALUES = [1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 7e-3, 8e-3, 1e-2, 1.2e-2]

_BASES = {
    "Z": (PauliEigenState.Z_plus, PauliChar.Z, "|0>"),
    "X": (PauliEigenState.X_plus, PauliChar.X, "|+>"),
}


def memory_program(distance: int, basis: str = "Z") -> list:
    """Allocate one patch, prepare it in the basis, extract d rounds, read it out."""
    state, readout_basis, _ = _BASES[basis]
    code = RotatedSurfaceCode.from_distance(distance, code_name=f"rsc_d{distance}")
    return [
        AllocCode(
            target_code=code, code_varname="patch", logical_qubits_varnames=["q"]
        ),
        InitCode(targets=["patch"], initial_state=state, tag=f"init_{basis}"),
        ReadoutCode(targets=["patch"], readout_basis=readout_basis, tag=f"L{basis}"),
    ]


def memory_spec(
    distance: int,
    basis: str = "Z",
    p_values: list[float] = P_VALUES,
    sampling: SamplingSpec | None = None,
    author: str = "",
) -> ExperimentSpec:
    _, _, prepared = _BASES[basis]
    return ExperimentSpec(
        name=f"rsc_memory_{basis.lower()}_d{distance}",
        author=author,
        description=(
            f"{basis}-basis memory on a distance-{distance} rotated surface code: "
            f"prepare {prepared}, {distance} rounds of syndrome extraction, "
            f"read out every data qubit in the {basis} basis."
        ),
        kind=ExperimentKind.MEMORY,
        custom={
            "rounds": distance,
            "basis": basis,
            "initial_state": prepared,
            "syndrome_extraction": "RSCSyndromeExtraction",
        },
        compiler_config={**CONFIG, "objective_distance": distance},
        observables=[[f"readout_L{basis}_rsc_d{distance}_lq_0"]],
        noise=NoiseSweep(p_values=p_values),
        decoders=[DecoderSpec(name="pymatching")],
        sampling=sampling or SamplingSpec(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7, 9])
    parser.add_argument(
        "--bases", nargs="+", choices=sorted(_BASES), default=["Z", "X"]
    )
    parser.add_argument("--max-shots", type=int, default=1_000_000)
    parser.add_argument("--max-errors", type=int, default=1_000)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2)
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--author", default="", help="recorded in each export")
    args = parser.parse_args()

    # The qec package sets the root logger to DEBUG on import.
    logging.getLogger().setLevel(logging.WARNING)
    sampling = SamplingSpec(
        max_shots=args.max_shots, max_errors=args.max_errors, num_workers=args.workers
    )
    source = Path(__file__).read_text()
    written: list[Experiment] = []
    for basis in args.bases:
        for distance in args.distances:
            spec = memory_spec(distance, basis, sampling=sampling, author=args.author)
            experiment = Experiment.compile(spec, memory_program(distance, basis))
            print(
                f"{spec.name}: sampling {len(spec.noise.p_values)} points", flush=True
            )
            experiment.sample()
            path = experiment.export(
                args.out / f"{spec.name}.zip",
                extra_files={"source/surface_code_memory.py": source},
            )
            print(f"  -> {path}", flush=True)
            written.append(experiment)

    # Logical error rate per shot at each p, for the experiments of this run.
    print()
    for experiment in written:
        circuit = experiment.summary(compute_distance=False)["circuit"]
        print(
            f"{experiment.spec.name}: {circuit['physical_qubits']} qubits, "
            f"depth {circuit['depth']}"
        )
        for curve in experiment.results.curves:
            print(
                f"  {curve.decoder}: "
                + "  ".join(f"p={q.p:g} {q.rate:.1e}" for q in curve.points)
            )


if __name__ == "__main__":  # sinter's worker processes re-import this file
    main()
