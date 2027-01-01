# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The code merged by HomologicalMeasurement, for codes with redundant checks.

The checks of each type of a toric code multiply to the identity, so some cycles
of the ancilla are already products of checks of the merged code.
"""

import numpy as np
import pytest
import stim
from ldpc import mod2

from epic import (
    AllocCode,
    InitCode,
    PauliChar,
    PauliEigenState,
    PauliString,
    QECCompiler,
    ReadoutCode,
    RotatedSurfaceCode,
)
from epic.modules.qec_gadgets.pauli_product_measurement.homological_measurement import (
    HomologicalMeasurement,
)
from epic.modules.stabilizers_codes.toric_code import ToricCode
from tests.fixtures.rsc_cnot import RSC_CNOT_CONFIG

Z = PauliChar.Z


def _checks(graph):
    """Hx and Hz of a CSS Tanner graph, and its data qubits in column order."""
    pcm, qubits, checks = graph.parity_check_matrix
    pcm = pcm.toarray().astype(np.uint8)
    is_x = np.array([c.check_type == PauliChar.X for c in checks])
    return pcm[is_x, : len(qubits)], pcm[~is_x, len(qubits) :], qubits


@pytest.mark.parametrize(
    "families",
    [
        (ToricCode,),
        (ToricCode, RotatedSurfaceCode),
        (ToricCode, ToricCode),
        (RotatedSurfaceCode, RotatedSurfaceCode),
    ],
)
def test_merged_code_loses_exactly_the_measured_product(families):
    codes = [family.from_distance(3) for family in families]
    logical_zs = [next(iter(code.logical_qubits)).logical_z for code in codes]
    ancilla, connecting_edges = HomologicalMeasurement._build_cone_code(
        codes, logical_zs, Z
    )
    base = codes[0].tanner_graph
    for code in codes[1:]:
        base = base | code.tanner_graph
    hx, hz, qubits = _checks(ancilla.connect_to(base, connecting_edges))

    assert not (hx.astype(int) @ hz.T % 2).any()
    k = len(qubits) - mod2.rank(hx) - mod2.rank(hz)
    assert k == sum(code.k for code in codes) - 1

    support = set().union(*(z.target_nodes for z in logical_zs))
    product = np.array([[q in support for q in qubits]], dtype=np.uint8)
    assert mod2.rank(np.vstack([hz, product])) == mod2.rank(hz)

    # No X check is a product of others: the ancilla adds none for the cycles that the
    # redundant checks of the toric codes already give.
    assert mod2.rank(hx) == len(hx)


def test_measurement_between_two_toric_codes_compiles():
    program = []
    for patch in ("a", "b"):
        code = ToricCode.from_distance(2, code_name=f"toric_{patch}")
        program += [
            AllocCode(
                target_code=code,
                code_varname=patch,
                logical_qubits_varnames=[f"{patch}0", f"{patch}1"],
            ),
            InitCode(targets=[patch], initial_state=PauliEigenState.Z_plus, tag=patch),
        ]
    program += [
        HomologicalMeasurement(
            targets=["a0", "b0"],
            tag="MZZ",
            product_to_measure=PauliString(string=(Z, Z)),
        ),
        ReadoutCode(targets=["a"], readout_basis=Z, tag="ra"),
        ReadoutCode(targets=["b"], readout_basis=Z, tag="rb"),
    ]
    primitives = RSC_CNOT_CONFIG["primitives"] | {
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.ZXColoringExtraction"
    }
    compiled = QECCompiler({"objective_distance": 2, "primitives": primitives}).compile(
        program
    )
    circuit = stim.Circuit(
        compiled.to_stim_program([[o.tag] for o in compiled.observables])
    )
    assert circuit.num_observables == 5
    circuit.detector_error_model()  # raises if a detector or observable is random
