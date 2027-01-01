# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""HomologicalMeasurement: the merged code, and circuits that use it.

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
from epic.modules.stabilizers_codes.css_code import CSSCode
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
    """Build the merged code of a Z...Z measurement and check its algebra, without a circuit.

    One logical Z is measured per code (a single Z for one code). The checks of the
    merged code are

        Hx = [Hx_codes  f0    ]      Hz = [Hz_codes  0       ]
             [0         delta0]           [f1^T      delta1^T]

    with the qubits of the codes in the first block and the ancilla in the second.
    The test checks that:

    1. all X checks commute with all Z checks;
    2. there is one logical qubit less than before. One more would be an ancilla cycle
       that no check covers, one less a second logical operator that gets measured;
    3. the product of the measured logical Zs is a stabilizer: it is what is measured;
    4. no X check is a product of the others, so delta0 has no row it does not need.
    """
    codes = [family.from_distance(3) for family in families]
    logical_zs = [next(iter(code.logical_qubits)).logical_z for code in codes]
    ancilla, connecting_edges = HomologicalMeasurement._build_cone_code(
        codes, logical_zs, Z
    )
    base = codes[0].tanner_graph
    for code in codes[1:]:
        base = base | code.tanner_graph
    hx, hz, qubits = _checks(ancilla.connect_to(base, connecting_edges))

    # 1. and 2.
    assert not (hx.astype(int) @ hz.T % 2).any()
    k = len(qubits) - mod2.rank(hx) - mod2.rank(hz)
    assert k == sum(code.k for code in codes) - 1

    # 3. Adding the product as a row does not increase the rank: it is in the row space.
    support = set().union(*(z.target_nodes for z in logical_zs))
    product = np.array([[q in support for q in qubits]], dtype=np.uint8)
    assert mod2.rank(np.vstack([hz, product])) == mod2.rank(hz)

    # 4. The X checks of a toric code multiply to the identity. In the merged code they
    # multiply to a cycle of the ancilla, so they are independent there, and a row of
    # delta0 for that same cycle would be redundant.
    assert mod2.rank(hx) == len(hx)


def _circuit(codes, targets, state, basis, observables):
    """Noiseless circuit that measures the product of the logical Zs of ``targets``.

    All logical qubits start in ``state`` and are read out in ``basis`` at the end.
    Logical qubit i of code "c" is the target "c_i".
    """
    program = []
    for code in codes:
        names = [f"{code.name}_{i}" for i in range(code.k)]
        program += [
            AllocCode(
                target_code=code,
                code_varname=code.name,
                logical_qubits_varnames=names,
            ),
            InitCode(targets=[code.name], initial_state=state, tag=code.name),
        ]
    product = PauliString(string=(Z,) * len(targets))
    program.append(
        HomologicalMeasurement(targets=targets, tag="M", product_to_measure=product)
    )
    for code in codes:
        program.append(ReadoutCode(targets=[code.name], readout_basis=basis, tag="r"))

    primitives = RSC_CNOT_CONFIG["primitives"] | {
        "epic.core.qec_primitives.interfaces.ExtractSyndrome": "epic.modules.qec_primitives.ZXColoringExtraction"
    }
    compiler = QECCompiler({"objective_distance": 2, "primitives": primitives})
    return stim.Circuit(compiler.compile(program).to_stim_program(observables))


def _assert_observables_are_zero(circuit):
    circuit.detector_error_model()  # raises if a detector or observable is random
    _, observables = circuit.reference_detector_and_observable_signs()
    assert not observables.any()


def test_measurement_between_two_toric_codes_compiles():
    """Compile a full ZZ measurement between two toric codes (it used to crash).

    Both codes start with all logical qubits in |0>, the logical ZZ of their first
    qubits is measured, and all data qubits are read out in Z. The 5 observables, the ZZ
    result and the 4 logical Zs, must all be 0.
    """
    codes = [ToricCode.from_distance(2, code_name=name) for name in ("a", "b")]
    readouts = [[f"readout_r_{name}_lq_{i}"] for name in ("a", "b") for i in (0, 1)]
    circuit = _circuit(
        codes, ["a_0", "b_0"], PauliEigenState.Z_plus, Z, [["hm_PP_M"]] + readouts
    )
    _assert_observables_are_zero(circuit)


@pytest.mark.parametrize(
    "measured, surviving_x",
    [
        ([0], [1]),  # Z_0 destroys X_0 and leaves X_1
        ([0, 1], [0, 1]),  # Z_0 Z_1 destroys X_0 and X_1 but leaves X_0 X_1
    ],
)
def test_measurement_inside_one_block(measured, surviving_x):
    """Measure one logical Z, or a product of two that share a qubit, in a [[4,2,2]] code.

    The logical qubits start in |+>, so the result is random. Two circuits check it:

    1. a readout in Z must agree with the result, so the right operator was measured;
    2. a readout in X must still give + for the logical X that the measurement leaves.
    """
    ones = np.ones((1, 4), dtype=np.uint8)
    # Z_0 and Z_1 share the first qubit, so it is not in the support of Z_0 Z_1.
    logicals = [([0, 1, 0, 1], [1, 1, 0, 0]), ([0, 0, 1, 1], [1, 0, 1, 0])]
    targets = [f"c_{i}" for i in measured]
    for basis, observable in [
        (Z, ["hm_PP_M"] + [f"readout_r_c_lq_{i}" for i in measured]),
        (PauliChar.X, [f"readout_r_c_lq_{i}" for i in surviving_x]),
    ]:
        code = CSSCode.from_css_pcm("c", hx=ones, hz=ones, logical_qubits=logicals)
        circuit = _circuit([code], targets, PauliEigenState.X_plus, basis, [observable])
        _assert_observables_are_zero(circuit)
