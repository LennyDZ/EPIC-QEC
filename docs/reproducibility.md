# Reproducible compilation

By default, compiling the same program twice gives **byte-identical Stim output**, even across separate Python processes. You can turn this off to skip a small amount of ordering work. This page explains why the option exists, what it changes, and what it costs.

## TL;DR

```python
QECCompiler(config)                              # reproducible (default)
QECCompiler({**config, "reproducible": False})   # fast mode: no ordering work
```

| | `reproducible=True` (default) | `reproducible=False` |
|---|---|---|
| Same program → same Stim text | yes | no |
| Same program → same circuit up to qubit relabelling | yes | **no**: the CNOT schedule and ancilla layout can change, and so can the circuit distance |
| Each compiled circuit is valid | yes | yes |
| Extra cost | a few sorts, O(k log k) each (see [Cost](#cost)) | none |

Use the default for experiments whose results you report, such as circuit distance, logical error rates and schedule comparisons. Use fast mode for throwaway runs where only speed matters.

## Why compilation is not reproducible by itself

Tanner nodes, physical qubits and gadgets are identified by UUIDs and stored in Python `set`s. A set gives O(1) membership tests, but **its iteration order follows hashing, which changes on every run**. Most code only *queries* those sets, and that is unaffected. A few places *iterate* over a set and make a choice that ends up in the circuit:

- **Which physical qubit each node gets.** This is the code allocation and the ancilla assignment in `InitCode`, `TransversalH`, `AutQecTransversal`, `RSCSurgery` and `HomologicalMeasurement`.
- **The CNOT schedule.** `ZXColoringExtraction` colors edges greedily, so the colors (the CNOT layers) depend on the order the edges arrive in.
- **The ancilla system of `HomologicalMeasurement`.** Its matrices are indexed by iterating node sets, and its δ0 search is random.

This matters in practice. For the HGP[[58,16,3]] CNOT by homological measurement, whether the circuit keeps distance 3 depends on the CNOT schedule. Before this mode existed, running the same notebook twice could report "distance ≥ 3" once and "weight-2 logical exists" the next time.

## What reproducible mode does

Sorting happens only at the choice points listed above. The data structures keep their sets, so membership tests are still O(1).

| Where | What | Cost | In fast mode |
|---|---|---|---|
| Node ids (`tanner_node._creation_ordered_uuid`) | Every node id stores a creation counter in its top 48 bits (the rest is random) | O(1) per node, same as `uuid4` | always on (free) |
| `epic.core.reproducibility.sorted_nodes(nodes)` at the choice points | Nodes in creation order | O(k log k), once per gadget | returns `nodes` unchanged |
| `TannerGraph.parity_check_matrix` | Rows/columns in creation order, i.e. **the order of the input matrices** | O(k log k), cached per graph | always on: column *j* is qubit *j* as given |
| `QuantumMemory` | Lowest free qubit index first, via a min-heap | O(log n) per qubit | `set.pop()`, O(1) |
| `ZXColoringExtraction` | Edges colored in (check qubit, data qubit) index order | O(E log E) per primitive | edges in set order |
| `HGPExtraction` | Checks and edges taken in qubit index order | O(E log E) per primitive | same as reproducible |
| `HomologicalMeasurement` | δ0 search seeded (see [Seeds](#seeds)) | none | fresh entropy unless `seed` is set |
| `CompiledExperiment.to_stim_program` | Same-time instructions, targets in an instruction, and detectors written in a canonical order | O(L log L) for L instructions | insertion order |

### Why creation order, not tags

Node tags are free text. Two patches built with the same `code_name` have identical tags, and codes without a name get a random one (`SC_<hex>`). Creation order is fixed by the program itself. Code constructors create nodes in a fixed order (`CSSCode.from_css_pcm` creates `v_0 … v_{n-1}`, then the checks row by row), so the same program creates its nodes in the same order on every run, and this order matches the input matrices.

**Requirement:** the program must create its nodes in a deterministic order. Anything EPIC builds from matrices, `range(...)` or ordered lists does. If you write your own code or gadget that creates nodes while looping over a `set`, wrap the loop in `sorted_nodes(...)` (or `nodes_in_creation_order(...)`).

### When the export reorders instructions, and when it doesn't

Instructions that start at the same time step are reordered **only if they act on pairwise-disjoint qubits**. A zero-length operation can share its start time with a later operation on the same qubit (e.g. `RZ q` of length 0, then `H q`), and such a time step keeps its insertion order. Inside one instruction:

- single-qubit gates are sorted;
- two-qubit gates are sorted as pairs, but only if no qubit repeats (`CX 1 2 0 1` applies its pairs in sequence, so it is left as is);
- measurements keep their order, because it defines `rec[...]`;
- any other gate is left as is.

## Seeds

`HomologicalMeasurement` builds its ancilla system with a random search, and takes a seed for it:

```python
HomologicalMeasurement(targets=["q0", "anc"], product_to_measure=..., seed=7)
```

- `seed=<int>`: always used, in both modes. Different seeds give different valid ancilla systems; the same seed gives the same one every time. Use this to explore or compare ancilla systems.
- `seed=None` (default): seed 0 in reproducible mode, fresh OS entropy in fast mode.

## Cost

Measured on an Apple-silicon laptop (median of 3–5 runs; `RSCSyndromeExtraction` for the surface code, `ZXColoringExtraction` for HGP):

| Experiment | Compile, reproducible / fast | Stim export, reproducible / fast |
|---|---|---|
| Surface-code CNOT by lattice surgery, d=9 | 399 ms / 389 ms | 409 ms / 326 ms |
| Surface-code CNOT by lattice surgery, d=15 | 1741 ms / 1772 ms | 6397 ms / 6134 ms |
| HGP[[58,16,3]] CNOT by homological measurement | 113 ms / 104 ms | 21 ms / 15 ms |

Compilation cost is within noise. The export costs 4–25% more, because it sorts the instructions once. The sorts work on lists of k nodes or L instructions, each O(k log k) or O(L log L), and each runs once per gadget, primitive or export. The surrounding work is at least linear in the same quantities: emitting `rounds × E` CNOTs, writing L lines. So the overhead is at most a log factor on a term that already exists.

Qubit allocation used to take the minimum by scanning the free pool for every qubit (O(n²) for n qubits). It now uses a heap: allocating 20,000 qubits takes 36 ms in reproducible mode and 7 ms in fast mode, compared with 5.8 s for the old scan.

## Implementation notes

- The mode is a context variable (`epic.core.reproducibility`). `QECCompiler.compile` sets it from the config, so helpers deep in gadgets and primitives read it without a new parameter. Outside the compiler, use `with reproducible(False): ...`.
- Keep the mode constant during one compilation. `QuantumMemory` only maintains its heap while the mode is on.
- `CompiledExperiment.reproducible` records the mode used, so `to_stim_program` (called later, outside the compiler) uses the same mode.
- Tests: `tests/core/test_reproducibility.py`, `tests/modules/qec_gadgets/test_homological_measurement_determinism.py`, `tests/modules/qec_primitives/syndrome_extraction/test_zxcoloring_determinism.py`.
