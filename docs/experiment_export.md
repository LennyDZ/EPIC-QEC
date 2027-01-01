# Step-by-step visualization and experiment export

_AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio._

Two pieces, built on top of each other:

1. **Compilation trace and animation.** The compiler can record, for every gate
   of the compiled circuit, which primitive emitted it and which program
   operation (gadget) that primitive belongs to. The record is organized in
   *frames*, one per circuit time step, and renders to a light animated SVG.
2. **Experiment export.** A compiled program plus a noise sweep, decoders and a
   shot budget is an *experiment*. It exports to one zip (or directory) holding
   the Stim circuits, the animation and the decoding results, so that many
   experiments can be collected into a benchmark library.

## 1. Compilation trace

```python
from epic import QECCompiler
from epic.export import write_animation_svg

compiled = QECCompiler(config).compile(program, record_trace=True)
trace = compiled.trace                      # a CompilationTrace
write_animation_svg(trace, "cnot.svg")      # or compile(..., visual_output_path="cnot.svg")
```

Recording is off by default and does not change the compiled circuit.

### What a frame is

One frame is one time step of the compiled circuit: the instructions between
two `TICK` lines of `CompiledExperiment.to_stim_program`. `frame.tick` is the
number of `TICK` lines before that layer, so frame *k* can be found in the Stim
file (noisy or not) by counting `TICK`s.

Primitives on disjoint qubits are scheduled as early as possible, so one frame
can hold gates of several primitives (initializing three patches at once, a
surgery merge on one side while the previous split finishes on the other).
Each gate keeps its primitive, so a frame says which qubits act for which
primitive.

### Nodes, not physical qubits

Physical qubits are freed and reallocated: in the d=3 CNOT, the physical
qubits that measure the control patch's checks later measure the target
patch's checks, and in the HGP example one physical qubit is an HGP check
ancilla, then an ancilla of `MZZ_ca`, then of `MXX_ta`. So the trace is built
on Tanner nodes. Each primitive stores its own `{physical qubit: node}` map,
and each gate is drawn on the nodes of the primitive that emitted it (`op.q`
and `op.n` side by side). Which physical qubit the allocator hands back never changes the
picture. A gate no primitive claims (none today) uses the last primitive
emitted before it on that physical qubit.

The physical qubits are recorded too, for when it matters which one is
which. `trace.qubits[q]` is the physical qubit with Stim index `q`: its
`roles` say which node it stands for and when (from its first gate as that node to its
last), and its `track` says where it is, read from `PhysicalQubit.position`
on every gate. The default memory gives no positions, so `track` is absent
today. A memory that places physical qubits under its own rules only has to
set `PhysicalQubit.position`, and one that moves a physical qubit gives it a
new position: the trace then records the move from its next gate on.
`trace.node_of_qubit_at(q, k)` and `trace.position_at(q, k)` answer "what is
physical qubit `q` doing at step `k`, and where is it".

The same holds for codes. A code allocated again after `FreeCode` keeps its
Tanner nodes, so it is drawn where it was, and its stabilizers start again
with its next syndrome extraction (its readout ended the previous ones). A
different code allocated under a name used before gets the node group
`"<name> (2)"`, so the layout gives it its own panel even at the same
coordinates. An `AllocCode` waits for every `FreeCode` written before it, so
a code allocated after a free reuses the freed physical qubits (see
`docs/qec_gadget.md`).

### Links between the program, primitives and frames

```
program[i]  ──primitives──▶  primitives[j]  ──frames──▶  frames[k]
    ▲                            │                           │
    └──────── program_op ────────┘                           │
    ▲                                                        │
    └──────────────────── program_ops ───────────────────────┘
```

- `program[i].frames = [first, last]`: the frames in which program operation
  *i* has a gate (`null` for operations without gates, such as `AllocCode`).
- `frames[k].program_ops` / `frames[k].primitives`: what is running at step *k*.
- `primitives[j].program_op`, `.gadget_id`, `.frames`.

A program viewer (e.g. React) can therefore scroll through the program and jump
to `program[i].frames[0]`, or follow the animation and highlight
`frames[k].program_ops`.

### `trace.json` schema (`schema_version: "epic.trace/1"`)

The trace is the animation as data: the renderers below read nothing else,
so other tools can draw it too. [trace_format.md](trace_format.md) is its
specification (field meanings, versioning, how to derive what a frame
shows), and every export ships its JSON Schema as
`visualization/trace.schema.json` (`trace_json_schema()`).

| Field | Content |
|---|---|
| `program_name`, `program_qubits` | the input program and its qubit names |
| `program[i]` | `index, name, start, length, targets, gadgets[{id,type,tag}], primitives, frames` |
| `primitives[j]` | `index, id, type, tag, gadget_id, gadget_tag, program_op, graph, qubits {physical index: node}, frames, lane` |
| `nodes[n]` | `id, tag, kind (data/check), pauli, coords (as given by the code), group, xy, panel, alive` |
| `graphs[g]` | a primitive's target Tanner graph: `nodes`, `edges [[data, check, pauli]]` |
| `panels[p]` | `title, x, y, w, h`: one region of the canvas per code system / plane / coordinate-free code |
| `frames[k]` | `index, t, tick, primitives, program_ops, ops[{g: gate, q: physical qubits, n: nodes, p: primitive, m: measurement tag}]` |
| `stabilizers[s]` | `p, c, first, last`: check `c`, with its edges in primitive `p`'s graph, holds from frame `first` to `last` |
| `qubits[q]` | `index, roles[{node, first, last}], track[{frame, coords}]`: physical qubit `q`, the nodes it stands for and when, and where it is (absent without positions) |

`lane` is a color slot: primitives that overlap in time get different lanes.
`xy` is in layout units (a viewer chooses the scale); `y` points down.

### Stabilizers in effect

A code's stabilizers change during a program: lattice surgery extends the
boundary checks of both patches and adds checks in the merge region, and the
split restores the patches; a homological measurement does the same with its
ancilla system. The same check node then has a different support in
different primitives' graphs, so the trace records which version holds when
(`stabilizers`). A version starts at the primitive's first two-qubit gate on
the check (not its first gate: fresh ancillas can be reset many steps
earlier), and holds until another primitive starts measuring that check, or
until one of its data qubits is measured (a readout, or the merge region
measured out at the split). A check never measured again ends with its last
measurement.

`trace.stabilizers_at(k)` and `trace.edges_at(k)` give what holds at frame
*k*; a viewer draws those edges and nothing else. In the d=3 CNOT: no edges
during the first resets, 24 checks once the three patches are initialized,
20 merged checks across the control and ancilla patches during `MZZ_ac`,
then the split checks; the control patch's checks end at its readout.

Layout follows the existing Matplotlib views: 4D coordinates
`(x, y, sys_x, sys_y)` give one panel per system on a grid, 3D one panel per
plane, 2D one shared panel, and codes without coordinates (e.g. built from
parity-check matrices) one panel per code, laid out as X checks | data | Z
checks. Two nodes never share a position: when a gadget places its nodes on
another group's coordinates (both homological measurements of the HGP CNOT
put their ancilla system at the same spot of system (0, 1)), its group gets
a panel of its own next to the first.

### Renderings (`epic.export.animation`)

| Function | Output |
|---|---|
| `render_animation_svg` / `write_animation_svg` | one animated SVG with every frame; plays in any browser, also in `<img>` |
| `render_frame_svg` / `write_frame_svgs` | static SVG of one frame / one file per frame (for figures) |
| `render_program_svg` | program map: program qubits as rows, operations as boxes over their frames; operations of one or two steps (readouts) as dark markers, at least 7 px wide and named beside them, at any zoom |
| `render_viewer_html` | single-file player: slider, play/pause, arrow keys, clickable program list, a "physical qubits" box, and a Code / Device switch when the trace has physical-qubit positions |

Two views, picked with `view=` in the animation and frame renderers:

- `view="code"` (default): Tanner nodes on their panels; gates are drawn on
  the nodes their physical qubits stand for. Each node also carries its
  physical qubit (`q<index>`) while it stands for the node. These labels are
  hidden unless the `<svg>` has the class `qlabels`: `qubit_labels=True` sets it, and
  the viewer's "physical qubits" box toggles it.
- `view="device"`: the physical qubits where the quantum memory places them
  (`trace.qubits[].track`, `y` up, the two closest 28 px apart), or in
  index order when it gives no positions. Each physical qubit is a ring with
  its Stim index; while it stands for a node, the ring holds that node's mark (circle
  for data, colored square for a check). Gates are drawn between physical
  qubits, and one that moves gets a dashed line from its old position in the
  step it arrives. Its element ids start with `d`, so it can share a page with the
  code view.

The animated SVG stays small because the static part (panels, nodes,
the program map) is drawn once and each frame only adds what changes.
Stabilizer edges hold for many frames, so each set of checks holding over the
same frames is one `<path class="st" data-a="<first>" data-b="<last>">`,
shown by its own CSS timing. Nodes are drawn only while they hold a physical
qubit (`TraceNode.alive`), timed the same way: a code from the first gate after
its `AllocCode` to its last gate before its `FreeCode` (to the end if never
freed), so a patch stays while it idles between gadgets; a gadget's own nodes
(a merge region, the ancilla system of a homological measurement) from the
first gate on them, the reset, to the last, the measurement that frees their
physical qubits. A panel is drawn while one of its nodes is. For the d=3 lattice-surgery CNOT of `getting_started.ipynb`
(51 qubits, 111 steps) it is 213 kB, 13 kB compressed; the trace JSON is
118 kB, 11 kB compressed.

Each frame is `<g class="f" id="f<k>" data-t data-tick data-prims data-ops>`.
To drive the animation from a page that inlines the SVG, add the class
`manual` to the `<svg>` (stops the CSS animation) and the class `on` to the
frame to show and to the `st` elements with `data-a <= k <= data-b`;
`viewer.html` does exactly that.

Reading a frame: circles are data qubits, squares are checks (red X, blue Z).
Gray lines are the stabilizers in effect (see above). Each active primitive
has a color. The nodes it works on at this step get a halo of that color
(those its gates touch, and the checks it is measuring with their data
qubits; not its whole graph, so a reset scheduled early does not light up a
merge that has not started), and its gates of this step are drawn in its
color: a line with a dot (control) and a ring (target) for CX, a labelled
ring for single-qubit gates (H, R reset, M measurement, MR, ...).

## 2. Experiment export (`epic.export`)

```python
from epic.export import (DecoderSpec, Experiment, ExperimentKind, ExperimentSpec,
                         ExportedExperiment, NoiseSweep, SamplingSpec,
                         list_experiments)

spec = ExperimentSpec(
    name="rsc_cnot_d3",
    author="Jane Doe",
    description="Lattice-surgery CNOT between rotated surface code patches.",
    kind=ExperimentKind.CLIFFORD,
    custom={"gadget": "CNOT", "schedule": ["MZZ_ac", "MXX_ct"]},
    compiler_config=config,
    observables=[["readout_LZ_control_rsc2_lq_0"],
                 ["rsc_surgery_MZZ_ac", "readout_LZ_ancilla_rsc1_lq_0",
                  "readout_LZ_target_rsc3_lq_0"]],
    noise=NoiseSweep(p_values=[1e-3, 2e-3, 5e-3, 1e-2]),
    decoders=[DecoderSpec(name="pymatching")],
    sampling=SamplingSpec(max_shots=100_000, max_errors=200, num_workers=4),
)

if __name__ == "__main__":          # sinter's worker processes need this in scripts
    experiment = Experiment.compile(spec, program)
    experiment.sample()             # sinter over every (p, decoder)
    experiment.export("benchmarks/rsc_cnot_d3.zip")
```

What the experiment is, in `experiment.json`:

| Field | Content |
|---|---|
| `name` | unique, usable as a file name |
| `author` | who made the experiment: a person, several people or a team (free text) |
| `description` | a sentence or two |
| `kind` | `memory`, `stability`, `clifford` (Clifford logic), `t_factory` (magic-state / T factory), `clifford_t` (T and Clifford gates), `other` |
| `code` | `{family, construction, n, k, d}` of the code protecting the logical qubits (`d` null if unknown). `construction` says how the code was built, as a string (`"hypergraph product"`, `"lifted product"`, `"bivariate bicycle"`, ...), null if not stated. Left out, `Experiment.compile` fills `code` in when every code the program allocates has the same parameters, with no construction: a code does not record how it was built, so give it yourself with `code=CodeParameters.of(hgp_code, construction="hypergraph product")` |
| `custom` | free-form JSON fields of the experiment: `{"rounds": 5, "basis": "Z"}` for a memory experiment, a schedule, a protocol, ... |
| `noise` | the sweep: `p_values`, `model`, `knobs`, an optional `label` (e.g. `"SI1000-like"`), and `description`, computed from the noise rules the model applies, so it always matches the circuits |

- `NoiseSweep` sets each knob of `StimLikeNoiseModel` to `factor * p` (default:
  uniform circuit noise, every knob equal to `p`). The generated description
  lists each rule, e.g. `DEPOLARIZE2(p) after CX, CY, CZ, SWAP`. Noise is
  attached to those gates only: a qubit with no gate in a layer gets none.
  A knob with factor 0 is off. `before_round_data_depolarization` is refused: `StimLikeNoiseModel` accepts
  it but does not apply it yet.
- `DecoderSpec(name=...)` names a sinter decoder. With ldpc 3
  (`uv sync --extra ldpc3`), `"ldpc_vibe"`, `"ldpc_bp_osd"` and `"ldpc_bp_lsd"`
  are built from the spec, `options` being the keywords of the ldpc class; see
  [decoders](decoders.md) for the choice, the options and the papers to cite.
  Any other decoder is passed at run time with
  `experiment.sample(custom_decoders={"mine": decoder})`; `options` then only
  records its configuration in the export.
- `export(path)` writes a `.zip` when the path ends in `.zip`, else a
  directory. Options: `frames=True` adds one SVG per frame,
  `noisy_circuits=False` keeps only the noiseless circuit,
  `compute_distance=False` skips the graphlike distance,
  `extra_files={"program/build.py": source}` adds files (e.g. the script that
  built the program; the program objects themselves are not serialized).
- An experiment can be exported without sampling: the results are then absent
  and `summary.sampling.sampled` is `false`.

### Layout of an export

```
rsc_cnot_d3/
├── manifest.json                  format + version, software versions, summary
│                                  (program and circuit metrics, sampling totals),
│                                  size and SHA-256 of every other file
├── experiment.json                the ExperimentSpec
├── README.md                      summary, results table, file list
├── circuit/
│   ├── noiseless.stim             compiled circuit with detectors and observables
│   └── noisy/p=0.001.stim ...     the same with the noise model at each p
├── visualization/
│   ├── trace.json                 CompilationTrace (section 1)
│   ├── trace.schema.json          its JSON Schema (trace_format.md)
│   ├── animation.svg
│   ├── device.svg                 the device view; only if physical qubits have positions
│   ├── program.svg
│   ├── viewer.html                open in a browser
│   └── frames/frame_0000.svg ...  only with frames=True
└── results/
    ├── stats.csv                  raw sinter statistics (sinter CSV format)
    ├── logical_error_rate.json    plottable: one curve per decoder
    └── logical_error_rate.svg     the curves (needs Matplotlib)
```

`manifest.json` → `summary` measures the program (`epic.export.metrics`):

| Group | Fields |
|---|---|
| `program` | `logical_qubits`, `operations` and `operations_by_type` (gadget classes), `depth` (program steps), `primitives` and `primitives_by_type`, `codes` (`name, family, n, k, d` of every `AllocCode`) |
| `circuit` | `physical_qubits`, `depth` (time steps with a gate), `gates` with `single_qubit_gates`, `two_qubit_gates`, `measurements`, `resets` (an `MR` is both) and `gate_counts` by Stim name, `spacetime_volume` (qubits × depth), `detectors`, `observables`, `graphlike_distance` (length of the shortest graphlike logical error under the noise at the largest p, an upper bound on the circuit distance) |
| `sampling` | `sampled`, and once sampled `total_shots`, `total_errors`, `total_seconds` |

`logical_error_rate.json`:

```json
{
  "x": "physical_error_rate",
  "y": "logical_error_rate_per_shot",
  "likelihood_ratio": 1000.0,
  "curves": [
    {"decoder": "pymatching",
     "points": [{"p": 0.001, "shots": 20000, "errors": 106, "discards": 0,
                 "seconds": 0.2, "rate": 0.0053, "rate_low": 0.0036, "rate_high": 0.0074}]}
  ]
}
```

`rate_low`/`rate_high` bound the rates whose likelihood is within a factor
1000 of the best fit (`sinter.fit_binomial`), as in sinter's own plots.

The d=3 CNOT above, sampled at four noise levels, exports to a 73 kB zip.

### Reading exports back, and a benchmark library

```python
record = ExportedExperiment.load("benchmarks/rsc_cnot_d3.zip")   # checks SHA-256 of every file
record.spec, record.manifest["summary"], record.results
record.circuit(), record.circuit(p=1e-3), record.trace(), record.stats()

rows = list_experiments("benchmarks/")    # one row per export
```

A benchmark library is a directory of exports; `list_experiments` indexes it
from the manifests and specs alone. `ExportedExperiment.load` refuses an export of another
format version (`manifest.format_version`, now `0.2`) with a clear error, and
`list_experiments` skips it with a warning. A row holds the path, `name`,
`author`, `description`, `kind`, `code`, `custom`, the noise description, the creation
time and the summary groups (`program`, `circuit`, `sampling`).

[`examples/surface_code_memory.py`](../examples/surface_code_memory.py)
builds such a library: Z- and X-basis memory experiments on rotated surface codes of
several distances, sampled over a noise sweep.

## Current limits and next steps

- One export is one compiled circuit. A threshold study (several distances) is
  several exports sharing `kind`, `code.family` and `custom`; the library
  groups them.
- Noise sweeps use `StimLikeNoiseModel` only; other noise models need a
  serializable description first.
- The program is stored as its trace (names, gadget types and tags, timing),
  not as Python objects. `extra_files` can carry the source that built it.
- No quantum memory sets `PhysicalQubit.position` yet, so the device view
  lays physical qubits out in index order. A move is seen at the next gate:
  the compiler has no move instruction, so a move with no gate after it is
  not recorded.
- Detectors are not yet linked to frames. Each detector's last measurement is
  in the trace (`ops[].m` holds measurement tags), so a viewer could show
  detection events per step.
