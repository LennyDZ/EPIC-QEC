# Trace format (`epic.trace/1`)

_AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio._

`trace.json` holds everything needed to draw the step-by-step animation of a compiled experiment. It covers the program, the compiled primitives, every gate of every time step, the Tanner nodes with their positions on the canvas, and the stabilizers in effect at each step. EPIC's own SVG renderer reads this file and nothing else. Rendering a trace that was loaded back from its JSON gives the same SVG byte for byte. So another tool, such as a web viewer, can draw the same animation without EPIC.

This page is the format specification for such tools. It covers:

- what the fields mean and how objects refer to each other;
- the versioning rule;
- how to compute what a frame shows, which the file leaves for the reader to derive;
- which parts of the animation are data and which are style.

Every field is also described in a JSON Schema. Each export ships it next to the trace as `visualization/trace.schema.json`. From Python it is `epic.export.trace_json_schema()`. It is generated from the models in [`epic/export/trace.py`](../src/epic/export/trace.py), so it is always in step with the code.

## Files

| File | Content |
|---|---|
| `visualization/trace.json` | the trace: one JSON object, UTF-8, no indentation |
| `visualization/trace.schema.json` | JSON Schema (draft 2020-12) of that object, with a description for every field |
| `visualization/animation.svg`, `program.svg`, `viewer.html` | the reference renderer's output, made from `trace.json` |

See [experiment_export.md](experiment_export.md) for the rest of an export.

## Versioning

`schema_version` is `epic.trace/<N>`.

- **N changes only when a reader of version N could misread a file of the new version.** That covers removing or renaming a field, and changing a field's type, unit, index base or meaning.
- **Adding a field does not change N** if two conditions hold: a reader that ignores the field still reads every other field right (it only misses the new information), and leaving the field out keeps the old meaning. `TraceNode.alive` was added this way: older readers draw every node in every frame, and when the field is absent, the node is alive in every frame. `qubits` was added the same way: absent, nothing is known about the physical qubits beyond `ops[].q`.
- **Readers must ignore fields they do not know, and refuse other versions.** `CompilationTrace.from_json` raises an error on any version other than its own.
- **Each export ships the schema it was written with.** An old export still documents its own format after the format moves on.

## Conventions

- **References are indices.** Every reference from one object to another is an integer index into one of the top-level arrays (`program`, `primitives`, `nodes`, `graphs`, `panels`, `frames`). An object with an `index` field sits at that position in its array.
- **`-1` means "none"** in the two integer fields that can be empty: `ops[].p`, a gate no primitive emitted, and `nodes[].panel`, a node not placed.
- **Optional fields may be absent.** The writer drops `null` values to keep the file small, and an absent field takes its default. Each field's default is in the schema.
- **Spans are `[first, last]` pairs of frame indices, with both ends included.**
- **Coordinates are in layout units.** The origin is at the top left and `y` points down, as in SVG. The reference renderer draws one unit as 22 px.
- **Qubit positions are in the memory's units.** `qubits[q].track[].coords` is where the quantum memory places qubit *q* (`PhysicalQubit.position`), with as many numbers as it uses and `y` pointing up. It is not a canvas position: a renderer scales it.
- **Object keys are strings in JSON.** `primitives[j].qubits` maps a physical qubit index, written as a decimal string, to a node index.

## Objects

Every reference, by field:

```
program[i].primitives        → primitives        primitives[j].program_op → program
primitives[j].graph          → graphs            graphs[g].nodes, .edges  → nodes
nodes[n].panel               → panels            frames[k].primitives     → primitives
frames[k].program_ops        → program           frames[k].ops[].p        → primitives
frames[k].ops[].n            → nodes             stabilizers[s].p / .c    → primitives / nodes
frames[k].ops[].q            → qubits            qubits[q].roles[].node   → nodes
program[i].frames, primitives[j].frames, nodes[n].alive, stabilizers[s].first / .last,
qubits[q].roles[].first / .last, qubits[q].track[].frame → frame indices
```

| Array | One entry is | Key fields |
|---|---|---|
| `program` | an operation of the input program, usually one gadget | `name`, `targets` (program qubit names), `frames` (absent for operations with no gate, such as `AllocCode`), `primitives` |
| `primitives` | a block of circuit compiled for one gadget | `type`, `tag`, `program_op`, `graph`, `qubits`, `frames`, `lane` |
| `graphs` | the Tanner graph a primitive acts on | `nodes`, `edges` as `[data, check, pauli]` |
| `nodes` | a data qubit or a check, placed on the canvas | `kind` (`data`/`check`), `pauli`, `group`, `xy`, `panel`, `alive` |
| `panels` | a rectangle of the canvas holding one group of nodes | `title`, `x`, `y`, `w`, `h` |
| `frames` | one time step: one Stim `TICK` layer that has at least one gate | `t`, `tick`, `ops`, `primitives`, `program_ops` |
| `frames[k].ops` | one gate | `g` (Stim name), `q` (physical qubits), `n` (their nodes), `p` (primitive), `m` (measurement tag) |
| `stabilizers` | one version of a check, as one primitive measures it | `p`, `c`, `first`, `last` |
| `qubits` | one physical qubit; `qubits[q]` is the qubit with Stim index *q* | `roles` (`node`, `first`, `last`), `track` (`frame`, `coords`) |

The schema describes each field fully. The notes below cover what isn't obvious from the field list.

- **Nodes and qubits.** A node is a role in a code (a data qubit or a check); a physical qubit is the hardware that plays it. Qubits are freed and reused, so one qubit can measure a check of one patch and later belong to a merge region. A gate is drawn on `ops[].n`, the nodes its qubits stand for in that gate's primitive, so a code-level view never needs to follow which qubit is which.
- **Which qubit is which.** `qubits[q].roles` says which node qubit *q* stands for, and when: one entry per run of gates on it as the same node, from the first of those gates to the last. Between entries the qubit has no gate. `qubits[q].track` says where it is, when the quantum memory gives positions (the default memory gives none, and then `track` is absent): at `coords` from `frame` until the next entry. A second entry is a move. Positions are read from the gates' qubits, so a move shows at the qubit's first gate after it.
- **Finding a frame in Stim.** `frames[k].tick` counts the `TICK` lines before that layer in the `.stim` files (noisy and noiseless), so frame *k* can be found there.
- **A check's support can change over time.** It is the check's edges in the graph of the primitive measuring it. Lattice surgery extends boundary checks and the split restores them, so one check node can have several `stabilizers` entries over time. Each entry says which primitive's version holds and for which frames.

## What a frame shows

The file stores the facts. A renderer derives each frame from them as follows (JavaScript, with `T` the parsed trace and `k` a frame index). EPIC's Python helpers `stabilizers_at` and `edges_at` compute the first two.

**Stabilizers in effect, and their edges.** Draw the edges of the stabilizers holding at frame *k*, and no other edges:

```js
const holding = T.stabilizers.filter(s => s.first <= k && k <= s.last);
const edges = holding.flatMap(s =>
  T.graphs[T.primitives[s.p].graph].edges.filter(([data, check]) => check === s.c));
```

**Nodes and panels drawn.** A node is drawn while it holds a qubit. A panel is drawn while any of its nodes is.

```js
const last = T.frames.length - 1;
const spans = node => node.alive ?? [[0, last]];
const drawn = node => spans(node).some(([a, b]) => a <= k && k <= b);
const panelDrawn = p => T.nodes.some(node => node.panel === p && drawn(node));
```

**Active primitives and their qubits.** `frames[k].primitives` are the primitives with a gate at frame *k*. The reference renderer gives each one a color from its `lane`, and draws a halo of that color over the nodes it works on at that step:

- the nodes its gates of that frame touch;
- each check it is measuring then (its stabilizers holding at *k*), with that check's data nodes.

Its whole graph is not included: a primitive can reset a fresh ancilla many steps before it measures anything.

```js
const working = (p, k) => {
  const nodes = new Set(T.frames[k].ops.filter(op => op.p === p).flatMap(op => op.n));
  const graph = T.graphs[T.primitives[p].graph];
  for (const s of holding.filter(s => s.p === p)) {
    nodes.add(s.c);
    graph.edges.forEach(([d, c]) => { if (c === s.c) nodes.add(d); });
  }
  return nodes;
};
```

**Gates.** The targets of a two-qubit gate come in consecutive pairs: `(n[0], n[1])`, `(n[2], n[3])`, and so on. The control comes first for controlled gates.
- Two-qubit gates are Stim's two-qubit gates (`CX`, `CZ`, `SWAP`, `ISWAP`, `SQRT_XX`, ..., `MXX`, `MYY`, `MZZ`; see `TWO_QUBIT_GATES` in `epic/export/trace.py`).
- Every other gate acts on each node of `n` on its own.
- A measurement (`M`, `MX`, `MR`, ...) of a data qubit ends the stabilizers that qubit supports. The `stabilizers` spans already account for this.

**Physical qubits.** Which qubit stands for a node at frame *k*, and where a qubit is then (EPIC's `node_of_qubit_at` and `position_at`):

```js
const qubitOf = (n, k) => T.qubits.findIndex(q => q.roles.some(r => r.node === n && r.first <= k && k <= r.last));
const positionAt = (q, k) => {
  const track = T.qubits[q].track;
  if (!track) return null;                       // the memory gives no positions
  let at = track[0].coords;                      // before its first entry: there too
  for (const entry of track) { if (entry.frame > k) break; at = entry.coords; }
  return at;
};
const movesAt = k => T.qubits.filter(q => (q.track ?? []).slice(1).some(e => e.frame === k));
```

The reference renderer uses them twice. In the code view it can label each node with its qubit (`q<index>`) while the qubit stands for it. In the device view it draws each qubit at its position (in index order without positions), with the node it stands for, gates between qubits, and a dashed line for each move.

**Program map.** Draw one row per entry of `program_qubits`. Each program operation with `frames` is a box over those frames on each row in its `targets`. At frame *k*, highlight `frames[k].program_ops`. To jump from operation *i* to the animation, go to `program[i].frames[0]`.

## Data and style

A renderer is free to choose anything that isn't in the file:

| Data (in the file, the same for every renderer) | Style (the renderer's choice) |
|---|---|
| positions (`xy`), panels and their titles | scale, margins, fonts |
| node kind and check type | shapes and colors (the reference renderer draws data as circles, X checks as red squares and Z checks as blue squares) |
| which primitives are active, and their `lane` | the palette lanes map to (the reference renderer cycles six colors) |
| gates, their nodes and primitive | glyphs (the reference renderer draws CX as a dot and a ring, and other gates as a labelled ring) |
| stabilizers in effect, node and panel lifetimes | how edges are drawn (the reference renderer draws graphs with more than 150 edges lighter) |
| which node each physical qubit stands for, and when; qubit positions and moves | whether to show them, and how to scale positions (the reference renderer puts its two closest qubits 28 px apart) |
| frame order, `t`, `tick` | playback speed, captions |

The reference renderer is `epic.export.animation` (see [experiment_export.md](experiment_export.md#renderings-epicexportanimation)). To check another renderer, compare a few frames side by side with `render_frame_svg(trace, k)` on the same `trace.json`.

## Validating a file

Any JSON Schema validator for draft 2020-12 can check a trace against `trace.schema.json`. For example, in Python with the `jsonschema` package:

```python
import json, jsonschema
schema = json.load(open("visualization/trace.schema.json"))
jsonschema.validate(json.load(open("visualization/trace.json")), schema)
```

The schema checks types and required fields. It doesn't check that indices are in range, or that spans and orderings are consistent. A reader that relies on them should check them itself.
