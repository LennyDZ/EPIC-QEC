# Decoders

_AI-generated with Claude Code._

EPIC compiles to Stim circuits, so any [sinter](https://github.com/quantumlib/Stim/tree/main/glue/sample) decoder can decode them. These are available by name:

| `DecoderSpec` name | Decoder | Comes from |
| --- | --- | --- |
| `"pymatching"` | minimum-weight perfect matching, for surface codes | [PyMatching](https://github.com/oscarhiggott/PyMatching), installed with EPIC |
| `"ldpc_vibe"` | `Vibe`, an ensemble of belief-propagation decoders. Start here for qLDPC codes | [ldpc](https://github.com/qec-codes/ldpc) 3 |
| `"ldpc_bp_osd"` | belief propagation, then ordered statistics decoding (BP+OSD) | ldpc 3 |
| `"ldpc_bp_lsd"` | belief propagation, then localized statistics decoding (BP+LSD) | ldpc 3 |

The last three are the work of the ldpc authors; EPIC only connects them. **If you use them, please [cite their papers](#credits-and-citation).**

## Installation

```bash
uv sync --extra ldpc3
```

ldpc 3 replaces ldpc 2, so one environment holds only one of them. The rest of EPIC works with both, except the `LRCircuit` syndrome extraction, which needs ldpc 2 (`uv sync --group lr`).

## In an experiment

Name the decoders in the spec. `sample()` builds them, and the [export](experiment_export.md) records their options and the version of ldpc.

```python
from epic.export import DecoderSpec

decoders = [
    DecoderSpec(name="ldpc_vibe"),
    DecoderSpec(name="ldpc_bp_osd", options={"max_iterations": 20}),
]
```

## With sinter directly

`ldpc_decoder` builds the same decoders for `sinter.collect`, as the [CNOT notebooks](example_notebooks/homol_product_cnot.ipynb) do:

```python
import sinter
from epic.export import DecoderSpec, ldpc_decoder

decoder = DecoderSpec(name="ldpc_vibe")
stats = sinter.collect(
    num_workers=4,
    tasks=tasks,
    decoders=[decoder.name],
    custom_decoders={decoder.name: ldpc_decoder(decoder, circuit)},
    max_shots=1000,
)
```

`circuit` is the compiled experiment as a `stim.Circuit`. Its noise does not matter, so one decoder serves the whole noise sweep.

The circuit is there because `Vibe` decodes the X and Z checks in turn, a method called sector passing. EPIC's detectors do not state their type, and sinter only gives a decoder the detector error model. Without the circuit, `Vibe` decodes all detectors together.

## Options

`options` are the keywords of the ldpc class, listed in [ldpc's documentation](https://github.com/qec-codes/ldpc/blob/main/docs/options.md). Some useful ones:

| Options | Effect |
| --- | --- |
| `{"ensemble_size": 16}` | `Vibe` runs more decoders per shot: fewer failures, more time |
| `{"method": "full"}` | `Vibe` decodes all detectors together. This can be faster on some circuits, at the cost of more failures |
| `{"method": "sector_passing"}` | BP+OSD or BP+LSD decode X and Z checks in turn, as `Vibe` does |
| `{"max_iterations": 20}` | limit on the belief-propagation iterations |

Coming from ldpc 2, `SinterBpOsdDecoder(max_iter=20, bp_method="ms", ms_scaling_factor=0.625)` becomes

```python
DecoderSpec(
    name="ldpc_bp_osd",
    options={"max_iterations": 20, "check_update": "MinSum", "min_sum_normalization": 0.625},
)
```

Some defaults changed too; see [ldpc's migration guide](https://qec.codes/ldpc/guides/from_v2.html).

## Credits and citation

[ldpc](https://github.com/qec-codes/ldpc) 3 is by **Stergios Koutsioumpas, Holly Farler and Joschka Roffe**, under the MIT licence ([documentation](https://qec.codes/ldpc/)). ldpc 2 is by **Joschka Roffe** and [contributors](https://github.com/qec-codes/ldpc/graphs/contributors). EPIC also uses ldpc's linear algebra over GF(2) (`ldpc.mod2`) to build homological measurements.

Please cite the paper of each method you use, as the ldpc authors ask:

- **`ldpc_vibe`:** S. Koutsioumpas, T. Noszko, H. Sayginel, M. Webster and J. Roffe, "Colour codes reach surface code performance using Vibe decoding", arXiv:2508.15743 (2025). [doi:10.48550/arXiv.2508.15743](https://doi.org/10.48550/arXiv.2508.15743)
- **`ldpc_bp_lsd`:** T. Hillmann, L. Berent, A. O. Quintavalle, J. Eisert, R. Wille and J. Roffe, "Localized statistics decoding for quantum low-density parity-check codes", Nature Communications 16, 8214 (2025). [doi:10.1038/s41467-025-63214-7](https://doi.org/10.1038/s41467-025-63214-7)
- **`ldpc_bp_osd`:** J. Roffe, D. R. White, S. Burton and E. Campbell, "Decoding across the quantum low-density parity-check code landscape", Physical Review Research 2, 043423 (2020). [doi:10.1103/PhysRevResearch.2.043423](https://doi.org/10.1103/PhysRevResearch.2.043423)
- **BP+OSD on quantum codes, also:** P. Panteleev and G. Kalachev, "Degenerate quantum LDPC codes with good finite length performance", Quantum 5, 585 (2021). [doi:10.22331/q-2021-11-22-585](https://doi.org/10.22331/q-2021-11-22-585)
- **Sector passing, also:** N. Delfosse and J.-P. Tillich, "A decoding algorithm for CSS codes using the X/Z correlations", 2014 IEEE International Symposium on Information Theory, 1071-1075 (2014). [doi:10.1109/ISIT.2014.6874997](https://doi.org/10.1109/ISIT.2014.6874997)

```bibtex
@misc{koutsioumpas2025vibe,
  title         = {Colour codes reach surface code performance using Vibe decoding},
  author        = {Koutsioumpas, Stergios and Noszko, Tamas and Sayginel, Hasan and Webster, Mark and Roffe, Joschka},
  year          = {2025},
  eprint        = {2508.15743},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2508.15743}
}

@article{hillmann2025localized,
  title   = {Localized statistics decoding for quantum low-density parity-check codes},
  author  = {Hillmann, Timo and Berent, Lucas and Quintavalle, Armanda O. and Eisert, Jens and Wille, Robert and Roffe, Joschka},
  journal = {Nature Communications},
  volume  = {16},
  pages   = {8214},
  year    = {2025},
  doi     = {10.1038/s41467-025-63214-7}
}

@article{roffe2020decoding,
  title   = {Decoding across the quantum low-density parity-check code landscape},
  author  = {Roffe, Joschka and White, David R. and Burton, Simon and Campbell, Earl},
  journal = {Physical Review Research},
  volume  = {2},
  number  = {4},
  pages   = {043423},
  year    = {2020},
  doi     = {10.1103/PhysRevResearch.2.043423}
}
```
