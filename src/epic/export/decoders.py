# AI-generated with Claude Code; supervised and reviewed by Lenny Del Zio.
"""The decoders of ldpc (version 3 or later), built from a :class:`DecoderSpec`.

``Vibe`` runs several belief-propagation decoders on each shot and keeps the
likeliest correction [1]. It decodes the X and Z checks in turn, which needs to
know the type of each detector. EPIC's detectors do not state it, so sinter's
detector error model does not tell: given only that, ``Vibe`` falls back to
decoding all detectors together, which fails more often. The decoders built here
get the circuit too.

The decoders are the work of the authors of ldpc (https://github.com/qec-codes/ldpc):
S. Koutsioumpas, H. Farler and J. Roffe. docs/decoders.md lists the papers to cite.

[1] S. Koutsioumpas, T. Noszko, H. Sayginel, M. Webster and J. Roffe, "Colour codes
reach surface code performance using Vibe decoding", arXiv:2508.15743 (2025),
doi:10.48550/arXiv.2508.15743.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .spec import DecoderSpec

if TYPE_CHECKING:
    import sinter
    import stim

# sinter name -> class of ldpc
LDPC_DECODERS = {
    "ldpc_vibe": "Vibe",
    "ldpc_bp_osd": "BpOsdDecoder",
    "ldpc_bp_lsd": "BpLsdDecoder",
}


def ldpc_decoder(spec: DecoderSpec, circuit: "stim.Circuit") -> "sinter.Decoder":
    """The decoder ``spec`` names, with ``spec.options`` as its keywords.

    ``circuit`` only gives the type of each detector, so a noiseless one works for
    every noise rate.
    """
    try:
        import ldpc
        from ldpc.sinter_decoder import SinterDecoder
    except ImportError as error:
        raise ImportError(
            f"The decoder {spec.name!r} needs ldpc >= 3 (uv sync --extra ldpc3)."
        ) from error

    options = dict(spec.options)
    # Vibe splits X and Z by default, the others on request. ldpc refuses a circuit
    # when all detectors are decoded together (method="full").
    default = "sector_passing" if spec.name == "ldpc_vibe" else "full"
    if options.get("method", default) == "sector_passing":
        options["circuit"] = circuit
    return SinterDecoder(getattr(ldpc, LDPC_DECODERS[spec.name]), **options)
