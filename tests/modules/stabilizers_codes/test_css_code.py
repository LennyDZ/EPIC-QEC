"""Codes built from matrices warn, without failing, about badly paired logical operators."""

import warnings

import numpy as np
import pytest

from debug.warnings import UnpairedLogicalOperatorsWarning
from epic import (
    CSSCode,
    RepetitionCode,
    RotatedSurfaceCode,
    ToricCode,
    UnrotatedSurfaceCode,
)


def _four_two_two(z_logicals):
    checks = np.ones((1, 4), dtype=np.uint8)
    x_logicals = [[1, 1, 0, 0], [1, 0, 1, 0]]
    return CSSCode.from_css_pcm(
        "[[4,2,2]]", checks, checks, list(zip(x_logicals, z_logicals))
    )


def test_paired_logical_operators_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _four_two_two([[1, 0, 1, 0], [1, 1, 0, 0]])
        for code in (
            RepetitionCode,
            RotatedSurfaceCode,
            ToricCode,
            UnrotatedSurfaceCode,
        ):
            code.from_distance(3)


def test_unpaired_logical_operators_warn_and_code_is_still_built():
    problems = (
        "X_0 and Z_0 commute; X_0 and Z_1 anticommute; "
        "X_1 and Z_0 anticommute; X_1 and Z_1 commute"
    )
    with pytest.warns(UnpairedLogicalOperatorsWarning, match=problems):
        code = _four_two_two([[1, 1, 0, 0], [1, 0, 1, 0]])
    assert (code.n, code.k, code.d) == (4, 2, 2)
