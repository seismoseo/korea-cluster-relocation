"""Focal mechanisms use first-motion polarities only by default (2026-12-05).

PhaseNet+ (EQNet) reports a pick's amplitude as the peak of a window that runs 10 s past the pick and is not cut at
the S arrival, so for S-P under 10 s the "P amplitude" is the S peak and the S/P ratio is 1 by construction. Fed to
SKHASH, these ratios pulled solutions away from the polarities and inflated the quality grades.
"""
import dataclasses

from pipeline.config import ClusterConfig


def test_sp_ratios_are_off_by_default():
    field = {f.name: f for f in dataclasses.fields(ClusterConfig)}["fm_use_sp_ratio"]
    assert field.default is False
