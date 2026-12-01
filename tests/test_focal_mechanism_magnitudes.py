"""SKHASH's catalog file never carries an empty magnitude: SKHASH would refuse the whole run."""
import numpy as np

from pipeline.core.focal_mechanism import skhash_magnitudes


def test_blank_and_missing_magnitudes_get_the_placeholder():
    cusp2eid = {200001: "20260624151040", 200002: "20260625052752", 200003: "20260626000000"}
    cat_mag = {"20260624151040": 5.59, "20260625052752": float("nan")}        # a ComCat row without a magnitude
    mags, no_mag = skhash_magnitudes([200001, 200002, 200003, 200004], cusp2eid, cat_mag)
    assert mags == [5.59, 0.0, 0.0, 0.0]
    assert no_mag == ["20260625052752", "20260626000000", 200004]
    assert np.isfinite(mags).all()


def test_complete_catalog_is_unchanged():
    mags, no_mag = skhash_magnitudes(np.array([1, 2]), {1: "a", 2: "b"}, {"a": 1.2, "b": 0.0})
    assert mags == [1.2, 0.0] and no_mag == []
