"""Tests for the canvas chain builder (wildfire.baseline.rollout)."""

import h5py
import numpy as np

from wildfire.baseline.rollout import Chain, chain_data, evaluation_windows

WIN = 135
FIRE_A = "V5_2020_2020_00001"   # 4 samples, step 0 is a 5-cell FEDS placeholder
FIRE_B = "V5_2020_2020_00002"   # 3 samples, 3rd window jumps 60 rows


def test_chain_data_cuts_the_start_window(real_root):
    cd = chain_data(Chain(FIRE_B, 0, 3), real_root, real_root / "canvas")
    assert cd.raw.shape == (3, 12, WIN, WIN)
    assert cd.truth.shape == (3, WIN, WIN)

    # the first step is the npz sample's own window, channel-first
    X = np.load(real_root / "samples" / f"{FIRE_B}.npz")["X"]
    np.testing.assert_array_equal(cd.raw[0], X[0].transpose(2, 0, 1))
    # channel 0 is the fire state: the builder zeroes it after step 0 (inference
    # writes its own forecast there), so it must not leak the observed mask
    assert (cd.raw[1:, 0] == 0).all()

    # every step reads that same window (fire B's 3rd sample drifts 60 rows)
    u10 = cd.names.index("u10")
    assert np.allclose(cd.raw[2, u10], 6.0)          # canvas field at j = 2
    assert not np.isnan(cd.raw).any()

    # the truth is cumulative: burned land does not unburn
    for k in range(1, cd.truth.shape[0]):
        assert not (cd.truth[k - 1] & ~cd.truth[k]).any()
        assert cd.growth[k] >= 0

    # the seed is the canvas frame the chain starts on, at its own window
    r0, c0 = cd.frame
    with h5py.File(real_root / "canvas" / f"{FIRE_B}.nc") as f:
        seed = f["perimeter"][0, r0:r0 + WIN, c0:c0 + WIN] > 0.5
    assert np.array_equal(cd.start, seed)


def test_chain_data_holds_weather_after_the_horizon(real_root):
    cd = chain_data(Chain(FIRE_A, 0, 4), real_root, real_root / "canvas",
                    hold_weather_after_h=24)
    u10 = cd.names.index("u10")
    wn_u10 = cd.names.index("wn_u10")
    # 24 h = 2 steps: everything from step 2 on reads step 1's frozen weather
    assert (cd.raw[2:, u10] == cd.raw[1, u10]).all()
    assert (cd.raw[2:, wn_u10] == cd.raw[1, wn_u10]).all()
    # the steps inside the horizon still read their own weather
    assert not (cd.raw[1, u10] == cd.raw[0, u10]).all()


def test_evaluation_windows():
    def cuts(n):
        return [(c.start, c.length) for c in evaluation_windows(n, "F")]

    # 28 samples: two 12-step windows and a 4-step tail (exactly the floor)
    assert cuts(28) == [(0, 12), (12, 12), (24, 4)]
    # 26 samples: the 2-step tail is dropped
    assert cuts(26) == [(0, 12), (12, 12)]
