"""Physiology-corrected connectivity: partial correlation and multivariate Granger causality.

Every test runs on simulated resting state with a known truth: AR(5) brain
noise, a global scalp signal that every channel sees with its own weight,
optional shared motion spikes, and planted zero-lag and lagged connections.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from synthetic import resting_state_recording
from wnirs.analysis import connectivity, granger, partial_correlation

ALPHA = 0.05
SEEDS = range(6)


def null_edges(P: np.ndarray, planted: tuple = ()) -> np.ndarray:
    """Upper-triangle p values, leaving out planted pairs."""
    keep = np.triu(np.ones(P.shape, bool), 1)
    for a, b in planted:
        keep[a, b] = keep[b, a] = False
    return P[keep]


def false_positive_rate(recordings, planted: tuple = (), **kw) -> float:
    p = np.concatenate([null_edges(connectivity(hb, **kw).P, planted) for hb in recordings])
    return float(np.mean(p < ALPHA))


@pytest.fixture(scope="module")
def null_recordings():
    return [resting_state_recording(seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def motion_recordings():
    return [resting_state_recording(seed, motion=8) for seed in SEEDS]


def test_global_signal_inflates_pearson_but_not_partial(null_recordings):
    """No true coupling, only shared physiology: Pearson flags nearly every edge, partial-on-short ~5%."""
    assert false_positive_rate(null_recordings) > 0.5
    assert false_positive_rate(null_recordings, method="partial", robust=False) <= 0.08
    assert false_positive_rate(null_recordings, method="partial") <= 0.08


def test_motion_inflates_least_squares_but_not_robust(motion_recordings):
    assert false_positive_rate(motion_recordings, method="partial", robust=False) > 0.3
    assert false_positive_rate(motion_recordings, method="partial") <= 0.08


def test_zero_lag_connections_are_detected():
    planted = ((0, 1), (2, 3), (4, 5))
    hits, recs = [], []
    for seed in SEEDS:
        hb = resting_state_recording(seed, zero_lag=planted, motion=4)
        C = connectivity(hb, method="partial")
        hits += [C.P[a, b] < ALPHA and C.R[a, b] > 0 for a, b in planted]
        recs.append(hb)
    assert np.mean(hits) >= 0.9
    assert false_positive_rate(recs, planted, method="partial") <= 0.08


def test_partial_result_shape_and_degrees_of_freedom(null_recordings):
    hb = null_recordings[0]
    C = connectivity(hb, method="partial", robust=False)
    n_long = 12
    T = hb.time.size - round(8 * hb.fs)
    assert C.R.shape == C.P.shape == C.dfe.shape == (n_long, n_long)
    assert np.all(np.isnan(np.diag(C.R))) and np.allclose(C.R, C.R.T, equal_nan=True)
    # least squares: every sample counts fully; one PC of the shorts carries the global signal
    off = ~np.eye(n_long, dtype=bool)
    assert np.allclose(C.dfe[off], T - 1 - 1)
    assert C.method == "partial" and C.condition_on == "short"
    robust = connectivity(hb, method="partial")
    assert np.all(robust.dfe[off] <= T - 2) and np.all(robust.dfe[off] > 0.8 * T)


def test_unusable_channel_is_missing():
    hb = resting_state_recording(0, duration=200)
    hb.channel_status[3] = "missing"
    C = connectivity(hb, method="partial", robust=False)
    assert np.isnan(C.R[3]).all() and np.isnan(C.R[:, 3]).all() and np.isnan(C.P[3]).all()
    assert np.isfinite(C.R[0, 1])


@pytest.mark.parametrize("make", [
    lambda: resting_state_recording(0, duration=200, n_long=6, n_short=0),
    lambda: _with_dark_shorts(resting_state_recording(0, duration=200, n_long=6, n_short=2)),
])
def test_falls_back_to_long_without_short_channels(make):
    hb = make()
    with pytest.warns(UserWarning, match="no usable short-separation"):
        C = connectivity(hb, method="partial", robust=False)
    assert C.condition_on == "long" and np.isfinite(C.R[0, 1])
    with pytest.warns(UserWarning, match="no usable short-separation"):
        assert granger(hb, robust=False).condition_on == "long"


def _with_dark_shorts(hb):
    hb.channel_status[hb.layout["Type"].to_numpy() == 2] = "dark"
    return hb


def test_condition_sets_and_pca_options_run():
    hb = resting_state_recording(1, duration=200, n_long=6, n_short=3)
    for kw in (dict(condition_on="long"), dict(condition_on="both"), dict(pca_var=None)):
        C = connectivity(hb, method="partial", robust=False, **kw)
        assert np.isfinite(C.R[np.triu_indices(6, 1)]).all()
    both = connectivity(hb, method="partial", robust=False, condition_on="both", pca_var=None)
    assert np.allclose(both.dfe[0, 1], hb.time.size - round(8 * hb.fs) - (4 + 3) - 1)
    with pytest.raises(ValueError, match="condition_on"):
        connectivity(hb, method="partial", condition_on="global")
    with pytest.raises(ValueError, match="long channels"):
        connectivity(hb, method="partial", show_short=True)


def test_array_entry_point_matches_recording_entry_point():
    hb = resting_state_recording(2, duration=200, n_long=5, n_short=2)
    res = partial_correlation(hb.hbo[:, :5], hb.hbo[:, 5:], pmax=32, robust=False)
    C = connectivity(hb, method="partial", robust=False)
    assert np.allclose(res.R, C.R, equal_nan=True) and np.allclose(res.P, C.P, equal_nan=True)


# ---------------------------------------------------------------------------
# Pearson / Spearman: unchanged values, new p values
# ---------------------------------------------------------------------------
def test_pearson_p_values_match_scipy():
    hb = resting_state_recording(3, duration=120, n_long=4, n_short=1)
    C = connectivity(hb, whiten_ar=False)
    r, p = stats.pearsonr(hb.hbo[:, 0], hb.hbo[:, 2])
    assert C.R[0, 2] == pytest.approx(r) and C.P[0, 2] == pytest.approx(p)
    assert C.dfe[0, 2] == hb.time.size - 1


def test_kind_is_still_accepted():
    hb = resting_state_recording(3, duration=120, n_long=4, n_short=1)
    assert np.allclose(connectivity(hb, kind="spearman").R, connectivity(hb, method="spearman").R, equal_nan=True)
    with pytest.raises(ValueError, match="disagree"):
        connectivity(hb, kind="spearman", method="pearson")


# ---------------------------------------------------------------------------
# Granger causality
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def coupled_recordings():
    """Channel 7 drives channel 6 one sample later; channels 0 and 1 are coupled at lag 0."""
    return [resting_state_recording(seed, n_long=8, n_short=3, zero_lag=((0, 1),), lagged=((6, 7, 1),),
                                    coupling=0.8, motion=3) for seed in range(4)]


def test_mvgc_finds_lagged_edge_in_the_right_direction(coupled_recordings):
    for hb in coupled_recordings:
        g = granger(hb)
        assert g.P[6, 7] < 1e-3                        # [target, source]: 7 -> 6
        assert g.P[7, 6] > 1e-3
        assert g.G[6, 7] > 5 * np.nanmedian(g.G)
        assert g.df1 == 1 and np.isnan(np.diag(g.G)).all()


def test_modified_mvgc_captures_zero_lag_coupling(coupled_recordings):
    plain = [granger(hb) for hb in coupled_recordings]
    modified = [granger(hb, zero_lag=True) for hb in coupled_recordings]
    assert all(g.P[0, 1] > 1e-3 and g.P[1, 0] > 1e-3 for g in plain)
    assert all(g.P[0, 1] < 1e-6 and g.P[1, 0] < 1e-6 for g in modified)
    assert all(g.P[6, 7] < 1e-3 for g in modified)
    assert modified[0].df1 == 2


def _granger_null_rate(recordings, **kw) -> float:
    planted = {(0, 1), (1, 0), (6, 7), (7, 6)}
    p = []
    for hb in recordings:
        P = granger(hb, **kw).P
        p += [P[i, j] for i in range(8) for j in range(8) if i != j and (i, j) not in planted]
    return float(np.mean(np.array(p) < ALPHA))


def test_mvgc_null_edges_hold_their_rate(coupled_recordings):
    """With motion, robust MVGC stays near 5% while least squares does not."""
    assert _granger_null_rate(coupled_recordings) <= 0.08
    assert _granger_null_rate(coupled_recordings, zero_lag=True) <= 0.08
    assert _granger_null_rate(coupled_recordings, robust=False) > 0.3
    clean = [resting_state_recording(seed, n_long=8, n_short=3, zero_lag=((0, 1),), lagged=((6, 7, 1),),
                                     coupling=0.8) for seed in range(4)]
    assert _granger_null_rate(clean, robust=False) <= 0.08
