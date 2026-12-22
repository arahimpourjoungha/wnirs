"""ICC of k-session averages for a single session measure (one element)."""
import numpy as np

from wnirs.analysis.reliability import icc_curve


def test_icc_curve_accepts_one_element_and_follows_spearman_brown():
    rng = np.random.default_rng(3)
    n_sub, n_ses, sd_b, sd_w = 60, 40, 1.0, 2.0
    subject = np.repeat(np.arange(n_sub).astype(str), n_ses)
    task = np.full(subject.size, "all")
    V = (np.repeat(rng.normal(0, sd_b, n_sub), n_ses) + rng.normal(0, sd_w, subject.size))[None, :]
    out = icc_curve(V, subject, task, max_sessions=16, n_rep=40, rng=1)
    assert list(out.nSessions) == list(range(1, 17))
    expected = sd_b**2 / (sd_b**2 + sd_w**2 / out.nSessions.to_numpy())
    assert np.all(np.abs(out.ICC.to_numpy() - expected) < 0.08)
    assert out.ICC.iloc[-1] > out.ICC.iloc[0]
