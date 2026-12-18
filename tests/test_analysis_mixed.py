"""fit_mixed against lme4 on a design where the search can stall on a variance boundary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from wnirs.analysis.mixed import RandomTerm, fit_mixed

FIXTURE = Path(__file__).parent / "fixtures" / "mixed_boundary.csv"
# lme4::lmer(y ~ x1 + x2 + (1 + x1 + x2 | person), REML = TRUE), best of bobyqa,
# Nelder_Mead and nloptwrap (lme4 1.1, R 4.6).
LME4_REML_LOGLIK = -1178.2323


def test_correlated_slopes_reach_lme4_optimum():
    d = pd.read_csv(FIXTURE)
    W = np.column_stack([np.ones(len(d)), d.x1, d.x2])
    codes, q = d.person.to_numpy(), 3
    rows = np.repeat(np.arange(len(d)), q)
    cols = (codes[:, None] * q + np.arange(q)).ravel()
    Z = sparse.csr_matrix((W.ravel(), (rows, cols)), shape=(len(d), (codes.max() + 1) * q))
    fit = fit_mixed(d.y.to_numpy(), W, [RandomTerm("person", Z, q)], method="reml")
    # Before restarting from the boundary, the search stopped 0.54 log-likelihood units short.
    assert fit.loglik > LME4_REML_LOGLIK - 1e-3
