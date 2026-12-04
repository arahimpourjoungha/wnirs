"""Channel-by-channel functional connectivity."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from ..types import Hb
from ._stats import EPS, channel_labels, corr_matrix, round_half_away
from .ar import arfit, whiten
from .connectivity_methods import (ConditionOn, correlation_pvalues, default_pmax, long_and_short,
                                   partial_correlation, window_mask)


@dataclass
class Connectivity:
    """Correlation matrix of one recording.

    ``R`` is NaN on the diagonal and on excluded channels; ``Z`` is its Fisher
    transform with NaN kept NaN. ``mean_r`` is the mean off-diagonal r, a
    one-number summary of global coupling. ``P`` are two-sided p values of
    ``R`` and ``dfe`` the residual degrees of freedom behind them.
    ``condition_on`` is the conditioning set of a partial correlation (after
    any fallback), None otherwise.
    """
    R: np.ndarray
    Z: np.ndarray | None
    labels: np.ndarray
    layout: pd.DataFrame
    mean_r: float
    whitened: bool
    subject: str
    task: str
    P: np.ndarray | None = None
    dfe: np.ndarray | None = None
    method: str = "pearson"
    condition_on: str | None = None


def fisher_z(R: np.ndarray) -> np.ndarray:
    """Fisher z of a correlation matrix, leaving missing entries missing.

    Only the finite entries are clamped. Clamping with NaN-ignoring min and
    max would turn every excluded channel into atanh(1-eps) ~ 18.7 -- one
    constant for every missing pair. With most channels excluded the matrix
    would collapse to that constant and reliability would score it 1.00, a
    perfect result manufactured from missing data.
    """
    Z = np.full(R.shape, np.nan)
    ok = np.isfinite(R)
    Z[ok] = np.arctanh(np.clip(R[ok], -1 + EPS, 1 - EPS))
    return Z


def connectivity(hb: Hb, *, chromophore: Literal["hbo", "hbr"] = "hbo",
                 method: Literal["pearson", "spearman", "partial"] | None = None,
                 kind: Literal["pearson", "spearman"] | None = None, whiten_ar: bool = True,
                 window: tuple[float, float] | None = None, fisher: bool = True,
                 show_short: bool = False, condition_on: ConditionOn = "short", robust: bool = True,
                 pca_var: float | None = 0.9, pmax: int | None = None) -> Connectivity:
    """Functional connectivity between channels of one recording.

    Motion and systemic physiology inflate fNIRS connectivity badly. With
    ``method='pearson'`` or ``'spearman'`` run this on data that has been
    through short-separation regression and read the absolute values with
    caution: differences between conditions or groups are far more
    trustworthy than the raw numbers. ``method='partial'`` corrects for
    physiology and motion itself (robust prewhitened partial correlation,
    Lanka, Bortfeld & Huppert 2022; see
    :func:`~wnirs.analysis.connectivity_methods.partial_correlation`) and
    gives p values that hold their nominal false-positive rate.

    Parameters
    ----------
    hb : Hb
        Preprocessed recording, already band-passed (filter it with
        :mod:`wnirs.preproc` first if a different band is wanted). For
        ``'partial'`` with short channels in the conditioning set, do not
        regress the short channels out beforehand.
    chromophore : {'hbo', 'hbr'}
    method : {'pearson', 'spearman', 'partial'}
        Default ``'pearson'``.
    kind : {'pearson', 'spearman'}, optional
        Former name of ``method``, still accepted.
    whiten_ar : bool
        Prewhiten each channel with its own AR model before correlating.
        Two channels sharing nothing but a slow drift correlate strongly,
        because autocorrelated series have far fewer independent samples than
        they appear to. Whitening removes the shared predictability and leaves
        co-fluctuation; it is what ``nirs.sFC.ar_corr`` does, and unwhitened
        matrices are inflated throughout. The order is chosen by BIC up to
        ``pmax``.
    window : (t1, t2), optional
        Seconds from the start of the recording to restrict to, e.g. a rest
        period.
    fisher : bool
        Also return Fisher z.
    show_short : bool
        Include short channels (Pearson / Spearman only). They share scalp
        signal with everything and inflate the whole matrix if left in.
    condition_on : {'short', 'long', 'both'}
        ``'partial'`` only: what to partial out. Falls back to ``'long'`` with
        a warning when no short channel is usable.
    robust : bool
        ``'partial'`` only: down-weight motion with bisquare weights.
    pca_var : float or None
        ``'partial'`` only: reduce the conditioning set to the principal
        components explaining this fraction of its variance.
    pmax : int, optional
        Largest AR order for prewhitening. Defaults to 4 s of samples for
        Pearson / Spearman (the GLM's rule) and 8 s for ``'partial'``
        (Lanka et al. 2022).

    Returns
    -------
    Connectivity
        ``P`` holds two-sided p values and ``dfe`` the residual degrees of
        freedom behind them (n - 1 for Pearson / Spearman, effective n minus
        conditioning regressors minus 1 for ``'partial'``).
    """
    if method is not None and kind is not None and method != kind:
        raise ValueError(f"method={method!r} and kind={kind!r} disagree; pass only method.")
    method = (method or kind or "pearson").lower()
    if method == "partial":
        if show_short:
            raise ValueError("Partial correlation is between long channels; short channels are the "
                             "conditioning set and cannot be shown.")
        Y, S, layout = long_and_short(hb, chromophore, window)
        if not whiten_ar:
            pmax = 0
        res = partial_correlation(Y, S, pmax=default_pmax(hb.fs) if pmax is None else pmax,
                                  condition_on=condition_on, robust=robust, pca_var=pca_var)
        R, P, dfe, used = res.R, res.P, res.dfe, res.condition_on
    else:
        X = getattr(hb, chromophore.lower())
        keep = np.ones(X.shape[1], bool) if show_short else hb.layout["Type"].to_numpy() == 1
        X = X[window_mask(hb, window)][:, keep]
        layout = hb.layout.loc[keep].reset_index(drop=True)
        if whiten_ar:
            X = whiten_columns(X, hb.fs, pmax)
        R = corr_matrix(X, method)
        M = np.isfinite(X).astype(float)
        dfe = M.T @ M - 1.0
        used = None
    np.fill_diagonal(R, np.nan)          # so the diagonal does not set the scale
    np.fill_diagonal(dfe, np.nan)
    if method != "partial":
        P = correlation_pvalues(R, dfe)
    return Connectivity(R=R, Z=fisher_z(R) if fisher else None, labels=channel_labels(layout), layout=layout,
                        mean_r=float(np.nanmean(R)) if np.isfinite(R).any() else np.nan,
                        whitened=whiten_ar, subject=hb.subject, task=hb.task, P=P, dfe=dfe, method=method,
                        condition_on=used)


def whiten_columns(X: np.ndarray, fs: float, pmax: int | None = None) -> np.ndarray:
    """Remove each channel's own autocorrelation before correlating.

    The filter start-up depends on assumed zeros before the recording, so
    those samples are not measurements and are set to NaN. ``pmax`` defaults
    to 4 s of samples.
    """
    Y = X.copy()
    pmax = max(1, round_half_away(4 * fs)) if pmax is None else pmax
    idx = np.arange(X.shape[0])
    for c in range(X.shape[1]):
        v = X[:, c]
        ok = np.isfinite(v)
        if ok.sum() < 20:
            continue
        if not ok.all():
            v = interp1d(idx[ok], v[ok], fill_value="extrapolate")(idx)
        a = arfit(v, pmax)[0]
        if a.size < 2:
            continue
        w = whiten(a, v)
        w[: a.size] = np.nan
        Y[:, c] = w
    return Y
