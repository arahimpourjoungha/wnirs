"""Connectivity corrected for autocorrelation, global physiology and motion.

Resting-state fNIRS correlations are biased in three separate ways
(Lanka, Bortfeld & Huppert 2022):

* **Serial autocorrelation.** Slow haemodynamics make neighbouring samples
  nearly redundant, so a correlation computed as if every sample were
  independent has a null distribution far wider than the textbook one. The
  estimators here therefore work on prewhitened series: each channel is
  filtered by an autoregressive model of its own noise, so that what is left
  is the part its own past could not predict.
* **Global physiology.** Cardiac, respiratory and blood-pressure (Mayer)
  oscillations reach every channel through the scalp, so all channels
  co-fluctuate whether or not the cortex beneath them is coupled.
  Prewhitening does not remove this: it is shared *instantaneously*. It is
  removed by partialling out a conditioning set that sees the physiology
  but not the coupling of interest -- the short-separation channels, the
  other long channels, or both.
* **Motion.** A head movement is a brief, large, shared transient. A few
  such samples can dominate a least-squares estimate, so each estimator
  can down-weight them with Tukey's bisquare.

Two estimators follow that recipe:

:func:`partial_correlation`
    Zero-lag (undirected) coupling between long channels.
:func:`granger_causality`
    Directed, lagged coupling between long channels (multivariate Granger
    causality, Geweke 1982; Barnett & Seth 2014), optionally *modified* to
    also count instantaneous coupling that the conditioning set does not
    explain.

The conditioning set is removed by regression with AR errors: the target
channel and its regressors are whitened with the *same* filter, fitted to
the target's residual (Barker, Aarabi & Huppert 2013), rather than each
series being whitened by its own model before the regression. Two channels
whose AR models differ carry the scalp signal through different filters, so
after separate whitening their physiological components no longer match
sample for sample and a lag-0 regression leaves part of the physiology in
-- enough, in the tests, to push the false-positive rate of a short-channel
partial correlation from 5% to well over 50%. Whitening both sides of the
regression with one filter is what keeps the regression exact.

References
----------
Lanka P, Bortfeld H, Huppert TJ (2022). Correction of global physiology in
resting-state functional near-infrared spectroscopy. *Neurophotonics* 9(3),
035003. doi:10.1117/1.NPh.9.3.035003

Barker JW, Aarabi A, Huppert TJ (2013). Autoregressive model based algorithm
for correcting motion and serially correlated errors in fNIRS. *Biomed Opt
Express* 4(8), 1366-1379.

Geweke J (1982). Measurement of linear dependence and feedback between
multiple time series. *J Am Stat Assoc* 77, 304-313.

Barnett L, Seth AK (2014). The MVGC multivariate Granger causality toolbox.
*J Neurosci Methods* 223, 50-68.

Holland PW, Welsch RE (1977). Robust regression using iteratively reweighted
least-squares. *Commun Stat Theory Methods* 6, 813-827.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from ..types import Hb
from ._stats import EPS, channel_labels, round_half_away, t_pvalue
from .ar import arfit, whiten
from .robust import BISQUARE_TUNE, bisquare, robust_fit

ConditionOn = Literal["short", "long", "both"]
Criterion = Literal["bic", "aic"]

#: Fewest finite samples a channel needs before it is modelled at all.
MIN_SAMPLES = 20


@dataclass
class PartialCorrelation:
    """Result of :func:`partial_correlation` on the long channels.

    ``R``, ``P``, ``dfe`` and ``n_regressors`` are (L, L), NaN on the
    diagonal and on excluded channels. ``dfe`` is the effective residual
    degrees of freedom of each pair (summed sample weights minus the
    conditioning regressors minus the intercept); ``P`` is two-sided from a
    t on ``dfe - 1`` degrees of freedom. ``n_regressors`` is the size of the
    conditioning set after PCA. ``condition_on`` is the set used, which
    differs from the one requested after a fallback.
    """
    R: np.ndarray
    P: np.ndarray
    dfe: np.ndarray
    n_regressors: np.ndarray
    condition_on: str


@dataclass
class Granger:
    """Multivariate Granger causality between the long channels of one recording.

    All matrices are directed and indexed ``[target, source]``:
    ``G[i, j]`` measures how much channel j's past (and, when ``zero_lag``
    is True, present) improves the prediction of channel i beyond the
    conditioning set -- the effect j -> i. Rows are effects, columns causes,
    the same convention as a VAR coefficient matrix. The diagonal and
    excluded channels are NaN.

    ``G`` is Geweke's log ratio of restricted to unrestricted residual sums
    of squares; ``F`` and ``P`` the nested-model F test on ``df1`` and
    ``df2[i, j]`` degrees of freedom.
    """
    G: np.ndarray
    F: np.ndarray
    P: np.ndarray
    df1: int
    df2: np.ndarray
    labels: np.ndarray
    layout: pd.DataFrame
    condition_on: str
    zero_lag: bool
    robust: bool
    subject: str
    task: str


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def default_pmax(fs: float) -> int:
    """Largest AR order considered: 8 s of samples (Lanka et al. 2022).

    Haemodynamic and systemic fluctuations are autocorrelated over several
    seconds, so the whitening model has to be allowed to look that far back.
    BIC then picks the order actually used, which is usually much lower.
    """
    return max(1, round_half_away(8 * fs))


def fill_columns(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centred copy of X with interior gaps interpolated.

    Returns the filled array (NaN columns where fewer than ``MIN_SAMPLES``
    samples are finite or the channel is flat) and the mask of usable columns.
    """
    X = np.asarray(X, float)
    T, C = X.shape
    out = np.full((T, C), np.nan)
    idx = np.arange(T)
    for c in range(C):
        v = X[:, c]
        ok = np.isfinite(v)
        if ok.sum() < MIN_SAMPLES:
            continue
        if not ok.all():
            v = np.interp(idx, idx[ok], v[ok])
        if np.ptp(v) > 0:
            out[:, c] = v - v.mean()
    return out, np.all(np.isfinite(out), axis=0)


def innovations(X: np.ndarray, pmax: int, criterion: Criterion = "bic") -> np.ndarray:
    """AR innovations of every column, on a common time base.

    Each column gets its own AR model (order chosen by ``criterion`` up to
    ``pmax``, see :func:`~wnirs.analysis.ar.arfit`) because channels differ in
    how much slow physiology they carry. The first ``pmax`` samples are
    dropped for every column, not only the first ``order`` of each, so that
    rows stay aligned across channels: they depend on the zeros the filter
    assumes before the recording and are not measurements.

    Parameters
    ----------
    X : (T, C) array
        Interior gaps are interpolated.
    pmax : int
    criterion : {'bic', 'aic'}

    Returns
    -------
    (T - pmax, C) array
        NaN columns for channels with too few samples.
    """
    Xf, ok = fill_columns(X)
    E = np.full_like(Xf, np.nan)
    for c in np.flatnonzero(ok):
        E[:, c] = whiten(arfit(Xf[:, c], pmax, criterion)[0], Xf[:, c])
    return E[min(int(pmax), E.shape[0]):]


def motion_weights(E: np.ndarray, tune: float = BISQUARE_TUNE) -> np.ndarray:
    """Joint per-sample weights that down-weight motion-corrupted time points.

    Motion moves the optodes against the scalp, so it shows up on many
    channels at once as a burst nothing in their past predicted -- a large
    innovation everywhere at the same time. Each channel's innovations are
    standardised with a robust (median / MAD) scale, so a spike cannot
    stretch its own yardstick, and the across-channel root-mean-square of
    that z-score is the per-sample outlyingness. Samples whose outlyingness
    is unusually *high* are down-weighted with Tukey's bisquare (Lanka et al.
    2022); unusually quiet samples are not, since low variance is no evidence
    of an artefact.

    Parameters
    ----------
    E : (n, C) array
        Innovations; columns must be finite.
    tune : float
        Bisquare tuning constant, in units of the robust scale of the
        outlyingness.

    Returns
    -------
    (n,) array in [0, 1]
    """
    Z = E - np.median(E, axis=0)
    scale = np.median(np.abs(Z), axis=0) / 0.6745
    scale[scale <= 0] = 1.0
    return upper_tail_weights(np.sqrt(np.mean((Z / scale) ** 2, axis=1)), tune)


def upper_tail_weights(d: np.ndarray, tune: float = BISQUARE_TUNE) -> np.ndarray:
    """Bisquare weight on how far each ``d`` sits *above* the median, in MAD units."""
    med = np.median(d)
    s = np.median(np.abs(d - med)) / 0.6745
    if not s > 0:
        return np.ones(d.size)
    return bisquare(np.maximum(d - med, 0.0) / (tune * s))


def principal_components(Z: np.ndarray, w: np.ndarray, var: float | None, rows: slice = slice(None)) -> np.ndarray:
    """Scores of the fewest principal components explaining ``var`` of ``Z``.

    The conditioning set is highly collinear -- every short channel sees
    nearly the same scalp physiology -- so regressing on all of it spends
    degrees of freedom on noise. Keeping the leading components that
    explain e.g. 90% of its variance retains the shared physiology and
    discards the rest (Lanka et al. 2022). The components are estimated on
    ``rows`` with weights ``w`` (so motion samples do not define them) and
    scored on every row.
    """
    if var is None or Z.shape[1] == 0:
        return Z
    Zr = Z[rows]
    Zc = Z - (w @ Zr) / w.sum()
    _, S, Vt = np.linalg.svd(Zc[rows] * np.sqrt(w)[:, None], full_matrices=False)
    energy = S**2
    if energy.sum() <= 0:
        return Zc[:, :0]
    k = min(int(np.searchsorted(np.cumsum(energy) / energy.sum(), var)) + 1, S.size)
    return Zc @ Vt[:k].T


def _robust_weights(X: np.ndarray, y: np.ndarray, w: np.ndarray, tune: float) -> np.ndarray:
    """Bisquare IRLS weights of y on X under prior weights w (zero-weight rows left out)."""
    keep = w > 0
    sw = np.sqrt(w[keep])
    out = np.zeros(y.size)
    out[keep] = robust_fit(X[keep] * sw[:, None], y[keep] * sw, tune).w
    return out


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares coefficients and residuals of y on X."""
    sw = np.sqrt(w)
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return b, y - X @ b


def ar_regression(y: np.ndarray, X: np.ndarray, w: np.ndarray, *, pmax: int, start: int, robust: bool,
                  criterion: Criterion = "bic", tune: float = BISQUARE_TUNE,
                  max_iter: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regression with AR errors: the whitening filter and the sample weights.

    Alternates an AR fit to the current residual with a (robust) refit of
    the whitened model, as AR-IRLS does (Barker, Aarabi & Huppert 2013),
    until the coefficients settle. Whitening y and X with the same filter
    keeps the regression exact while making the residual white, which is
    what the downstream correlation or F test assumes.

    Parameters
    ----------
    y : (T,) array
    X : (T, p) array
        Design including the intercept.
    w : (T - start,) array
        Prior (motion) weights for the rows used.
    pmax : int
        Largest AR order.
    start : int
        Rows before ``start`` are dropped after filtering (at least ``pmax``).
    robust : bool
        Combine the prior weights with bisquare weights of the whitened fit.

    Returns
    -------
    a : array
        Whitening filter ``[1, -phi_1, ..., -phi_p]``.
    v : (T - start,) array
        Final sample weights.
    resid : (T - start,) array
        Whitened residual.
    """
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    v = w
    for _ in range(max_iter):
        # Additive outliers bias AR coefficients towards zero and leave the
        # residual under-whitened, so the AR model is fitted to the residual
        # with rejected samples shrunk by their weight.
        a = arfit((y - X @ b)[start:] * v, pmax, criterion)[0]
        yw, Xw = whiten(a, y)[start:], whiten(a, X)[start:]
        v = np.minimum(w, _robust_weights(Xw, yw, w, tune)) if robust else w
        b_new, resid = _wls(Xw, yw, v)
        done = np.linalg.norm(b_new - b) <= 1e-3 * max(np.linalg.norm(b), EPS)
        b = b_new
        if done:
            break
    return a, v, resid


def _weighted_corr(a: np.ndarray, b: np.ndarray, v: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Weighted Pearson r and the weighted z-scores of a and b."""
    s = v.sum()
    da = a - (v @ a) / s
    db = b - (v @ b) / s
    saa, sbb = v @ (da * da), v @ (db * db)
    if saa <= 0 or sbb <= 0:
        return np.nan, da, db
    r = float(np.clip(v @ (da * db) / np.sqrt(saa * sbb), -1.0, 1.0))
    return r, da / np.sqrt(saa / s), db / np.sqrt(sbb / s)


def robust_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray, tune: float = BISQUARE_TUNE,
                max_iter: int = 10) -> tuple[float, np.ndarray]:
    """Bisquare M-estimate of a correlation, starting from prior weights w.

    A residual motion artefact that survives regression is a point far from
    the bulk of the joint (a, b) cloud. Its distance is the Mahalanobis
    distance under the current correlation -- not the distance from the
    origin -- so strongly coupled pairs are not penalised for being coupled.
    Samples with unusually large distance are down-weighted and r is
    re-estimated until the weights settle (iteratively reweighted
    estimation; Holland & Welsch 1977). Weights never exceed the prior.

    Returns
    -------
    r : float
    v : (n,) array
        Final sample weights.
    """
    v = w
    r = np.nan
    for _ in range(max_iter):
        r, za, zb = _weighted_corr(a, b, v)
        if not np.isfinite(r):
            break
        d2 = (za * za - 2 * r * za * zb + zb * zb) / max(1.0 - r * r, EPS)
        v_new = np.minimum(w, upper_tail_weights(np.sqrt(np.maximum(d2, 0.0)), tune))
        done = np.max(np.abs(v_new - v)) < 1e-6
        v = v_new
        if done:
            break
    return r, v


def correlation_pvalues(R: np.ndarray, dfe: np.ndarray) -> np.ndarray:
    """Two-sided p of (partial) correlations from t on ``dfe - 1`` degrees of freedom.

    ``dfe`` counts the residual degrees of freedom after the intercept and
    the k conditioning regressors (n - k - 1); the correlation spends one
    more, giving the familiar n - k - 2.
    """
    df = dfe - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        t = R * np.sqrt(df / np.maximum(1.0 - R**2, EPS))
        return np.where(np.isfinite(R) & (df > 0), t_pvalue(t, np.maximum(df, 1)), np.nan)


def _prepare(Y: np.ndarray, S: np.ndarray | None, pmax: int, robust: bool, criterion: Criterion,
             tune: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filled long and short channels, the valid-long mask and the motion weights.

    Returns the long channels (T, L) centred with gaps filled and NaN
    columns for excluded channels, the usable short channels (T, Ns'), the
    mask of valid long channels and the motion weights of rows ``pmax:``
    (ones when not ``robust``).
    """
    Y = np.asarray(Y, float)
    S = np.empty((Y.shape[0], 0)) if S is None else np.asarray(S, float)
    L = Y.shape[1]
    X, ok = fill_columns(np.column_stack([Y, S]))
    if robust:
        E = innovations(X[:, ok], pmax, criterion)
        w = motion_weights(E, tune)
    else:
        w = np.ones(X.shape[0] - pmax)
    return X[:, :L], X[:, L:][:, ok[L:]], ok[:L], w


def _resolve_condition(condition_on: str, n_short: int) -> str:
    if condition_on not in ("short", "long", "both"):
        raise ValueError(f"Unknown condition_on {condition_on!r}; use 'short', 'long' or 'both'.")
    if condition_on != "long" and n_short == 0:
        warnings.warn(f"condition_on={condition_on!r} but no usable short-separation channel; "
                      "conditioning on the other long channels instead.", stacklevel=3)
        return "long"
    return condition_on


def _conditioning(XY: np.ndarray, XS: np.ndarray, long_idx: np.ndarray, pair: tuple[int, ...],
                  condition_on: str) -> np.ndarray:
    """Raw conditioning set for a pair of long channels (positions in ``long_idx``)."""
    if condition_on == "short":
        return XS
    others = XY[:, np.delete(long_idx, pair)]
    return others if condition_on == "long" else np.column_stack([others, XS])


# ---------------------------------------------------------------------------
# Estimators on arrays
# ---------------------------------------------------------------------------
def partial_correlation(Y: np.ndarray, S: np.ndarray | None = None, *, pmax: int,
                        condition_on: ConditionOn = "short", robust: bool = True, pca_var: float | None = 0.9,
                        criterion: Criterion = "bic", tune: float = BISQUARE_TUNE) -> PartialCorrelation:
    """Prewhitened, optionally robust, partial correlation between long channels.

    For every pair of long channels the conditioning set is regressed out of
    both channels and the whitened residuals are correlated (Lanka et al.
    2022):

    1. With ``robust``, a joint bisquare weight per time point
       (:func:`motion_weights`, computed on each channel's AR innovations)
       down-weights samples where many channels jump at once.
    2. The conditioning set -- short channels, the *other* long channels, or
       both -- is optionally reduced to its leading principal components.
    3. Each channel is regressed on it with AR errors
       (:func:`ar_regression`): the channel and the regressors are whitened
       by one AR filter fitted to the channel's residual (order by
       ``criterion`` up to ``pmax``), by bisquare IRLS when ``robust`` and
       weighted least squares otherwise.
    4. The whitened residuals are correlated, with :func:`robust_corr` when
       ``robust``.

    Conditioning on short channels removes scalp physiology while leaving
    cortical coupling intact. Conditioning on the other long channels also
    removes physiology (it is in all of them) but additionally removes
    coupling mediated by, or shared with, the rest of the network, so it
    answers a narrower question; it is the fallback when no short channel
    is usable. It is also less complete: the other long channels measure the
    physiology only through their own cortical signals, so a regression on
    them removes it imperfectly, and with strong physiology the remainder is
    enough to raise the false-positive rate well above nominal (about 25%
    at alpha 0.05 for 31 channels in the tests' simulation, against about 4%
    for ``'short'``). Its cost also grows with the square of the channel
    count, since every pair has its own conditioning set.

    Parameters
    ----------
    Y : (T, L) array
        Long channels; all-NaN columns are excluded and come out NaN.
    S : (T, Ns) array, optional
        Short channels; all-NaN columns are ignored.
    pmax : int
        Largest AR order considered (see :func:`default_pmax`); 0 turns
        prewhitening off, which is useful only to see what autocorrelation
        does to the result.
    condition_on : {'short', 'long', 'both'}
        Falls back to ``'long'`` with a warning when no short channel is usable.
    robust : bool
        Motion weights, bisquare regression and robust correlation.
    pca_var : float or None
        Keep the fewest principal components of the conditioning set that
        explain at least this fraction of its variance; ``None`` regresses
        on the raw channels.
    criterion : {'bic', 'aic'}
        AR order selection.
    tune : float
        Bisquare tuning constant.

    Returns
    -------
    PartialCorrelation
    """
    XY, XS, valid, w = _prepare(Y, S, pmax, robust, criterion, tune)
    condition_on = _resolve_condition(condition_on, XS.shape[1])
    T, L = XY.shape
    long_idx = np.flatnonzero(valid)
    rows = slice(pmax, None)
    ones = np.ones((T, 1))

    def residual(c: int, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, v, res = ar_regression(XY[:, c], np.column_stack([ones, Z]), w, pmax=pmax, start=pmax, robust=robust,
                                  criterion=criterion, tune=tune)
        return res, v

    R, dfe, k_used = (np.full((L, L), np.nan) for _ in range(3))
    if condition_on == "short":
        Z = principal_components(XS, w, pca_var, rows)
        fits = {c: residual(c, Z) for c in long_idx}
    for a in range(long_idx.size):
        for b in range(a + 1, long_idx.size):
            i, j = long_idx[a], long_idx[b]
            if condition_on == "short":
                (ri, wi), (rj, wj) = fits[i], fits[j]
            else:
                Z = principal_components(_conditioning(XY, XS, long_idx, (a, b), condition_on), w, pca_var, rows)
                (ri, wi), (rj, wj) = residual(i, Z), residual(j, Z)
            v = np.minimum(wi, wj)
            r, v = robust_corr(ri, rj, v, tune) if robust else (_weighted_corr(ri, rj, v)[0], v)
            R[i, j], dfe[i, j], k_used[i, j] = r, v.sum() - Z.shape[1] - 1, Z.shape[1]

    R, dfe, k_used = (np.fmax(M, M.T) for M in (R, dfe, k_used))   # mirror the upper triangle
    return PartialCorrelation(R=R, P=correlation_pvalues(R, dfe), dfe=dfe, n_regressors=k_used,
                              condition_on=condition_on)


def _shifted(X: np.ndarray, lags: range) -> np.ndarray:
    """Columns X(t - l) for each column of X and each l in ``lags``; zeros before the start."""
    T = X.shape[0]
    X = X.reshape(T, -1)
    cols = []
    for lag in lags:
        Xl = np.zeros_like(X)
        Xl[lag:] = X[:T - lag]
        cols.append(Xl)
    return np.column_stack(cols) if cols else np.empty((T, 0))


def granger_causality(Y: np.ndarray, S: np.ndarray | None = None, *, pmax: int,
                      condition_on: ConditionOn = "short", zero_lag: bool = False, robust: bool = True,
                      pca_var: float | None = 0.9, max_lag: int = 1, criterion: Criterion = "bic",
                      tune: float = BISQUARE_TUNE) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, str]:
    """Conditional multivariate Granger causality between long channels.

    For a target i and a source j two regressions of i are compared
    (Geweke 1982), both with AR errors so that i's own past is accounted
    for by its whitening filter:

    * restricted: intercept and the conditioning set at lags 0..``max_lag``;
    * unrestricted: the same plus j at lags 1..``max_lag`` -- and lag 0 too
      when ``zero_lag``.

    G[i, j] = log(SSE_restricted / SSE_unrestricted), with a nested F test.
    The conditioning set enters at lag 0 even in the classical form: it is a
    nuisance, and its instantaneous physiology has to be removed for i's
    residual to be white.

    Classical Granger causality is blind to instantaneous coupling, which in
    fNIRS sampled at a few hertz is where most coupling lives. The
    *modified* form (``zero_lag=True``; Lanka et al. 2022) adds the source's
    lag-0 term so it counts zero-lag coupling that the conditioning set does
    not explain. It is then no longer purely directional: a zero-lag edge
    appears in both directions.

    The whitening filter and sample weights come from the restricted model
    (:func:`ar_regression`); with ``robust`` the weights are further
    capped by the bisquare weights of the unrestricted model. Both models
    are then refitted by weighted least squares with the *same* filter and
    weights, so their residual sums of squares are comparable and the F test
    stays nested. Degrees of freedom use the summed weights.

    Parameters
    ----------
    Y, S, pmax, condition_on, robust, pca_var, criterion, tune
        As for :func:`partial_correlation`. With ``'long'`` or ``'both'``
        the conditioning set excludes both channels of the pair.
    zero_lag : bool
        Modified MVGC including the source's instantaneous term.
    max_lag : int
        Largest lag of source and conditioning set. Whitening has already
        removed the slow memory, so 1 is usually enough.

    Returns
    -------
    G, F, P : (L, L) arrays indexed ``[target, source]``
    df1 : int
    df2 : (L, L) array
    condition_on : str
        The set used, after any fallback.
    """
    if max_lag < 1:
        raise ValueError("max_lag must be at least 1.")
    XY, XS, valid, w_all = _prepare(Y, S, pmax, robust, criterion, tune)
    condition_on = _resolve_condition(condition_on, XS.shape[1])
    T, L = XY.shape
    long_idx = np.flatnonzero(valid)
    start = pmax + max_lag
    # A row is only as trustworthy as the samples its lagged regressors come from.
    n = w_all.size
    w = np.min([w_all[max_lag - lag:n - lag] for lag in range(max_lag + 1)], axis=0)
    src_lags = range(0 if zero_lag else 1, max_lag + 1)
    cond_lags = range(0, max_lag + 1)
    df1 = len(src_lags)
    ones = np.ones((T, 1))

    def restricted(y: np.ndarray, pair: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Restricted model of target y: whitening filter, weights, whitened y and design."""
        Z = principal_components(_conditioning(XY, XS, long_idx, pair, condition_on), w, pca_var,
                                 slice(start, None))
        Xr = np.column_stack([ones, _shifted(Z, cond_lags)])
        a_i, v, _ = ar_regression(y, Xr, w, pmax=pmax, start=start, robust=robust, criterion=criterion, tune=tune)
        return a_i, v, whiten(a_i, y)[start:], whiten(a_i, Xr)[start:]

    G, F, P, df2 = (np.full((L, L), np.nan) for _ in range(4))
    for a, i in enumerate(long_idx):
        y = XY[:, i]
        shared = restricted(y, ()) if condition_on == "short" else None   # same for every source
        for b, j in enumerate(long_idx):
            if i == j:
                continue
            a_i, v, yw, Xrw = shared if shared is not None else restricted(y, (a, b))
            Xuw = np.column_stack([Xrw, whiten(a_i, _shifted(XY[:, j], src_lags))[start:]])
            vv = np.minimum(v, _robust_weights(Xuw, yw, w, tune)) if robust else v
            sse_r = vv @ _wls(Xrw, yw, vv)[1] ** 2
            sse_u = vv @ _wls(Xuw, yw, vv)[1] ** 2
            dfu = vv.sum() - Xuw.shape[1]
            G[i, j] = np.log(sse_r / sse_u)
            F[i, j] = max((sse_r - sse_u) / df1 / (sse_u / dfu), 0.0)
            P[i, j] = stats.f.sf(F[i, j], df1, dfu)
            df2[i, j] = dfu
    return G, F, P, df1, df2, condition_on


# ---------------------------------------------------------------------------
# Recording-level entry points
# ---------------------------------------------------------------------------
def window_mask(hb: Hb, window: tuple[float, float] | None) -> np.ndarray:
    """Samples inside ``window`` (seconds from the start), all samples if None."""
    if window is None:
        return np.ones(hb.time.size, bool)
    t = hb.time - hb.time[0]
    m = (t >= window[0]) & (t <= window[1])
    if m.sum() < MIN_SAMPLES:
        raise ValueError(f"The window {window[0]:g}-{window[1]:g} s leaves only {m.sum()} samples.")
    return m


def long_and_short(hb: Hb, chromophore: str, window: tuple[float, float] | None
                   ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Long channels (unusable ones set to NaN), usable short channels, and the long layout."""
    X = getattr(hb, chromophore.lower())[window_mask(hb, window)]
    kind = hb.layout["Type"].to_numpy()
    usable = hb.usable
    Y = np.where(usable[kind == 1], X[:, kind == 1], np.nan)
    S = X[:, (kind == 2) & usable]
    return Y, S, hb.layout.loc[kind == 1].reset_index(drop=True)


def granger(hb: Hb, *, chromophore: Literal["hbo", "hbr"] = "hbo", condition_on: ConditionOn = "short",
            zero_lag: bool = False, robust: bool = True, pca_var: float | None = 0.9, pmax: int | None = None,
            max_lag: int = 1, window: tuple[float, float] | None = None) -> Granger:
    """Directed connectivity between the long channels of one recording.

    See :func:`granger_causality` for the method. Unusable channels
    (:attr:`~wnirs.types.Hb.usable`) and channels without enough data are NaN.

    Parameters
    ----------
    hb : Hb
        Preprocessed recording. When ``condition_on`` includes the short
        channels, do not regress them out beforehand: the conditioning here
        does that job.
    chromophore : {'hbo', 'hbr'}
    condition_on : {'short', 'long', 'both'}
    zero_lag : bool
        Modified MVGC: also count instantaneous coupling.
    robust : bool
    pca_var : float or None
    pmax : int, optional
        Largest prewhitening AR order; default 8 s of samples.
    max_lag : int
    window : (t1, t2), optional
        Seconds from the start of the recording to restrict to.
    """
    Y, S, layout = long_and_short(hb, chromophore, window)
    G, F, P, df1, df2, used = granger_causality(
        Y, S, pmax=default_pmax(hb.fs) if pmax is None else pmax, condition_on=condition_on, zero_lag=zero_lag,
        robust=robust, pca_var=pca_var, max_lag=max_lag)
    return Granger(G=G, F=F, P=P, df1=df1, df2=df2, labels=channel_labels(layout), layout=layout,
                   condition_on=used, zero_lag=zero_lag, robust=robust, subject=hb.subject, task=hb.task)
