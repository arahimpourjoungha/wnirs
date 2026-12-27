"""Reader for SNIRF files (the community format for fNIRS data, https://fnirs.org/resources/data-analysis/standards/).

Continuous-wave amplitude data (``dataType`` 1) are read into a :class:`~wnirs.Raw`, so every later
step of the package (preprocessing, quality control, GLM, connectivity, reliability) works on them
unchanged. Reading needs ``h5py`` (``pip install "wnirs[snirf]"``).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from ..types import Conditions, Raw

#: Source-detector distance (mm) below which a channel is treated as short-separation when the file
#: does not say which channels are short.
SHORT_MAX_MM = 15.0

_LENGTH_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
_BIDS = re.compile(r"sub-([A-Za-z0-9]+)(?:_ses-([A-Za-z0-9]+))?(?:_task-([A-Za-z0-9]+))?")


def _h5py():
    try:
        import h5py
    except ImportError as e:     # pragma: no cover -- exercised only without the extra
        raise ImportError('Reading SNIRF files needs h5py: pip install "wnirs[snirf]"') from e
    return h5py


def _text(x) -> str:
    x = x[()] if hasattr(x, "shape") else x
    if isinstance(x, np.ndarray):
        x = x.item() if x.size == 1 else x[0]
    return x.decode() if isinstance(x, bytes) else str(x)


def _scalar(g, key, default=None):
    if key not in g:
        return default
    v = np.asarray(g[key][()])
    return v.item() if v.size == 1 else v


def _measurements(d) -> pd.DataFrame:
    """One row per data column: source, detector, wavelength index and data type.

    SNIRF stores these either as numbered ``measurementList<k>`` groups or, from version 1.1, as one
    ``measurementLists`` group of vectors; both are accepted.
    """
    if "measurementLists" in d:
        g = d["measurementLists"]
        n = len(g["sourceIndex"][()])
        return pd.DataFrame({"col": np.arange(n), "S": g["sourceIndex"][()].astype(int),
                             "D": g["detectorIndex"][()].astype(int),
                             "w": g["wavelengthIndex"][()].astype(int),
                             "type": g["dataType"][()].astype(int) if "dataType" in g else np.ones(n, int)})
    rows = []
    for k in d:
        m = re.fullmatch(r"measurementList(\d+)", k)
        if m:
            g = d[k]
            rows.append((int(m.group(1)) - 1, int(_scalar(g, "sourceIndex")), int(_scalar(g, "detectorIndex")),
                         int(_scalar(g, "wavelengthIndex")), int(_scalar(g, "dataType", 1))))
    if not rows:
        raise ValueError("The SNIRF data block has no measurement list.")
    return pd.DataFrame(rows, columns=["col", "S", "D", "w", "type"]).sort_values("col").reset_index(drop=True)


def _positions(probe, which: str, scale: float) -> Optional[np.ndarray]:
    for key in (f"{which}Pos3D", f"{which}Pos2D", f"{which}Pos"):
        if key in probe:
            p = np.asarray(probe[key][()], float)
            return p * scale
    return None


def _bids_short(path: Path) -> Optional[pd.DataFrame]:
    """The BIDS ``_channels.tsv`` sidecar next to the file, if there is one."""
    tsv = Path(str(path).replace("_nirs.snirf", "_channels.tsv"))
    if tsv == path or not tsv.exists():
        return None
    t = pd.read_csv(tsv, sep="\t")
    if not {"source", "detector"} <= set(t.columns):
        return None
    t = t.assign(S=t["source"].astype(str).str.extract(r"(\d+)$")[0].astype(int),
                 D=t["detector"].astype(str).str.extract(r"(\d+)$")[0].astype(int))
    return t.drop_duplicates(["S", "D"]).set_index(["S", "D"])


def read_snirf(path: str | Path, *, subject: str | None = None, session: str | None = None,
               task: str | None = None, short_max_mm: float = SHORT_MAX_MM,
               short_channels: str | bool = "auto", condition_names: Mapping[str, str] | None = None,
               durations: Mapping[str, float] | None = None, nirs_block: int = 1) -> Raw:
    """Read one SNIRF recording into a :class:`~wnirs.Raw`.

    Parameters
    ----------
    path : str or Path
        A ``.snirf`` file.
    subject, session, task : str, optional
        Default: parsed from a BIDS file name (``sub-01_ses-02_task-rest_nirs.snirf``), else the
        file's ``SubjectID`` tag, ``"1"`` and ``"task"``.
    short_max_mm : float
        Channels whose source-detector distance is below this are short-separation (``Type`` 2),
        unless a BIDS ``_channels.tsv`` with a ``short_channel`` column says otherwise.
    short_channels : "auto", True or False
        ``"auto"`` (default) uses the BIDS sidecar when present and the distance rule otherwise;
        ``True`` forces the distance rule; ``False`` marks every channel long.
    condition_names : mapping, optional
        Renames stimulus groups (``{"1.0": "rest"}``).
    durations : mapping, optional
        Block length in seconds per condition (after renaming), replacing the durations stored in
        the file. Many exports store a placeholder duration (0 or 1 s) for each trigger.
    nirs_block : int
        Which ``/nirs<k>`` block to read when a file holds several.

    Notes
    -----
    Only continuous-wave amplitude data (``dataType`` 1) with two wavelengths are read. Positions
    are converted to millimetres from the file's ``LengthUnit``. Time is shifted so that the first
    sample is at 0, and stimulus onsets are shifted with it. Short-separation channels of SNIRF
    montages often have sources of their own, so the default ``ssr="samesource"`` of
    :func:`~wnirs.preproc.preprocess` finds no partner for them; use ``ssr="mean"`` there. The
    channel ``status`` of a BIDS sidecar is kept in ``raw.meta["bids_status"]`` but not applied:
    the package's own quality control decides.
    """
    h5py = _h5py()
    path = Path(path)
    with h5py.File(path, "r") as f:
        root = f[f"nirs{nirs_block}"] if f"nirs{nirs_block}" in f else f["nirs"]
        d = root["data1"]
        X = np.asarray(d["dataTimeSeries"][()], float)
        t = np.asarray(d["time"][()], float).ravel()
        ml = _measurements(d)
        probe = root["probe"]
        wl = tuple(float(w) for w in np.asarray(probe["wavelengths"][()]).ravel())
        tags = root["metaDataTags"] if "metaDataTags" in root else {}
        unit = _text(tags["LengthUnit"]).strip().lower() if "LengthUnit" in tags else "mm"
        scale = _LENGTH_TO_MM.get(unit, 1.0)
        src, det = _positions(probe, "source", scale), _positions(probe, "detector", scale)
        stims = []
        for k in root:
            if re.fullmatch(r"stim\d+", k) and "data" in root[k]:
                data = np.atleast_2d(np.asarray(root[k]["data"][()], float))
                if data.size:
                    stims.append((_text(root[k]["name"]), data))
        date = _text(tags["MeasurementDate"]) if "MeasurementDate" in tags else None
        clock = _text(tags["MeasurementTime"]) if "MeasurementTime" in tags else None
        subject_tag = _text(tags["SubjectID"]) if "SubjectID" in tags else None

    if not (ml["type"] == 1).all():
        raise ValueError(f"{path.name}: only continuous-wave amplitude data (dataType 1) can be read; "
                         f"found data types {sorted(set(ml['type']))}.")
    if len(wl) != 2:
        raise ValueError(f"{path.name}: two wavelengths are needed, found {len(wl)}.")
    if t.size == 2 and X.shape[0] > 2:      # SNIRF allows time as [start, step]
        t = t[0] + t[1] * np.arange(X.shape[0])
    pairs = sorted(set(zip(ml["S"], ml["D"])))
    col = {(s, dd, w): c for c, s, dd, w in zip(ml["col"], ml["S"], ml["D"], ml["w"])}
    intensity = np.full((X.shape[0], len(pairs), 2), np.nan)
    for c, (s, dd) in enumerate(pairs):
        for w in (1, 2):
            if (s, dd, w) in col:
                intensity[:, c, w - 1] = X[:, col[(s, dd, w)]]

    dist = (np.array([np.linalg.norm(src[s - 1] - det[dd - 1]) for s, dd in pairs])
            if src is not None and det is not None else np.full(len(pairs), np.nan))
    sidecar = _bids_short(path) if short_channels == "auto" else None
    if short_channels is False:
        short = np.zeros(len(pairs), bool)
    elif sidecar is not None and "short_channel" in sidecar:
        short = np.array([str(sidecar["short_channel"].get(p, "false")).lower() == "true" for p in pairs])
    else:
        if np.isnan(dist).all():
            warnings.warn(f"{path.name}: no probe positions, so no channel can be marked short-separation.",
                          stacklevel=2)
        short = np.nan_to_num(dist, nan=np.inf) < short_max_mm

    layout = pd.DataFrame({
        "S": [p[0] for p in pairs], "D": [p[1] for p in pairs], "C": np.arange(1, len(pairs) + 1),
        "Row": 0, "Column": np.arange(len(pairs)), "Type": np.where(short, 2, 1), "Comparison": 0,
        "Index": np.arange(1, len(pairs) + 1),
        "Label": [f"S{s}-D{dd}" + (" (sc)" if sh else "") for (s, dd), sh in zip(pairs, short)],
        "GridSlot": np.arange(1, len(pairs) + 1), "distance_mm": dist})

    m = _BIDS.search(path.name)
    subject = subject or (m.group(1) if m else None) or (subject_tag if subject_tag not in (None, "", "default")
                                                          else path.stem)
    session = session or (m.group(2) if m and m.group(2) else "1")
    task = task or (m.group(3) if m and m.group(3) else "task")

    t0 = t[0]
    cond = Conditions()
    names = dict(condition_names or {})
    for name, data in sorted(stims, key=lambda x: x[0]):
        label = names.get(name, name)
        dur = data[:, 1] if data.shape[1] > 1 else np.zeros(len(data))
        if durations and label in durations:
            dur = np.full(len(data), float(durations[label]))
        cond.name.append(label)
        cond.onsets.append(data[:, 0] - t0)
        cond.durations.append(np.asarray(dur, float))

    recorded_at = None
    if date:
        hhmmss = re.match(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?", clock or "")
        recorded_at = pd.Timestamp(f"{date} {hhmmss.group(0) if hhmmss else '00:00:00'}")
    meta = {"recorded_at": recorded_at, "source": "snirf", "length_unit": unit}
    if sidecar is not None and "status" in sidecar:
        meta["bids_status"] = [sidecar["status"].get(p, None) for p in pairs]
    return Raw(subject=str(subject), task=str(task), session=str(session), file=path, time=t - t0,
               fs=float(1.0 / np.median(np.diff(t))), intensity=intensity, layout=layout, wavelengths=wl,
               conditions=cond, meta=meta)
