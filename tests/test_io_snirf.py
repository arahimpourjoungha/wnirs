"""SNIRF reader: synthetic files written with h5py in both measurement-list layouts."""
import numpy as np
import pandas as pd
import pytest

h5py = pytest.importorskip("h5py")

from wnirs.io import read_snirf  # noqa: E402
from wnirs.preproc import preprocess  # noqa: E402

FS = 5.0
N = 1500                     # 300 s
# sources 1-2 long (30 mm), source 3 a short channel (8 mm) to detector 1
SRC = np.array([[0.0, 0, 0], [60, 0, 0], [22, 0, 0]])
DET = np.array([[30.0, 0, 0], [30, 0, 0]])     # all detectors at the same place except via distance
PAIRS = [(1, 1), (2, 1), (3, 1)]


def _signal(rng):
    t = np.arange(N) / FS
    base = 1.0 + 0.01 * np.sin(2 * np.pi * 1.0 * t)
    return np.column_stack([base * (1 + 0.002 * rng.standard_normal(N)) for _ in range(2 * len(PAIRS))])


def _write(path, *, vector_lists=False, time_as_step=False, unit="mm", stim_duration=1.0):
    rng = np.random.default_rng(0)
    X = _signal(rng)
    scale = {"mm": 1.0, "cm": 0.1}[unit]
    with h5py.File(path, "w") as f:
        f["formatVersion"] = "1.1"
        n = f.create_group("nirs")
        d = n.create_group("data1")
        d["dataTimeSeries"] = X
        d["time"] = np.array([0.0, 1 / FS]) if time_as_step else np.arange(N) / FS + 12.5
        cols = [(s, dd, w) for (s, dd) in PAIRS for w in (1, 2)]
        if vector_lists:
            g = d.create_group("measurementLists")
            g["sourceIndex"] = np.array([c[0] for c in cols]); g["detectorIndex"] = np.array([c[1] for c in cols])
            g["wavelengthIndex"] = np.array([c[2] for c in cols]); g["dataType"] = np.ones(len(cols), int)
        else:
            for k, (s, dd, w) in enumerate(cols, 1):
                g = d.create_group(f"measurementList{k}")
                g["sourceIndex"] = s; g["detectorIndex"] = dd; g["wavelengthIndex"] = w; g["dataType"] = 1
        p = n.create_group("probe")
        p["wavelengths"] = np.array([760.0, 850.0])
        p["sourcePos3D"] = SRC * scale
        p["detectorPos3D"] = DET * scale
        m = n.create_group("metaDataTags")
        m["LengthUnit"] = unit; m["MeasurementDate"] = "2026-03-04"; m["MeasurementTime"] = "09:15:00+01"
        m["SubjectID"] = "default"
        for k, (name, on) in enumerate([("1", 60.0), ("2", 180.0)], 1):
            s = n.create_group(f"stim{k}")
            s["name"] = name
            s["data"] = np.array([[on + (0 if time_as_step else 12.5), stim_duration, 1.0]])
    return path


@pytest.mark.parametrize("vector_lists", [False, True])
def test_reads_channels_wavelengths_and_short_channels(tmp_path, vector_lists):
    f = _write(tmp_path / "sub-07_ses-03_task-rest_nirs.snirf", vector_lists=vector_lists)
    r = read_snirf(f)
    assert (r.subject, r.session, r.task) == ("07", "03", "rest")
    assert r.intensity.shape == (N, 3, 2)
    assert r.wavelengths == (760.0, 850.0)
    assert r.fs == pytest.approx(FS)
    assert list(r.layout.Type) == [1, 1, 2]
    np.testing.assert_allclose(r.layout.distance_mm, [30, 30, 8])
    assert r.meta["recorded_at"] == pd.Timestamp("2026-03-04 09:15:00")
    assert r.time[0] == 0.0


def test_onsets_follow_the_time_shift_and_durations_can_be_set(tmp_path):
    f = _write(tmp_path / "rec.snirf")
    r = read_snirf(f, condition_names={"1": "alone", "2": "together"}, durations={"alone": 60.0})
    assert r.conditions.name == ["alone", "together"]
    np.testing.assert_allclose(r.conditions.onsets[0], [60.0])
    np.testing.assert_allclose(r.conditions.durations[0], [60.0])
    np.testing.assert_allclose(r.conditions.durations[1], [1.0])        # kept from the file
    assert (r.subject, r.session, r.task) == ("rec", "1", "task")      # no BIDS name, no SubjectID


def test_time_as_start_and_step_and_centimetre_positions(tmp_path):
    r = read_snirf(_write(tmp_path / "a.snirf", time_as_step=True, unit="cm"))
    assert r.time.size == N and r.time[1] == pytest.approx(1 / FS)
    np.testing.assert_allclose(r.layout.distance_mm, [30, 30, 8])
    assert list(r.layout.Type) == [1, 1, 2]


def test_bids_sidecar_decides_which_channels_are_short(tmp_path):
    f = _write(tmp_path / "sub-1_ses-1_task-x_nirs.snirf")
    pd.DataFrame({"name": ["S1_D1 760", "S2_D1 760", "S3_D1 760"], "source": ["S1", "S2", "S3"],
                  "detector": ["D1", "D1", "D1"], "short_channel": ["false", "true", "false"],
                  "status": ["good", "bad", "good"]}).to_csv(tmp_path / "sub-1_ses-1_task-x_channels.tsv",
                                                             sep="\t", index=False)
    r = read_snirf(f)
    assert list(r.layout.Type) == [1, 2, 1]
    assert r.meta["bids_status"] == ["good", "bad", "good"]
    assert list(read_snirf(f, short_channels=True).layout.Type) == [1, 1, 2]
    assert list(read_snirf(f, short_channels=False).layout.Type) == [1, 1, 1]


def test_other_data_types_are_refused(tmp_path):
    f = _write(tmp_path / "b.snirf")
    with h5py.File(f, "a") as h:
        del h["nirs/data1/measurementList1/dataType"]
        h["nirs/data1/measurementList1/dataType"] = 99999
    with pytest.raises(ValueError, match="continuous-wave"):
        read_snirf(f)


def test_preprocessing_runs_on_a_snirf_recording(tmp_path):
    r = read_snirf(_write(tmp_path / "c.snirf"))
    with pytest.warns(Warning):
        hb = preprocess(r, ssr="mean")
    assert hb.hbo.shape == (N, 3)
    assert np.isfinite(hb.hbo[:, :2]).all()
