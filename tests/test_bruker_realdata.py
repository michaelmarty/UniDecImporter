"""Opt-in checks of the Bruker TSF reader against a real timsTOF acquisition.

Set ``UNIDEC_BRUKER_TSF`` to a TSF ``.d`` folder to run them; they are skipped otherwise.
They were written against ``20240718_NISTmAb_5mgml_CE-MS_1.d`` from the public MassIVE
dataset MSV000098656 (timsTOF SCP, CE-MS of NISTmAb), and the checks marked as specific
to that run only apply when the folder has that name. Every other check holds for any TSF
acquisition that stores both profile and line spectra.

    $env:UNIDEC_BRUKER_TSF = "C:\\path\\to\\20240718_NISTmAb_5mgml_CE-MS_1.d"
    python -m pytest -m local_data
"""

import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.Bruker.Bruker import BrukerTSFImporter, _sqlite_readonly_uri

pytestmark = pytest.mark.local_data

TSF_DIR = os.environ.get("UNIDEC_BRUKER_TSF")
NISTMAB_RUN = "20240718_NISTmAb_5mgml_CE-MS_1.d"


@pytest.fixture(scope="module")
def tsf_dir():
    if not TSF_DIR:
        pytest.skip("set UNIDEC_BRUKER_TSF to a Bruker TSF .d folder to run real-data tests")
    path = Path(TSF_DIR)
    if not (path / "analysis.tsf").is_file():
        pytest.skip(f"UNIDEC_BRUKER_TSF does not point to a TSF .d folder: {path}")
    return path


@pytest.fixture(scope="module")
def database(tsf_dir):
    db = sqlite3.connect(_sqlite_readonly_uri(tsf_dir / "analysis.tsf"), uri=True)
    yield db
    db.close()


@pytest.fixture(scope="module")
def importer(tsf_dir):
    with get_importer(tsf_dir) as reader:
        yield reader


def _calibration_blob(database, key, dtype="<f8"):
    row = database.execute("SELECT Value FROM CalibrationInfo WHERE KeyName = ?", (key,)).fetchone()
    if row is None:
        pytest.skip(f"CalibrationInfo has no {key}")
    return np.frombuffer(row[0], dtype=dtype)


def test_calibration_reproduces_bruker_reference_masses(importer, database):
    """The stored calibrant flight times convert back to the reference masses."""
    reference = _calibration_blob(database, "ReferencePeakMasses")
    tof = _calibration_blob(database, "MeasuredTimesOfFlight")
    corrected = _calibration_blob(database, "MassesCorrectedCalibration")
    assert len(reference) == len(tof) == len(corrected) > 3
    calibration = importer.calibrations[importer._calibration_ids[0]]
    # The calibration spectrum was recorded at the calibration temperatures.
    mz = calibration.time_to_mz(tof, calibration.t1, calibration.t2)
    np.testing.assert_allclose(mz, corrected, rtol=1e-9)
    assert np.max(np.abs((mz - reference) / reference * 1e6)) < 2.0


def test_frames_metadata_and_chromatograms(importer, database):
    frame_count = database.execute("SELECT COUNT(*) FROM Frames").fetchone()[0]
    assert len(importer.scans) == frame_count
    assert np.all(np.diff(importer.times) > 0)
    assert importer.has_profile and importer.has_line
    tic = importer.get_tic()
    assert tic.shape == (frame_count, 2) and tic[:, 1].max() > 0
    assert np.all(importer.get_bpc()[:, 1] <= tic[:, 1])


def test_profile_and_line_spectra_agree(importer):
    metadata = importer.metadata
    low = float(metadata.get("MzAcqRangeLower", 0))
    high = float(metadata.get("MzAcqRangeUpper", np.inf))
    apex = importer.scans[int(np.argmax(importer.get_tic()[:, 1]))]
    with BrukerTSFImporter(str(importer._dir), spectrum_type="line") as line_reader:
        for scan in (importer.scans[0], apex, importer.scans[-1]):
            profile = importer.get_single_scan(scan)
            line = line_reader.get_single_scan(scan)
            if not len(line):
                continue
            assert profile[0, 0] >= low * 0.99 and profile[-1, 0] <= high * 1.01
            assert np.all(np.diff(profile[:, 0]) > 0)
            # The strongest profile sample sits within a few ppm of a Bruker centroid.
            peak = profile[np.argmax(profile[:, 1]), 0]
            nearest = line[np.argmin(np.abs(line[:, 0] - peak)), 0]
            assert abs(peak - nearest) / nearest * 1e6 < 5.0


def test_short_average_and_sum(importer):
    centre = int(np.argmax(importer.get_tic()[:, 1]))
    low, high = max(centre - 5, 0), min(centre + 5, len(importer.scans) - 1)
    scan_range = (importer.scans[low], importer.scans[high])
    average = importer.get_avg_scan(scan_range=scan_range)
    summed = importer.get_avg_scan(scan_range=scan_range, sum_mode=True)
    assert len(average) and np.all(np.diff(average[:, 0]) > 0)
    np.testing.assert_allclose(summed[:, 1], average[:, 1] * (high - low + 1))
    binned = importer.get_avg_scan(scan_range=scan_range, mzbins=1, sum_mode=True)
    assert binned[:, 1].sum() == pytest.approx(summed[:, 1].sum(), rel=1e-6)


def test_reader_leaves_folder_untouched(tsf_dir):
    before = sorted((p.name, p.stat().st_size) for p in tsf_dir.iterdir())
    with get_importer(tsf_dir) as reader:
        reader.get_single_scan(reader.scans[0])
    assert sorted((p.name, p.stat().st_size) for p in tsf_dir.iterdir()) == before


def test_nistmab_run_specifics(importer, tsf_dir):
    if tsf_dir.name != NISTMAB_RUN:
        pytest.skip(f"specific to {NISTMAB_RUN} (MassIVE MSV000098656)")
    assert importer.metadata["InstrumentName"] == "timsTOF SCP"
    assert len(importer.scans) == 1962
    assert importer.times[-1] == pytest.approx(32.79, abs=0.01)
    assert set(importer.levels) == {1} and importer.get_polarity() == "Positive"
    # Frames ran ~0.2 K above the calibration temperature: about a 4.3 ppm m/z correction.
    calibration = importer.calibrations[importer._calibration_ids[0]]
    ppm = [(1 - calibration.c1_at(t1, t2) / calibration.c1) * 1e6 for t1, t2 in zip(importer._t1, importer._t2)]
    assert 4.0 < min(ppm) <= max(ppm) < 4.6
