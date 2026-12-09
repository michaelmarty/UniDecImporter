"""Bruker readers on the bundled real timsTOF data (public CC0 MassIVE files, see TestData/Bruker)."""

import sqlite3

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.Bruker.Bruker import BrukerTSFImporter, MzCalibration, _sqlite_readonly_uri

pytestmark = pytest.mark.integration

MALDI_MS1 = "Ecoli_K12_DHB_neg_0_F2_MS.d"
MALDI_MS2 = "20250731_MS2_1310_Ecoli_MeOH_DCM_DHB_0_D10_MSMS1310.7544.d"
PEG_TIMS = "PEG8000_0.1_P1-D-3_1_8202.d"
ALL_RUNS = [(MALDI_MS1, "analysis.tsf"), (MALDI_MS2, "analysis.tsf"), (PEG_TIMS, "analysis.tdf")]


@pytest.fixture(scope="module")
def bruker_dir(data_dir):
    path = data_dir / "Bruker"
    if not (path / PEG_TIMS / "analysis.tdf_bin").is_file():
        pytest.skip("bundled Bruker test data are not available")
    return path


def _calibration_info(db_file):
    db = sqlite3.connect(_sqlite_readonly_uri(db_file), uri=True)
    try:
        info = dict(db.execute("SELECT KeyName, Value FROM CalibrationInfo"))
        row = db.execute(
            "SELECT ModelType, DigitizerTimebase, DigitizerDelay, C0, C1, C2, C3, C4, T1, T2, dC1, dC2 "
            "FROM MzCalibration ORDER BY Id LIMIT 1"
        ).fetchone()
    finally:
        db.close()
    blob = {key: np.frombuffer(info[key], dtype="<f8")
            for key in ("ReferencePeakMasses", "MeasuredTimesOfFlight", "MassesCorrectedCalibration")}
    return MzCalibration(*row), blob


@pytest.mark.parametrize(("run", "db_name"), ALL_RUNS)
def test_calibration_reproduces_bruker_calibrant_masses(bruker_dir, run, db_name):
    """Calibrant flight times convert to Bruker's own calibrated masses (TSF and TDF share the model)."""
    calibration, blob = _calibration_info(bruker_dir / run / db_name)
    reference, tof, corrected = blob["ReferencePeakMasses"], blob["MeasuredTimesOfFlight"], blob["MassesCorrectedCalibration"]
    assert len(reference) == len(tof) == len(corrected) >= 3
    mz = calibration.time_to_mz(tof, calibration.t1, calibration.t2)
    np.testing.assert_allclose(mz, corrected, rtol=1e-9)
    assert np.max(np.abs((mz - reference) / reference * 1e6)) < 1.0


@pytest.mark.parametrize(("run", "db_name"), ALL_RUNS)
def test_readers_leave_folders_untouched(bruker_dir, run, db_name):
    if db_name == "analysis.tdf":
        pytest.importorskip("tdfpy.timsdata")
    path = bruker_dir / run
    before = sorted((p.name, p.stat().st_size) for p in path.iterdir())
    with get_importer(path) as reader:
        reader.get_single_scan(reader.scans[0])
    assert sorted((p.name, p.stat().st_size) for p in path.iterdir()) == before


def test_maldi_negative_ms1(bruker_dir):
    path = bruker_dir / MALDI_MS1
    with get_importer(path) as reader:
        assert isinstance(reader, BrukerTSFImporter)
        assert list(reader.scans) == [1] and list(reader.levels) == [1]
        assert reader.get_polarity() == "Negative"
        profile = reader.get_single_scan(1)
        tic, bpc = reader.get_tic()[0, 1], reader.get_bpc()[0, 1]
    # Within the 950-2100 acquisition range, give or take the zero samples bordering signal.
    assert profile[0, 0] > 949.9 and profile[-1, 0] < 2100.1
    assert np.all(np.diff(profile[:, 0]) > 0)
    assert profile[np.argmax(profile[:, 1]), 0] == pytest.approx(1133.2457, abs=2e-4)
    with get_importer(path, spectrum_type="line") as reader:
        line = reader.get_single_scan(1)
    assert len(line) == 14370
    top = line[np.argmax(line[:, 1])]
    # The stored TIC and base peak are the line-spectrum sum and maximum.
    assert tic == pytest.approx(line[:, 1].sum(), rel=1e-5)  # float32 intensities
    assert bpc == pytest.approx(top[1])
    # The profile apex and Bruker's centroid agree to a few ppm.
    assert abs(top[0] - 1133.2457) / top[0] * 1e6 < 5


def test_maldi_ms2_precursor(bruker_dir):
    path = bruker_dir / MALDI_MS2
    with get_importer(path) as reader:
        assert list(reader.levels) == [2] and reader.get_polarity() == "Positive"
        profile = reader.get_single_scan(1)
    with get_importer(path, spectrum_type="line") as reader:
        line = reader.get_single_scan(1)
        tic = reader.get_tic()[0, 1]
    # The base peak is the unfragmented precursor named in the folder (m/z 1310.75).
    assert profile[np.argmax(profile[:, 1]), 0] == pytest.approx(1310.741, abs=1e-3)
    assert line[np.argmax(line[:, 1]), 0] == pytest.approx(1310.7385, abs=1e-3)
    assert len(line) == 7 and tic == pytest.approx(line[:, 1].sum())
    with pytest.raises(ValueError, match="no matching frames"):
        BrukerTSFImporter(str(path), ms_level=1)


@pytest.fixture(scope="module")
def peg(bruker_dir):
    pytest.importorskip("tdfpy.timsdata")
    with get_importer(bruker_dir / PEG_TIMS) as reader:
        yield reader


def test_peg_tims_frames_and_levels(bruker_dir, peg):
    assert len(peg.scans) == 447 and set(peg.levels) == {1}
    assert peg.times[0] == pytest.approx(0.211, abs=1e-3)
    assert peg.times[-1] == pytest.approx(4.998, abs=1e-3)
    assert peg.get_polarity() == "Positive" and peg.imms_support
    with get_importer(bruker_dir / PEG_TIMS, ms_level=None) as reader:
        levels = np.asarray(reader.levels)
        assert len(reader.scans) == 1258 and int(np.sum(levels == 2)) == 811
        first_ms2 = int(reader.scans[levels == 2][0])
        mz, width = reader.get_isolation_mz_width(first_ms2)
    assert (first_ms2, mz, width) == (42, pytest.approx(81.5191, abs=1e-4), pytest.approx(2.2884, abs=1e-4))


def test_peg_tic_matches_decoded_spectra(peg):
    tic = peg.get_tic()
    summed = peg.get_avg_scan(sum_mode=True)
    # Stored frame sums are already normalised to 100 ms, like the decoded spectra.
    assert summed[:, 1].sum() == pytest.approx(tic[:, 1].sum(), rel=1e-3)
    assert summed[0, 0] >= 20.0 and summed[-1, 0] <= 1200.0
    apex = int(peg.scans[np.argmax(tic[:, 1])])
    assert apex == 586
    scan = peg.get_single_scan(apex)
    assert scan[:, 1].sum() == pytest.approx(tic[:, 1].max(), rel=1e-3)
    assert np.all(peg.get_bpc()[:, 1] <= tic[:, 1])


def test_peg_ion_mobility(peg):
    apex = int(peg.scans[np.argmax(peg.get_tic()[:, 1])])
    rows = peg.get_imms_scan(apex)
    grid = peg.get_imms_avg_scan(scan_range=(apex, apex), mzbins=1)
    assert rows.shape[1] == 3
    assert grid[:, 2].sum() == pytest.approx(rows[:, 2].sum())
    nonzero = grid[grid[:, 2] > 0]
    assert 0.44 < nonzero[:, 1].min() < nonzero[:, 1].max() < 1.42
    assert rows[:, 2].sum() == pytest.approx(peg.get_single_scan(apex)[:, 1].sum())
