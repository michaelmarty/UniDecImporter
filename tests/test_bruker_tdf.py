"""Tests for the tdfpy-backed Bruker timsTOF TIMS (analysis.tdf) reader on synthetic data."""

import importlib
import sqlite3
import struct

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.ImporterFactory import VendorReaderUnavailableError

tdf_module = importlib.import_module("UniDecImporter.Bruker.BrukerTDF")

CAL = dict(timebase=0.2, delay=81156.8, c0=315.81104652174207, c1=153013.06551655772, c2=-0.000624255479860644)
NUM_SAMPLES = 5000
NUM_SCANS = 20
# 1/K0 = V / (C7 + C6 * V), V = C2 + (C3 - C2) / C1 * (scan - C0 - C4)
TIMS_CAL = dict(C0=1.0, C1=NUM_SCANS, C2=213.6, C3=75.5, C4=0.0, C5=0.0, C6=0.0, C7=150.0, C8=0.0, C9=0.0)


def _zstd_compress():
    try:
        from compression import zstd

        return zstd.compress
    except ImportError:
        zstandard = pytest.importorskip("zstandard")
        return zstandard.ZstdCompressor().compress


def _encode_frame(peaks, compress):
    """Encode {scan: [(tof, intensity), ...]} as a TDF frame record (header + payload)."""
    counts = [len(peaks.get(scan, [])) for scan in range(NUM_SCANS)]
    if not sum(counts):
        return struct.pack("<II", 8, NUM_SCANS), 0
    words = [NUM_SCANS] + [2 * c for c in counts[:-1]]
    for scan in range(NUM_SCANS):
        previous = -1
        for tof, intensity in sorted(peaks.get(scan, [])):
            words += [tof - previous, intensity]
            previous = tof
    raw = np.asarray(words, dtype="<u4").view(np.uint8).reshape(-1, 4).T.tobytes()
    payload = compress(raw)
    return struct.pack("<II", 8 + len(payload), NUM_SCANS) + payload, sum(counts)


def write_tdf(directory, frames, polarity="+"):
    """Write a minimal TDF ``.d`` folder.

    *frames* is a list of dicts with ``time`` (s), ``peaks`` ({scan: [(tof, intensity)]}),
    and optional ``msms`` (MsMsType), ``accumulation`` (ms), ``t1``/``t2``.
    """
    pytest.importorskip("tdfpy.timsdata")
    compress = _zstd_compress()
    directory.mkdir()
    db = sqlite3.connect(directory / "analysis.tdf")
    db.executescript("""
        CREATE TABLE GlobalMetadata (Key TEXT PRIMARY KEY, Value TEXT);
        CREATE TABLE MzCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER, DigitizerTimebase REAL,
            DigitizerDelay REAL, T1 REAL, T2 REAL, dC1 REAL, dC2 REAL, C0, C1, C2, C3, C4);
        CREATE TABLE TimsCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER,
            C0, C1, C2, C3, C4, C5, C6, C7, C8, C9);
        CREATE TABLE Frames (Id INTEGER PRIMARY KEY, Time REAL, Polarity CHAR(1), ScanMode INTEGER,
            MsMsType INTEGER, TimsId INTEGER, MaxIntensity INTEGER, SummedIntensities INTEGER,
            NumScans INTEGER, NumPeaks INTEGER, MzCalibration INTEGER, T1 REAL, T2 REAL,
            TimsCalibration INTEGER, PropertyGroup INTEGER, AccumulationTime REAL, RampTime REAL);
        CREATE TABLE PasefFrameMsMsInfo (Frame INTEGER, ScanNumBegin INTEGER, ScanNumEnd INTEGER,
            IsolationMz REAL, IsolationWidth REAL, CollisionEnergy REAL, Precursor INTEGER);
    """)
    db.executemany("INSERT INTO GlobalMetadata VALUES (?, ?)", [
        ("SchemaType", "TDF"), ("TimsCompressionType", "2"), ("DigitizerNumSamples", str(NUM_SAMPLES)),
    ])
    db.execute("INSERT INTO MzCalibration VALUES (1, 1, ?, ?, 25, 22, 20, 0, ?, ?, ?, 0, 0)",
               (CAL["timebase"], CAL["delay"], CAL["c0"], CAL["c1"], CAL["c2"]))
    db.execute("INSERT INTO TimsCalibration VALUES (1, 2, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", tuple(TIMS_CAL.values()))
    blob = bytearray(b"\0" * 64)
    for frame_id, frame in enumerate(frames, start=1):
        record, num_peaks = _encode_frame(frame["peaks"], compress)
        offset = len(blob)
        blob += record
        # Bruker stores the frame sum and single-peak maximum normalised to 100 ms.
        scale = 100.0 / frame.get("accumulation", 100.0)
        intensities = [i * scale for scan in frame["peaks"].values() for _, i in scan] or [0]
        db.execute(
            "INSERT INTO Frames VALUES (?, ?, ?, 9, ?, ?, ?, ?, ?, ?, 1, ?, ?, 1, NULL, ?, 100)",
            (frame_id, frame["time"], polarity, frame.get("msms", 0), offset, max(intensities),
             sum(intensities), NUM_SCANS, num_peaks, frame.get("t1", 25), frame.get("t2", 22),
             frame.get("accumulation", 100.0)),
        )
    db.execute("INSERT INTO PasefFrameMsMsInfo VALUES (2, 5, 9, 1234.5, 3.0, 40, 1)")
    db.commit()
    db.close()
    (directory / "analysis.tdf_bin").write_bytes(bytes(blob))
    return directory


@pytest.fixture
def tdf_dir(tmp_path):
    frames = [
        {"time": 6.0, "peaks": {3: [(1000, 10), (1001, 20)], 7: [(1000, 5), (3000, 40)]}},
        {"time": 9.0, "msms": 8, "peaks": {6: [(2000, 7)]}},
        {"time": 12.0, "peaks": {3: [(1000, 30)], 12: [(3000, 10)]}, "accumulation": 50.0, "t1": 26},
        {"time": 18.0, "peaks": {}},
    ]
    return write_tdf(tmp_path / "tims.d", frames)


@pytest.fixture
def timsdata(tdf_dir):
    from tdfpy.timsdata import TimsData

    reader = TimsData(str(tdf_dir))
    yield reader
    reader.close()


def test_factory_dispatches_tdf_folder_and_keeps_ms1(tdf_dir):
    with get_importer(tdf_dir) as importer:
        assert isinstance(importer, tdf_module.BrukerTDFImporter)
        assert list(importer.scans) == [1, 3, 4]
        assert importer.times == pytest.approx([0.1, 0.2, 0.3])
        assert list(importer.levels) == [1, 1, 1]
        assert importer.imms_support and importer.chrom_support and not importer.centroided
        assert importer.get_polarity() == "Positive"
    with get_importer(tdf_dir, ms_level=None) as importer:
        assert list(importer.scans) == [1, 2, 3, 4]
        assert list(importer.levels) == [1, 2, 1, 1]
        assert importer.get_isolation_mz_width(2) == (1234.5, 3.0)
        assert importer.get_isolation_mz_width(1) == (None, None)


def test_single_scan_sums_over_mobility(tdf_dir, timsdata):
    with get_importer(tdf_dir) as importer:
        scan = importer.get_single_scan(1)
        empty = importer.get_single_scan(4)
    nonzero = scan[scan[:, 1] > 0]
    assert nonzero[:, 1] == pytest.approx([15, 20, 40])  # tof 1000 summed across scans 3 and 7
    np.testing.assert_allclose(nonzero[:, 0], timsdata.index_to_mz(1, [1000, 1001, 3000]), rtol=1e-12)
    assert len(scan) == 4 + 3  # zero neighbours kept around each peak run
    assert len(empty) == 0


def test_temperature_and_accumulation_normalisation(tdf_dir, timsdata):
    with get_importer(tdf_dir) as importer:
        scan = importer.get_single_scan(3)
        tic = importer.get_tic()
        bpc = importer.get_bpc()
    nonzero = scan[scan[:, 1] > 0]
    # 50 ms accumulation is scaled to 100 ms; frame 3 is 1 K warmer (20 ppm/K).
    assert nonzero[:, 1] == pytest.approx([60, 20])
    np.testing.assert_allclose(nonzero[:, 0], timsdata.index_to_mz(3, [1000, 3000]), rtol=1e-12)
    assert tic[:, 1] == pytest.approx([75, 80, 0])
    assert bpc[:, 1] == pytest.approx([40, 60, 0])


def test_average_and_sum(tdf_dir):
    with get_importer(tdf_dir) as importer:
        summed = importer.get_avg_scan(sum_mode=True)
        average = importer.get_avg_scan()
        first = importer.get_avg_scan(scan_range=(1, 1), sum_mode=True)
        binned = importer.get_avg_scan(mzbins=1, sum_mode=True)
    assert summed[:, 1].sum() == pytest.approx(75 + 80)
    assert average[:, 1] == pytest.approx(summed[:, 1] / 3)
    assert first[:, 1].sum() == pytest.approx(75)
    assert binned[:, 1].sum() == pytest.approx(75 + 80)


def test_eic(tdf_dir, timsdata):
    mz = float(timsdata.index_to_mz(1, [3000])[0])
    with get_importer(tdf_dir) as importer:
        eic = importer.get_eic(mz, mz_tol=0.05)
        window = importer.get_eic(mz, mz_tol=0.05, rt_range=(0.15, 0.25))
        assert importer.get_chrom("EIC", mz=mz, mz_tol=0.05).shape == (3, 2)
    assert eic[:, 1] == pytest.approx([40, 20, 0])
    assert window[:, 0] == pytest.approx([0.2])


def test_imms_scan_matches_tdfpy_conversions(tdf_dir, timsdata):
    with get_importer(tdf_dir) as importer:
        rows = importer.get_imms_scan(1)
        all_rows = importer.get_all_imms_scans()
    assert rows.shape == (4, 3)
    np.testing.assert_allclose(rows[:, 0], timsdata.index_to_mz(1, [1000, 1001, 1000, 3000]), rtol=1e-12)
    np.testing.assert_allclose(rows[:, 1], timsdata.scan_num_to_ook0(1, [3, 3, 7, 7]), rtol=1e-12)
    assert rows[:, 2] == pytest.approx([10, 20, 5, 40])
    assert len(all_rows) == 3


def test_imms_average_grid(tdf_dir, timsdata):
    with get_importer(tdf_dir, ms_level=2) as reader:
        for bins in (1, None):
            assert reader.get_imms_avg_scan(mzbins=bins)[:, 2].sum() == pytest.approx(7)
    with get_importer(tdf_dir) as importer:
        grid = importer.get_imms_avg_scan(mzbins=1)
        first = importer.get_imms_avg_scan(scan_range=(1, 1), mzbins=1)
    assert grid.shape[1] == 3
    assert grid[:, 2].sum() == pytest.approx(75 + 80)
    assert first[:, 2].sum() == pytest.approx(75)
    expected_ook0 = timsdata.scan_num_to_ook0(1, [3, 7, 12])
    np.testing.assert_allclose(np.unique(grid[:, 1]), np.sort(expected_ook0), rtol=1e-12)
    # Scan 3 holds tof 1000 in both frames: 10 + 30 * 2 (accumulation-normalised) = 70.
    ook0_3 = timsdata.scan_num_to_ook0(1, [3])[0]
    assert grid[np.isclose(grid[:, 1], ook0_3), 2].sum() == pytest.approx(10 + 20 + 60)


def test_missing_tdfpy_reports_unavailable_reader(tmp_path, monkeypatch):
    path = tmp_path / "tims.d"
    path.mkdir()
    (path / "analysis.tdf").write_bytes(b"")
    (path / "analysis.tdf_bin").write_bytes(b"")

    def missing():
        raise ImportError("Bruker timsTOF TIMS data need tdfpy")

    monkeypatch.setattr(tdf_module, "_load_timsdata", missing)
    with pytest.raises(VendorReaderUnavailableError, match="tdfpy"):
        get_importer(path)
