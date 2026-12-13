import importlib
import sqlite3
import struct

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.Bruker.Bruker import BrukerTSFImporter, MzCalibration, bruker_data_kind
from UniDecImporter.ImporterFactory import VendorReaderUnavailableError

factory_module = importlib.import_module("UniDecImporter.ImporterFactory")
bruker_module = importlib.import_module("UniDecImporter.Bruker.Bruker")

# Calibration constants and reference points from a real timsTOF SCP TSF file.
CAL = dict(model_type=1, timebase=0.2, delay=81156.8, c0=315.81104652174207,
           c1=153013.06551655772, c2=-0.000624255479860644)
REFERENCE_MZ = np.array([2121.93315, 3059.96222, 4259.885574, 5459.808925])
REFERENCE_TOF = np.array([118075.53807112, 141728.35631134, 167166.46561287, 189209.17056318])
NUM_SAMPLES = 2000


def test_calibration_reproduces_bruker_reference_masses():
    calibration = MzCalibration(**CAL)
    ppm = (calibration.time_to_mz(REFERENCE_TOF) - REFERENCE_MZ) / REFERENCE_MZ * 1e6
    assert np.all(np.abs(ppm) < 1.0)
    assert calibration.mz_to_time(calibration.time_to_mz(150000.0)) == pytest.approx(150000.0)


def test_calibration_rejects_unknown_model():
    with pytest.raises(NotImplementedError):
        MzCalibration(**{**CAL, "model_type": 2})


def zstd_compress():
    """Return a zstd compressor: the stdlib one on Python 3.14+, else ``zstandard``."""
    try:
        from compression import zstd

        return zstd.compress
    except ImportError:
        zstandard = pytest.importorskip("zstandard")
        return zstandard.ZstdCompressor().compress


def test_temperature_correction_shifts_c1_by_ppm():
    calibration = MzCalibration(**CAL, t1=25.0, t2=22.0, dc1=20.0, dc2=-5.0)
    assert calibration.c1_at(25.0, 22.0) == calibration.c1
    assert calibration.c1_at() == calibration.c1
    expected = calibration.c1 * (1 - 1e-6 * (20.0 * 1.0 - 5.0 * 2.0))
    assert calibration.c1_at(26.0, 24.0) == pytest.approx(expected, rel=1e-15)
    shifted = calibration.index_to_mz(1500.0, 26.0, 24.0)
    assert shifted == pytest.approx(calibration.index_to_mz(1500.0, c1=expected), rel=1e-15)
    # m/z scales with C1, so the shift is about the drift in ppm.
    ppm = (shifted / calibration.index_to_mz(1500.0) - 1) * 1e6
    assert ppm == pytest.approx(-10.0, abs=0.01)
    assert calibration.mz_to_index(shifted, 26.0, 24.0) == pytest.approx(1500.0)


def test_calibration_matches_tdfpy():
    tdfpy_calibration = pytest.importorskip("tdfpy.calibration")
    ours = MzCalibration(**CAL, t1=25.0, t2=22.0, dc1=20.0, dc2=-5.0)
    theirs = tdfpy_calibration.MzCalibration(
        1, CAL["timebase"], CAL["delay"], 25.0, 22.0, 20.0, -5.0, CAL["c0"], CAL["c1"], CAL["c2"]
    )
    indices = np.linspace(0, 400000, 9)
    mz = np.array([500.0, 2000.0, 8000.0])
    for temps in [(25.0, 22.0), (25.7, 21.4), (23.0, 24.0)]:
        np.testing.assert_allclose(ours.index_to_mz(indices, *temps), theirs.index_to_mz(indices, *temps), rtol=1e-12)
        np.testing.assert_allclose(ours.mz_to_index(mz, *temps), theirs.mz_to_index(mz, *temps), rtol=1e-12)


def _shuffle_u32(values):
    return np.asarray(values, dtype="<u4").view(np.uint8).reshape(-1, 4).T.tobytes()


def write_tsf(directory, frames, polarity="+", profile=True, line=True, temperatures=None, msms_types=None):
    """Write a minimal TSF ``.d`` folder; *frames* is a list of (time_s, line_idx, line_int, profile)."""
    compress = zstd_compress()
    directory.mkdir()
    db = sqlite3.connect(directory / "analysis.tsf")
    db.executescript("""
        CREATE TABLE GlobalMetadata (Key TEXT PRIMARY KEY, Value TEXT);
        CREATE TABLE MzCalibration (Id INTEGER PRIMARY KEY, ModelType INTEGER, DigitizerTimebase REAL,
            DigitizerDelay REAL, T1 REAL, T2 REAL, dC1 REAL, dC2 REAL, C0, C1, C2, C3, C4);
        CREATE TABLE Frames (Id INTEGER PRIMARY KEY, Time REAL, Polarity CHAR(1), ScanMode INTEGER,
            MsMsType INTEGER, TimsId INTEGER, MaxIntensity INTEGER, SummedIntensities INTEGER,
            NumPeaks INTEGER, MzCalibration INTEGER, T1 REAL, T2 REAL, PropertyGroup INTEGER);
    """)
    db.executemany("INSERT INTO GlobalMetadata VALUES (?, ?)", [
        ("SchemaType", "TSF"), ("TimsCompressionType", "3"), ("DigitizerNumSamples", str(NUM_SAMPLES)),
        ("HasLineSpectra", "1" if line else "0"), ("HasProfileSpectra", "1" if profile else "0"),
    ])
    db.execute("INSERT INTO MzCalibration VALUES (1, 1, ?, ?, 25, 22, 20, 0, ?, ?, ?, 0, 0)",
               (CAL["timebase"], CAL["delay"], CAL["c0"], CAL["c1"], CAL["c2"]))
    blob = bytearray(b"\0" * 64)
    for frame_id, (time_s, line_idx, line_int, profile_values) in enumerate(frames, start=1):
        if line:
            line_block = compress(np.asarray(line_idx, "<f8").tobytes() + np.asarray(line_int, "<f4").tobytes())
        else:
            line_block = b""
        prof = compress(_shuffle_u32(profile_values)) if profile else b""
        offset = len(blob)
        blob += struct.pack("<II", 8 + len(line_block) + len(prof), len(line_block)) + line_block + prof
        t1, t2 = temperatures[frame_id - 1] if temperatures else (25, 22)
        msms = msms_types[frame_id - 1] if msms_types else 0
        db.execute("INSERT INTO Frames VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, 1, ?, ?, 1)",
                   (frame_id, time_s, polarity, msms, offset, int(max(line_int)), int(sum(line_int)),
                    len(line_idx) if line else 0, t1, t2))
    db.commit()
    db.close()
    (directory / "analysis.tsf_bin").write_bytes(bytes(blob))
    return directory


def _profile(peaks):
    values = np.zeros(NUM_SAMPLES, dtype=np.uint32)
    for index, height in peaks.items():
        values[index - 1:index + 2] = [height // 2, height, height // 2]
    return values


@pytest.fixture
def tsf_dir(tmp_path):
    frames = [
        (6.0, [100.25, 1500.5], [10.0, 40.0], _profile({100: 8, 1500: 40})),
        (12.0, [100.25, 1500.5], [30.0, 20.0], _profile({100: 30, 1500: 20})),
        (18.0, [700.0], [5.0], _profile({700: 6})),
    ]
    return write_tsf(tmp_path / "sample.d", frames)


def test_factory_dispatches_tsf_folder(tsf_dir):
    assert bruker_data_kind(tsf_dir) == "tsf"
    with get_importer(tsf_dir) as importer:
        assert isinstance(importer, BrukerTSFImporter)
        assert list(importer.scans) == [1, 2, 3]
        assert importer.times == pytest.approx([0.1, 0.2, 0.3])
        assert list(importer.levels) == [1, 1, 1]
        assert importer.scan_range == [1, 3]
        assert importer.get_polarity() == "Positive"
        assert importer.spectrum_type == "profile" and not importer.centroided
        assert importer.chrom_support


def test_profile_scan_uses_calibrated_sample_axis(tsf_dir):
    calibration = MzCalibration(**CAL)
    with get_importer(tsf_dir) as importer:
        scan = importer.get_single_scan(1)
        apex = scan[np.argmax(scan[:, 1])]
        assert apex[1] == 40
        assert apex[0] == pytest.approx(calibration.index_to_mz(1500))
        # Zeros are trimmed except the samples bordering each peak.
        assert len(scan) == 2 * 5
        assert np.all(np.diff(scan[:, 0]) > 0)


def test_profile_average_and_sum(tsf_dir):
    with get_importer(tsf_dir) as importer:
        summed = importer.get_avg_scan(sum_mode=True)
        average = importer.get_avg_scan()
        first_two = importer.get_avg_scan(scan_range=(1, 2), sum_mode=True)
        by_time = importer.get_avg_scan(time_range=(0.1, 0.2), sum_mode=True)
    assert summed[:, 1].max() == 60  # 40 + 20 at sample 1500
    assert average[:, 1] == pytest.approx(summed[:, 1] / 3)
    assert np.array_equal(first_two, by_time)
    # Each synthetic peak is [h/2, h, h/2]: frame 1 holds 16 + 80, frame 2 holds 60 + 40.
    assert first_two[:, 1].sum() == pytest.approx(196)
    assert summed[:, 1].sum() == pytest.approx(196 + 12)


def test_line_mode_reads_centroids(tsf_dir):
    calibration = MzCalibration(**CAL)
    with get_importer(tsf_dir, spectrum_type="line") as importer:
        assert importer.centroided
        scan = importer.get_single_scan(2)
        assert scan[:, 0] == pytest.approx(calibration.index_to_mz([100.25, 1500.5]))
        assert scan[:, 1] == pytest.approx([30.0, 20.0])
        assert len(importer.get_all_scans()) == 3
        assert importer.get_single_scan(2, threshold=25)[:, 1] == pytest.approx([30.0])
        for bins in (None, 1):
            assert importer.get_avg_scan(mzbins=bins, sum_mode=True)[:, 1].sum() == pytest.approx(105)
            assert importer.get_avg_scan(mzbins=bins)[:, 1].sum() == pytest.approx(35)


def test_chromatograms(tsf_dir):
    calibration = MzCalibration(**CAL)
    with get_importer(tsf_dir) as importer:
        tic = importer.get_tic()
        bpc = importer.get_bpc()
        mz = calibration.index_to_mz(1500.5)
        eic = importer.get_eic(mz, mz_tol=0.5)
        eic_window = importer.get_eic(mz, mz_tol=0.5, rt_range=(0.15, 0.35))
        assert importer.get_chrom("BPC").shape == (3, 2)
    assert tic[:, 1] == pytest.approx([50, 50, 5])
    assert bpc[:, 1] == pytest.approx([40, 30, 5])
    assert eic[:, 1] == pytest.approx([40, 20, 0])
    assert eic_window[:, 0] == pytest.approx([0.2, 0.3])


def test_line_fallback_without_profile_and_negative_polarity(tmp_path):
    frames = [(6.0, [100.0], [3.0], None)]
    path = write_tsf(tmp_path / "line_only.d", frames, polarity="-", profile=False)
    with get_importer(path) as importer:
        assert importer.spectrum_type == "line"
        assert importer.get_polarity(1) == "Negative"
        assert importer.get_avg_scan()[:, 1] == pytest.approx([3.0])


def test_invalid_spectrum_type(tsf_dir):
    with pytest.raises(ValueError, match="spectrum_type"):
        BrukerTSFImporter(str(tsf_dir), spectrum_type="bogus")


def test_reader_does_not_write_into_data_folder(tsf_dir):
    before = sorted(p.name for p in tsf_dir.iterdir())
    with get_importer(tsf_dir) as importer:
        importer.get_avg_scan()
    assert sorted(p.name for p in tsf_dir.iterdir()) == before


def test_baf_without_baf2sql_reports_missing_library(tmp_path, monkeypatch):
    path = tmp_path / "sample.d"
    path.mkdir()
    (path / "analysis.baf").write_bytes(b"")
    monkeypatch.setenv("BAF2SQL_DLL", str(tmp_path / "missing" / "baf2sql_c.dll"))
    with pytest.raises(VendorReaderUnavailableError, match="baf2sql"):
        get_importer(path)


def test_frame_temperatures_correct_mz(tmp_path):
    frames = [(6.0, [1500.5], [10.0], _profile({1500: 40})), (12.0, [1500.5], [10.0], _profile({1500: 40}))]
    path = write_tsf(tmp_path / "warm.d", frames, temperatures=[(25, 22), (26, 22)])
    calibration = MzCalibration(**CAL, t1=25, t2=22, dc1=20, dc2=0)
    with get_importer(path, spectrum_type="line") as importer:
        cool = importer.get_single_scan(1)[0, 0]
        warm = importer.get_single_scan(2)[0, 0]
    assert cool == pytest.approx(calibration.index_to_mz(1500.5), rel=1e-12)
    assert warm == pytest.approx(calibration.index_to_mz(1500.5, 26, 22), rel=1e-12)
    assert (warm / cool - 1) * 1e6 == pytest.approx(-20.0, abs=0.01)
    with get_importer(path) as importer:
        scan = importer.get_single_scan(2)
        average = importer.get_avg_scan()
    assert scan[np.argmax(scan[:, 1]), 0] == pytest.approx(calibration.index_to_mz(1500, 26, 22), rel=1e-12)
    # Equal-intensity frames at +0 and +1 K average to the +0.5 K calibration.
    assert average[np.argmax(average[:, 1]), 0] == pytest.approx(
        calibration.index_to_mz(1500, 25.5, 22), rel=1e-12)


def test_line_average_divides_by_all_selected_frames(tsf_dir):
    with get_importer(tsf_dir, spectrum_type="line") as importer:
        summed = importer.get_avg_scan(sum_mode=True)
        average = importer.get_avg_scan()
    assert average[:, 1] == pytest.approx(summed[:, 1] / 3)


def test_ms_level_filter(tmp_path):
    frames = [(6.0, [100.0], [3.0], _profile({100: 3})), (12.0, [200.0], [4.0], _profile({200: 4})),
              (18.0, [300.0], [5.0], _profile({300: 5}))]
    path = write_tsf(tmp_path / "msms.d", frames, msms_types=[0, 2, 0])
    with get_importer(path) as importer:
        assert list(importer.levels) == [1, 2, 1]
    with get_importer(path, ms_level=1) as importer:
        assert list(importer.scans) == [1, 3]
        assert importer.get_tic()[:, 1] == pytest.approx([3, 5])
    with get_importer(path, ms_level=2) as importer:
        assert list(importer.scans) == [2]
    with pytest.raises(ValueError, match="no matching frames"):
        BrukerTSFImporter(str(path), ms_level=3)


def test_eic_uses_profile_when_file_has_no_line_spectra(tmp_path):
    frames = [(6.0, [1500.0], [40.0], _profile({1500: 40})), (12.0, [100.0], [8.0], _profile({100: 8}))]
    path = write_tsf(tmp_path / "profile_only.d", frames, line=False)
    mz = MzCalibration(**CAL).index_to_mz(1500)
    with get_importer(path) as importer:
        assert not importer.has_line
        eic = importer.get_eic(mz, mz_tol=0.5)
    with pytest.raises(ValueError, match="no line spectra"):
        BrukerTSFImporter(str(path), spectrum_type="line")
    assert eic[:, 1] == pytest.approx([80, 0])  # 20 + 40 + 20 inside the window


def test_corrupt_frame_header_is_reported(tsf_dir):
    path = tsf_dir / "analysis.tsf_bin"
    data = bytearray(path.read_bytes())
    data[64:72] = struct.pack("<II", 4, 0)  # frame 1: length shorter than the header itself
    path.write_bytes(bytes(data))
    with get_importer(tsf_dir) as importer:
        with pytest.raises(ValueError, match="corrupt header"):
            importer.get_single_scan(1)
        assert len(importer.get_single_scan(2))


def test_truncated_frame_is_reported(tsf_dir):
    path = tsf_dir / "analysis.tsf_bin"
    path.write_bytes(path.read_bytes()[:-5])
    with get_importer(tsf_dir) as importer:
        with pytest.raises(ValueError, match="truncated"):
            importer.get_single_scan(3)


def test_missing_zstd_reports_unavailable_reader(tsf_dir, monkeypatch):
    def missing():
        raise ImportError("no zstd")

    monkeypatch.setattr(bruker_module, "_zstd_decompressor", missing)
    with pytest.raises(VendorReaderUnavailableError, match="Bruker reader"):
        get_importer(tsf_dir)


def test_agilent_folder_still_dispatches_to_agilent(tmp_path, monkeypatch):
    path = tmp_path / "agilent.d"
    (path / "AcqData").mkdir(parents=True)
    assert bruker_data_kind(path) is None
    monkeypatch.setattr(factory_module, "_is_windows_x64", lambda: False)
    with pytest.raises(VendorReaderUnavailableError, match="Agilent"):
        get_importer(path)


@pytest.mark.parametrize(("path", "prefix"), [
    ("\\\\server\\share dir\\run.d\\analysis.tsf", "file:////server/share%20dir/run.d/"),
    (r"C:\data\run.d\analysis.tsf", "file:///C:/data/run.d/"),
])
def test_sqlite_uri_handles_unc_and_drive_paths(monkeypatch, path, prefix):
    monkeypatch.setattr(bruker_module.os.path, "abspath", lambda value: value)
    uri = bruker_module._sqlite_readonly_uri(path)
    assert uri.startswith(prefix)
    assert uri.endswith("analysis.tsf?mode=ro&immutable=1")
