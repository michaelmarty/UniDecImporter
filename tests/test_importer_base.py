import importlib

import numpy as np
import pytest

from UniDecImporter.Importer import Importer


class DummyImporter(Importer):
    def __init__(self, path):
        super().__init__(path)
        self.scans = np.array([1, 3, 5])
        self.times = np.array([0.0, 1.0, 2.0])
        self.levels = np.array([1, 2, 1])
        self.scan_range = [1, 5]
        self.chrom_support = True
        self.cdms_support = True
        self.imms_support = True
        self._spectra = [
            np.array([[100, 1], [101, 2], [102, 1]], dtype=float),
            np.array([[100, 2], [101, 4], [102, 2]], dtype=float),
            np.array([[100, 3], [101, 6], [102, 3]], dtype=float),
        ]

    def get_all_scans(self):
        self.data = self._spectra
        return self.data

    def get_single_scan(self, scan):
        return self._spectra[self.get_scan_index(scan)]

    def get_avg_scan(self, scan_range=None, time_range=None, sum_mode=False):
        return self.avg_fast(scan_range, time_range, sum_mode=sum_mode)

    def get_tic(self):
        return np.column_stack((self.times, [np.sum(spectrum[:, 1]) for spectrum in self._spectra]))

    def get_all_imms_scans(self):
        self.immsdata = [
            np.array([[100, 1, 1], [100, 2, 2], [101, 1, 3], [101, 2, 4]], dtype=float)
            for _ in self.scans
        ]
        return self.immsdata


def test_base_metadata_and_lookup(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    assert importer.get_max_scan() == 5
    assert importer.get_max_time() == 2
    assert importer.get_scan_index(0) == 0
    assert importer.get_scan_index(4) == 2
    assert importer.get_scan_index(99) == 2
    assert importer.get_scan_time(3) == 1
    assert importer.get_time_scan(1.6) == 5
    assert importer.get_ms_order(3) == 2
    assert importer.get_scans_from_times((0.1, 1.9)) == [1, 5]
    assert importer.get_times_from_scans((1, 5)) == [0, 1, 2]
    with importer as entered:
        assert entered is importer


def test_base_ranges_averaging_and_centroiding(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    np.testing.assert_array_equal(importer.scan_range_from_inputs((-5, 99)), [1, 5])
    np.testing.assert_array_equal(importer.scan_range_from_inputs(time_range=(0.9, 0.9)), [3, 3])
    averaged = importer.get_avg_scan(scan_range=(1, 3))
    np.testing.assert_allclose(averaged[:, 1], [1.5, 3, 1.5], rtol=0.02)
    summed = importer.get_avg_scan(scan_range=(1, 3), sum_mode=True)
    np.testing.assert_allclose(summed[:, 1], [3, 6, 3], rtol=0.02)
    assert isinstance(importer.check_centroided(), bool)


def test_base_get_mz_localmax_uses_ppm_and_skips_unmatched_scans(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    importer._spectra = [
        np.array([[1000.002, 4], [1000.008, 9], [1000.020, 50]]),
        np.array([[999.980, 20], [1000.020, 30]]),
        np.array([[999.995, 7], [1000.001, 3]]),
    ]

    np.testing.assert_array_equal(importer.get_mz_localmax(1000, 10), [[1000.008, 9], [999.995, 7]])


def test_base_get_mz_localmax_empty_run(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    importer._spectra = []

    assert importer.get_mz_localmax(1000, 10) is None


def test_base_average_with_no_cached_spectra_in_range(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    importer._spectra = []

    assert importer.get_avg_scan(scan_range=(1, 3)) is None


@pytest.mark.parametrize(
    "scan_range",
    [
        pytest.param((5, 3), id="reversed-endpoints"),
        pytest.param((7, 9), id="above-last-scan"),
    ],
)
def test_base_average_clamps_mismatched_scan_range(tmp_path, scan_range):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)

    np.testing.assert_array_equal(importer.scan_range_from_inputs(scan_range), [5, 5])
    np.testing.assert_array_equal(
        importer.get_avg_scan(scan_range=scan_range),
        [[100, 3], [101, 6], [102, 3]],
    )


def test_base_chromatogram_cdms_and_imms(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    importer.index_scans(0, 1)
    # Only MS1 scans are indexed.
    assert [scan.scan_num for scan in importer.indexed_file.indexed_scans] == [1, 5]
    default_eic = importer.get_eic(101)
    assert default_eic.shape == (2, 2)
    np.testing.assert_array_equal(default_eic, importer.get_eic(101, 1.0))
    assert importer.get_cdms_data().shape == (9, 5)
    assert importer.get_imms_scan(3).shape == (4, 3)
    assert importer.get_imms_avg_scan(mzbins=1).shape[1] == 3


def test_base_imms_average_with_no_loaded_scans(tmp_path, monkeypatch):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)

    def load_empty_scans():
        importer.immsdata = []

    monkeypatch.setattr(importer, "get_all_imms_scans", load_empty_scans)

    assert importer.get_imms_avg_scan() is None
    assert importer.immsdata == []


@pytest.mark.parametrize(
    "mass, tolerance, expected",
    [
        pytest.param(100.25, 0.125, [[0.0, 5], [2.0, 0]], id="within-one-bin"),
        pytest.param(100.375, 0.125, [[0.0, 10], [2.0, 0]], id="ends-at-bin-edge"),
        pytest.param(101.5, 1.0, [[0.0, 80], [2.0, 7]], id="spans-empty-bin"),
    ],
)
def test_indexed_eic_mz_bin_boundaries(tmp_path, mass, tolerance, expected):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    importer._spectra[0] = np.array([
        [100.0, 32], [100.25, 2], [100.375, 3],
        [100.5, 5], [100.625, 64], [102.5, 11],
    ])
    importer._spectra[2] = np.array([[100.625, 7]])
    importer.index_scans(min_mz=99.5, bin_width=1)

    np.testing.assert_array_equal(importer.get_eic(mass, mz_tol=tolerance), expected)


def test_base_peak_chromatogram_uses_scan_maxima(tmp_path):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    tic = importer.get_tic()
    bpc = importer.get_bpc()
    np.testing.assert_array_equal(
        bpc,
        [[0.0, 2.0], [1.0, 4.0], [2.0, 6.0]],
    )
    assert bpc.shape == tic.shape
    np.testing.assert_array_equal(bpc[:, 0], tic[:, 0])
    assert np.all(bpc[:, 1] < tic[:, 1])
    np.testing.assert_array_equal(importer.get_bpi(), bpc)

    importer._spectra[1] = np.empty((0, 2))
    np.testing.assert_array_equal(importer.get_bpc()[:, 1], [2.0, 0.0, 6.0])


def test_chromatogram_dispatch(tmp_path, monkeypatch):
    path = tmp_path / "dummy.raw"
    path.write_bytes(b"x")
    importer = DummyImporter(path)
    calls = []
    monkeypatch.setattr(importer, "get_tic", lambda: calls.append(("TIC",)) or "tic")
    monkeypatch.setattr(importer, "get_bpc", lambda: calls.append(("BPC",)) or "bpc")
    monkeypatch.setattr(
        importer,
        "get_eic",
        lambda mz, mz_tol: calls.append(("EIC", mz, mz_tol)) or "eic",
    )

    assert importer.get_chrom() == "tic"
    assert importer.get_chrom(type="TIC") == "tic"
    assert importer.get_chrom(type="BPC") == "bpc"
    assert importer.get_chrom(type="BPI") == "bpc"
    assert importer.get_chrom(type="EIC", mz=100) == "eic"
    assert importer.get_chrom(type="XIC", mz=200, mz_tol=0.25) == "eic"
    assert calls == [
        ("TIC",),
        ("TIC",),
        ("BPC",),
        ("BPC",),
        ("EIC", 100, 1.0),
        ("EIC", 200, 0.25),
    ]

    with pytest.raises(ValueError, match="mz is required"):
        importer.get_chrom(type="EIC")
    with pytest.raises(ValueError, match="unsupported chromatogram type"):
        importer.get_chrom(type="unknown")


def test_base_abstract_and_capability_errors(tmp_path):
    path = tmp_path / "base.txt"
    path.write_text("1 2\n", encoding="utf-8")
    base = Importer(path)
    with pytest.raises(NotImplementedError):
        base.get_all_scans()
    with pytest.raises(NotImplementedError):
        base.get_avg_scan()
    with pytest.raises(NotImplementedError):
        base.get_single_scan(1)
    with pytest.raises(Exception):
        base.get_tic()
    with pytest.raises(Exception):
        base.get_cdms_data()
    with pytest.raises(Exception):
        base.get_imms_avg_scan()
    with pytest.raises(FileNotFoundError):
        Importer(tmp_path / "missing")


@pytest.fixture
def base_reader(tmp_path):
    path = tmp_path / "dummy.raw"
    path.touch()
    return DummyImporter(path)


@pytest.mark.parametrize(("scan_range", "times"), [
    ((1, 1), [0, 0.5, 1]),
    ((2, 3), [1, 1.5, 2]),
    ((5, 1), [2, 2, 2]),
])
def test_base_scan_range_time_endpoints(base_reader, scan_range, times):
    assert base_reader.get_times_from_scans(scan_range) == times


def test_base_profile_centroid_detection(base_reader):
    base_reader._spectra[0] = np.column_stack((np.arange(100, 106), np.ones(6)))

    assert base_reader.check_centroided() is False


def test_base_average_returns_spectra_when_merge_fails(base_reader, monkeypatch, capsys):
    module = importlib.import_module("UniDecImporter.Importer")

    def fail_merge(*args, **kwargs):
        raise ValueError("failed to merge")

    monkeypatch.setattr(module, "merge_spectra", fail_merge)
    result = base_reader.get_avg_scan(scan_range=(1, 3))

    np.testing.assert_array_equal(result, base_reader._spectra[:2])
    assert "Merge Spectra Error 2: failed to merge" in capsys.readouterr().out


def test_base_cached_open_average_without_scans(base_reader):
    base_reader.scans = np.array([], dtype=int)

    assert base_reader._avg_open_cached(None, None, False) is None
    assert base_reader.data is None


@pytest.mark.parametrize(("method", "args", "message"), [
    ("index_scans", (0, 1), "scan indexing is not supported"),
    ("get_eic", (100,), "chromatograms are not supported"),
    ("get_imms_scan", (1,), "ion-mobility data are not supported"),
    ("get_all_imms_scans", (), "ion mobility data are not supported"),
])
def test_base_unsupported_chromatogram_and_mobility(base_reader, method, args, message):
    base = Importer(base_reader._file_path)

    with pytest.raises(NotImplementedError, match=message):
        getattr(base, method)(*args)


def test_base_supported_capabilities_without_reader_implementations(base_reader):
    base = Importer(base_reader._file_path)
    base.chrom_support = base.imms_support = True

    with pytest.raises(NotImplementedError):
        base.get_tic()
    assert base.get_all_imms_scans() is None


def test_base_localmax_uses_cache_and_skips_zero_positions(base_reader):
    base_reader.data = [np.array([[0., 10.]]), np.array([[1., 5.]])]

    np.testing.assert_array_equal(base_reader.get_mz_localmax(1, 1e6), [[1., 5.]])
