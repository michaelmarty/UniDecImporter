"""Bruker BAF reader (baf2sql). Tests that read data need Bruker's baf2sql library."""

import os

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.Bruker import BrukerBAF
from UniDecImporter.Bruker.BrukerBAF import BrukerBAFImporter, find_baf2sql

from conftest import DATA, require_real_data

AMPK = DATA / "Bruker" / "AMPK_Native_MS1_R2.d"

needs_baf2sql = pytest.mark.skipif(find_baf2sql() is None, reason="Bruker baf2sql library not found")


def test_env_var_names_library_or_folder(tmp_path, monkeypatch):
    library = tmp_path / BrukerBAF._library_name()
    library.write_bytes(b"")
    monkeypatch.setenv(BrukerBAF.DLL_ENV, str(tmp_path))
    assert find_baf2sql() == str(library)
    monkeypatch.setenv(BrukerBAF.DLL_ENV, str(library))
    assert find_baf2sql() == str(library)


def test_env_var_is_not_second_guessed(tmp_path, monkeypatch):
    monkeypatch.setenv(BrukerBAF.DLL_ENV, str(tmp_path / "nowhere.dll"))
    assert find_baf2sql() is None
    with pytest.raises(BrukerBAF.Baf2SqlUnavailableError, match=BrukerBAF.DLL_ENV):
        BrukerBAF.load_baf2sql()


def test_missing_baf_file(tmp_path):
    (tmp_path / "empty.d").mkdir()
    with pytest.raises(FileNotFoundError):
        BrukerBAFImporter(tmp_path / "empty.d")


@pytest.fixture()
def ampk():
    return require_real_data(AMPK / "analysis.baf")


@needs_baf2sql
@pytest.mark.vendor
@pytest.mark.integration
def test_solarix_native_profile(ampk):
    before = sorted(os.listdir(AMPK))
    with get_importer(AMPK) as importer:
        assert isinstance(importer, BrukerBAFImporter)
        assert list(importer.scans) == [1]
        assert importer.get_ms_order(1) == 1
        assert importer.get_polarity() == "Positive"
        assert importer.metadata["InstrumentName"] == "solariX XR"
        assert importer.times[0] == pytest.approx(350.169 / 60)
        spectrum = importer.get_single_scan(1)
        tempdir = importer._tempdir
        tic, bpc = importer.get_tic(), importer.get_bpc()
        average = importer.get_avg_scan()
        summed = importer.get_avg_scan(sum_mode=True)
        binned = importer.get_avg_scan(mzbins=1)
    # A 2M-point transient gives about a million points over m/z 200-10000.
    assert spectrum.shape == (1027319, 2)
    assert spectrum[0, 0] == pytest.approx(202.75516, abs=1e-4)
    assert spectrum[-1, 0] == pytest.approx(9999.3927, abs=1e-3)
    assert np.all(np.diff(spectrum[:, 0]) > 0)
    # Native AMPK heterotrimer charge state; the base peak matches the stored maximum.
    assert spectrum[np.argmax(spectrum[:, 1]), 0] == pytest.approx(6163.39, abs=0.05)
    assert spectrum[:, 1].max() == pytest.approx(bpc[0, 1], rel=1e-3)
    assert tic[0, 1] > bpc[0, 1]
    assert np.array_equal(average, spectrum) and np.array_equal(summed, spectrum)
    assert binned[1, 0] - binned[0, 0] == pytest.approx(1.0)
    # Nothing is written into the data folder and the temporary copy is removed.
    assert sorted(os.listdir(AMPK)) == before
    assert not os.path.exists(tempdir)


@needs_baf2sql
@pytest.mark.vendor
@pytest.mark.integration
def test_solarix_line_spectrum(ampk):
    with get_importer(AMPK, spectrum_type="line") as importer:
        assert importer.centroided
        peaks = importer.get_single_scan(1)
        strong = importer.get_single_scan(1, threshold=1e9)
        eic = importer.get_eic(6163.37, mz_tol=0.01)
    assert peaks.shape == (289, 2)
    assert peaks[np.argmax(peaks[:, 1]), 0] == pytest.approx(6163.37, abs=0.01)
    assert 0 < len(strong) < len(peaks)
    assert eic[0, 1] == pytest.approx(peaks[:, 1].max())


@needs_baf2sql
@pytest.mark.vendor
@pytest.mark.integration
def test_ms_level_filter(ampk):
    with pytest.raises(ValueError, match="no matching spectra"):
        BrukerBAFImporter(AMPK, ms_level=2)
