"""Sciex .wiff reader. Tests that read data need the Sciex assemblies (vendor/Sciex or SCIEX_WIFF_DIR)."""

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.ImporterFactory import (
    ImporterFactory,
    UnsupportedFormatError,
    VendorReaderUnavailableError,
    _is_windows_x64,
)
from UniDecImporter.Sciex import Sciex
from UniDecImporter.Sciex.Sciex import SciexImporter, find_sciex_dir

from conftest import DATA, require_real_data

NISTMAB = DATA / "Sciex" / "20230417_NIST-mAb_intact_25ng.wiff"

needs_sciex = pytest.mark.skipif(find_sciex_dir() is None, reason="Sciex assemblies not found")


def test_env_var_folder_is_not_second_guessed(tmp_path, monkeypatch):
    monkeypatch.setenv(Sciex.DLL_ENV, str(tmp_path))
    assert find_sciex_dir() is None
    (tmp_path / "BlaisWiff.dll").write_bytes(b"")
    (tmp_path / "WiffReaderCOM.dll").write_bytes(b"")
    assert find_sciex_dir() == str(tmp_path)


@pytest.mark.skipif(not _is_windows_x64(), reason="Sciex reader is Windows x86-64 only")
def test_missing_assemblies_report_vendor_error(tmp_path, monkeypatch):
    wiff = tmp_path / "x.wiff"
    wiff.write_bytes(b"\0" * 16)
    monkeypatch.setenv(Sciex.DLL_ENV, str(tmp_path / "nowhere"))
    monkeypatch.setattr(Sciex, "_MODEL", None)
    with pytest.raises(VendorReaderUnavailableError, match=Sciex.DLL_ENV):
        ImporterFactory.create_importer(wiff)


@pytest.mark.skipif(not _is_windows_x64(), reason="Sciex reader is Windows x86-64 only")
def test_missing_wiff_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        ImporterFactory.create_importer(tmp_path / "absent.wiff")


def test_wiff2_is_explicitly_unsupported(tmp_path):
    with pytest.raises(UnsupportedFormatError, match=r"\.wiff"):
        ImporterFactory.create_importer(tmp_path / "run.wiff2")


@pytest.fixture()
def nistmab():
    require_real_data(NISTMAB.with_name(NISTMAB.name + ".scan"))
    return require_real_data(NISTMAB, minimum_size=1000)


@needs_sciex
@pytest.mark.vendor
@pytest.mark.integration
def test_zenotof_intact_mab(nistmab):
    with get_importer(nistmab) as importer:
        assert isinstance(importer, SciexImporter)
        assert importer.sample_names == ["NIST-mAb_intact_25ng"]
        assert (importer.sample, importer.experiment) == (0, 0)
        assert importer.info[3] == "TOF MS"
        assert importer.get_polarity() == "Positive"
        assert importer.get_ms_order(1) == 1
        assert len(importer.scans) == 771
        assert importer.times[0] == pytest.approx(0.0125333, abs=1e-6)
        assert importer.times[-1] == pytest.approx(9.99465, abs=1e-5)

        scan = importer.get_single_scan(400)
        assert scan.shape == (30088, 2)
        assert scan[0, 0] == pytest.approx(500.00484, abs=1e-4)
        assert scan[:, 1].max() == pytest.approx(701.0)

        tic = importer.get_tic()
        assert tic.shape == (771, 2)
        assert tic[np.argmax(tic[:, 1]), 0] == pytest.approx(6.8574, abs=1e-4)

        avg = importer.get_avg_scan(time_range=[6.6, 7.2])
        assert avg[np.argmax(avg[:, 1]), 0] == pytest.approx(2745.42, abs=0.05)

        eic = importer.get_eic(2905, 5)
        assert eic.shape == (771, 2)
        assert eic[np.argmax(eic[:, 1]), 0] == pytest.approx(6.8574, abs=1e-4)


@needs_sciex
@pytest.mark.vendor
@pytest.mark.integration
def test_unknown_experiment_is_rejected(nistmab):
    with pytest.raises(ValueError, match="available"):
        SciexImporter(nistmab, experiment=3)
