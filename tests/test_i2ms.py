import sqlite3
from contextlib import closing

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.I2MS.I2MS import I2MSImporter


@pytest.mark.parametrize("suffix", [".i2ms", ".dmt"])
def test_i2ms_sparse_scan_selection(tmp_path, suffix):
    path = tmp_path / f"ions{suffix}"
    with closing(sqlite3.connect(path)) as database:
        database.execute(
            "CREATE TABLE Ion (Mz REAL, ScanNumber INTEGER, Slope REAL, InverseInjectionTimeSeconds REAL)"
        )
        database.executemany("INSERT INTO Ion VALUES (?, ?, ?, ?)", [
            (105.5, 10, 32, 8),
            (102.25, 7, 12, 4),
            (100.25, 2, 2, 1),
            (100.75, 5, 6, 2),
            (101.25, 5, 8, 2),
        ])
        database.commit()

    expected = np.array([
        [100.25, 2, 2, 1, -1],
        [100.75, 6, 5, 2, -1],
        [101.25, 8, 5, 2, -1],
        [102.25, 12, 7, 4, -1],
        [105.5, 32, 10, 8, -1],
    ])
    scan_range = (5, 7)
    with get_importer(path) as importer:
        assert isinstance(importer, I2MSImporter)
        np.testing.assert_array_equal(importer.get_cdms_data(), expected)
        np.testing.assert_array_equal(importer.get_cdms_data_by_scans(scan_range), expected[1:4])
        np.testing.assert_array_equal(
            importer.get_avg_scan(bins=1, scan_range=scan_range, sum_mode=True),
            [[100, 6], [101, 8], [102, 12]],
        )
        np.testing.assert_array_equal(
            importer.get_avg_scan(bins=1, scan_range=scan_range),
            [[100, 3], [101, 4], [102, 6]],
        )


@pytest.fixture
def i2ms(data_dir):
    importer = get_importer(data_dir / "CDMS" / "test_dmt_cdms.dmt")
    yield importer
    importer.close()


@pytest.mark.integration
def test_i2ms_metadata_and_scans(i2ms):
    assert isinstance(i2ms, I2MSImporter)
    assert i2ms.get_scan_range() == i2ms.scan_range
    assert i2ms.scan_range[1] > i2ms.scan_range[0]
    scans = i2ms.get_all_scans()
    assert len(scans) == len(i2ms.scans)
    assert all(scan.shape[1] == 2 for scan in scans)
    assert i2ms.get_single_scan(i2ms.scans[0]).shape[1] == 2
    assert sum(len(scan) for scan in i2ms.get_all_scans(threshold=0)) <= sum(map(len, scans))


@pytest.mark.integration
def test_i2ms_cdms_filter_and_average(i2ms):
    cdms = i2ms.get_cdms_data()
    assert cdms.shape[1] == 5 and len(cdms) > 100
    subset = i2ms.get_cdms_data_by_scans(i2ms.scan_range[:])
    np.testing.assert_array_equal(subset, cdms)
    average = i2ms.get_avg_scan(bins=2)
    assert average.shape[1] == 2
    assert average[:, 1].sum() == pytest.approx(cdms[:, 1].sum() / len(i2ms.scans))
    summed = i2ms.get_avg_scan(bins=2, sum_mode=True)
    assert summed[:, 1].sum() == pytest.approx(cdms[:, 1].sum())


@pytest.mark.integration
def test_i2ms_average_empty_scan_selection(i2ms):
    first_outside = i2ms.scan_range[1] + 1
    assert i2ms.get_avg_scan(scan_range=(first_outside, first_outside + 1)).shape == (0, 2)


@pytest.mark.integration
@pytest.mark.parametrize("bins", [0, -1], ids=["zero", "negative"])
def test_i2ms_average_rejects_nonpositive_bins(i2ms, bins):
    with pytest.raises(ValueError, match="bins must be positive"):
        i2ms.get_avg_scan(bins=bins, scan_range=tuple(i2ms.scan_range))


@pytest.mark.integration
def test_i2ms_close_is_idempotent(i2ms):
    i2ms.close()
    i2ms.close()
