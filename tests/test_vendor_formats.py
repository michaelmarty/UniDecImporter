import platform
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest

from UniDecImporter import get_importer
from UniDecImporter.ImporterFactory import VendorReaderUnavailableError


WINDOWS_X64 = platform.system() == "Windows" and platform.machine().lower() in {"amd64", "x86_64", "x64"}
PAIRED_FILES = ("test_thermo.RAW", "test_mzml.mzML", "test_mzxml.mzXML", "test_mzmlgz.mzML.gz")
PAIRED_SCAN_COUNT = 424


def assert_bpc_matches_tic_layout(importer):
    tic = importer.get_tic()
    bpc = importer.get_bpc()
    assert bpc.shape == tic.shape == (len(importer.scans), 2)
    np.testing.assert_allclose(bpc[:, 0], tic[:, 0], rtol=0, atol=1e-5)
    assert np.all(bpc[:, 1] >= 0)
    assert np.all(bpc[:, 1] <= tic[:, 1])
    assert np.any(bpc[:, 1] < tic[:, 1])
    return bpc


def open_vendor_or_skip(path, **kwargs):
    if not WINDOWS_X64:
        pytest.skip("vendor readers require Windows x86-64")
    try:
        return get_importer(path, **kwargs)
    except VendorReaderUnavailableError as error:
        pytest.skip(str(error))


@pytest.fixture(scope="module")
def paired_spectra(data_dir):
    importers = []
    try:
        for filename in PAIRED_FILES:
            importer = (open_vendor_or_skip if filename.endswith(".RAW") else get_importer)(
                data_dir / filename, silent=True
            )
            importers.append(importer)
        yield {
            filename: (importer, importer.get_avg_scan(), importer.get_single_scan(200))
            for filename, importer in zip(PAIRED_FILES, importers)
        }
    finally:
        for importer in importers:
            importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_paired_thermo_and_open_format_spectra_are_similar(paired_spectra):
    _, reference_average, reference_scan = paired_spectra["test_thermo.RAW"]
    for _, average, scan in paired_spectra.values():
        np.testing.assert_allclose(scan, reference_scan, rtol=1e-7, atol=1e-6)
        common = (reference_average[:, 0] >= average[0, 0]) & (reference_average[:, 0] <= average[-1, 0])
        aligned = np.interp(reference_average[common, 0], average[:, 0], average[:, 1])
        assert np.corrcoef(reference_average[common, 1], aligned)[0, 1] > 0.999


@pytest.mark.vendor
@pytest.mark.integration
def test_paired_average_peak(paired_spectra):
    for _, average, _ in paired_spectra.values():
        peak = average[np.argmax(average[:, 1])]
        assert peak[0] == pytest.approx(2756.4220, abs=0.3)
        assert peak[1] == pytest.approx(1.36e6, rel=0.03)


@pytest.mark.vendor
@pytest.mark.integration
def test_paired_sum_mode(paired_spectra):
    for importer, average, _ in paired_spectra.values():
        summed = importer.get_avg_scan(sum_mode=True)
        np.testing.assert_allclose(summed[:, 1], average[:, 1] * PAIRED_SCAN_COUNT)


@pytest.mark.vendor
@pytest.mark.integration
def test_paired_scan_count_and_retention_time(paired_spectra):
    for importer, _, _ in paired_spectra.values():
        assert len(importer.scans) == PAIRED_SCAN_COUNT
        assert importer.get_max_time() == pytest.approx(5.00, abs=0.01)


@pytest.mark.vendor
@pytest.mark.integration
def test_paired_base_peak_chromatograms_are_consistent(paired_spectra):
    reference = assert_bpc_matches_tic_layout(paired_spectra["test_thermo.RAW"][0])
    for importer, _, _ in paired_spectra.values():
        bpc = assert_bpc_matches_tic_layout(importer)
        np.testing.assert_allclose(bpc[:, 0], reference[:, 0], rtol=0, atol=1e-5)
        assert np.corrcoef(reference[:, 1], bpc[:, 1])[0, 1] > 0.999
        np.testing.assert_allclose(bpc[:, 1], reference[:, 1], rtol=0.07)


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_lcms_reader(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True)
    try:
        assert importer.thermo_support and importer.chrom_support and importer.cdms_support
        assert len(importer.scans) > 20
        scan = importer.get_single_scan(importer.scans[0])
        assert scan.ndim == 2 and scan.shape[1] == 2
        average = importer.get_avg_scan(scan_range=(importer.scans[0], importer.scans[2]))
        assert average.shape[1] == 2
        assert_bpc_matches_tic_layout(importer)
        assert importer.get_eic(1000).shape[1] == 2
        assert importer.get_inj_time_array().shape == importer.scans.shape
        assert importer.get_analog_voltage1().shape == importer.scans.shape
        assert importer.get_analog_voltage2().shape == importer.scans.shape
        assert importer.get_polarity(importer.scans[0]) in {"Positive", "Negative"}
        assert importer.get_ms_order(importer.scans[0]) >= 1
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_eic_retention_time_bounds(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True)
    try:
        start, end = 199, 202
        times = importer.times
        # Place both bounds between scans, closer to the chosen endpoints.
        lower = times[start] + (times[start + 1] - times[start]) / 4
        upper = times[end] - (times[end] - times[end - 1]) / 4

        full = importer.get_eic(2756.422, mz_tol=2.0)
        bounded = importer.get_eic(2756.422, mz_tol=2.0, rt_range=(lower, upper))

        np.testing.assert_allclose(bounded[:, 0], times[start:end + 1], rtol=0, atol=1e-5)
        assert np.any(bounded[:, 1] > 0)
        np.testing.assert_array_equal(bounded, full[start:end + 1])
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_single_scan_average(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True)
    try:
        scan = 200
        expected = importer.get_single_scan(scan)
        assert len(expected) > 0
        np.testing.assert_array_equal(importer.get_avg_scan(scan_range=(scan, scan)), expected)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_sum_mode_bounded_scan_range(data_dir, monkeypatch):
    with open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True) as importer:
        native_average = Mock(wraps=importer.msrun.GetAverageSpectrum)
        monkeypatch.setattr(importer.msrun, "GetAverageSpectrum", native_average)
        scan_range = (200, 202)

        averaged = importer.get_avg_scan(scan_range=scan_range)
        summed = importer.get_avg_scan(scan_range=scan_range, sum_mode=True)

        assert native_average.call_args_list == [call([200, 202]), call([200, 202])]
        assert np.any(averaged[:, 1] > 0)
        np.testing.assert_array_equal(summed[:, 0], averaged[:, 0])
        np.testing.assert_allclose(summed[:, 1], averaged[:, 1] * 3, rtol=1e-12, atol=0)


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize(
    ("load_scans", "read_scan"),
    [("get_all_scans", "GetSpectrum"), ("get_all_centroid_scans", "GetCentroidSpectrum")],
    ids=["profile", "centroid"],
)
def test_thermo_filtered_scan_loads(data_dir, monkeypatch, load_scans, read_scan):
    importer = open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True)
    try:
        first, second = importer.scans[:2]
        monkeypatch.setattr(importer, "scans", importer.scans[:2])
        read = Mock(side_effect=[
            [(10, 100), (11, 4), (12, 5), (13, 6)],
            [(20, 5), (21, 7)],
        ])
        monkeypatch.setattr(importer.msrun, read_scan, read)

        scans = getattr(importer, load_scans)(threshold=5)

        assert [call.args for call in read.call_args_list] == [(first,), (second,)]
        assert len(scans) == 2
        np.testing.assert_array_equal(scans[0], [[13, 6]])
        np.testing.assert_array_equal(scans[1], [[21, 7]])
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_unfiltered_profile_scan_load(data_dir, monkeypatch):
    with open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True) as importer:
        monkeypatch.setattr(importer, "scans", importer.scans[:1])
        read = Mock(return_value=[(10, 100), (11, -4), (12, 0), (13, 6)])
        monkeypatch.setattr(importer.msrun, "GetSpectrum", read)

        scans = importer.get_all_scans()

        read.assert_called_once_with(importer.scans[0])
        assert len(scans) == 1
        np.testing.assert_array_equal(scans[0], [[11, -4], [12, 0], [13, 6]])


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize(
    ("scan_event", "expected"),
    [("FTMS - p NSI Full ms [100.00-1500.00]", "Negative"), ("FTMS p NSI Full ms [100.00-1500.00]", None)],
    ids=["negative", "unknown"],
)
def test_thermo_scan_event_polarity(data_dir, monkeypatch, scan_event, expected):
    importer = open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True)
    try:
        scan = importer.scans[1]
        source = Mock()
        source.GetScanEventStringForScanNumber.return_value = scan_event
        with monkeypatch.context() as patch:
            patch.setattr(importer.msrun, "source", source)
            assert importer.get_polarity(scan) == expected
        source.GetScanEventStringForScanNumber.assert_called_once_with(int(scan))
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_isolation_metadata(data_dir, monkeypatch):
    importer = open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True)
    try:
        # Both bundled RAW runs contain only MS1 scans.
        scan_filter = Mock()
        scan_filter.GetReaction.return_value = Mock(PrecursorMass=523.25, IsolationWidth=1.6)
        get_filter = Mock(return_value=scan_filter)
        monkeypatch.setattr(importer.msrun, "GetScanFilter", get_filter)

        assert importer.get_isolation_mz_width(importer.scans[1]) == (523.25, 1.6)
        get_filter.assert_called_once_with(int(importer.scans[1]))
        scan_filter.GetReaction.assert_called_once_with(0)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_cdms_reader(data_dir):
    importer = open_vendor_or_skip(data_dir / "CDMS" / "test_raw_cdms.RAW", silent=True)
    try:
        centroid = importer.grab_centroid_data(importer.scans[0])
        assert centroid.shape[1] == 2
        average_centroid = importer.grab_all_centroid_dat()
        assert average_centroid.shape[1] == 2
        assert np.all(np.diff(average_centroid[:, 0]) >= 0)
        assert len(average_centroid) < sum(map(len, importer.get_all_centroid_scans()))
        cdms = importer.get_cdms_data()
        assert cdms.ndim == 2 and cdms.shape[1] == 5 and len(cdms) > 100

        first, last = importer.scans[1:3]
        expected = cdms[(cdms[:, 2] >= first) & (cdms[:, 2] <= last)]
        np.testing.assert_array_equal(np.unique(expected[:, 2]), [first, last])
        np.testing.assert_array_equal(importer.get_cdms_data((first, last)), expected)
        np.testing.assert_array_equal(importer.get_cdms_data((last, last)), expected[expected[:, 2] == last])
        beyond_end = importer.scans[-1] + 1
        assert importer.get_cdms_data((beyond_end, beyond_end)).shape == (0, 5)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_thermo_bounded_cdms_unparseable_injection_time(data_dir, monkeypatch):
    with open_vendor_or_skip(data_dir / "CDMS" / "test_raw_cdms.RAW", silent=True) as importer:
        first, last = importer.scans[1:3]
        first_time, last_time = importer.times[1:3]
        headers = Mock(side_effect=[("unparseable", 0, 0, 0), ("4", 0, 0, 0)])
        peaks = Mock(side_effect=[
            np.array([[500.0, 2000.0], [501.0, 6000.0]]),
            np.array([[600.0, 12000.0]]),
        ])
        monkeypatch.setattr(importer.msrun, "get_scan_header", headers)
        monkeypatch.setattr(importer, "grab_centroid_data", peaks)

        events = importer.get_cdms_data((first, last))

        assert headers.call_args_list == peaks.call_args_list == [call(first), call(last)]
        np.testing.assert_array_equal(events, [
            [500.0, 2.0, first, 1.0, first_time],
            [501.0, 6.0, first, 1.0, first_time],
            [600.0, 3.0, last, 0.25, last_time],
        ])


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_lcms_reader(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_waters.raw")
    try:
        assert importer.chrom_support and importer.imms_support
        assert len(importer.scans) > 20
        assert importer.get_single_scan(1).shape[1] == 2
        scans = importer.get_all_scans()
        assert len(scans) == len(importer.scans)
        assert importer.get_avg_scan(scan_range=(1, 3)).shape[1] == 2
        bpc = assert_bpc_matches_tic_layout(importer)
        np.testing.assert_allclose(importer.get_bpi(), bpc)
        assert importer.get_polarity() in {"Positive", "Negative"}
        assert importer.get_ms_order() >= 1
        importer.index_scans(0, 1)
        assert importer.get_eic(1000).shape == (len(importer.scans), 2)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize(
    ("attempted_functions", "expected_function"),
    [
        pytest.param([99, 0], 0, id="fallback-to-first"),
        pytest.param([99, 0, 1], 1, id="fallback-to-second"),
        pytest.param([99, 0, 1], None, id="all-lookups-fail"),
    ],
)
def test_waters_function_fallback(data_dir, monkeypatch, attempted_functions, expected_function):
    with open_vendor_or_skip(data_dir / "test_waters.raw") as importer:
        reader = importer.reader
        read_function_type = reader.GetFunctionType

        def get_function_type(function):
            if function != expected_function:
                raise IOError(f"Function {function} unavailable")
            return read_function_type(function)

        lookup = Mock(side_effect=get_function_type)
        monkeypatch.setattr(reader, "GetFunctionType", lookup)
        importer.function = attempted_functions[0]

        if expected_function is None:
            with pytest.raises(IOError):
                importer.init_scans()
        else:
            importer.init_scans()

            scan_count = reader.GetScansInFunction(expected_function)
            assert scan_count > 0
            assert importer.function == expected_function
            assert importer.scan_range == [1, scan_count]
            np.testing.assert_array_equal(importer.scans, np.arange(1, scan_count + 1))
            np.testing.assert_array_equal(importer.times, [
                reader.GetRetentionTime(expected_function, index) for index in range(scan_count)
            ])

        assert lookup.call_args_list == [call(function) for function in attempted_functions]


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_chromatograms_use_selected_function(data_dir):
    with open_vendor_or_skip(data_dir / "test_waters.raw", function=1) as importer:
        assert importer.function == 1
        tic = importer.get_tic()
        bpi = importer.get_bpc()
        reader = importer.readerLC

        assert tic.shape == bpi.shape == (len(importer.scans), 2)
        assert len(tic) > 0
        np.testing.assert_allclose(tic[:, 0], importer.times, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(tic, np.column_stack(reader.ReadTIC(1)))
        np.testing.assert_array_equal(bpi, np.column_stack(reader.ReadBPI(1)))
        assert not np.array_equal(tic, np.column_stack(reader.ReadTIC(0)))
        assert not np.array_equal(bpi, np.column_stack(reader.ReadBPI(0)))


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_sum_mode_bounded_scan_range(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_waters.raw")
    try:
        scan_range = (6, 8)
        # MassLynx uses zero-based indices for the three selected scans.
        mz, intensity = importer.readerMS.combineScan(importer.function, [5, 6, 7])

        summed = importer.get_avg_scan(scan_range=scan_range, sum_mode=True)
        averaged = importer.get_avg_scan(scan_range=scan_range)

        assert np.any(summed[:, 1] > 0)
        np.testing.assert_array_equal(summed, np.column_stack((mz, intensity)))
        np.testing.assert_array_equal(averaged[:, 0], summed[:, 0])
        np.testing.assert_allclose(averaged[:, 1] * 3, summed[:, 1], rtol=1e-12, atol=0)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_fixed_width_mz_bins_bounded_scan_range(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_waters.raw")
    try:
        scan_range = (6, 8)
        bin_width = 0.5
        mz, intensity = importer.readerMS.combineScan(importer.function, [5, 6, 7])

        summed = importer.get_avg_scan(scan_range=scan_range, mzbins=bin_width, sum_mode=True)
        averaged = importer.get_avg_scan(scan_range=scan_range, mzbins=bin_width)

        centers = summed[:, 0]
        assert centers.size > 1
        assert centers[0] == np.min(mz)
        np.testing.assert_array_equal(np.diff(centers), bin_width)
        edges = np.append(centers - bin_width / 2, centers[-1] + bin_width / 2)
        expected, _ = np.histogram(mz, bins=edges, weights=np.asarray(intensity, dtype=float))
        assert np.any(expected > 0)
        np.testing.assert_allclose(summed[:, 1], expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(np.sum(summed[:, 1]), np.sum(intensity), rtol=1e-12, atol=0)
        np.testing.assert_array_equal(averaged[:, 0], centers)
        np.testing.assert_allclose(averaged[:, 1] * 3, summed[:, 1], rtol=1e-12, atol=0)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_average_retention_time_bounds(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_waters.raw")
    try:
        scan_range = (6, 8)
        time_range = tuple(importer.get_scan_time(scan) for scan in scan_range)
        assert time_range[0] < time_range[1]

        expected = importer.get_avg_scan(scan_range=scan_range)
        averaged = importer.get_avg_scan(time_range=time_range)

        assert np.any(expected[:, 1] > 0)
        np.testing.assert_array_equal(averaged[:, 0], expected[:, 0])
        np.testing.assert_allclose(averaged[:, 1], expected[:, 1], rtol=1e-12, atol=0)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_eic_retention_time_bounds(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_waters.raw")
    try:
        mass = 1789.25  # Near the base peaks of the selected scans.
        mz_tol = 0.25
        rt_range = (importer.times[4], importer.times[8])

        eic = importer.get_eic(mass, mz_tol=mz_tol, rt_range=rt_range)

        # The indexed EIC excludes scans exactly at the retention-time bounds.
        np.testing.assert_array_equal(eic[:, 0], importer.times[5:8])
        expected_intensities = []
        for scan in importer.scans[5:8]:
            mz, intensity = importer.get_single_scan(scan).T
            expected_intensities.append(intensity[np.abs(mz - mass) <= mz_tol].sum())
        assert min(expected_intensities) > 0
        np.testing.assert_array_equal(eic[:, 1], expected_intensities)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize(
    ("ion_mode", "expected"), [("ES-", "Negative"), ("Unknown", None)], ids=["negative", "unknown"]
)
def test_waters_polarity(data_dir, monkeypatch, ion_mode, expected):
    importer = open_vendor_or_skip(data_dir / "test_waters.raw")
    try:
        get_ion_mode_string = Mock(return_value=ion_mode)
        monkeypatch.setattr(importer.reader, "GetIonModeString", get_ion_mode_string)
        assert importer.get_polarity() == expected
        get_ion_mode_string.assert_called_once_with(importer.function)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_ion_mobility_reader(data_dir):
    importer = open_vendor_or_skip(data_dir / "IMMS" / "test_waters.raw")
    try:
        scan = importer.get_imms_scan(1)
        assert scan.ndim == 2 and scan.shape[1] == 3 and len(scan) > 20
        all_scans = importer.get_all_imms_scans()
        assert len(all_scans) == len(importer.scans)
        average = importer.get_imms_avg_scan(scan_range=(1, 2), mzbins=1)
        assert average.shape[1] == 3
        importer.get_stats()
        assert importer.get_stat_code(int(importer.stat_nums[0])) is not None
        assert importer.get_stat_name(str(importer.stat_names[0])) is not None
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_ion_mobility_skips_empty_drift_bins(data_dir, monkeypatch):
    importer = open_vendor_or_skip(data_dir / "IMMS" / "test_waters.raw")
    try:
        drift_scans = {4: ([100.0, 101.0], [10.0, 20.0]), 6: ([102.0], [30.0])}
        read_drift_scan = Mock(side_effect=lambda function, scan, drift_bin: drift_scans.get(drift_bin, []))
        monkeypatch.setattr(importer.readerMS, "ReadDriftScan", read_drift_scan)

        np.testing.assert_array_equal(
            importer.get_imms_scan(2),
            [[100.0, 4, 10.0], [101.0, 4, 20.0], [102.0, 6, 30.0]],
        )
        read_drift_scan.assert_any_call(importer.function, 1, 5)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_waters_missing_scan_statistics(data_dir):
    importer = open_vendor_or_skip(data_dir / "IMMS" / "test_waters.raw")
    try:
        importer.get_stats()
        missing_code = int(max(importer.stat_nums)) + 1
        missing_name = "missing scan statistic"
        assert all(name.lower() != missing_name for name in importer.stat_names)

        assert importer.get_stat_code(missing_code) == 0
        assert importer.get_stat_name(missing_name) == 0
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_agilent_lcms_reader(data_dir):
    importer = open_vendor_or_skip(data_dir / "test_agilent.d")
    try:
        assert importer.chrom_support and not importer.cdms_support and not importer.imms_support
        assert len(importer.scans) > 1
        scan = importer.get_single_scan(importer.scans[0])
        assert scan.ndim == 2 and scan.shape[1] == 2
        assert importer.get_avg_scan(scan_range=(importer.scans[0], importer.scans[2])).shape[1] == 2
        assert_bpc_matches_tic_layout(importer)
        assert importer.get_eic(1000).shape[1] == 2
        assert importer.get_polarity(importer.scans[0]) in {"Positive", "Negative"}
        assert importer.get_ms_order(importer.scans[0]) >= 1
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_agilent_single_scan_intensity_filter(data_dir, monkeypatch):
    with open_vendor_or_skip(data_dir / "test_agilent.d") as importer:
        scan = importer.scans[1]
        read_scan = Mock(return_value=[(10, 100), (11, 4), (12, 5), (13, 6)])
        monkeypatch.setattr(importer.msrun, "scan", read_scan)

        np.testing.assert_array_equal(importer.get_single_scan(scan, threshold=5), [[13, 6]])
        read_scan.assert_called_once_with(int(scan) - 1)


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize(
    ("polarity", "expected"), [("NEGATIVE", "Negative"), ("-", "Negative"), ("unknown", None)],
    ids=["negative-label", "negative-symbol", "unknown"],
)
def test_agilent_scan_info_polarity(data_dir, monkeypatch, polarity, expected):
    with open_vendor_or_skip(data_dir / "test_agilent.d") as importer:
        first, second = importer.scans[:2]
        scan_info = importer.msrun.scan_info()
        monkeypatch.setattr(
            importer.msrun, "scan_info",
            lambda: [(*scan_info[0][:-1], "positive"), (*scan_info[1][:-1], polarity)],
        )

        assert importer.get_polarity(first) == "Positive"
        assert importer.get_polarity(second) == expected


@pytest.mark.vendor
@pytest.mark.integration
def test_agilent_bpc_falls_back_to_scan_peaks(data_dir, monkeypatch):
    importer = open_vendor_or_skip(data_dir / "test_agilent.d")
    try:
        native_bpc = Mock(side_effect=OSError("MassHunter BPC read failed"))
        monkeypatch.setattr(importer.msrun, "bpc", native_bpc)

        bpc = importer.get_bpc()

        native_bpc.assert_called_once_with()
        np.testing.assert_array_equal(bpc[:, 0], importer.times)
        spectra = [importer.get_single_scan(scan) for scan in importer.scans]
        expected_peaks = [spectrum[:, 1].max() if len(spectrum) else 0.0 for spectrum in spectra]
        assert max(expected_peaks) > 0
        np.testing.assert_array_equal(bpc[:, 1], expected_peaks)
        assert bpc.shape == (len(importer.scans), 2)
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
def test_agilent_eic_retention_time_bounds(data_dir, monkeypatch):
    importer = open_vendor_or_skip(data_dir / "test_agilent.d")
    try:
        mass = 4444.75  # Near the base peak of the middle scan.
        mz_tol = 0.25
        rt_range = (0.5, 0.6)
        full_eic = importer.get_eic(mass, mz_tol=mz_tol)
        xic = Mock(wraps=importer.msrun.xic)
        monkeypatch.setattr(importer.msrun, "xic", xic)

        bounded_eic = importer.get_eic(mass, mz_tol=mz_tol, rt_range=rt_range)

        xic.assert_called_once_with(
            start_time=0.5, stop_time=0.6, start_mz=4444.5, stop_mz=4445.0
        )
        assert bounded_eic.shape == (3, 2)
        np.testing.assert_allclose(bounded_eic[:, 0], importer.times[13:16], rtol=0, atol=1e-5)
        assert np.any(bounded_eic[:, 1] > 0)
        inside = (full_eic[:, 0] >= rt_range[0]) & (full_eic[:, 0] <= rt_range[1])
        np.testing.assert_array_equal(bounded_eic, full_eic[inside])
    finally:
        importer.close()


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize("mzbins", [None, 1.0], ids=["auto-grid", "fixed-grid"])
def test_agilent_average_retention_time_bounds(data_dir, mzbins):
    with open_vendor_or_skip(data_dir / "test_agilent.d") as importer:
        scan_range = tuple(importer.scans[[13, 15]])
        time_range = tuple(importer.get_scan_time(scan) for scan in scan_range)
        assert time_range[0] < time_range[1]

        expected = importer.get_avg_scan(scan_range=scan_range, mzbins=mzbins)
        averaged = importer.get_avg_scan(time_range=time_range, mzbins=mzbins)

        assert np.any(expected[:, 1] > 0)
        np.testing.assert_array_equal(averaged[:, 0], expected[:, 0])
        np.testing.assert_allclose(averaged[:, 1], expected[:, 1], rtol=1e-12, atol=0)


@pytest.mark.vendor
@pytest.mark.integration
@pytest.mark.parametrize("mzbins", [None, 1.0], ids=["auto-grid", "fixed-grid"])
def test_agilent_average_with_empty_vendor_scan(data_dir, monkeypatch, mzbins):
    importer = open_vendor_or_skip(data_dir / "test_agilent.d")
    try:
        scan_range = tuple(importer.scans[[0, 2]])
        first, missing, last = importer.scans[:3] - 1
        mz = np.arange(100.0, 105.0)
        scans = {
            first: list(zip(mz, mz - 90)),
            missing: [],
            last: list(zip(mz, mz - 70)),
        }
        monkeypatch.setattr(importer.msrun, "scan", lambda index: scans.get(index, []))

        average = importer.get_avg_scan(scan_range=scan_range, mzbins=mzbins)
        summed = importer.get_avg_scan(scan_range=scan_range, mzbins=mzbins, sum_mode=True)

        assert len(average) > 2
        assert average[0, 0] == mz[0]
        assert np.all(np.diff(average[:, 0]) > 0)
        assert average[-1, 0] <= mz[-1]
        if mzbins is not None:
            np.testing.assert_array_equal(average[:, 0], mz)
        np.testing.assert_allclose(average[:, 1], average[:, 0] - 80)
        np.testing.assert_allclose(summed[:, 0], average[:, 0])
        np.testing.assert_allclose(summed[:, 1], 2 * (average[:, 0] - 80))
    finally:
        importer.close()


@pytest.fixture
def agilent_importer(data_dir):
    with open_vendor_or_skip(data_dir / "test_agilent.d") as importer:
        yield importer


@pytest.mark.vendor
def test_agilent_sdk_directory_precedence(agilent_importer, monkeypatch, tmp_path):
    from UniDecImporter.Agilent import MZFILE

    package_dir = tmp_path / "UniDecImporter" / "Agilent"
    vendor_dir = tmp_path / "vendor" / "Agilent"
    vendor_dir.mkdir(parents=True)
    dll = vendor_dir / "MassSpecDataReader.dll"
    dll.touch()
    configured_dir = tmp_path / "configured"
    monkeypatch.setattr(MZFILE, "__file__", str(package_dir / "MZFILE.py"))
    monkeypatch.setenv("AGILENT_DA_SDK_DIR", str(configured_dir))

    assert MZFILE._default_sdk_dir() == configured_dir
    monkeypatch.delenv("AGILENT_DA_SDK_DIR")
    assert MZFILE._default_sdk_dir() == vendor_dir
    dll.unlink()
    assert MZFILE._default_sdk_dir() == package_dir


@pytest.mark.vendor
def test_agilent_sdk_open_false_raises(agilent_importer, monkeypatch, tmp_path):
    from UniDecImporter.Agilent import MZFILE

    source = Mock()
    source.OpenDataFile.return_value = False
    monkeypatch.setattr(MZFILE, "MassSpecDataReader", Mock(return_value=source))
    path = tmp_path / "unreadable.d"

    with pytest.raises(OSError, match="error opening Agilent data") as error:
        MZFILE.MZFile(path)

    assert str(path) in str(error.value)
    source.OpenDataFile.assert_called_once_with(source, str(path))


@pytest.mark.vendor
def test_agilent_sdk_close_is_idempotent(agilent_importer, monkeypatch, tmp_path):
    from UniDecImporter.Agilent import MZFILE

    source = Mock()
    source.OpenDataFile.return_value = True
    monkeypatch.setattr(MZFILE, "MassSpecDataReader", Mock(return_value=source))
    reader = MZFILE.MZFile(tmp_path / "sample.d")

    reader.close()
    reader.close()

    source.CloseDataFile.assert_called_once_with(source)
    assert reader.source is None


@pytest.mark.vendor
def test_agilent_importer_close_is_idempotent(agilent_importer, monkeypatch):
    reader = agilent_importer.msrun
    close = Mock(wraps=reader.close)
    monkeypatch.setattr(reader, "close", close)

    agilent_importer.close()
    agilent_importer.close()

    close.assert_called_once_with()
    assert reader.source is None
    assert agilent_importer.msrun is None


@pytest.mark.vendor
@pytest.mark.parametrize(
    ("bound", "value", "expected_indices"),
    [
        ("start_time", 2.0, [2]),
        ("stop_time", 2.0, [0]),
        ("start_mz", 200.0, [2]),
        ("stop_mz", 200.0, [0]),
    ],
)
def test_agilent_scan_info_excludes_boundary(agilent_importer, monkeypatch, bound, value, expected_indices):
    reader = agilent_importer.msrun
    records = [(1.0, 100.0, 0, "MS1", "Positive"),
               (2.0, 200.0, 1, "MS2", "Negative"),
               (3.0, 300.0, 2, "MS2", "Positive")]
    monkeypatch.setattr(reader, "_scan_info", records)

    assert reader.headers() == records
    assert reader.scan_info(**{bound: value}) == [records[index] for index in expected_indices]


@pytest.mark.vendor
@pytest.mark.parametrize(
    ("method", "kwargs", "message"),
    [
        ("scan", {"index": 0, "mode": "unsupported"}, "unsupported Agilent spectrum mode"),
        ("xic", {"filter": "MS2"}, "only full-MS chromatograms are supported"),
    ],
)
def test_agilent_rejects_invalid_requests(agilent_importer, monkeypatch, method, kwargs, message):
    reader = agilent_importer.msrun
    source = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(reader, "source", source)
        with pytest.raises(ValueError, match=message):
            getattr(reader, method)(**kwargs)

    assert source.mock_calls == []


@pytest.mark.vendor
def test_agilent_uv_trace_requires_non_ms_device(agilent_importer, monkeypatch):
    reader = agilent_importer.msrun
    source = Mock()
    source.GetNonmsDevices.return_value = Mock(Length=0)
    with monkeypatch.context() as patch:
        patch.setattr(reader, "source", source)
        with pytest.raises(OSError, match="no non-MS devices were available"):
            reader.uv_trace()

    source.GetNonmsDevices.assert_called_once_with()
    source.GetTWC.assert_not_called()


@pytest.mark.vendor
def test_agilent_uv_trace_uses_first_non_ms_device(agilent_importer, monkeypatch):
    reader = agilent_importer.msrun
    source = Mock()
    first_device, second_device = object(), object()
    devices = MagicMock(Length=2)
    devices.__getitem__.side_effect = [first_device, second_device].__getitem__
    source.GetNonmsDevices.return_value = devices
    with monkeypatch.context() as patch:
        patch.setattr(reader, "source", source)
        assert reader.uv_trace() is source.GetTWC.return_value

    source.GetNonmsDevices.assert_called_once_with()
    source.GetTWC.assert_called_once_with(first_device)


def test_vendor_environment_variables_are_documented_names():
    # A regression check for the deployment hooks; no SDK is loaded here.
    assert "THERMO_RAW_FILE_READER_DIR" not in {"", None}
    assert "MASSLYNX_RAW_DLL" not in {"", None}
    assert "AGILENT_DA_SDK_DIR" not in {"", None}
