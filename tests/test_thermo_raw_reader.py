import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from test_vendor_formats import WINDOWS_X64, open_vendor_or_skip


pytestmark = [
    pytest.mark.vendor,
    pytest.mark.skipif(not WINDOWS_X64, reason="Thermo RawFileReader requires Windows x64"),
]


@pytest.fixture
def sdk():
    return pytest.importorskip("UniDecImporter.Thermo.RawFileReader")


@pytest.fixture
def reader(sdk):
    reader = sdk.RawFileReader.__new__(sdk.RawFileReader)
    reader.source = Mock()
    reader.FirstSpectrumNumber = 1
    reader.LastSpectrumNumber = 4
    return reader


def test_thermo_assembly_lookup_by_name(sdk, monkeypatch, tmp_path):
    names = sdk.dlls
    add_reference = Mock(side_effect=[None, OSError("retry by name"), None, None, None, None])
    spec = importlib.util.spec_from_file_location("thermo_assembly_probe", sdk.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setenv("THERMO_RAW_FILE_READER_DIR", str(tmp_path))
    monkeypatch.setattr(sdk.clr, "AddReference", add_reference)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    spec.loader.exec_module(module)
    assert add_reference.call_args_list == [
        call(names[0]), call(names[1]), call(names[1]), call(names[2]), call(names[3]),
        call("System.Collections"),
    ]


@pytest.mark.parametrize("is_open,is_error,acquiring", [
    (False, False, False),
    (True, True, False),
    (True, False, True),
])
def test_thermo_file_open_states(sdk, monkeypatch, tmp_path, capsys, is_open, is_error, acquiring):
    path = tmp_path / "run.raw"
    path.touch()
    header = SimpleNamespace(
        StartTime=0.1, EndTime=0.3, FirstSpectrum=1, LastSpectrum=2,
        LowMass=100., HighMass=400., MassResolution=30000., SpectraCount=2,
    )
    source = Mock(IsOpen=is_open, IsError=is_error, InAcquisition=acquiring,
                  FileError="test SDK error", RunHeaderEx=header)
    source.RetentionTimeFromScanNumber.side_effect = [0.1, 0.3]
    source.GetTrailerExtraHeaderInformation.return_value = []
    source.GetTrailerExtraValues.return_value = []
    source.GetStatusLogHeaderInformation.return_value = []
    source.GetStatusLogValues.return_value = SimpleNamespace(Values=[])
    factory = Mock(return_value=source)
    core = SimpleNamespace(RawFileReader=SimpleNamespace(
        RawFileReaderAdapter=SimpleNamespace(FileFactory=factory)), Data=SimpleNamespace(
        Business=SimpleNamespace(Device=sdk.Device)))
    monkeypatch.setattr(sdk, "ThermoFisher", SimpleNamespace(CommonCore=core))

    if is_open and not is_error:
        with open_vendor_or_skip(path, silent=False) as importer:
            assert importer.msrun.acquiring
            np.testing.assert_array_equal(importer.scans, [1, 2])
            np.testing.assert_allclose(importer.times, [0.1, 0.3])
            source.SelectInstrument.assert_called_once_with(sdk.Device.MS, 1)
        source.Dispose.assert_called_once()
        output = capsys.readouterr().out
        assert "Launching Thermo Importer" in output
        assert f"Warning: RAW file is still being acquired: {path}" in output
    else:
        with pytest.raises(OSError, match="could not be opened"):
            sdk.RawFileReader(path)
        source.SelectInstrument.assert_not_called()
        if is_error:
            assert "test SDK error" in capsys.readouterr().out
    factory.assert_called_once_with(str(path))


def test_thermo_missing_path(sdk, tmp_path, capsys):
    path = tmp_path / "missing.raw"
    assert not hasattr(sdk.RawFileReader(path), "source")
    assert path.name in capsys.readouterr().out


@pytest.mark.parametrize(("labels", "values", "expected"), [
    (["Ion Injection Time (ms):", "FT Resolution:", "Analog Input 1 (V):", "Analog Input 2 (V):"],
     ["20", "30000", "0.5", "-0.5"], (20., 30000., 0.5, -0.5)),
    (["FT Resolution (m/z=400):"], ["60000"], (None, 60000., None, None)),
    (["Ion Injection Time (ms):", "FT Resolution:"], ["invalid", "invalid"], (None,) * 4),
])
def test_thermo_scan_header(reader, labels, values, expected):
    reader.source.GetTrailerExtraHeaderInformation.return_value = [
        SimpleNamespace(Label=label) for label in labels
    ]
    reader.source.GetTrailerExtraValues.return_value = values
    assert reader.get_scan_header(2) == expected
    reader.source.GetTrailerExtraValues.assert_called_once_with(2)


def test_thermo_invalid_or_unreadable_header(reader, capsys):
    with pytest.raises(ValueError, match="start from 1"):
        reader.get_scan_header(0)
    reader.source.GetTrailerExtraHeaderInformation.side_effect = OSError
    assert reader.get_scan_header() == (None,) * 4
    assert reader.header is None
    assert "Error getting header" in capsys.readouterr().out


def test_thermo_status_and_tune_logs(reader, capsys):
    source = reader.source
    source.GetStatusLogHeaderInformation.return_value = [SimpleNamespace(Label="UHV Sensor (mbar)")]
    source.GetStatusLogValues.return_value = SimpleNamespace(Values=["0.001"])
    source.GetTuneDataHeaderInformation.return_value = [SimpleNamespace(Label="Tune voltage")]
    source.GetTuneDataValues.return_value = ["3"]
    reader.get_status_log(2)
    assert reader.uhv_pressure == pytest.approx(0.001)
    source.GetStatusLogValues.assert_called_once_with(2, True)
    reader.get_tune_data(2)
    assert reader.tunedata == {"Tune voltage": "3"}
    source.GetTuneDataValues.assert_called_once_with(2)
    source.GetTuneDataHeaderInformation.return_value = []
    reader.get_tune_data()
    assert reader.tunedata == {}
    source.GetStatusLogHeaderInformation.side_effect = OSError
    source.GetTuneDataHeaderInformation.side_effect = OSError
    reader.get_status_log()
    reader.get_tune_data()
    assert reader.statuslog is reader.tunedata is None
    output = capsys.readouterr().out
    assert "Error getting status log" in output
    assert "Error getting tune data" in output


@pytest.mark.integration
def test_thermo_native_reader_metadata_and_chromatograms(data_dir, sdk, capsys):
    with open_vendor_or_skip(data_dir / "test_thermo.RAW", silent=True) as importer:
        reader = importer.msrun
        assert reader.scan_range == [1, 424]
        np.testing.assert_allclose(reader.time_range(), importer.times[[0, -1]])
        assert reader.GetFilters()
        assert reader.GetScanFilter(1).ToString()

        tic = reader.GetChromatogram(reader.scan_range)
        bpc = reader.GetBasePeakChromatogram(reader.scan_range)
        eic = reader.Get_EIC()
        for actual, expected in [(tic, importer.get_tic()), (bpc, importer.get_bpc()),
                                 (eic, reader.Get_EIC([10000, 15000], reader.scan_range))]:
            assert actual.shape == (424, 2)
            np.testing.assert_allclose(actual, expected)

        reader.ListTrailerExtraFields()
        reader.ListTrailerExtraFields([1, 2])
        output = capsys.readouterr().out
        assert "Trailer Extra Data Information:" in output
        assert "Total number of filters:" in output
        assert "RAW file is still being acquired" not in output


@pytest.mark.parametrize("windows", [True, False])
def test_thermo_file_summary(reader, sdk, monkeypatch, capsys, windows):
    reader.StartTime, reader.EndTime = 0.1, 0.4
    reader.source.RunHeaderEx = SimpleNamespace(
        MassResolution=30000., SpectraCount=4, LowMass=100., HighMass=400.)
    reader.source.FileName = "run.raw"
    reader.source.GetAllInstrumentNamesFromInstrumentMethod.return_value = ["Orbitrap method"]
    monkeypatch.setattr(sdk, "Enum", SimpleNamespace(GetName=Mock(return_value="known")))
    monkeypatch.setattr(sdk, "Environment", SimpleNamespace(OSVersion="Windows" if windows else "Linux"))
    reader.PrintInfo()
    output = capsys.readouterr().out
    assert "RAW file: run.raw" in output
    assert "Scan range: 1 - 4" in output
    assert "Sample Information:" in output
    assert ("Instrument method: Orbitrap method" in output) is windows
    assert reader.source.GetAllInstrumentNamesFromInstrumentMethod.called is windows


@pytest.mark.parametrize("output", [True, False])
def test_thermo_scan_information(reader, sdk, monkeypatch, capsys, output):
    orders = {1: sdk.MSOrderType.Ms, 2: sdk.MSOrderType.Ms2, 3: 3}
    reaction = SimpleNamespace(PrecursorMass=500., CollisionEnergy=25., IsolationWidth=2.)
    source = reader.source
    source.GetFilterForScanNumber.side_effect = lambda scan: SimpleNamespace(
        MSOrder=orders[scan], IonizationMode=1)
    source.GetScanEventForScanNumber.return_value = SimpleNamespace(GetReaction=Mock(return_value=reaction))
    source.GetScanDependents.return_value = SimpleNamespace(
        RawFileInstrumentType=1, ScanDependentDetailArray=SimpleNamespace(Length=2))
    source.GetTrailerExtraInformation.return_value = SimpleNamespace(
        Length=3, Labels=["Monoisotopic M/Z:", "Master Index:", "Other"], Values=["499.95", "1", "0"])
    source.RetentionTimeFromScanNumber.side_effect = lambda scan: scan * 0.1
    monkeypatch.setattr(sdk, "IScanFilter", lambda value: value)
    monkeypatch.setattr(sdk, "IScanEventBase", lambda value: value)
    monkeypatch.setattr(sdk, "Enum", SimpleNamespace(GetName=Mock(return_value="known")))
    if output:
        reader.ReadScanInformation()
    else:
        reader.ReadScanInformation([1, 4], outputData=False)
    source.GetScanDependents.assert_called_once_with(1, 5)
    source.GetTrailerExtraInformation.assert_called_once_with(2)
    text = capsys.readouterr().out
    assert "Number dependent scans=2" in text
    assert ("Monoisotopic Mass = 499.9500" in text) is output
    assert ("Master scan = 1" in text) is output


class SdkArray(list):
    @property
    def Length(self):
        return len(self)


def test_thermo_spectrum_and_centroid_metadata(reader, sdk, monkeypatch, capsys):
    source = reader.source
    statistics = SimpleNamespace(IsCentroidScan=True)
    source.GetScanStatsForScanNumber.return_value = statistics
    scan = SimpleNamespace(PreferredMasses=[100], PreferredIntensities=[25],
                           PreferredNoises=[2], PreferredResolutions=[30000])
    from_file = Mock(return_value=scan)
    monkeypatch.setattr(sdk, "Scan", SimpleNamespace(FromFile=from_file))
    assert reader.GetSpectrum(2, scanFilter="") is None
    source.GetScanStatsForScanNumber.assert_not_called()
    np.testing.assert_array_equal(reader.GetSpectrum(2, scanFilter="FTMS"), [[100., 25.]])
    from_file.assert_called_once_with(source, 2)
    np.testing.assert_array_equal(reader.GetCentroidArray(2), [[100., 25., 2., 30000.]])
    assert sdk.DotNetArrayToNPArray(None) == []

    statistics.IsCentroidScan = False
    source.GetSegmentedScanFromScanNumber.return_value = SimpleNamespace(
        Positions=SdkArray([110.]), Intensities=[30.])
    np.testing.assert_array_equal(reader.GetSpectrum(2, scanFilter="FTMS", outputData=True), [[110., 30.]])
    assert "110.0000" in capsys.readouterr().out


@pytest.mark.parametrize("centroid", [True, False])
def test_thermo_average_defaults_and_filter_retry(reader, sdk, monkeypatch, capsys, centroid):
    source = reader.source
    source.GetFilterForScanNumber.return_value = "initial"
    source.GetScanStatsForScanNumber.return_value = SimpleNamespace(IsCentroidScan=False)
    options = SimpleNamespace()
    average = SimpleNamespace(
        CentroidScan=SimpleNamespace(Length=1, Masses=[100.], Intensities=[20.], Charges=[2]),
        SegmentedScan=SimpleNamespace(Positions=SdkArray([101.]), Intensities=[21.]),
    )
    extensions = SimpleNamespace(
        DefaultMassOptions=Mock(return_value=options),
        BuildFilterHelper=Mock(return_value=SimpleNamespace(Filter="fallback")),
        AverageScansInScanRange=Mock(side_effect=[None, average]),
    )
    monkeypatch.setattr(sdk, "Extensions", extensions)
    monkeypatch.setattr(sdk, "IScanFilter", lambda value: value)
    result = reader.GetAverageSpectrum(filter=None, outputData=True, centroid=centroid)
    extensions.BuildFilterHelper.assert_called_once_with(source, "Full")
    assert extensions.AverageScansInScanRange.call_args_list == [
        call(source, 1, 4, "initial", options), call(source, 1, 4, "fallback", options)]
    assert options.Tolerance == 5.
    mass, intensity = (100., 20.) if centroid else (101., 21.)
    np.testing.assert_array_equal(result, [[mass, intensity]])
    assert f"{mass:.4f}" in capsys.readouterr().out


@pytest.mark.parametrize("has_results", [True, False])
def test_thermo_mass_precision_and_sequence(reader, sdk, monkeypatch, capsys, has_results):
    source = reader.source
    source.RunHeader.MassResolution = 30000.
    source.GetScanEventForScanNumber.return_value = SimpleNamespace(MassAnalyzer="FT")
    source.GetTrailerExtraInformation.return_value = SimpleNamespace(
        Length=1, Labels=["Ion Injection Time (ms):"], Values=["20"])
    scan = object()
    estimate = SimpleNamespace(Mass=100., MassAccuracyInMmu=0.1, MassAccuracyInPpm=1.)
    precision = Mock()
    precision.GetIonTime.return_value = 20.
    precision.GetMassPrecisionEstimate.return_value = [estimate] if has_results else []
    monkeypatch.setattr(sdk, "Scan", SimpleNamespace(FromFile=Mock(return_value=scan)))
    monkeypatch.setattr(sdk, "IScanEventBase", lambda event: event)
    monkeypatch.setattr(sdk, "PrecisionEstimate", lambda: precision)
    reader.CalculateMassPrecision(1)
    analyzer, actual_scan, labels, values = precision.GetIonTime.call_args.args
    assert (analyzer, actual_scan, list(labels), list(values)) == (
        "FT", scan, ["Ion Injection Time (ms):"], ["20"])
    precision.GetMassPrecisionEstimate.assert_called_once_with(scan, "FT", 20., 30000.)
    assert ("ppm = 1.00" in capsys.readouterr().out) is has_results

    reader.filename = "sequence.raw"
    open_sequence = Mock(return_value=SimpleNamespace(Samples=["sample A"]))
    monkeypatch.setattr(sdk, "SequenceFileReader", SimpleNamespace(OpenSequence=open_sequence))
    reader.GetSeqInfo()
    open_sequence.assert_called_once_with("sequence.raw")
    assert "sample A" in capsys.readouterr().out


def test_thermo_cdms_empty_and_peak_alignment(data_dir, monkeypatch):
    with open_vendor_or_skip(data_dir / "CDMS/test_raw_cdms.RAW", silent=True) as importer:
        assert importer.get_cdms_data([int(importer.scans[-1]) + 1] * 2).shape == (0, 5)
        monkeypatch.setattr(importer, "get_all_centroid_scans", lambda threshold: [])
        monkeypatch.setattr(importer, "get_inj_time_array", lambda: np.array([]))
        assert importer.get_cdms_data().shape == (0, 5)

        first = int(importer.scans[0])
        scans = {
            first: np.empty((0, 2)),
            first + 1: np.array([[101., 20.], [102., 30.], [103., 0.]]),
            first + 2: np.array([[104., 40.]]),
        }
        monkeypatch.setattr(importer, "grab_centroid_data", scans.__getitem__)
        monkeypatch.setattr(importer.msrun, "get_scan_header",
                            lambda scan: ({first: 2., first + 1: None, first + 2: 4.}[scan], None, None, None))
        np.testing.assert_allclose(importer.get_cdms_data([first, first + 2]), [
            [101., 0.020, first + 1, 1., importer.times[1]],
            [102., 0.030, first + 1, 1., importer.times[1]],
            [104., 0.010, first + 2, 0.25, importer.times[2]],
        ])
