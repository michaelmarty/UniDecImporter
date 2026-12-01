import ctypes
import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from UniDecImporter.ImporterFactory import get_polarity
from test_vendor_formats import WINDOWS_X64, open_vendor_or_skip


pytestmark = [
    pytest.mark.vendor,
    pytest.mark.skipif(not WINDOWS_X64, reason="MassLynx requires Windows x64"),
]


@pytest.fixture
def sdk():
    try:
        return importlib.import_module("UniDecImporter.Waters.MassLynxRawReader")
    except OSError as error:
        pytest.skip(str(error))


@pytest.fixture
def dll(sdk, monkeypatch):
    dll = Mock()
    for name in ("createRawReaderFromPath", "createRawReaderFromReader", "createRawProcessor",
                 "setRawPath", "setRawReader", "destroyRawReader", "destroyRawProcessor", "releaseMemory"):
        getattr(dll, name).return_value = 0
    monkeypatch.setattr(sdk.MassLynxRawReader, "massLynxDll", dll)
    return dll


def test_masslynx_dll_path_precedence(sdk, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    package = tmp_path / "UniDecImporter" / "Waters"
    monkeypatch.setattr(sdk, "__file__", str(package / "MassLynxRawReader.py"))
    bundled = tmp_path / "vendor" / "Waters" / "MassLynxRaw.dll"
    bundled.parent.mkdir(parents=True)
    bundled.touch()
    configured = tmp_path / "licensed.dll"
    monkeypatch.setenv("MASSLYNX_RAW_DLL", str(configured))
    assert Path(sdk._default_dll_path()) == configured
    monkeypatch.delenv("MASSLYNX_RAW_DLL")
    assert Path(sdk._default_dll_path()) == bundled
    bundled.unlink()
    assert Path(sdk._default_dll_path()) == package / "MassLynxRaw.dll"


@pytest.mark.parametrize("missing_load", [1, 2])
def test_masslynx_dll_load_error(sdk, monkeypatch, missing_load):
    failure = OSError("DLL load failed")
    load = Mock(side_effect=([Mock()] * (missing_load - 1)) + [failure])
    spec = importlib.util.spec_from_file_location("masslynx_dll_probe", sdk.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(ctypes, "WinDLL", load)
    with pytest.raises(OSError, match="MASSLYNX_RAW_DLL") as error:
        spec.loader.exec_module(module)
    assert error.value.__cause__ is failure
    assert load.call_count == missing_load


def test_masslynx_reader_and_processor_lifecycle(sdk, dll):
    def set_handle(_source, handle, _kind):
        handle.value = 42
        return 0

    dll.createRawReaderFromPath.side_effect = set_handle
    reader = sdk.MassLynxRawReader("example.raw", sdk.MassLynxBaseType.INFO)
    handle = reader._getReader()
    assert handle.value == 42
    dll.createRawReaderFromPath.assert_called_once_with(b"example.raw", handle, sdk.MassLynxBaseType.INFO)
    child = sdk.MassLynxRawReader(reader, sdk.MassLynxBaseType.CHROM)
    child_handle = child._getReader()
    dll.createRawReaderFromReader.assert_called_once_with(handle, child_handle, sdk.MassLynxBaseType.CHROM)

    def setup_processor(handle, kind, *_):
        assert kind == sdk.MassLynxBaseType.SCAN
        handle.value = 62
        return 0

    dll.createRawProcessor.side_effect = setup_processor
    processor = sdk.MassLynxRawProcessor(reader)
    processor_handle = processor._getProcessor()
    assert processor_handle.value == 62
    dll.setRawReader.assert_called_once_with(processor_handle, handle)
    assert processor.CheckReturnCode(0)
    assert processor.ToString(ctypes.c_char_p(b"processor")) == "processor"
    memory = ctypes.c_void_p(99)
    processor.ReleaseMemory(memory)
    dll.releaseMemory.assert_called_once_with(memory)

    del processor, child, reader
    assert dll.destroyRawReader.call_args_list == [call(child_handle), call(handle)]
    dll.destroyRawProcessor.assert_called_once_with(processor_handle)


@pytest.mark.parametrize("handler_type,entry_point", [
    ("MassLynxCodeHandler", "getErrorMessage"),
    ("MassLynxProcessCodeHandler", "getProcessorMessage"),
])
def test_masslynx_error_handler_and_string_release(sdk, dll, handler_type, entry_point):
    released = b"SDK error"

    def get_message(code, output):
        assert code == 7
        output.value = released
        return 0

    message = getattr(dll, entry_point)
    message.side_effect = get_message
    handler = getattr(sdk, handler_type)()
    assert handler.CheckReturnCode(0)
    assert not handler.CheckReturnCode(7, throw=False)
    assert handler.GetLastCode() == 7
    message.assert_not_called()
    with pytest.raises(sdk.MassLynxException, match="SDK error") as error:
        handler.CheckReturnCode(7)
    assert error.value.code == 7
    assert str(error.value) == repr(released.decode())
    assert error.value.Handler() is None
    assert dll.releaseMemory.call_args.args[0].value == released

    strings = sdk.MassLynxStringHandler()
    assert strings.ToString(None, release=True) == ""
    assert strings.ToString(ctypes.c_char_p(), release=True) == ""
    assert strings.ToString(ctypes.c_char_p(b"retained"), release=False) == "retained"
    assert dll.releaseMemory.call_count == 1


def test_masslynx_invalid_reader_source_and_failed_cleanup(sdk, dll):
    dll.getErrorMessage.side_effect = lambda code, message: setattr(message, "value", b"bad source")
    with pytest.raises(sdk.MassLynxException, match="bad source"):
        sdk.MassLynxRawReader(object(), sdk.MassLynxBaseType.INFO)
    dll.createRawReaderFromPath.assert_not_called()
    dll.createRawReaderFromReader.assert_not_called()
    reader = sdk.MassLynxRawReader("example.raw", sdk.MassLynxBaseType.INFO)
    processor = sdk.MassLynxRawProcessor(reader)
    handle = processor._getProcessor()
    dll.destroyRawProcessor.side_effect = OSError("SDK cleanup failed")
    del processor
    dll.destroyRawProcessor.assert_called_once_with(handle)


@pytest.mark.integration
def test_masslynx_native_info_metadata(data_dir, sdk):
    header = sdk.MassLynxHeaderItem
    path = data_dir / "test_waters.raw"
    with open_vendor_or_skip(path) as importer:
        info = importer.reader
        function = importer.function
        assert info.GetAcquisitionMassRange(function) == pytest.approx((1000., 7500.))
        assert info.GetAcquisitionTimeRange(function) == pytest.approx(importer.times[[0, -1]])
        assert info.IsContinuum(function)
        assert info.GetIonModeString(info.GetIonMode(function))
        name = info.GetHeaderItem(header.ACQUIRED_NAME)
        assert name == "HG_20160420_LYS_IM_1"
        assert info.GetHeaderItems([header.ACQUIRED_NAME, header.ACQUIRED_DATE]).splitlines() == [
            name, "21-Apr-2016"]
        item = sdk.MassLynxScanItem.TOTAL_ION_CURRENT
        assert float(info.GetScanItem(function, 0, item)) == pytest.approx(importer.get_tic()[0, 1])
        assert info.CanLockMassCorrect()
        assert not info.IsLockMassCorrected()
        polarity = importer.get_polarity()

    assert get_polarity(path) == polarity
    with open_vendor_or_skip(data_dir / "IMMS/test_waters.raw") as importer:
        info = importer.reader
        assert 0 < info.GetDriftTime(importer.function, 1) < info.GetDriftTime(importer.function, 2)


@pytest.mark.integration
def test_masslynx_native_chromatograms_and_scan_flags(data_dir, sdk):
    from UniDecImporter.Waters.MassLynxRawChromatogramReader import MassLynxRawChromatogramReader

    path = data_dir / "test_waters.raw"
    with open_vendor_or_skip(path) as importer:
        reader = MassLynxRawChromatogramReader(str(path))
        function = importer.function
        times, traces = reader.ReadMassChromatograms(function, [1500., 2000.], 1., False)
        np.testing.assert_allclose(times, importer.times)
        assert len(traces) == 2
        for mass, trace in zip([1500., 2000.], traces):
            single_times, single_trace = reader.ReadMassChromatogram(function, mass, 1., False)
            assert single_times == times
            assert single_trace == trace
            assert any(value > 0. for value in trace)
        assert traces[0] != traces[1]

        masses, intensities, flags = importer.readerMS.ReadScanFlags(function, 0)
        expected_masses, expected_intensities = importer.readerMS.ReadScan(function, 0)
        np.testing.assert_allclose(masses, expected_masses)
        np.testing.assert_allclose(intensities, expected_intensities)
        assert flags == []


def test_masslynx_empty_mass_chromatograms(sdk, dll):
    from UniDecImporter.Waters.MassLynxRawChromatogramReader import MassLynxRawChromatogramReader

    reader = MassLynxRawChromatogramReader("example.raw")

    def read(handle, function, masses, count, times, intensities, tolerance, daughters, size):
        assert handle is reader._getReader()
        assert (function, list(masses), count, tolerance, daughters) == (2, [], 0, 1., False)
        assert size.value == 0
        assert times.value is intensities.value is None
        return 0

    dll.readMassChromatograms.side_effect = read
    assert reader.ReadMassChromatograms(2, [], 1., False) == ([], [])
    assert dll.releaseMemory.call_count == 2


def test_masslynx_scan_with_flags(sdk, dll):
    from UniDecImporter.Waters.MassLynxRawScanReader import MassLynxRawScanReader

    reader = MassLynxRawScanReader("example.raw")
    masses = (ctypes.c_float * 2)(101., 102.)
    intensities = (ctypes.c_float * 2)(20., 30.)
    flags = (ctypes.c_byte * 2)(1, 0)

    def read(handle, function, scan, out_mass, out_intensity, out_flags, size):
        assert handle is reader._getReader()
        assert (function, scan) == (1, 2)
        out_mass.value = ctypes.addressof(masses)
        out_intensity.value = ctypes.addressof(intensities)
        out_flags.value = ctypes.addressof(flags)
        size.value = 2
        return 0

    dll.readScanFlags.side_effect = read
    assert reader.ReadScanFlags(1, 2) == ([101., 102.], [20., 30.], [1, 0])


def test_masslynx_lock_mass_processor(sdk, dll):
    from UniDecImporter.Waters.MassLynxLockMassProcessor import MasslynxLockMassProcessor

    def setup_processor(handle, kind, *_):
        assert kind == sdk.MassLynxBaseType.LOCKMASS
        handle.value = 77
        return 0

    dll.createRawProcessor.side_effect = setup_processor
    dll.getErrorMessage.side_effect = lambda code, message: setattr(message, "value", b"bad source")
    reader = sdk.MassLynxRawReader("example.raw", sdk.MassLynxBaseType.INFO)
    processor = MasslynxLockMassProcessor()
    handle = processor.mlLockMassProcessor
    assert handle.value == 77
    processor.SetRawData("example.raw")
    dll.setRawPath.assert_called_once_with(handle, b"example.raw")
    processor.SetRawData(reader)
    dll.setRawReader.assert_called_once_with(handle, reader._getReader())
    with pytest.raises(sdk.MassLynxException, match="bad source"):
        processor.SetRawData(object())
    dll.setLockMassParameters_dep.return_value = 0
    processor.SetParameters("test parameters")
    dll.setLockMassParameters_dep.assert_called_once_with(handle, b"test parameters")

    state = SimpleNamespace(corrected=False)

    def correct(_, result):
        state.corrected = result.value = True
        return 0

    def remove(_):
        state.corrected = False
        return 0

    def values(_, mass, tolerance):
        mass.value, tolerance.value = 556.25, 0.125
        return 0

    def correction(_, time, gain):
        assert time == 0.75
        gain.value = 1.25
        return 0

    def flag(output, value):
        output.value = value
        return 0

    # These export names start with underscores, which Mock does not create.
    dll._canLockMassCorrect = Mock(side_effect=lambda _, output: flag(output, True))
    dll._isLockMassCorrected = Mock(side_effect=lambda _, output: flag(output, state.corrected))
    dll.lockMassCorrect.side_effect = correct
    dll.removeLockMassCorrection.side_effect = remove
    dll.getLockMassValues.side_effect = values
    dll.getLockMassCorrection.side_effect = correction
    assert processor.CanLockMassCorrect()
    assert not processor.IsLockMassCorrected()
    assert processor.LockMassCorrect()
    assert processor.IsLockMassCorrected()
    assert processor.GetLockMassValues() == (556.25, 0.125)
    assert processor.GetLockMassCorrection(0.75) == 1.25
    processor.RemoveLockMassCorrection()
    assert not processor.IsLockMassCorrected()
    del processor
    dll.destroyRawProcessor.assert_called_once_with(handle)
