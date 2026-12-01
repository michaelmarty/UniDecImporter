"""Check aggregation and metadata with small, generated open-format runs."""

from base64 import b64encode
from contextlib import closing
import gzip
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pyteomics import mzxml

from UniDecImporter import get_importer, get_polarity
from UniDecImporter.MZML import mzML


MZ = np.array([100, 110, 121, 135], dtype=float)
INTENSITY = np.array([2, 3, 5, 7], dtype=float)
SCAN_SCALES = (1, 2, 4, 8, 16)


def encode(values, dtype):
    return b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def mzml_binary_arrays(*arrays):
    elements = []
    for accession, name, values in arrays:
        binary = encode(values, "<f8")
        elements.append(f"""
          <binaryDataArray encodedLength="{len(binary)}">
            <cvParam accession="{accession}" name="{name}"/>
            <cvParam accession="MS:1000523" name="64-bit float"/>
            <cvParam accession="MS:1000576" name="no compression"/>
            <binary>{binary}</binary>
          </binaryDataArray>""")
    return f'<binaryDataArrayList count="{len(elements)}">{"".join(elements)}</binaryDataArrayList>'


def mzml_spectrum(index, scan, mz, intensity, scan_params="", precursors="", spectrum_params=""):
    ms_level = 2 if precursors else 1
    arrays = mzml_binary_arrays(
        ("MS:1000514", "m/z array", mz),
        ("MS:1000515", "intensity array", intensity),
    )
    return f"""
      <spectrum id="scan={scan}" index="{index}" defaultArrayLength="{len(mz)}">
        <cvParam accession="MS:1000511" name="ms level" value="{ms_level}"/>
        {spectrum_params}
        <scanList count="1"><scan>
          <cvParam accession="MS:1000016" name="scan start time" value="{scan}"
                   unitAccession="UO:0000031" unitName="minute"/>
          {scan_params}
        </scan></scanList>
        {precursors}
        {arrays}
      </spectrum>"""


def mzml_tic(times, intensities):
    arrays = mzml_binary_arrays(
        ("MS:1000595", "time array", times),
        ("MS:1000515", "intensity array", intensities),
    )
    return f"""
      <chromatogramList count="1">
        <chromatogram id="TIC" index="0" defaultArrayLength="{len(times)}">
          <cvParam accession="MS:1000235" name="total ion current chromatogram"/>
          {arrays}
        </chromatogram>
      </chromatogramList>"""


def mzxml_scan(scan, mz, intensity, polarity=None):
    polarity_attr = f' polarity="{polarity}"' if polarity else ""
    binary = encode(np.column_stack((mz, intensity)), ">f8")
    return f'''
      <scan num="{scan}" msLevel="1" retentionTime="PT{scan * 60}S"
            peaksCount="{len(mz)}"{polarity_attr}>
        <peaks precision="64" byteOrder="network" pairOrder="m/z-int"
               compressionType="none">{binary}</peaks>
      </scan>'''


def write_run(path, scans, *, chromatograms=""):
    """Write scan IDs, m/z grids, and intensities to either open format."""
    if path.suffix == ".mzML":
        spectra = "".join(mzml_spectrum(index, *scan) for index, scan in enumerate(scans))
        xml = (
            '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">'
            '<run id="streaming">'
            f'<spectrumList count="{len(scans)}">{spectra}</spectrumList>'
            f'{chromatograms}</run></mzML>'
        )
    else:
        spectra = "".join(mzxml_scan(*scan) for scan in scans)
        xml = (
            '<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">'
            f'<msRun scanCount="{len(scans)}">{spectra}</msRun></mzXML>'
        )
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + xml, encoding="utf-8")
    return path


def test_mzxml_skips_incomplete_scan_metadata(tmp_path, monkeypatch, capsys):
    path = write_run(tmp_path / "metadata.mzXML", [(1, MZ, INTENSITY)])
    reader = MagicMock()
    reader.__iter__.return_value = iter([
        {"num": "1", "msLevel": 1, "retentionTime": 1.0},
        {"num": "2", "msLevel": None, "retentionTime": 2.0},
        {"num": "3", "msLevel": 3},
        {"num": "4", "msLevel": 2, "retentionTime": 4.0},
    ])
    monkeypatch.setattr(mzxml, "read", lambda path: reader)

    with get_importer(path) as importer:
        np.testing.assert_array_equal(importer.scans, [1, 4])
        np.testing.assert_array_equal(importer.times, [1.0, 4.0])
        np.testing.assert_array_equal(importer.levels, [1, 2])
        assert importer.get_ms_order(4) == 2

    output = capsys.readouterr().out
    assert output.count("Error Importing Data") == 1
    assert "Error Importing Data, Scan: 2 Error: 'retentionTime'" in output


def test_mzxml_tic_uses_stored_value_and_falls_back_to_peak_sum(tmp_path):
    path = write_run(tmp_path / "tic.mzXML", [(1, MZ, INTENSITY), (2, MZ, 2 * INTENSITY)])
    xml = path.read_text(encoding="utf-8")
    path.write_text(xml.replace('num="1"', 'num="1" totIonCurrent="123"'), encoding="utf-8")

    with get_importer(path) as importer:
        np.testing.assert_array_equal(importer.get_tic(), [[1, 123], [2, 2 * INTENSITY.sum()]])


def test_mzxml_average_dispatches_above_size_cutoff(tmp_path, monkeypatch):
    path = write_run(tmp_path / "cutoff.mzXML", [
        (scan, MZ, scale * INTENSITY) for scan, scale in enumerate(SCAN_SCALES, start=1)
    ])
    scan_range = (2, 3)
    with get_importer(path) as cached, get_importer(path) as large:
        monkeypatch.setattr(cached, "filesize", 1_000_000_000)
        monkeypatch.setattr(large, "filesize", 1_000_000_001)
        expected = cached.get_avg_scan(scan_range=scan_range)
        assert cached.data is not None

        np.testing.assert_allclose(large.get_avg_scan(scan_range=scan_range), expected)
        assert large.data is None

        cache = large.get_all_scans()
        np.testing.assert_allclose(large.get_avg_scan(scan_range=scan_range), expected)
        assert large.data is cache


@pytest.mark.parametrize("suffix", [".mzML", ".mzML.gz", ".gz"])
def test_mzml_duplicate_scan_id_recovery(tmp_path, suffix):
    source = write_run(tmp_path / "duplicate.mzML", [
        (17, MZ, INTENSITY),
        (29, MZ, 2 * INTENSITY, "", '<precursorList count="1"><precursor/></precursorList>'),
    ])
    duplicate_xml = source.read_text(encoding="utf-8").replace('id="scan=29"', 'id="scan=17"')
    source.write_text(duplicate_xml, encoding="utf-8")
    if suffix.endswith(".gz"):
        source = tmp_path / f"duplicate{suffix}"
        source.write_bytes(gzip.compress(duplicate_xml.encode("utf-8")))
    original = source.read_bytes()

    with get_importer(source) as importer:
        np.testing.assert_array_equal(importer.scans, [1, 2])
        np.testing.assert_array_equal(importer.times, [17, 29])
        np.testing.assert_array_equal(importer.levels, [1, 2])
        assert importer.scan_range == [1, 2]
        for scan, scale in [(1, 1), (2, 2)]:
            np.testing.assert_array_equal(importer.get_single_scan(scan), np.column_stack((MZ, scale * INTENSITY)))

    assert source.read_bytes() == original


def test_mzml_indexed_gzip_round_trip(tmp_path):
    source = write_run(tmp_path / "run.mzML", [
        (scan, MZ, scale * INTENSITY) for scan, scale in enumerate(SCAN_SCALES, 1)
    ])
    source.write_text(source.read_text(encoding="utf-8").replace(
        '<spectrumList', '\n<spectrumList'
    ), encoding="utf-8")
    compressed = Path(mzML.auto_gzip(source))
    alias = tmp_path / "run.gz"
    alias.write_bytes(compressed.read_bytes())

    with get_importer(source) as plain:
        expected = plain.get_avg_scan(scan_range=(2, 4))
        for path in (compressed, alias):
            with get_importer(path) as importer:
                assert importer.msrun.file_class.__name__ == "IndexedGzip"
                np.testing.assert_array_equal(importer.scans, plain.scans)
                np.testing.assert_array_equal(importer.times, plain.times)
                np.testing.assert_array_equal(importer.levels, plain.levels)
                np.testing.assert_array_equal(importer.get_single_scan(3), plain.get_single_scan(3))
                np.testing.assert_allclose(importer.get_avg_scan(scan_range=(2, 4)), expected)


@pytest.mark.parametrize("duplicate", [False, True], ids=["initial", "repaired"])
def test_mzml_skips_incomplete_scan_metadata(tmp_path, monkeypatch, duplicate):
    path = write_run(tmp_path / "metadata.mzML", [(1, MZ, INTENSITY)])

    def bad_time():
        raise ValueError("missing retention time")

    def reader(source):
        first_id, last_id = (1, 1) if duplicate and source == str(path) else (1, 4)
        spectra = [
            SimpleNamespace(ID=first_id, ms_level=1, scan_time_in_minutes=lambda: 1.5),
            SimpleNamespace(ID=2, ms_level=None),
            SimpleNamespace(ID=3, ms_level=1, scan_time_in_minutes=bad_time),
            SimpleNamespace(ID=last_id, ms_level=2, scan_time_in_minutes=lambda: 4.5),
        ]
        run = MagicMock()
        run.__iter__.side_effect = lambda: iter(spectra)
        return run

    monkeypatch.setattr(mzML.pymzml.run, "Reader", reader)
    with get_importer(path) as importer:
        np.testing.assert_array_equal(importer.scans, [1, 4])
        np.testing.assert_array_equal(importer.times, [1.5, 4.5])
        np.testing.assert_array_equal(importer.levels, [1, 2])
        if duplicate:
            assert importer._reader_path != str(path)


def test_mzml_get_property(tmp_path):
    path = write_run(tmp_path / "properties.mzML", [(
        1, MZ, INTENSITY,
        '<cvParam name="numeric property" value="12.5"/><cvParam name="text property" value="invalid"/>',
    )])
    with get_importer(path) as importer:
        assert importer.get_property(1, "numeric property") == 12.5
        assert importer.get_property(1, "text property") == 1


def test_mzml_mobility_and_injection_time_remain_aligned(tmp_path, monkeypatch, capsys):
    path = write_run(tmp_path / "mobility.mzML", [
        (scan, MZ, INTENSITY, f'<cvParam name="ion injection time" value="{scan * 10}"/>')
        for scan in range(1, 5)
    ])
    xml = path.read_text(encoding="utf-8")
    first, rest = xml.split('</spectrum>', 1)
    first = first.replace('<cvParam accession="MS:1000511" name="ms level" value="1"/>', '')
    path.write_text(first + '</spectrum>' + rest, encoding="utf-8")

    def decode_mobility(spectrum):
        if spectrum.ID == 3:
            raise ValueError("invalid mobility array")
        return np.array([[100, spectrum.ID, 2]])

    monkeypatch.setattr(mzML, "get_im_data_from_spectrum", decode_mobility)
    with get_importer(path) as importer:
        importer.index_scans(0, 1)
        np.testing.assert_array_equal(importer.scans, [2, 3, 4])
        np.testing.assert_array_equal(importer.get_all_imms_scans(), [[[100, 2, 2]], [[100, 4, 2]]])
        np.testing.assert_array_equal(importer.scans, [2, 4])
        np.testing.assert_array_equal(importer.times, [2, 4])
        np.testing.assert_array_equal(importer.levels, [1, 1])
        np.testing.assert_array_equal(importer.get_inj_time_array(), [20, 40])
        np.testing.assert_array_equal(importer.get_bpc(), [[2, 7], [4, 7]])
        np.testing.assert_array_equal(importer.get_eic(100), [[2, 2], [4, 2]])
    assert "invalid mobility array" in capsys.readouterr().out


def test_mzml_cdms_returns_no_events_when_all_spectra_are_unreadable(tmp_path, monkeypatch):
    path = write_run(tmp_path / "unreadable.mzML", [(1, MZ, INTENSITY)])

    def unreadable(spectrum, threshold):
        raise ValueError("invalid peak array")

    with get_importer(path) as importer:
        monkeypatch.setattr(importer, "_open_scan_array", unreadable)
        assert importer.get_cdms_data().shape == (0, 5)


def test_mzml_tic_assigns_zero_to_empty_spectrum(tmp_path):
    path = write_run(tmp_path / "empty_peak_list.mzML", [
        (1, [5], [99]),
        (2, MZ, INTENSITY),
    ])
    with get_importer(path) as importer:
        np.testing.assert_array_equal(importer.get_tic(), [[1, 0], [2, np.sum(INTENSITY)]])


def test_mzml_missing_scan_lookup_leaves_reader_usable(tmp_path, capsys):
    path = write_run(tmp_path / "missing_scan.mzML", [(1, MZ, INTENSITY), (3, MZ, 2 * INTENSITY)])
    with get_importer(path) as importer:
        assert importer.get_single_scan(2) is None
        assert "spectrum 2 was not found" in capsys.readouterr().out
        np.testing.assert_array_equal(importer.get_single_scan(3), np.column_stack((MZ, 2 * INTENSITY)))


@pytest.fixture(params=["mzML", "mzXML"])
def tiny_run(tmp_path, request):
    scans = [(scan, MZ, INTENSITY * scale) for scan, scale in enumerate(SCAN_SCALES, start=1)]
    return write_run(tmp_path / f"streaming.{request.param}", scans)


@pytest.mark.parametrize("sum_mode", [False, True], ids=["average", "sum"])
@pytest.mark.parametrize(
    "selection, scales",
    [
        pytest.param({}, SCAN_SCALES, id="whole-run"),
        pytest.param({"scan_range": (3, 4)}, (4, 8), id="scan-range"),
        pytest.param({"time_range": (2.0, 3.0)}, (2, 4), id="time-range"),
        pytest.param({"scan_range": (1, 2), "time_range": (3.0, 4.0)}, (4, 8), id="time-precedence"),
        pytest.param({"scan_range": (5, 5)}, (16,), id="single-scan"),
    ],
)
def test_streaming_matches_cached_spectra(tiny_run, sum_mode, selection, scales):
    with get_importer(tiny_run) as normal, get_importer(tiny_run) as streaming:
        assert normal.filesize < 1e9
        # Trigger the large-file dispatch while reading the same real, tiny input.
        streaming.filesize = 1_000_000_001

        expected = normal.get_avg_scan(**selection, sum_mode=sum_mode)
        actual = streaming.get_avg_scan(**selection, sum_mode=sum_mode)

        assert normal.data is not None
        assert streaming.data is None
        scale = sum(scales) if sum_mode else sum(scales) / len(scales)
        np.testing.assert_allclose(expected[0], [MZ[0], INTENSITY[0] * scale])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("extension", ["mzML", "mzXML"])
@pytest.mark.parametrize("sum_mode", [False, True], ids=["average", "sum"])
@pytest.mark.parametrize("selection", [{"scan_range": (2, 5)}, {"time_range": (2, 5)}],
                         ids=["scan-range", "time-range"])
def test_streaming_matches_cached_for_sparse_grids(tmp_path, extension, sum_mode, selection):
    path = write_run(tmp_path / f"sparse.{extension}", [
        (1, [60, 70, 80], [100, 100, 100]),
        (2, [100, 110, 120], [4, 4, 4]),
        (4, [80, 90, 100, 110, 120, 130, 140], [8] * 7),
        (5, [110, 125, 145, 160], [16] * 4),
        (7, [180, 190, 200], [100, 100, 100]),
    ])
    with get_importer(path) as normal, get_importer(path) as streaming:
        streaming.filesize = 1_000_000_001
        expected = normal.get_avg_scan(**selection, sum_mode=sum_mode)
        actual = streaming.get_avg_scan(**selection, sum_mode=sum_mode)

        assert streaming.data is None
        # Scan 4 supplies both the minimum m/z and the longest spectrum's resolution.
        np.testing.assert_allclose(expected[:2, 0], [80, 80 + 80 / 11.5])
        assert expected[-1, 0] > 145
        assert expected[0, 1] == (8 if sum_mode else 8 / 3)
        assert expected[-1, 1] == (16 if sum_mode else 16 / 3)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("extension", ["mzML", "mzXML"])
@pytest.mark.parametrize(
    "scan_range, selected",
    [
        pytest.param((2, 3), 2, id="missing-end"),
        pytest.param((3, 3), None, id="no-scans-in-range"),
        pytest.param((0, 1), None, id="before-first-scan"),
        pytest.param((5, 6), None, id="after-last-scan"),
    ],
)
def test_streaming_matches_cached_when_scan_id_is_absent(tmp_path, extension, scan_range, selected):
    path = write_run(tmp_path / f"missing.{extension}", [
        (2, MZ, INTENSITY * 2),
        (4, MZ, INTENSITY * 4),
    ])
    with get_importer(path) as normal, get_importer(path) as streaming:
        streaming.filesize = 1_000_000_001
        expected = normal.get_avg_scan(scan_range=scan_range)
        actual = streaming.get_avg_scan(scan_range=scan_range)

        if selected is None:
            assert expected is actual is None
        else:
            np.testing.assert_array_equal(expected, np.column_stack((MZ, INTENSITY * selected)))
            np.testing.assert_array_equal(actual, expected)
        assert streaming.data is None


@pytest.mark.parametrize("sum_mode", [False, True], ids=["average", "sum"])
@pytest.mark.parametrize("missing", [(3, 5), (2, 3, 4, 5)], ids=["partial", "all"])
@pytest.mark.parametrize("decode_error", [False, True], ids=["omitted", "unreadable"])
def test_streaming_matches_cached_when_indexed_scans_are_unavailable(
    tiny_run, monkeypatch, sum_mode, missing, decode_error
):
    with get_importer(tiny_run) as normal, get_importer(tiny_run) as streaming:
        streaming.filesize = 1_000_000_001

        def omit_scans(importer):
            original = importer._iter_spectra

            def read():
                with closing(original()) as spectra:
                    for scan_id, spectrum in spectra:
                        if scan_id not in missing:
                            yield scan_id, spectrum

            monkeypatch.setattr(importer, "_iter_spectra", read)

        def fail_decoding(importer):
            original = importer._open_scan_array

            def decode(spectrum, threshold):
                scan_id = spectrum.ID if tiny_run.suffix == ".mzML" else int(spectrum["num"])
                if scan_id in missing:
                    raise ValueError("unreadable spectrum")
                return original(spectrum, threshold=threshold)

            monkeypatch.setattr(importer, "_open_scan_array", decode)

        simulate_missing = fail_decoding if decode_error else omit_scans
        simulate_missing(normal)
        simulate_missing(streaming)
        expected = normal.get_avg_scan(time_range=(2, 5), sum_mode=sum_mode)
        actual = streaming.get_avg_scan(time_range=(2, 5), sum_mode=sum_mode)

        assert streaming.data is None
        if len(missing) == 4:
            assert expected is actual is None
        else:
            np.testing.assert_array_equal(normal.scans, [1, 2, 4])
            np.testing.assert_array_equal(normal.times, [1, 2, 4])
            assert len(normal.levels) == 3
            np.testing.assert_allclose(expected[0], [100, 20 if sum_mode else 10])
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

        # An exact time for an unavailable scan should not move after caching.
        assert normal.get_avg_scan(time_range=(3, 3), sum_mode=sum_mode) is None
        assert streaming.get_avg_scan(time_range=(3, 3), sum_mode=sum_mode) is None


@pytest.mark.parametrize("extension", ["mzML", "mzXML"])
@pytest.mark.parametrize("sum_mode", [False, True], ids=["average", "sum"])
@pytest.mark.parametrize(
    "spectra, expected_mz, expected_intensity",
    [
        pytest.param(
            [([], []), ([100], [50]), ([100, 110], [30, 40]), (MZ, INTENSITY)],
            100, (2 / 3, 2), id="empty-and-short-with-profile",
        ),
        pytest.param(
            [([], []), (MZ, INTENSITY), ([], [])],
            100, (2, 2), id="one-nonempty-profile",
        ),
        pytest.param(
            [([], []), ([100], [50]), ([100, 110], [30, 40])],
            100, (0, 0), id="one-and-two-point-only",
        ),
        pytest.param(
            [([], []), ([100], [50]), ([100.01], [30])],
            100, (0, 0), id="one-point-only",
        ),
        pytest.param([([], []), ([], [])], None, None, id="all-empty"),
    ],
)
def test_streaming_matches_cached_for_empty_and_short_spectra(
    tmp_path, extension, sum_mode, spectra, expected_mz, expected_intensity
):
    scans = [(1, MZ, INTENSITY * 100)]
    scans.extend((scan, *spectrum) for scan, spectrum in enumerate(spectra, start=2))
    path = write_run(tmp_path / f"short.{extension}", scans)

    with get_importer(path) as normal, get_importer(path) as streaming:
        streaming.filesize = 1_000_000_001
        selection = {"scan_range": (2, len(scans)), "sum_mode": sum_mode}
        expected = normal.get_avg_scan(**selection)
        actual = streaming.get_avg_scan(**selection)

        np.testing.assert_array_equal(normal.scans, np.arange(1, len(scans) + 1))
        assert [len(spectrum) for spectrum in normal.data[1:]] == [len(mz) for mz, _ in spectra]
        assert streaming.data is None
        if expected_mz is None:
            assert expected is actual is None
        else:
            np.testing.assert_allclose(expected[0], [expected_mz, expected_intensity[sum_mode]])
            if expected_intensity[sum_mode] == 0:
                np.testing.assert_array_equal(expected[:, 1], 0)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "stored_times, unreadable_scan",
    [
        pytest.param([1, 3], False, id="shorter"),
        pytest.param([0.5, 1, 2, 3], False, id="longer"),
        pytest.param([1, 2, 3], False, id="matching"),
        pytest.param([1, 3], True, id="shorter-with-unreadable-scan"),
        pytest.param([1, 2, 3], True, id="matching-index-with-unreadable-scan"),
    ],
)
def test_mzml_tic_reconstruction(tmp_path, monkeypatch, stored_times, unreadable_scan):
    # The final stored time matches the last scan in every case, isolating the length check.
    stored_totals = np.arange(len(stored_times)) + 1000
    path = write_run(
        tmp_path / "tic.mzML",
        [(1, MZ, INTENSITY), (2, [], []), (3, MZ, INTENSITY * 2)],
        chromatograms=mzml_tic(stored_times, stored_totals),
    )

    with get_importer(path) as importer:
        stored_tic = importer.msrun["TIC"]
        np.testing.assert_array_equal(stored_tic.time, stored_times)
        np.testing.assert_array_equal(stored_tic.i, stored_totals)
        np.testing.assert_array_equal(importer.times, [1, 2, 3])
        matches_index = len(stored_times) == len(importer.scans)
        if matches_index and not unreadable_scan:
            np.testing.assert_array_equal(
                importer.get_tic(), np.column_stack((stored_times, stored_totals))
            )
            assert importer.data is None
            return

        expected = [[1, 17], [2, 0], [3, 34]]
        if unreadable_scan:
            decode = importer._open_scan_array

            def decode_scan(spectrum, threshold):
                if spectrum.ID == 2:
                    raise ValueError("unreadable spectrum")
                return decode(spectrum, threshold=threshold)

            monkeypatch.setattr(importer, "_open_scan_array", decode_scan)
            del expected[1]
            if matches_index:
                importer.get_all_scans()

        np.testing.assert_array_equal(importer.get_tic(), expected)
        np.testing.assert_array_equal(importer.times, np.asarray(expected)[:, 0])
        np.testing.assert_array_equal(
            [spectrum[:, 1].sum() for spectrum in importer.data], np.asarray(expected)[:, 1]
        )
        np.testing.assert_array_equal(importer.get_tic(), expected)


@pytest.mark.parametrize("final_time", [2.5, 3.5], ids=["before-last-scan", "after-last-scan"])
def test_mzml_tic_reconstruction_with_mismatched_end_time(tmp_path, final_time):
    stored_times = [1, 2, final_time]
    stored_totals = [1000, 1001, 1002]
    path = write_run(
        tmp_path / "tic-end-time.mzML",
        [(1, MZ, INTENSITY), (2, [], []), (3, MZ, INTENSITY * 2)],
        chromatograms=mzml_tic(stored_times, stored_totals),
    )

    with get_importer(path) as importer:
        stored_tic = importer.msrun["TIC"]
        np.testing.assert_array_equal(stored_tic.time, stored_times)
        np.testing.assert_array_equal(stored_tic.i, stored_totals)
        np.testing.assert_array_equal(importer.times, [1, 2, 3])
        assert len(stored_tic.time) == len(importer.scans)
        assert importer.data is None

        expected = [[1, 17], [2, 0], [3, 34]]
        np.testing.assert_array_equal(importer.get_tic(), expected)
        scan_totals = [spectrum[:, 1].sum() for spectrum in importer.data]
        np.testing.assert_array_equal(np.column_stack((importer.times, scan_totals)), expected)
        np.testing.assert_array_equal(importer.get_tic(), expected)



@pytest.mark.parametrize(
    "injection_param",
    [
        pytest.param("", id="no-injection-time"),
        pytest.param(
            '<cvParam accession="MS:1000927" name="ion injection time"/>',
            id="no-value-attribute",
        ),
        pytest.param(
            '<cvParam accession="MS:1000927" name="ion injection time" value="unavailable"/>',
            id="nonnumeric-value",
        ),
    ],
)
def test_mzml_missing_injection_time(tmp_path, injection_param):
    path = write_run(
        tmp_path / "injection-times.mzML",
        [
            (1, [100], [12500],
             '<cvParam accession="MS:1000927" name="ion injection time" value="12.5" '
             'unitAccession="UO:0000028" unitName="millisecond"/>'),
            (3, [110, 120], [2000, 3000], injection_param),
        ],
    )

    with get_importer(path) as importer:
        np.testing.assert_array_equal(importer.scans, [1, 3])
        np.testing.assert_array_equal(importer.get_inj_time_array(), [12.5, 1.0])
        np.testing.assert_allclose(
            importer.get_cdms_data(),
            [
                [100, 1, 1, 0.08, 1],
                [110, 2, 3, 1, 3],
                [120, 3, 3, 1, 3],
            ],
        )



@pytest.mark.parametrize(
    "scan_range, expected",
    [
        pytest.param((4, 7), [[110, 2, 4, 0.25, 4], [120, 3, 4, 0.25, 4], [130, 5, 7, 0.125, 7]],
                     id="inclusive-bounds"),
        pytest.param((5, 6), np.empty((0, 5)), id="gap-between-scans"),
    ],
)
def test_mzml_cdms_scan_range(tmp_path, scan_range, expected):
    injection = (
        '<cvParam accession="MS:1000927" name="ion injection time" value="{}" '
        'unitAccession="UO:0000028" unitName="millisecond"/>'
    )
    path = write_run(tmp_path / "cdms-selection.mzML", [
        (2, [100], [1000], injection.format(1)),
        (4, [110, 120, 125], [8000, 12000, 0], injection.format(4)),
        (7, [130], [40000], injection.format(8)),
        (9, [140], [16000], injection.format(16)),
    ])

    with get_importer(path) as importer:
        np.testing.assert_allclose(importer.get_cdms_data(scan_range), expected)
        np.testing.assert_array_equal(importer.get_cdms_data()[:, 2], [2, 4, 4, 7, 9])


@pytest.mark.parametrize(
    "selected_mz, target_mz, lower, upper, expected",
    [
        pytest.param(500.25, 500.5, 0.75, 1.5, (500.25, 2.25), id="asymmetric-window"),
        pytest.param(None, 500.5, 0.75, 1.5, (500.5, 2.25), id="target-only"),
        pytest.param(500.25, None, 0.75, 1.5, (500.25, 2.25), id="no-target"),
        pytest.param(500.25, None, None, None, (500.25, 3), id="no-window"),
        pytest.param(500.25, 500.5, None, 1.5, (500.25, 3), id="no-lower-offset"),
        pytest.param(500.25, 500.5, 0.75, None, (500.25, 3), id="no-upper-offset"),
        pytest.param(500.25, 500.5, "unknown", 1.5, (500.25, 3), id="invalid-offset"),
        pytest.param(None, None, 0.75, 1.5, (None, None), id="no-precursor-mz"),
    ],
)
def test_mzml_isolation_window(tmp_path, selected_mz, target_mz, lower, upper, expected):
    window_params = "".join(
        f'<cvParam accession="{accession}" name="{name}" value="{value}"/>'
        for accession, name, value in [
            ("MS:1000827", "isolation window target m/z", target_mz),
            ("MS:1000828", "isolation window lower offset", lower),
            ("MS:1000829", "isolation window upper offset", upper),
        ]
        if value is not None
    )
    window = f"<isolationWindow>{window_params}</isolationWindow>" if window_params else ""
    selected_ions = ""
    if selected_mz is not None:
        selected_ions = f"""
          <selectedIonList count="1"><selectedIon>
            <cvParam accession="MS:1000744" name="selected ion m/z" value="{selected_mz}"/>
          </selectedIon></selectedIonList>"""
    precursors = (
        f'<precursorList count="1"><precursor spectrumRef="scan=1">'
        f'{window}{selected_ions}</precursor></precursorList>'
    )
    path = write_run(
        tmp_path / "isolation-window.mzML",
        [(1, MZ, INTENSITY), (3, MZ, INTENSITY, "", precursors)],
    )

    with get_importer(path) as importer:
        assert importer.get_isolation_mz_width(3) == expected
        assert importer.get_isolation_mz_width(1) == (None, None)


@pytest.mark.parametrize("extension", ["mzML", "mzXML"])
@pytest.mark.parametrize(
    "polarities",
    [
        pytest.param(("Positive", "Negative", None), id="positive-first"),
        pytest.param(("Negative", None, "Positive"), id="negative-first"),
        pytest.param((None, "Positive", "Negative"), id="missing-first"),
    ],
)
def test_scan_polarity(tmp_path, extension, polarities):
    scan_ids = (2, 4, 7)
    if extension == "mzML":
        metadata = {
            "Positive": '<cvParam accession="MS:1000130" name="positive scan"/>',
            "Negative": '<cvParam accession="MS:1000129" name="negative scan"/>',
            None: "",
        }
        scans = [
            (scan, MZ, INTENSITY, "", "", metadata[polarity])
            for scan, polarity in zip(scan_ids, polarities)
        ]
        # Free-form text can contain a CV term's name without declaring polarity.
        scans.append((9, MZ, INTENSITY, "", "", '<userParam name="positive scan count" value="0"/>'))
    else:
        metadata = {"Positive": "+", "Negative": "-", None: None}
        scans = [
            (scan, MZ, INTENSITY, metadata[polarity])
            for scan, polarity in zip(scan_ids, polarities)
        ]
    path = write_run(tmp_path / f"polarity.{extension}", scans)

    with get_importer(path) as importer:
        assert importer.get_polarity() == polarities[0]
        assert importer.get_polarity(-1) == polarities[0]
        assert [importer.get_polarity(scan) for scan in scan_ids] == list(polarities)
        if extension == "mzML":
            assert importer.get_polarity(9) is None

    assert get_polarity(path) == (polarities[0] or "Positive")


def test_mzml_polarity_retries_second_scan(tmp_path, monkeypatch):
    metadata = '<cvParam accession="MS:1000129" name="negative scan"/>'
    path = write_run(
        tmp_path / "polarity-retry.mzML",
        [(2, MZ, INTENSITY), (4, MZ, INTENSITY, "", "", metadata)],
    )

    with get_importer(path) as importer:
        get_spectrum = importer._get_spectrum
        calls = []

        def fail_requested_scan(scan):
            calls.append(scan)
            if scan == 2:
                raise KeyError(scan)
            return get_spectrum(scan)

        monkeypatch.setattr(importer, "_get_spectrum", fail_requested_scan)
        assert importer.get_polarity(2) == "Negative"
        assert calls == [2, 4]


def test_mzml_polarity_defaults_positive_when_retry_fails(tmp_path, monkeypatch):
    path = write_run(
        tmp_path / "polarity-fallback.mzML",
        [(2, MZ, INTENSITY), (4, MZ, INTENSITY)],
    )

    with get_importer(path) as importer:
        calls = []

        def fail_all_scans(scan):
            calls.append(scan)
            raise KeyError(scan)

        monkeypatch.setattr(importer, "_get_spectrum", fail_all_scans)
        assert importer.get_polarity(2) == "Positive"
        assert calls == [2, 4]
