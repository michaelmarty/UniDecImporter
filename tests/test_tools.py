import numpy as np
import pytest

from UniDecImporter import tools
from UniDecImporter.ImportTools import (
    IndexedFile,
    IndexedScan,
    compute_bin_indices,
    fit_line,
    get_longest_index,
    get_resolution,
    get_resolution_im,
    header_test,
    merge_im_spectra,
    merge_spectra,
    nonlinear_axis,
)


def test_core_numerical_helpers():
    assert tools.isempty(None)
    assert tools.isempty([])
    assert not tools.isempty([1])
    np.testing.assert_allclose(tools.safedivide(np.array([4, 3]), np.array([2, 0])), [2, 0])
    assert tools.nearestunsorted([10, 4, 8], 7.5) == 2
    np.testing.assert_allclose(tools.nonlinear_axis(100, 103, 100), [100, 101, 102.01])
    with pytest.raises(ValueError):
        tools.nonlinear_axis(0, 10, 100)


def test_interpolation_binning_and_peak_extraction():
    template = np.column_stack(([1, 2, 3], np.zeros(3)))
    data = np.array([[1, 2], [3, 6]])
    np.testing.assert_allclose(tools.mergedata(template, data)[:, 1], [2, 4, 6])

    binned = tools.lintegrate(np.array([[0.9, 2], [1.1, 3], [2.1, 5]]), np.array([1, 2]))
    assert binned[:, 1].sum() == 10
    assert tools.data_extract(np.array([[9.9, 2], [10.0, 7], [10.1, 3]]), 10, 1, 0.2) == 7
    assert tools.data_extract(np.array([[9.9, 2], [10.0, 7]]), 10, 4, 0.2) == 10
    assert tools.data_extract(np.empty((0, 2)), 10, 1, 1) == 0
    with pytest.raises(ValueError):
        tools.data_extract(data, 2, 99)


def test_autocorrelation_ratio():
    assert tools.get_autocorr_ratio(np.array([[1, 3]])) == 0
    assert tools.get_autocorr_ratio(np.array([[1, 0], [2, 0]])) == 0
    assert tools.get_autocorr_ratio(np.array([[1, 1], [2, 1], [3, 1]])) == pytest.approx(2 / 3)


def test_header_test_stops_at_first_numeric_line(tmp_path):
    path = tmp_path / "header.csv"
    path.write_text("title\nunits,counts\n1,2\nnot,data\n", encoding="utf-8")
    assert header_test(path) == 2
    assert header_test(tmp_path / "missing.txt") == 0


def test_resolution_and_axis_helpers():
    spectrum = np.array([[100, 1], [101, 2], [102, 3]], dtype=float)
    assert get_resolution(spectrum) == pytest.approx(101.5)
    with pytest.raises(ValueError):
        get_resolution(spectrum[:1])
    assert fit_line(4, 2, 0.5) == 4
    assert get_longest_index([np.zeros((2, 2)), np.zeros((3, 2))]) == 1
    with pytest.raises(ValueError):
        get_longest_index([])
    assert len(nonlinear_axis(100, 102, (100, 0))) == 2


@pytest.mark.parametrize(("resolution", "message"), [
    ([100], "scalar or an"),
    (0, "positive and finite"),
    (np.inf, "positive and finite"),
])
def test_nonlinear_axis_rejects_invalid_resolution(resolution, message):
    with pytest.raises(ValueError, match=message):
        nonlinear_axis(100, 102, resolution)


@pytest.mark.parametrize(("operation", "args", "message"), [
    (tools.mergedata, ([1, 2], [[1, 2]]), "template must be"),
    (tools.mergedata, ([[1, 0]], [[1]]), "data must be"),
    (tools.lintegrate, ([[1, 2]], []), "axis must be"),
    (tools.lintegrate, ([1, 2], [1]), "data must be"),
])
def test_resampling_rejects_invalid_shapes(operation, args, message):
    with pytest.raises(ValueError, match=message):
        operation(*args)


def test_integrate_single_bin():
    np.testing.assert_array_equal(tools.lintegrate([[1, 2], [2, 3]], [1]), [[1, 5]])


@pytest.mark.parametrize("strip_end_space", [True, False])
def test_header_test_with_blank_lines_and_repeated_delimiters(tmp_path, strip_end_space):
    path = tmp_path / "header.txt"
    path.write_text('\n"1",,"2" ', encoding="utf-8")

    assert header_test(path, deletechars='"', strip_end_space=strip_end_space) == 1


def test_header_test_with_no_numeric_lines(tmp_path):
    path = tmp_path / "header.txt"
    path.write_text("title\nunits\n", encoding="utf-8")

    assert header_test(path) == 2

    path.write_text("1,2\n", encoding="utf-8")
    assert header_test(path) == 0


def test_merge_spectra_integrates_and_interpolates():
    first = np.array([[100, 1], [101, 2], [102, 3]], dtype=float)
    second = np.array([[100, 3], [101, 2], [102, 1]], dtype=float)
    integrated = merge_spectra([first, second, np.empty((0, 2))], mzbins=1)
    np.testing.assert_allclose(integrated[:, 1], [4, 4, 4])
    interpolated = merge_spectra([first, second], mzbins=1, type="Interpolate")
    np.testing.assert_allclose(interpolated[:, 1], [4, 4, 4])
    assert merge_spectra([], mzbins=1).shape == (0, 2)
    with pytest.raises(ValueError):
        merge_spectra([first], mzbins=-1)


def test_merge_spectra_uses_absolute_resolution_for_descending_mz():
    spectrum = np.array([[102, 3], [101, 2], [100, 1]], dtype=float)

    merged = merge_spectra([spectrum])

    # The median magnitude of m/z divided by the signed spacing is 100.5.
    step_factor = 1 + 1 / 100.5
    np.testing.assert_allclose(merged[:, 0], [100, 100 * step_factor, 100 * step_factor**2])
    np.testing.assert_array_equal(merged[:, 1], [1, 2, 3])


def test_merge_spectra_uses_default_resolution_for_repeated_mz():
    first = np.array([[100, 1], [100, 2], [100, 3]], dtype=float)
    second = np.array([[100.006, 4], [100.006, 5], [100.006, 6]], dtype=float)

    merged = merge_spectra([first, second])

    # At m/z 100, the fallback resolving power of 20,000 gives a step of 0.005.
    np.testing.assert_allclose(merged[:, 0], [100, 100.005], rtol=1e-12)
    np.testing.assert_array_equal(merged[:, 1], [6, 15])


def test_merge_spectra_on_single_point_axis():
    spectrum = np.array([[100, 1], [100, 2], [100, 3]])
    short_scan = np.array([[100, 10]])

    np.testing.assert_array_equal(merge_spectra([spectrum, short_scan]), [[100, 6]])


def test_merge_spectra_with_unknown_mode(capsys):
    spectrum = np.array([[100, 1], [101, 2], [102, 3]])

    np.testing.assert_array_equal(
        merge_spectra([spectrum], mzbins=1, type="unknown"),
        [[100, 0], [101, 0], [102, 0]],
    )
    assert "unrecognized merge spectra type: unknown" in capsys.readouterr().out


def test_merge_ion_mobility_spectra():
    data = np.array([
        [100, 1, 2], [100, 2, 3], [101, 1, 4], [101, 2, 5],
    ], dtype=float)
    assert get_resolution_im(data) > 0
    merged = merge_im_spectra([data, data], mzbins=1)
    assert merged.shape == (4, 3)
    assert merged[:, 2].sum() == 2 * data[:, 2].sum()
    assert merge_im_spectra([], mzbins=1).shape == (0, 3)
    with pytest.raises(ValueError):
        merge_im_spectra([data], mzbins=1, type="Interpolate")


def test_merge_ion_mobility_with_automatic_axis():
    data = np.array([[100, 1, 2], [101, 1, 3], [102, 1, 5]])

    merged = merge_im_spectra([data])

    np.testing.assert_allclose(merged[:, 0], 100 * (1 + 1 / 101.5) ** np.arange(3))
    np.testing.assert_array_equal(merged[:, 1:], [[1, 2], [1, 3], [1, 5]])


def test_merge_ion_mobility_on_single_bin_axes():
    data = np.array([[100, 1, 2], [100, 1, 3], [100, 1, 5]])
    short_scan = np.array([[100, 1, 100]])

    np.testing.assert_array_equal(merge_im_spectra([data, short_scan], mzbins=1), [[100, 1, 10]])


def test_merge_ion_mobility_with_invalid_bin_width_or_mode(capsys):
    data = np.array([[100, 1, 2], [100, 1, 3], [100, 1, 5]])

    with pytest.raises(ValueError, match="mzbins must be non-negative"):
        merge_im_spectra([data], mzbins=-1)

    np.testing.assert_array_equal(
        merge_im_spectra([data], mzbins=1, type="unknown"), [[100, 1, 0]],
    )
    assert "unrecognized merge spectra type: unknown" in capsys.readouterr().out


def test_indexed_scan_and_file():
    spectrum = np.array([[99.9, 2], [100.05, 5], [101.0, 3]])
    indices, mzs, intensities = compute_bin_indices(spectrum[:, 0], spectrum[:, 1], 0, 1)
    assert list(indices) == [99, 100, 101]
    np.testing.assert_array_equal(mzs, spectrum[:, 0])
    np.testing.assert_array_equal(intensities, spectrum[:, 1])
    with pytest.raises(ValueError):
        compute_bin_indices(mzs, intensities, 0, 0)

    scan = IndexedScan(spectrum, rt=2.0, scan_num=7, min_mz=0, bin_width=1)
    assert scan.get_intensity(100, 0.11) == 7
    assert scan.get_intensity(500, 0.1) == 0
    assert scan.get_exp_mz(100, 0.2) == 100.05
    assert scan.get_exp_mz(500, 0.1) is None

    indexed = IndexedFile()
    indexed.indexed_scans = [scan, IndexedScan(spectrum, 4.0, 8, 0, 1)]
    xic = indexed.extract_xic(100, 0.11)
    np.testing.assert_allclose(xic, [[2, 7], [4, 7]])
    assert indexed.extract_xic(100, 0.11, (2.5, 4.5)).shape == (1, 2)
    assert indexed.get_indexed_spectrum_atRt(3.8).scan_num == 8
    with pytest.raises(LookupError):
        IndexedFile().get_indexed_spectrum_atRt(1)


def test_indexed_experimental_mz_in_same_bin_and_across_bins():
    spectrum = np.array([[100.125, 4], [100.375, 7], [102.125, 9], [102.75, 20]])
    scan = IndexedScan(spectrum, rt=1, scan_num=1, min_mz=100, bin_width=1)

    assert scan.get_exp_mz(100.25, 0.125) == 100.375
    assert scan.get_exp_mz(101.25, 1) == 102.125
