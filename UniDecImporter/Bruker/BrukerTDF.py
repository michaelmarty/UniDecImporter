"""Read Bruker timsTOF TIMS data (``analysis.tdf`` + ``analysis.tdf_bin``) through ``tdfpy``.

Frame decoding, intensity normalisation and the m/z and 1/K0 calibrations come from the
MIT-licensed `tdfpy <https://pypi.org/project/tdfpy/>`_ package, which reads the files
directly (no Bruker SDK) on every platform. Install it with
``python -m pip install "UniDecImporter[bruker]"`` (Python 3.12+).

Each TIMS frame is exposed as one scan. :meth:`BrukerTDFImporter.get_single_scan` and
:meth:`~BrukerTDFImporter.get_avg_scan` collapse the mobility dimension by summing
intensities per TOF sample; the ion-mobility methods return m/z, 1/K0 (V·s/cm²), intensity
rows. Intensities are normalised to a 100 ms accumulation, as in Bruker software.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..Importer import Importer
from ..ImportTools import merge_im_spectra
from .Bruker import MzCalibration, ProfileAccumulator, _trim_profile, merge_group_spectra

MIN_TDFPY_VERSION = "5.2"

# MS/MS window tables in the order they are consulted by get_isolation_mz_width.
_ISOLATION_QUERIES = (
    "SELECT IsolationMz, IsolationWidth FROM PasefFrameMsMsInfo WHERE Frame = ? "
    "ORDER BY ScanNumBegin LIMIT 1",
    "SELECT w.IsolationMz, w.IsolationWidth FROM DiaFrameMsMsInfo f "
    "JOIN DiaFrameMsMsWindows w ON w.WindowGroup = f.WindowGroup WHERE f.Frame = ? "
    "ORDER BY w.ScanNumBegin LIMIT 1",
    "SELECT IsolationMz, IsolationWidth FROM PrmFrameMsMsInfo WHERE Frame = ? "
    "ORDER BY ScanNumBegin LIMIT 1",
)


def _load_timsdata():
    """Import ``tdfpy.timsdata.TimsData`` with an actionable error when unavailable."""
    try:
        from tdfpy.timsdata import TimsData
    except ImportError as error:
        raise ImportError(
            "Bruker timsTOF TIMS data (analysis.tdf) are read with the 'tdfpy' package; "
            "install it with python -m pip install \"UniDecImporter[bruker]\" "
            f"(requires Python 3.12+): {error}"
        ) from error
    return TimsData


class _SparseSum:
    """Sum (key, intensity) pairs across many frames without a dense key space."""

    _COMPACT_AT = 5_000_000

    def __init__(self):
        self._keys, self._values, self._size = [], [], 0

    def add(self, keys, values):
        self._keys.append(np.asarray(keys, dtype=np.int64))
        self._values.append(np.asarray(values, dtype=np.float64))
        self._size += len(keys)
        if self._size >= self._COMPACT_AT:
            self._compact()

    def _compact(self):
        if len(self._keys) <= 1:
            return
        keys, inverse = np.unique(np.concatenate(self._keys), return_inverse=True)
        values = np.bincount(inverse, weights=np.concatenate(self._values))
        self._keys, self._values, self._size = [keys], [values], len(keys)

    def result(self):
        """Return the unique keys and their summed values."""
        if not self._keys:
            return np.empty(0, dtype=np.int64), np.empty(0)
        keys, inverse = np.unique(np.concatenate(self._keys), return_inverse=True)
        return keys, np.bincount(inverse, weights=np.concatenate(self._values))


class BrukerTDFImporter(Importer):
    """Read Bruker timsTOF ``.d`` folders acquired with TIMS (``analysis.tdf``).

    Parameters
    ----------
    path : str or os.PathLike
        The ``.d`` directory.
    ms_level : int or None
        Expose only frames of this MS level. The default, 1, keeps the MS1 frames; PASEF
        and diaPASEF MS2 frames hold fragments of several precursors and are rarely useful
        as whole spectra. ``None`` keeps every frame.
    """

    def __init__(self, path, ms_level=1, **kwargs):
        super().__init__(path, **kwargs)
        timsdata_class = _load_timsdata()
        self._ms_level = ms_level
        self._dir = Path(path)
        self._td = timsdata_class(str(self._dir))
        try:
            self._load_metadata()
        except Exception:
            self.close()
            raise
        self.centroided = False
        self.chrom_support = True
        self.imms_support = True
        self.cdms_support = False

    def _load_metadata(self):
        conn = self._td.conn
        self.metadata = {row[0]: row[1] for row in conn.execute("SELECT Key, Value FROM GlobalMetadata")}
        self.num_samples = int(self.metadata["DigitizerNumSamples"])
        # Bruker stores both values already normalised to a 100 ms accumulation, like the
        # spectra tdfpy returns (verified on timsTOF Pro 2 data from MassIVE MSV000102755).
        stored = {
            int(row[0]): (float(row[1] or 0), float(row[2] or 0))
            for row in conn.execute("SELECT Id, SummedIntensities, MaxIntensity FROM Frames")
        }
        frames = [self._td.frame_metadata(frame_id) for frame_id in self._td.frame_ids]
        if self._ms_level is not None:
            frames = [f for f in frames if (1 if f.msms_type == 0 else 2) == int(self._ms_level)]
        if not frames:
            raise ValueError(f"Bruker TDF file contains no matching frames: {self._file_path}")
        self.scans = np.asarray([f.frame_id for f in frames], dtype=int)
        self.times = np.asarray([f.rt for f in frames], dtype=float) / 60.0
        self.levels = np.asarray([1 if f.msms_type == 0 else 2 for f in frames], dtype=int)
        self._polarities = [f.polarity for f in frames]
        self._mz_calibration_ids = [f.mz_calibration_id for f in frames]
        self._tims_calibration_ids = [f.tims_calibration_id for f in frames]
        self.scan_range = [int(self.scans[0]), int(self.scans[-1])]
        self.polarity = "Negative" if self._polarities[0] == "-" else "Positive"

        self._summed_intensity = np.asarray([stored[int(f)][0] for f in self.scans])
        self._max_intensity = np.asarray([stored[int(f)][1] for f in self.scans])

        self._calibration_params = {}
        self._c1_values = []
        for frame_id, cal_id in zip(self.scans, self._mz_calibration_ids):
            timebase, delay, c0, c1, c2 = self._td.mz_calibration_key(int(frame_id))
            self._calibration_params.setdefault(cal_id, (timebase, delay, c0, c2))
            self._c1_values.append(c1)
        self._axes = {}

    # --- helpers ---------------------------------------------------------------------

    def _axis(self, cal_id, c1):
        """Dense m/z axis over every digitizer sample for a calibration and corrected C1."""
        key = (cal_id, c1)
        if key not in self._axes:
            if len(self._axes) >= 16:
                self._axes.clear()
            timebase, delay, c0, c2 = self._calibration_params[cal_id]
            calibration = MzCalibration(1, timebase, delay, c0, c1, c2)
            self._axes[key] = calibration.index_to_mz(np.arange(self.num_samples))
        return self._axes[key]

    def _dense_frame(self, index):
        """Sum a frame over its mobility scans: one intensity per digitizer sample."""
        _, tof, intensity = self._td.read_frame_arrays(int(self.scans[index]))
        return np.bincount(tof, weights=intensity, minlength=self.num_samples)

    def _selected_indices(self, scan_range, time_range):
        scan_range = self.scan_range_from_inputs(scan_range, time_range)
        return np.flatnonzero((self.scans >= scan_range[0]) & (self.scans <= scan_range[1]))

    # --- Importer interface ----------------------------------------------------------

    def get_single_scan(self, scan, threshold=-1):
        """Return one frame, summed over mobility, as an ``N x 2`` m/z-intensity array."""
        index = self.get_scan_index(scan)
        dense = self._dense_frame(index)
        data = _trim_profile(self._axis(self._mz_calibration_ids[index], self._c1_values[index]), dense)
        if threshold >= 0:
            data = data[data[:, 1] > threshold]
        return data

    def get_all_scans(self, threshold=-1):
        """Load every frame summed over mobility."""
        self.data = [self.get_single_scan(scan, threshold=threshold) for scan in self.scans]
        return self.data

    def get_avg_scan(self, scan_range=None, time_range=None, mzbins=None, sum_mode=False):
        """Average (or sum) the selected frames over mobility and time.

        Frames are summed per digitizer sample, then converted to m/z with the
        intensity-weighted mean temperature correction of the summed frames.
        """
        indices = self._selected_indices(scan_range, time_range)
        if not len(indices):
            return None
        accumulator = ProfileAccumulator()
        for index in indices:
            accumulator.add(self._mz_calibration_ids[index], self._dense_frame(index), self._c1_values[index])
        spectra = accumulator.spectra(self._axis)
        return merge_group_spectra(spectra, len(indices), sum_mode, mzbins)

    def get_tic(self):
        """Return the TIC from the per-frame summed intensities stored in the file."""
        return np.column_stack((self.times, self._summed_intensity))

    def get_bpc(self):
        """Return the base-peak chromatogram from the per-frame maxima stored in the file.

        Bruker's ``MaxIntensity`` is the most intense single peak (one mobility scan and
        TOF sample), so it can be lower than the maximum of the mobility-summed spectrum.
        """
        return np.column_stack((self.times, self._max_intensity))

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram summed over mobility."""
        indices = np.arange(len(self.scans))
        if rt_range is not None:
            indices = indices[(self.times >= rt_range[0]) & (self.times <= rt_range[1])]
        values = []
        for index in indices:
            frame_id = int(self.scans[index])
            low, high = self._td.mz_to_index(frame_id, [mass - mz_tol, mass + mz_tol])
            _, tof, intensity = self._td.read_frame_arrays(frame_id)
            values.append(float(np.sum(intensity[(tof >= low) & (tof <= high)], dtype=np.float64)))
        return np.column_stack((self.times[indices], np.asarray(values, dtype=float)))

    def get_polarity(self, scan=None):
        """Return the polarity of *scan*, or of the first frame."""
        index = 0 if scan is None else self.get_scan_index(scan)
        return "Negative" if self._polarities[index] == "-" else "Positive"

    def get_isolation_mz_width(self, s):
        """Return ``(isolation m/z, isolation width)`` of an MS2 frame's first window."""
        for query in _ISOLATION_QUERIES:
            try:
                row = self._td.conn.execute(query, (int(s),)).fetchone()
            except Exception:  # table absent in this acquisition type
                continue
            if row is not None:
                return float(row[0]), float(row[1])
        return None, None

    # --- ion mobility ----------------------------------------------------------------

    def get_imms_scan(self, s):
        """Return one frame as m/z, 1/K0, and intensity rows."""
        frame_id = int(self.scans[self.get_scan_index(s)])
        scan_numbers, tof, intensity = self._td.read_frame_arrays(frame_id)
        return np.column_stack((
            self._td.index_to_mz(frame_id, tof),
            self._td.scan_num_to_ook0(frame_id, scan_numbers),
            intensity.astype(float),
        ))

    def get_all_imms_scans(self):
        """Load every frame as m/z, 1/K0, intensity rows. Memory-heavy for long runs."""
        self.immsdata = [self.get_imms_scan(scan) for scan in self.scans]
        return self.immsdata

    def get_imms_avg_scan(self, scan_range=None, time_range=None, mzbins=1):
        """Sum the selected frames into a 2D m/z by 1/K0 grid (``N x 3`` rows).

        Peaks are summed on the native (mobility scan, TOF sample) grid first, so frames
        are combined without interpolation; the result is then binned with the shared
        :func:`merge_im_spectra` (linear m/z bins of width ``mzbins``, or the estimated
        nonlinear axis when ``mzbins`` is false-like).
        """
        indices = self._selected_indices(scan_range, time_range)
        if not len(indices):
            return None
        groups = {}
        for index in indices:
            frame_id = int(self.scans[index])
            key = (self._mz_calibration_ids[index], self._tims_calibration_ids[index])
            group = groups.get(key)
            if group is None:
                group = groups[key] = [_SparseSum(), 0.0, 0.0, frame_id]
            scan_numbers, tof, intensity = self._td.read_frame_arrays(frame_id)
            group[0].add(scan_numbers.astype(np.int64) * self.num_samples + tof, intensity)
            weight = float(np.sum(intensity, dtype=np.float64))
            group[1] += weight
            group[2] += weight * self._c1_values[index]
        rows = []
        for (cal_id, _), (sparse, weight, weighted_c1, frame_id) in groups.items():
            keys, values = sparse.result()
            if not len(keys):
                continue
            c1 = weighted_c1 / weight if weight > 0 else self._c1_values[self.get_scan_index(frame_id)]
            timebase, delay, c0, c2 = self._calibration_params[cal_id]
            mz = MzCalibration(1, timebase, delay, c0, c1, c2).index_to_mz(keys % self.num_samples)
            ook0 = self._td.scan_num_to_ook0(frame_id, keys // self.num_samples)
            rows.append(np.column_stack((mz, ook0, values)))
        if not rows:
            return np.empty((0, 3))
        peaks = np.concatenate(rows)
        if not mzbins:
            peaks = peaks[np.argsort(peaks[:, 0])]
        return merge_im_spectra([peaks], mzbins=mzbins, min_points=1)

    def close(self):
        """Close the tdfpy reader."""
        if getattr(self, "_td", None) is not None:
            self._td.close()
            self._td = None
