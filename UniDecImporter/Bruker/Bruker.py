"""Read Bruker timsTOF TSF data (``analysis.tsf`` + ``analysis.tsf_bin``) without the vendor SDK.

TSF is what a timsTOF writes when TIMS is off. ``analysis.tsf`` is an SQLite database of
frame metadata and m/z calibration. Each frame in ``analysis.tsf_bin`` starts at the
``Frames.TimsId`` byte offset and has this layout::

    uint32  total byte length of the frame record, header included
    uint32  byte length of the line-spectrum block
    zstd    line spectrum: float64 TOF indices[NumPeaks], then float32 intensities[NumPeaks]
    zstd    profile spectrum (optional): one uint32 per digitizer sample, byte-shuffled
            (all low bytes first, then the second bytes, and so on)

TOF indices convert to flight time ``t = DigitizerDelay + index * DigitizerTimebase`` (ns),
and calibration model 1 relates time to m/z as
``t = C0 + sqrt(1e12 / C1 * mz) + C2 * mz``. This reproduces the reference masses stored
in ``CalibrationInfo`` to well below 1 ppm. ``C1`` is corrected for each frame's temperature
drift as Bruker software does: ``C1 * (1 - 1e-6 * (dC1 * (T1 - T1cal) + dC2 * (T2 - T2cal)))``,
with ``T1``/``T2`` from the frame and ``T1cal``/``T2cal``/``dC1``/``dC2`` from ``MzCalibration``.
Without it, m/z drifts by about ``dC1`` ppm per kelvin (typically ~20 ppm/K). The MIT-licensed
``tdfpy`` package uses the same model; the test suite cross-checks the two when it is installed.
"""

from __future__ import annotations

import os
import sqlite3
import struct
from pathlib import Path
from urllib.parse import quote

import numpy as np

from ..Importer import Importer
from ..ImportTools import lintegrate, merge_spectra

SUPPORTED_COMPRESSION_TYPES = {"3"}


def _zstd_decompressor():
    """Return a callable that decompresses one zstd frame and reports leftover bytes."""
    try:  # Python 3.14+
        from compression import zstd as _stdlib_zstd  # type: ignore[import-not-found]

        def decompress(blob):
            decompressor = _stdlib_zstd.ZstdDecompressor()
            data = decompressor.decompress(blob)
            return data, decompressor.unused_data

        return decompress
    except ImportError:
        pass
    try:
        import zstandard
    except ImportError as error:
        raise ImportError(
            "Bruker TSF data are zstd-compressed; install the 'zstandard' package "
            "(python -m pip install \"UniDecImporter[bruker]\") or use Python 3.14+"
        ) from error

    def decompress(blob):
        decompressor = zstandard.ZstdDecompressor().decompressobj()
        data = decompressor.decompress(blob)
        return data, decompressor.unused_data

    return decompress


def _sqlite_readonly_uri(path):
    """Build a read-only, immutable SQLite URI that also works for mapped and UNC paths.

    ``Path.resolve().as_uri()`` turns a mapped network drive into ``file://server/share``,
    whose authority SQLite rejects; SQLite wants ``file:////server/share`` instead.
    """
    text = os.path.abspath(path).replace("\\", "/")
    if text.startswith("//"):
        prefix = "file://"  # UNC: file:////server/share/...
    elif text.startswith("/"):
        prefix = "file://"  # POSIX: file:///path
    else:
        prefix = "file:///"  # Windows drive: file:///C:/path
    return prefix + quote(text, safe="/:") + "?mode=ro&immutable=1"


def bruker_data_kind(path):
    """Return ``'tsf'``, ``'tdf'``, ``'baf'``, or ``None`` for a Bruker ``.d`` directory."""
    path = Path(path)
    if not path.is_dir():
        return None
    for kind in ("tsf", "tdf", "baf"):
        if (path / f"analysis.{kind}").is_file():
            return kind
    return None


class MzCalibration:
    """Convert TOF sample indices to m/z with a Bruker ``MzCalibration`` row (model 1).

    ``t1``/``t2``/``dc1``/``dc2`` are the calibration temperatures and drift coefficients.
    Conversions take either the frame temperatures (``frame_t1``/``frame_t2``), which apply
    the temperature correction to ``C1``, or an already-corrected ``c1``. With neither, the
    stored ``C1`` is used unchanged.
    """

    def __init__(self, model_type, timebase, delay, c0, c1, c2, c3=0.0, c4=0.0,
                 t1=None, t2=None, dc1=0.0, dc2=0.0):
        if int(model_type) != 1:
            raise NotImplementedError(f"unsupported Bruker m/z calibration model {model_type}")
        if (c3 or 0.0) != 0.0 or (c4 or 0.0) != 0.0:
            raise NotImplementedError("Bruker m/z calibration terms C3/C4 are not supported")
        self.timebase = float(timebase)
        self.delay = float(delay)
        self.c0 = float(c0)
        self.c1 = float(c1)
        self.c2 = float(c2 or 0.0)
        self.t1 = None if t1 is None else float(t1)
        self.t2 = None if t2 is None else float(t2)
        self.dc1 = float(dc1 or 0.0)
        self.dc2 = float(dc2 or 0.0)

    def c1_at(self, frame_t1=None, frame_t2=None):
        """Return ``C1`` corrected for a frame's temperatures (ppm drift model)."""
        if None in (frame_t1, frame_t2, self.t1, self.t2):
            return self.c1
        drift = self.dc1 * (float(frame_t1) - self.t1) + self.dc2 * (float(frame_t2) - self.t2)
        return self.c1 * (1.0 - 1e-6 * drift)

    def _slope(self, frame_t1, frame_t2, c1):
        return np.sqrt(1e12 / (self.c1_at(frame_t1, frame_t2) if c1 is None else float(c1)))

    def time_to_mz(self, tof, frame_t1=None, frame_t2=None, c1=None):
        """Convert flight times in ns to m/z."""
        slope = self._slope(frame_t1, frame_t2, c1)
        dt = np.asarray(tof, dtype=float) - self.c0
        # Solve c2*x**2 + slope*x - dt = 0 for x = sqrt(mz) in a cancellation-free form.
        root = np.sqrt(np.maximum(slope ** 2 + 4.0 * self.c2 * dt, 0.0))
        x = 2.0 * dt / (slope + root)
        return x * x

    def mz_to_time(self, mz, frame_t1=None, frame_t2=None, c1=None):
        """Convert m/z to flight time in ns."""
        mz = np.asarray(mz, dtype=float)
        return self.c0 + self._slope(frame_t1, frame_t2, c1) * np.sqrt(mz) + self.c2 * mz

    def index_to_mz(self, index, frame_t1=None, frame_t2=None, c1=None):
        """Convert (possibly fractional) TOF sample indices to m/z."""
        tof = self.delay + np.asarray(index, dtype=float) * self.timebase
        return self.time_to_mz(tof, frame_t1, frame_t2, c1)

    def mz_to_index(self, mz, frame_t1=None, frame_t2=None, c1=None):
        """Convert m/z to fractional TOF sample indices."""
        return (self.mz_to_time(mz, frame_t1, frame_t2, c1) - self.delay) / self.timebase


def _trim_profile(mz, intensity):
    """Drop zero-intensity samples except those bordering nonzero signal."""
    nonzero = intensity > 0
    keep = nonzero.copy()
    keep[1:] |= nonzero[:-1]
    keep[:-1] |= nonzero[1:]
    return np.column_stack((mz[keep], intensity[keep].astype(float)))


class ProfileAccumulator:
    """Sum dense per-sample spectra that share a digitizer grid.

    Frames are grouped by ``key`` (calibration and grid size). Within a group the
    intensities are summed sample by sample, and the intensity-weighted mean of the
    frames' temperature-corrected ``C1`` is kept, so the summed grid is converted to m/z
    with the calibration the signal was recorded at.
    """

    def __init__(self):
        self.groups = {}

    def add(self, key, intensity, c1):
        """Add one frame's dense intensities and its corrected ``C1``."""
        group = self.groups.get(key)
        if group is None:
            group = self.groups[key] = [np.zeros(len(intensity), dtype=np.float64), 0.0, 0.0, float(c1)]
        group[0] += intensity
        weight = float(np.sum(intensity))
        group[1] += weight
        group[2] += weight * float(c1)

    def spectra(self, axis):
        """Yield trimmed ``N x 2`` spectra; ``axis(key, c1)`` returns each group's m/z grid."""
        for key, (total, weight, weighted_c1, first_c1) in self.groups.items():
            c1 = weighted_c1 / weight if weight > 0 else first_c1
            yield _trim_profile(axis(key, c1), total)


def merge_group_spectra(spectra, frame_count, sum_mode, mzbins):
    """Combine group spectra, divide by *frame_count* unless summing, and optionally rebin."""
    spectra = [s for s in spectra if len(s)]
    if not spectra:
        return np.empty((0, 2))
    data = spectra[0] if len(spectra) == 1 else merge_spectra(spectra, type="Interpolate")
    if not sum_mode and frame_count:
        data[:, 1] /= frame_count
    if mzbins is not None and float(mzbins) != 0 and len(data):
        data = merge_spectra([data], mzbins=mzbins, type="Integrate")
    return data


def _table_columns(db, table):
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def _optional_columns(columns, names):
    return ", ".join(name if name in columns else "NULL" for name in names)


class BrukerTSFImporter(Importer):
    """Read Bruker timsTOF ``.d`` folders acquired without TIMS (``analysis.tsf``).

    Parameters
    ----------
    path : str or os.PathLike
        The ``.d`` directory.
    spectrum_type : {"profile", "line"}
        ``"profile"`` (default) returns the raw profile spectra when the file stores them;
        ``"line"`` returns Bruker's centroided line spectra.
    ms_level : int, optional
        Expose only frames of this MS level (1 or 2). ``None`` (default) keeps every frame.
    """

    def __init__(self, path, spectrum_type="profile", ms_level=None, **kwargs):
        super().__init__(path, **kwargs)
        self._ms_level = ms_level
        self._dir = Path(path)
        self._db_path = self._dir / "analysis.tsf"
        self._bin_path = self._dir / "analysis.tsf_bin"
        for required in (self._db_path, self._bin_path):
            if not required.is_file():
                raise FileNotFoundError(required)
        self._decompress = _zstd_decompressor()
        # Read-only and immutable so nothing (journals, locks) is written next to the data.
        uri = _sqlite_readonly_uri(self._db_path)
        self._db = sqlite3.connect(uri, uri=True)
        self._bin = open(self._bin_path, "rb")
        try:
            self._load_metadata(spectrum_type)
        except Exception:
            self.close()
            raise
        self.chrom_support = True
        self.cdms_support = False
        self.imms_support = False

    def _load_metadata(self, spectrum_type):
        self.metadata = dict(self._db.execute("SELECT Key, Value FROM GlobalMetadata"))
        compression = self.metadata.get("TimsCompressionType")
        if compression is not None and compression not in SUPPORTED_COMPRESSION_TYPES:
            raise NotImplementedError(f"unsupported TSF compression type {compression}")
        self.num_samples = int(self.metadata.get("DigitizerNumSamples", 0))
        self.has_profile = self.metadata.get("HasProfileSpectra", "0") == "1"
        self.has_line = self.metadata.get("HasLineSpectra", "1") == "1"

        spectrum_type = str(spectrum_type).lower()
        if spectrum_type not in {"profile", "line"}:
            raise ValueError("spectrum_type must be 'profile' or 'line'")
        if spectrum_type == "profile" and not self.has_profile:
            print("Bruker TSF file has no profile spectra; using line spectra")
            spectrum_type = "line"
        if spectrum_type == "line" and not self.has_line:
            raise ValueError("Bruker TSF file has no line spectra")
        self.spectrum_type = spectrum_type
        self.centroided = spectrum_type == "line"

        temperature = _optional_columns(_table_columns(self._db, "MzCalibration"), ("T1", "T2", "dC1", "dC2"))
        self.calibrations = {
            row[0]: MzCalibration(*row[1:])
            for row in self._db.execute(
                "SELECT Id, ModelType, DigitizerTimebase, DigitizerDelay, C0, C1, C2, C3, C4, "
                f"{temperature} FROM MzCalibration"
            )
        }
        self._profile_axes = {}
        self.init_scans()

    def init_scans(self):
        """Load frame identifiers, times (minutes), MS levels, and per-frame metadata."""
        temperature = _optional_columns(_table_columns(self._db, "Frames"), ("T1", "T2"))
        rows = self._db.execute(
            "SELECT Id, Time, Polarity, MsMsType, TimsId, NumPeaks, MaxIntensity, "
            f"SummedIntensities, MzCalibration, {temperature} FROM Frames ORDER BY Id"
        ).fetchall()
        if self._ms_level is not None:
            rows = [row for row in rows if (1 if row[3] == 0 else 2) == int(self._ms_level)]
        if not rows:
            raise ValueError(f"Bruker TSF file contains no matching frames: {self._file_path}")
        columns = list(zip(*rows))
        self.scans = np.asarray(columns[0], dtype=int)
        self.times = np.asarray(columns[1], dtype=float) / 60.0
        self._polarities = np.asarray(columns[2])
        self.levels = np.where(np.asarray(columns[3]) == 0, 1, 2)
        self._offsets = np.asarray(columns[4], dtype=np.int64)
        self._num_peaks = np.asarray([n or 0 for n in columns[5]], dtype=np.int64)
        self._max_intensity = np.asarray(columns[6], dtype=float)
        self._summed_intensity = np.asarray(columns[7], dtype=float)
        self._calibration_ids = np.asarray(columns[8], dtype=int)
        self._t1 = list(columns[9])
        self._t2 = list(columns[10])
        self.scan_range = [int(self.scans[0]), int(self.scans[-1])]
        self.polarity = "Negative" if self._polarities[0] == "-" else "Positive"

    # --- raw frame access -------------------------------------------------------------

    def _read_record(self, index):
        offset = int(self._offsets[index])
        self._bin.seek(offset)
        header = self._bin.read(8)
        if len(header) < 8:
            raise ValueError(f"Bruker TSF frame {self.scans[index]}: truncated header at byte {offset}")
        total, line_size = struct.unpack("<II", header)
        if total < 8 or line_size > total - 8:
            raise ValueError(
                f"Bruker TSF frame {self.scans[index]}: corrupt header "
                f"(length {total}, line block {line_size})"
            )
        record = self._bin.read(total - 8)
        if len(record) < total - 8:
            raise ValueError(f"Bruker TSF frame {self.scans[index]}: truncated frame data")
        return record, line_size

    def _read_line(self, index):
        """Return fractional TOF indices and intensities of a frame's line spectrum."""
        record, line_size = self._read_record(index)
        count = int(self._num_peaks[index])
        if count == 0 or line_size == 0:
            return np.empty(0), np.empty(0, dtype=np.float32)
        data, _ = self._decompress(record[:line_size])
        tof = np.frombuffer(data, dtype="<f8", count=count)
        intensity = np.frombuffer(data, dtype="<f4", count=count, offset=8 * count)
        return tof, intensity

    def _read_profile(self, index):
        """Return a frame's profile intensities, one per digitizer sample."""
        record, line_size = self._read_record(index)
        block = record[line_size:]
        if not block:
            return np.zeros(self.num_samples, dtype=np.uint32)
        data, _ = self._decompress(block)
        raw = np.frombuffer(data, dtype=np.uint8)
        n = raw.size // 4
        return raw[:4 * n].reshape(4, n).T.copy().view("<u4").ravel()

    def _calibration(self, index):
        return self.calibrations[self._calibration_ids[index]]

    def _c1(self, index):
        """Temperature-corrected ``C1`` for the frame at *index*."""
        return self._calibration(index).c1_at(self._t1[index], self._t2[index])

    def _profile_axis(self, calibration_id, size, c1=None):
        key = (int(calibration_id), int(size), c1)
        if key not in self._profile_axes:
            if len(self._profile_axes) >= 16:
                self._profile_axes.clear()
            calibration = self.calibrations[calibration_id]
            self._profile_axes[key] = calibration.index_to_mz(np.arange(size), c1=c1)
        return self._profile_axes[key]

    def _frame_profile_axis(self, index, size):
        return self._profile_axis(self._calibration_ids[index], size, self._c1(index))

    def _line_mz(self, index, tof):
        return self._calibration(index).index_to_mz(tof, c1=self._c1(index))

    # --- Importer interface -----------------------------------------------------------

    def get_single_scan(self, scan, threshold=-1):
        """Return one frame as an ``N x 2`` m/z-intensity array."""
        index = self.get_scan_index(scan)
        if self.spectrum_type == "profile":
            intensity = self._read_profile(index)
            data = _trim_profile(self._frame_profile_axis(index, intensity.size), intensity)
        else:
            tof, intensity = self._read_line(index)
            data = np.column_stack((self._line_mz(index, tof), intensity.astype(float)))
        if threshold >= 0:
            data = data[data[:, 1] > threshold]
        return data

    def get_all_scans(self, threshold=-1):
        """Load every frame. Profile frames are large; prefer :meth:`get_avg_scan`."""
        self.data = [self.get_single_scan(scan, threshold=threshold) for scan in self.scans]
        return self.data

    def _selected_indices(self, scan_range, time_range):
        scan_range = self.scan_range_from_inputs(scan_range, time_range)
        return np.flatnonzero((self.scans >= scan_range[0]) & (self.scans <= scan_range[1]))

    def get_avg_scan(self, scan_range=None, time_range=None, mzbins=None, sum_mode=False):
        """Average (or sum) the selected frames.

        Profile frames share a sample grid, so they are summed sample by sample and the
        grid is converted to m/z with the intensity-weighted mean temperature correction
        of the summed frames; no interpolation is involved. Line spectra are summed at
        their calibrated masses or on the requested linear bins. Averages divide by the number
        of selected frames in both modes.
        """
        indices = self._selected_indices(scan_range, time_range)
        if not len(indices):
            return None
        if self.spectrum_type == "profile":
            accumulator = ProfileAccumulator()
            for index in indices:
                intensity = self._read_profile(index)
                key = (int(self._calibration_ids[index]), intensity.size)
                accumulator.add(key, intensity, self._c1(index))
            spectra = accumulator.spectra(lambda key, c1: self._profile_axis(*key, c1))
        else:
            peaks = np.concatenate([self.get_single_scan(self.scans[i]) for i in indices])
            if not len(peaks):
                return peaks
            if mzbins:
                width = float(mzbins)
                if width <= 0:
                    raise ValueError("mzbins must be positive")
                low, high = peaks[:, 0].min(), peaks[:, 0].max()
                axis = low + np.arange(int(np.floor((high - low) / width + 0.5)) + 1) * width
                data = lintegrate(peaks, axis)
            else:
                masses, inverse = np.unique(peaks[:, 0], return_inverse=True)
                data = np.column_stack((masses, np.bincount(inverse, weights=peaks[:, 1])))
            return merge_group_spectra([data], len(indices), sum_mode, None)
        return merge_group_spectra(spectra, len(indices), sum_mode, mzbins)

    def get_tic(self):
        """Return the TIC from the per-frame summed intensities stored in the file."""
        return np.column_stack((self.times, self._summed_intensity))

    def get_bpc(self):
        """Return the base-peak chromatogram from the per-frame maxima stored in the file."""
        return np.column_stack((self.times, self._max_intensity))

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram, from line spectra when the file has them."""
        indices = np.arange(len(self.scans))
        if rt_range is not None:
            indices = indices[(self.times >= rt_range[0]) & (self.times <= rt_range[1])]
        values = []
        for index in indices:
            if self.has_line:
                tof, intensity = self._read_line(index)
                mz = self._line_mz(index, tof)
            else:
                intensity = self._read_profile(index)
                mz = self._frame_profile_axis(index, intensity.size)
            values.append(float(np.sum(intensity[np.abs(mz - mass) <= mz_tol])))
        return np.column_stack((self.times[indices], np.asarray(values, dtype=float)))

    def get_polarity(self, scan=None):
        """Return the polarity of *scan*, or of the first frame."""
        index = 0 if scan is None else self.get_scan_index(scan)
        return "Negative" if self._polarities[index] == "-" else "Positive"

    def close(self):
        """Close the frame-data file and metadata database."""
        if getattr(self, "_bin", None) is not None:
            self._bin.close()
            self._bin = None
        if getattr(self, "_db", None) is not None:
            self._db.close()
            self._db = None
