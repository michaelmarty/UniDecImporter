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
in ``CalibrationInfo`` to well below 1 ppm. The small temperature compensation
(``dC1``/``dC2`` with frame ``T1``/``T2``) that Bruker software applies is not applied here.
"""

from __future__ import annotations

import os
import sqlite3
import struct
from pathlib import Path
from urllib.parse import quote

import numpy as np

from ..Importer import Importer
from ..ImportTools import merge_spectra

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
    """Convert TOF sample indices to m/z with a Bruker ``MzCalibration`` row (model 1)."""

    def __init__(self, model_type, timebase, delay, c0, c1, c2, c3=0.0, c4=0.0):
        if int(model_type) != 1:
            raise NotImplementedError(f"unsupported Bruker m/z calibration model {model_type}")
        if (c3 or 0.0) != 0.0 or (c4 or 0.0) != 0.0:
            raise NotImplementedError("Bruker m/z calibration terms C3/C4 are not supported")
        self.timebase = float(timebase)
        self.delay = float(delay)
        self.c0 = float(c0)
        self.c1 = float(c1)
        self.c2 = float(c2 or 0.0)
        self._slope = np.sqrt(1e12 / self.c1)

    def time_to_mz(self, tof):
        """Convert flight times in ns to m/z."""
        dt = np.asarray(tof, dtype=float) - self.c0
        # Solve c2*x**2 + slope*x - dt = 0 for x = sqrt(mz) in a cancellation-free form.
        root = np.sqrt(np.maximum(self._slope ** 2 + 4.0 * self.c2 * dt, 0.0))
        x = 2.0 * dt / (self._slope + root)
        return x * x

    def mz_to_time(self, mz):
        """Convert m/z to flight time in ns."""
        mz = np.asarray(mz, dtype=float)
        return self.c0 + self._slope * np.sqrt(mz) + self.c2 * mz

    def index_to_mz(self, index):
        """Convert (possibly fractional) TOF sample indices to m/z."""
        return self.time_to_mz(self.delay + np.asarray(index, dtype=float) * self.timebase)


def _trim_profile(mz, intensity):
    """Drop zero-intensity samples except those bordering nonzero signal."""
    nonzero = intensity > 0
    keep = nonzero.copy()
    keep[1:] |= nonzero[:-1]
    keep[:-1] |= nonzero[1:]
    return np.column_stack((mz[keep], intensity[keep].astype(float)))


class BrukerTSFImporter(Importer):
    """Read Bruker timsTOF ``.d`` folders acquired without TIMS (``analysis.tsf``).

    Parameters
    ----------
    path : str or os.PathLike
        The ``.d`` directory.
    spectrum_type : {"profile", "line"}
        ``"profile"`` (default) returns the raw profile spectra when the file stores them;
        ``"line"`` returns Bruker's centroided line spectra.
    """

    def __init__(self, path, spectrum_type="profile", **kwargs):
        super().__init__(path, **kwargs)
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

        self.calibrations = {
            row[0]: MzCalibration(row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8])
            for row in self._db.execute(
                "SELECT Id, ModelType, DigitizerTimebase, DigitizerDelay, C0, C1, C2, C3, C4 "
                "FROM MzCalibration"
            )
        }
        self._profile_axes = {}
        self.init_scans()

    def init_scans(self):
        """Load frame identifiers, times (minutes), MS levels, and per-frame metadata."""
        rows = self._db.execute(
            "SELECT Id, Time, Polarity, MsMsType, TimsId, NumPeaks, MaxIntensity, "
            "SummedIntensities, MzCalibration FROM Frames ORDER BY Id"
        ).fetchall()
        if not rows:
            raise ValueError(f"Bruker TSF file contains no frames: {self._file_path}")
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
        self.scan_range = [int(self.scans[0]), int(self.scans[-1])]
        self.polarity = "Negative" if self._polarities[0] == "-" else "Positive"

    # --- raw frame access -------------------------------------------------------------

    def _read_record(self, index):
        self._bin.seek(int(self._offsets[index]))
        header = self._bin.read(8)
        total, line_size = struct.unpack("<II", header)
        return self._bin.read(total - 8), line_size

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

    def _profile_axis(self, calibration_id, size):
        key = (calibration_id, size)
        if key not in self._profile_axes:
            self._profile_axes[key] = self.calibrations[calibration_id].index_to_mz(np.arange(size))
        return self._profile_axes[key]

    # --- Importer interface -----------------------------------------------------------

    def get_single_scan(self, scan, threshold=-1):
        """Return one frame as an ``N x 2`` m/z-intensity array."""
        index = self.get_scan_index(scan)
        calibration = self.calibrations[self._calibration_ids[index]]
        if self.spectrum_type == "profile":
            intensity = self._read_profile(index)
            mz = self._profile_axis(self._calibration_ids[index], intensity.size)
            data = _trim_profile(mz, intensity)
        else:
            tof, intensity = self._read_line(index)
            data = np.column_stack((calibration.index_to_mz(tof), intensity.astype(float)))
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

        Profile frames share a sample grid, so they are summed sample-by-sample before the
        grid is converted to m/z; no interpolation is involved. Line spectra are merged with
        the shared interpolation used by the other readers.
        """
        indices = self._selected_indices(scan_range, time_range)
        if not len(indices):
            return None
        if self.spectrum_type == "profile":
            totals = {}
            for index in indices:
                intensity = self._read_profile(index)
                key = (int(self._calibration_ids[index]), intensity.size)
                if key not in totals:
                    totals[key] = np.zeros(intensity.size, dtype=np.float64)
                totals[key] += intensity
            spectra = [_trim_profile(self._profile_axis(*key), total) for key, total in totals.items()]
            data = spectra[0] if len(spectra) == 1 else merge_spectra(spectra, type="Interpolate")
            if not sum_mode:
                data[:, 1] /= len(indices)
        else:
            spectra = [self.get_single_scan(self.scans[i]) for i in indices]
            if len(spectra) == 1:
                data = spectra[0]
            else:
                data = merge_spectra(spectra, type="Interpolate")
                if not sum_mode:
                    data[:, 1] /= sum(len(s) > 0 for s in spectra)
        if mzbins is not None and float(mzbins) != 0:
            data = merge_spectra([data], mzbins=mzbins, type="Integrate")
        return data

    def get_tic(self):
        """Return the TIC from the per-frame summed intensities stored in the file."""
        return np.column_stack((self.times, self._summed_intensity))

    def get_bpc(self):
        """Return the base-peak chromatogram from the per-frame maxima stored in the file."""
        return np.column_stack((self.times, self._max_intensity))

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram summed from line spectra."""
        indices = np.arange(len(self.scans))
        if rt_range is not None:
            indices = indices[(self.times >= rt_range[0]) & (self.times <= rt_range[1])]
        values = []
        for index in indices:
            tof, intensity = self._read_line(index)
            mz = self.calibrations[self._calibration_ids[index]].index_to_mz(tof)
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
