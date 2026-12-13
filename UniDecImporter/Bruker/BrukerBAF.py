"""Read Bruker BAF data (``analysis.baf``) through Bruker's ``baf2sql`` library.

BAF is written by Bruker FTMS instruments (solariX, scimaX, apex) and by older
Bruker TOF and ion-trap instruments (maXis, impact, micrOTOF, amaZon). The format is
proprietary, so this reader loads Bruker's ``baf2sql_c`` library with :mod:`ctypes`. The
library is not bundled; it is found, in this order, at:

1. ``BAF2SQL_DLL``: the path to ``baf2sql_c.dll`` (``libbaf2sql_c.so`` on Linux) or to the
   folder that holds it;
2. the private repository folder ``vendor/Bruker``, then this package folder;
3. a ProteoWizard installation (Windows), which ships ``baf2sql_c.dll``.

``baf2sql`` converts the BAF metadata to an SQLite cache (``analysis.sqlite``) that holds one
row per spectrum in the ``Spectra`` table. The m/z and intensity arrays stay in the BAF and are
read by id. Profile arrays are Bruker's processed spectrum, which for FTMS data is the Fourier-
transformed transient with the acquisition's apodization. Line arrays are Bruker's peak list.

``baf2sql`` writes its cache next to ``analysis.baf``. By default (``cache="temp"``) this reader
copies the small set of files it needs into a temporary folder and builds the cache there, so
nothing is written into the data folder; the copy is removed by :meth:`BrukerBAFImporter.close`.
Pass ``cache="inplace"`` to build (and reuse) ``analysis.sqlite`` inside the ``.d`` folder.
"""

from __future__ import annotations

import ctypes
import glob
import os
import platform
import shutil
import sqlite3
import tempfile
from pathlib import Path

import numpy as np

from ..Importer import Importer
from ..ImportTools import lintegrate, merge_spectra
from .Bruker import _sqlite_readonly_uri, _trim_profile, merge_group_spectra

DLL_ENV = "BAF2SQL_DLL"
# Files baf2sql reads. analysis.sqlite is copied too so an existing cache is reused.
_BAF_FILES = ("analysis.baf", "analysis.baf_idx", "analysis.baf_xtr", "Calibrator.ami", "analysis.sqlite")


def _library_name():
    return "baf2sql_c.dll" if platform.system() == "Windows" else "libbaf2sql_c.so"


def _candidate_paths():
    """Yield possible locations of the baf2sql library, most specific first."""
    name = _library_name()
    configured = os.environ.get(DLL_ENV)
    if configured:
        yield os.path.join(configured, name) if os.path.isdir(configured) else configured
        return  # an explicit setting is never second-guessed
    package_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(package_dir))
    yield os.path.join(repo_root, "vendor", "Bruker", name)
    yield os.path.join(package_dir, name)
    if platform.system() == "Windows":
        for root in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                     os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")):
            # Newest ProteoWizard first; its folder names carry the version.
            for path in sorted(glob.glob(os.path.join(root, "ProteoWizard", "*", name)), reverse=True):
                yield path


def find_baf2sql():
    """Return the path of the baf2sql library, or ``None`` when it cannot be found."""
    for path in _candidate_paths():
        if os.path.isfile(path):
            return path
    return None


_LIBRARIES = {}


class Baf2SqlUnavailableError(OSError):
    """Raised when the baf2sql library cannot be found or loaded."""


def load_baf2sql(path=None):
    """Load baf2sql with typed function signatures and return the library handle."""
    path = path or find_baf2sql()
    if path in _LIBRARIES:
        return _LIBRARIES[path]
    if path is None:
        raise Baf2SqlUnavailableError(
            f"Bruker BAF data need Bruker's {_library_name()} library. Install ProteoWizard, "
            f"or set {DLL_ENV} to the library (or its folder), or convert to mzML with msconvert."
        )
    try:
        library = ctypes.CDLL(path)
    except OSError as error:
        raise Baf2SqlUnavailableError(f"could not load {path}: {error}") from error
    u32, u64, i32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int
    signatures = {
        "baf2sql_get_sqlite_cache_filename_v2": (u32, [ctypes.c_char_p, u32, ctypes.c_char_p, i32]),
        "baf2sql_get_last_error_string": (u32, [ctypes.c_char_p, u32]),
        "baf2sql_array_open_storage": (u64, [i32, ctypes.c_char_p]),
        "baf2sql_array_close_storage": (None, [u64]),
        "baf2sql_array_get_num_elements": (i32, [u64, u64, ctypes.POINTER(u64)]),
        "baf2sql_array_read_double": (i32, [u64, u64, ctypes.c_void_p]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(library, name)
        function.restype = restype
        function.argtypes = argtypes
    library.baf2sql_path = path
    _LIBRARIES[path] = library
    return library


def _encode(path):
    """Encode a path for baf2sql, which takes UTF-8 C strings."""
    return os.fspath(path).encode("utf-8")


class BrukerBAFImporter(Importer):
    """Read Bruker ``.d`` folders that hold ``analysis.baf`` (solariX, maXis, impact, ...).

    Parameters
    ----------
    path : str or os.PathLike
        The ``.d`` directory.
    spectrum_type : {"profile", "line"}
        ``"profile"`` (default) returns Bruker's profile spectra; ``"line"`` returns its
        peak lists. Spectra without profile data fall back to line data.
    ms_level : int, optional
        Expose only spectra of this MS level. ``None`` (default) keeps every spectrum.
    cache : {"temp", "inplace"}
        Where baf2sql builds its SQLite cache (see the module docstring).
    ignore_calibrator_ami : bool
        Ask baf2sql to ignore a recalibration stored in ``Calibrator.ami``. Default ``False``,
        as in Bruker software.
    library_path : str, optional
        Explicit path to the baf2sql library.
    """

    def __init__(self, path, spectrum_type="profile", ms_level=None, cache="temp",
                 ignore_calibrator_ami=False, library_path=None, **kwargs):
        super().__init__(path, **kwargs)
        self._dir = Path(path)
        if not (self._dir / "analysis.baf").is_file():
            raise FileNotFoundError(self._dir / "analysis.baf")
        spectrum_type = str(spectrum_type).lower()
        if spectrum_type not in {"profile", "line"}:
            raise ValueError("spectrum_type must be 'profile' or 'line'")
        if cache not in {"temp", "inplace"}:
            raise ValueError("cache must be 'temp' or 'inplace'")
        self._ms_level = ms_level
        self._tempdir = None
        self._db = None
        self._handle = 0
        self._lib = load_baf2sql(library_path)
        try:
            work = self._dir
            if cache == "temp":
                self._tempdir = tempfile.mkdtemp(prefix="unidec_baf_")
                work = Path(self._tempdir)
                for name in _BAF_FILES:
                    if (self._dir / name).is_file():
                        shutil.copy2(self._dir / name, work / name)
            baf = work / "analysis.baf"
            self._db = sqlite3.connect(_sqlite_readonly_uri(self._build_cache(baf)), uri=True)
            self._handle = self._lib.baf2sql_array_open_storage(int(bool(ignore_calibrator_ami)), _encode(baf))
            if not self._handle:
                raise OSError(f"baf2sql could not open {baf}: {self._last_error()}")
            self._load_metadata(spectrum_type)
        except Exception:
            self.close()
            raise
        self.chrom_support = True
        self.cdms_support = False
        self.imms_support = False

    # --- baf2sql access ---------------------------------------------------------------

    def _last_error(self):
        buffer = ctypes.create_string_buffer(2048)
        self._lib.baf2sql_get_last_error_string(buffer, len(buffer))
        return buffer.value.decode("utf-8", "replace")

    def _build_cache(self, baf):
        """Create (or reuse) the SQLite cache for *baf* and return its path."""
        size = 4096
        while True:
            buffer = ctypes.create_string_buffer(size)
            needed = self._lib.baf2sql_get_sqlite_cache_filename_v2(buffer, size, _encode(baf), 0)
            if needed == 0:
                raise OSError(f"baf2sql could not read {baf}: {self._last_error()}")
            if needed <= size:
                return buffer.value.decode("utf-8")
            size = int(needed)

    def _read_array(self, array_id):
        """Read one baf2sql array of doubles; a missing id gives an empty array."""
        if array_id is None:
            return np.empty(0)
        count = ctypes.c_uint64()
        if not self._lib.baf2sql_array_get_num_elements(self._handle, int(array_id), ctypes.byref(count)):
            raise OSError(f"baf2sql could not size array {array_id}: {self._last_error()}")
        values = np.empty(count.value, dtype=np.float64)
        if count.value and not self._lib.baf2sql_array_read_double(self._handle, int(array_id), values.ctypes.data):
            raise OSError(f"baf2sql could not read array {array_id}: {self._last_error()}")
        return values

    # --- metadata ---------------------------------------------------------------------

    def _load_metadata(self, spectrum_type):
        self.metadata = dict(self._db.execute("SELECT Key, Value FROM Properties"))
        rows = self._db.execute(
            "SELECT s.Id, s.Rt, k.Polarity, k.MsLevel, s.SumIntensity, s.MaxIntensity, "
            "s.ProfileMzId, s.ProfileIntensityId, s.LineMzId, s.LineIntensityId "
            "FROM Spectra s LEFT JOIN AcquisitionKeys k ON k.Id = s.AcquisitionKey ORDER BY s.Id"
        ).fetchall()
        # AcquisitionKeys.MsLevel counts from 0 (0 = MS1).
        if self._ms_level is not None:
            rows = [row for row in rows if (row[3] or 0) + 1 == int(self._ms_level)]
        if not rows:
            raise ValueError(f"Bruker BAF file contains no matching spectra: {self._file_path}")
        columns = list(zip(*rows))
        self.scans = np.asarray(columns[0], dtype=int)
        self.times = np.asarray([t or 0.0 for t in columns[1]], dtype=float) / 60.0
        self._polarities = np.asarray([p or 0 for p in columns[2]], dtype=int)
        self.levels = np.asarray([(m or 0) + 1 for m in columns[3]], dtype=int)
        self._summed_intensity = np.asarray([v or 0.0 for v in columns[4]], dtype=float)
        self._max_intensity = np.asarray([v or 0.0 for v in columns[5]], dtype=float)
        self._profile_ids = list(zip(columns[6], columns[7]))
        self._line_ids = list(zip(columns[8], columns[9]))
        self.has_profile = any(None not in ids for ids in self._profile_ids)
        self.has_line = any(None not in ids for ids in self._line_ids)
        if spectrum_type == "profile" and not self.has_profile:
            print("Bruker BAF file has no profile spectra; using line spectra")
            spectrum_type = "line"
        if spectrum_type == "line" and not self.has_line:
            raise ValueError("Bruker BAF file has no line spectra")
        self.spectrum_type = spectrum_type
        self.centroided = spectrum_type == "line"
        self.scan_range = [int(self.scans[0]), int(self.scans[-1])]
        self.polarity = self.get_polarity()
        self._precursors = {}
        try:
            for target, mass in self._db.execute(
                    "SELECT TargetSpectrum, Mass FROM Steps WHERE Mass IS NOT NULL ORDER BY Number"):
                self._precursors.setdefault(int(target), float(mass))
        except sqlite3.Error:
            pass

    # --- spectra ----------------------------------------------------------------------

    def _arrays(self, index, spectrum_type=None):
        """Return m/z and intensity arrays of the spectrum at *index*."""
        spectrum_type = spectrum_type or self.spectrum_type
        mz_id, intensity_id = (self._profile_ids if spectrum_type == "profile" else self._line_ids)[index]
        if mz_id is None or intensity_id is None:
            if spectrum_type == "profile":  # this spectrum was stored as peaks only
                return self._arrays(index, "line")
            return np.empty(0), np.empty(0)
        mz, intensity = self._read_array(mz_id), self._read_array(intensity_id)
        if mz.size != intensity.size:
            raise ValueError(f"Bruker BAF spectrum {self.scans[index]}: m/z and intensity lengths differ")
        return mz, intensity

    def get_single_scan(self, scan, threshold=-1):
        """Return one spectrum as an ``N x 2`` m/z-intensity array."""
        mz, intensity = self._arrays(self.get_scan_index(scan))
        if self.spectrum_type == "profile":
            data = _trim_profile(mz, intensity)
        else:
            data = np.column_stack((mz, intensity))
        if threshold >= 0:
            data = data[data[:, 1] > threshold]
        return data

    def get_all_scans(self, threshold=-1):
        """Load every spectrum."""
        self.data = [self.get_single_scan(scan, threshold=threshold) for scan in self.scans]
        return self.data

    def get_avg_scan(self, scan_range=None, time_range=None, mzbins=None, sum_mode=False):
        """Average (or sum) the selected spectra.

        Profile spectra that share an m/z grid (same acquisition settings) are summed point
        by point; spectra on different grids are merged by interpolation. Line spectra are
        summed at their masses or on the requested linear bins.
        """
        scan_range = self.scan_range_from_inputs(scan_range, time_range)
        indices = np.flatnonzero((self.scans >= scan_range[0]) & (self.scans <= scan_range[1]))
        if not len(indices):
            return None
        if self.spectrum_type == "profile":
            groups = {}
            for index in indices:
                mz, intensity = self._arrays(index)
                if not mz.size:
                    continue
                key = (mz.size, float(mz[0]), float(mz[-1]))
                if key in groups:
                    groups[key][1] += intensity
                else:
                    groups[key] = [mz, intensity.astype(np.float64)]
            spectra = [_trim_profile(mz, total) for mz, total in groups.values()]
            return merge_group_spectra(spectra, len(indices), sum_mode, mzbins)
        peaks = [self.get_single_scan(self.scans[i]) for i in indices]
        peaks = np.concatenate([p for p in peaks if len(p)] or [np.empty((0, 2))])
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

    # --- chromatograms and metadata ---------------------------------------------------

    def get_tic(self):
        """Return the TIC from the per-spectrum summed intensities stored in the file."""
        return np.column_stack((self.times, self._summed_intensity))

    def get_bpc(self):
        """Return the base-peak chromatogram from the per-spectrum maxima stored in the file."""
        return np.column_stack((self.times, self._max_intensity))

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram summed from the selected spectrum type."""
        indices = np.arange(len(self.scans))
        if rt_range is not None:
            indices = indices[(self.times >= rt_range[0]) & (self.times <= rt_range[1])]
        values = []
        for index in indices:
            mz, intensity = self._arrays(index)
            values.append(float(np.sum(intensity[np.abs(mz - mass) <= mz_tol])))
        return np.column_stack((self.times[indices], np.asarray(values, dtype=float)))

    def get_polarity(self, scan=None):
        """Return the polarity of *scan*, or of the first spectrum (0 = positive)."""
        index = 0 if scan is None else self.get_scan_index(scan)
        return "Negative" if self._polarities[index] == 1 else "Positive"

    def get_precursor_mz(self, scan):
        """Return the precursor m/z recorded for an MS/MS spectrum, or ``None``."""
        return self._precursors.get(int(scan))

    def close(self):
        """Close the BAF storage and cache, and remove the temporary copy if one was made."""
        if getattr(self, "_handle", 0):
            self._lib.baf2sql_array_close_storage(self._handle)
            self._handle = 0
        if getattr(self, "_db", None) is not None:
            self._db.close()
            self._db = None
        if getattr(self, "_tempdir", None):
            shutil.rmtree(self._tempdir, ignore_errors=True)
            self._tempdir = None
