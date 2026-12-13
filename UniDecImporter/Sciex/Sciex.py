"""Sciex ``.wiff`` reader (Windows x86-64; needs the Sciex Clearcore2 assemblies and BlaisWiff).

The ``.wiff`` file holds the method and index; most instruments write the spectra to a
sibling ``.wiff.scan`` file, which must sit next to it. Data are read through the
``WiffReader.BlaisModel`` wrapper (BlaisWiff.dll / WiffReaderCOM.dll) over Sciex's
Clearcore2 data-access assemblies, loaded with pythonnet. None of these binaries are
shipped with the package.

Assembly lookup: the ``SCIEX_WIFF_DIR`` environment variable (a folder), then the
repository ``vendor/Sciex`` folder, then this package folder. .NET does not load these
assemblies from a network share, so keep the folder on a local disk.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..Importer import Importer

DLL_ENV = "SCIEX_WIFF_DIR"
ASSEMBLIES = (
    "Clearcore2.Muni",
    "BlaisWiff",
    "Clearcore2.Data.AnalystDataProvider",
    "Clearcore2.Data",
    "Clearcore2.Utility",
    "Clearcore2.RawXYProcessing",
    "Clearcore2.StructuredStorage",
    "Sciex.TofTof.T2DFMan",
    "WiffReaderCOM",
)
_MODEL = None


class SciexUnavailableError(OSError):
    """Raised when the Sciex data-access assemblies cannot be found or loaded."""


def _has_assemblies(folder: Path) -> bool:
    return (folder / "BlaisWiff.dll").is_file() and (folder / "WiffReaderCOM.dll").is_file()


def find_sciex_dir():
    """Return the folder holding the Sciex assemblies, or ``None`` if none is found.

    A folder named by ``SCIEX_WIFF_DIR`` is used as given, even when it lacks the
    assemblies, so a wrong setting is reported rather than silently replaced.
    """
    configured = os.environ.get(DLL_ENV)
    if configured:
        folder = Path(configured)
        return str(folder) if _has_assemblies(folder) else None
    here = Path(__file__).resolve()
    for folder in (here.parents[2] / "vendor" / "Sciex", here.parent):
        if _has_assemblies(folder):
            return str(folder)
    return None


def load_sciex(folder=None):
    """Load the Sciex assemblies once and return the ``BlaisModel`` class."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    folder = folder or find_sciex_dir()
    if folder is None:
        where = os.environ.get(DLL_ENV)
        hint = (f"{DLL_ENV}={where!r} does not contain BlaisWiff.dll and WiffReaderCOM.dll"
                if where else f"set {DLL_ENV} to the folder holding BlaisWiff.dll, "
                              "WiffReaderCOM.dll and the Clearcore2 assemblies")
        raise SciexUnavailableError(f"Sciex data-access assemblies not found: {hint}")
    try:
        import clr
    except ImportError as error:
        raise ImportError("Sciex support requires pythonnet (the 'vendor' extra)") from error
    try:
        for assembly in ASSEMBLIES:
            clr.AddReference(str(Path(folder) / f"{assembly}.dll"))
        from WiffReader import BlaisModel
    except Exception as error:
        raise SciexUnavailableError(
            f"Unable to load the Sciex assemblies from {folder}: {error}. They must be on a "
            "local disk (not a network share) and unblocked."
        ) from error
    _MODEL = BlaisModel
    return _MODEL


def _experiment_info(model, sample, experiment):
    return [("" if item is None else str(item)) for item in model.ExperimentInfo(sample, experiment)]


class SciexImporter(Importer):
    """Read one sample/experiment of a Sciex ``.wiff`` file.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.wiff`` file. Its ``.wiff.scan`` companion, when the instrument wrote one,
        must be in the same folder.
    sample, experiment : int, optional
        Zero-based sample and experiment indices. By default the first sample and its
        first full-scan (non-MRM) experiment are used.
    """

    def __init__(self, path, sample=None, experiment=None, **kwargs):
        super().__init__(path, **kwargs)
        model_class = load_sciex()
        self._model = model_class()
        self._model.OpenWiffFile(str(path))
        self.sample_names = [str(name) for name in self._model.GetSampleNames()]
        self.experiments = {
            (s, e): _experiment_info(self._model, s, e)
            for s in range(self._model.GetSamples())
            for e in range(self._model.GetExperiments(s))
        }
        if not self.experiments:
            raise ValueError(f"No samples or experiments found in {path}")
        self.sample, self.experiment = self._choose(sample, experiment)
        self.info = self.experiments[(self.sample, self.experiment)]
        self.chrom_support = True
        self.imms_support = False
        self.cdms_support = False
        self.init_scans()

    def _choose(self, sample, experiment):
        keys = [k for k in self.experiments if sample is None or k[0] == sample]
        if experiment is not None:
            keys = [k for k in keys if k[1] == experiment]
        if not keys:
            raise ValueError(f"No experiment {experiment!r} in sample {sample!r}; "
                             f"available: {sorted(self.experiments)}")
        full_scan = [k for k in keys if "MRM" not in " ".join(self.experiments[k]).upper()]
        return (full_scan or keys)[0]

    def init_scans(self):
        """Load scan numbers (1-based cycles), retention times (minutes) and MS levels."""
        tic = np.asarray(self._model.TicByExp(self.sample, self.experiment), dtype=float)
        self.times = tic[0]
        self.scans = np.arange(1, len(self.times) + 1)
        level = 2 if any(t.upper() in {"MSMS", "MS2", "PRODUCT ION"} or "MSMS" in t.upper()
                         for t in self.info[3:5]) else 1
        self.levels = np.full(len(self.scans), level, dtype=int)
        self.scan_range = [1, int(self.scans[-1])]
        self.polarity = "Negative" if "Negative" in self.info else "Positive"

    def get_single_scan(self, scan, threshold=-1):
        """Return one scan (1-based cycle number) as an ``N x 2`` m/z-intensity array."""
        data = np.asarray(self._model.GetSpectrumIndex(self.sample, self.experiment, int(scan) - 1),
                          dtype=float)
        if data.ndim != 2 or data.shape[0] != 2 or data.shape[1] == 0:
            return np.empty((0, 2))
        data = data.T
        data = data[data[:, 0] > 10]
        if threshold >= 0:
            data = data[data[:, 1] > threshold]
        return data

    def get_all_scans(self, threshold=-1):
        """Read every scan of the selected experiment."""
        self.data = [self.get_single_scan(scan, threshold=threshold) for scan in self.scans]
        return self.data

    def get_avg_scan(self, scan_range=None, time_range=None, mzbins=None, sum_mode=False):
        """Average (or sum) the selected scans, merged onto a common m/z axis.

        Only the selected scans are read, so a narrow range on a long run stays fast.
        """
        from ..ImportTools import merge_spectra

        scan_range = self.scan_range_from_inputs(scan_range, time_range)
        spectra = [self.get_single_scan(scan) for scan in self.scans
                   if scan_range[0] <= scan <= scan_range[1]]
        spectra = [s for s in spectra if len(s)]
        if not spectra:
            return np.empty((0, 2))
        if len(spectra) == 1:
            return spectra[0]
        if mzbins is None:
            data = merge_spectra(spectra, type="Interpolate")
        else:
            data = merge_spectra(spectra, mzbins=mzbins, type="Interpolate")
        if not sum_mode:
            data[:, 1] /= len(spectra)
        return data

    def get_tic(self):
        """Return the total-ion chromatogram (minutes, intensity)."""
        return np.asarray(self._model.TicByExp(self.sample, self.experiment), dtype=float).T

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram for ``mass +/- mz_tol``."""
        data = np.asarray(self._model.XicByExp(self.sample, self.experiment,
                                               float(mass - mz_tol), float(mass + mz_tol)),
                          dtype=float).T
        if rt_range is not None:
            data = data[(data[:, 0] >= rt_range[0]) & (data[:, 0] <= rt_range[1])]
        return data

    def get_polarity(self, scan=None):
        """Return ``'Positive'`` or ``'Negative'`` for the selected experiment."""
        return self.polarity

    def close(self):
        """Release the reader (the wrapper has no explicit close)."""
        self._model = None
