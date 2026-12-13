"""Select an importer from a mass-spectrometry data path."""

from __future__ import annotations

import os
import platform
from pathlib import Path

from . import SingleScanImporter as SSI
from .I2MS.I2MS import I2MSImporter
from .MZML.mzML import MZMLImporter
from .MZXML.mzXML import MZXMLImporter


class UniDecImporterError(Exception):
    """Base error for this package."""


class UnsupportedFormatError(UniDecImporterError, OSError):
    """Raised when no reader is registered for a path."""


class VendorReaderUnavailableError(UniDecImporterError):
    """Raised when a vendor reader cannot run on the current platform."""


OPEN_FORMATS = (".mzxml", ".mzml", ".mzml.gz", ".gz", ".txt", ".dat", ".csv", ".tsv",
                ".xlsx", ".npz", ".i2ms", ".dmt", ".bin")
VENDOR_FORMATS = (".raw", ".d", ".wiff")
recognized_types = list(VENDOR_FORMATS + OPEN_FORMATS)


def _is_windows_x64() -> bool:
    """Return whether the current platform can load the supported vendor SDKs."""
    return platform.system() == "Windows" and platform.machine().lower() in {
        "amd64", "x86_64", "x64"
    }


def _vendor_platform_error(vendor: str) -> VendorReaderUnavailableError:
    """Build a platform error naming the unavailable *vendor* reader."""
    return VendorReaderUnavailableError(
        f"{vendor} data require 64-bit x86 Windows and the bundled vendor runtime; "
        f"current platform is {platform.system()} {platform.machine()}"
    )


class ImporterFactory:
    """Create the reader appropriate for a path's extension and shape."""

    def __init__(self):
        """Initialize the factory's list of recognized file extensions."""
        self.recognized_file_types = list(recognized_types)

    @staticmethod
    def create_importer(file_path, **kwargs):
        """Create and return the reader appropriate for *file_path*.

        Parameters
        ----------
        file_path : str or os.PathLike
            Mass-spectrometry file, or a Waters ``.raw``, Agilent ``.d``, or Bruker
            timsTOF ``.d`` (TSF or TIMS/TDF) or BAF ``.d`` directory, or a Sciex ``.wiff`` file.
        **kwargs
            Options forwarded to the selected reader.

        Raises
        ------
        UnsupportedFormatError
            If the path extension is not recognized.
        VendorReaderUnavailableError
            If a proprietary reader cannot run on the current platform.
        """
        path = Path(file_path)
        name = path.name.lower()
        ending = ".mzml.gz" if name.endswith(".mzml.gz") else path.suffix.lower()

        if ending == ".raw":
            vendor = "Waters" if path.is_dir() else "Thermo"
            if not _is_windows_x64():
                raise _vendor_platform_error(vendor)
            try:
                if path.is_dir():
                    from .Waters.Waters import WatersDataImporter

                    return WatersDataImporter(str(path), **kwargs)
                from .Thermo.Thermo import ThermoImporter

                return ThermoImporter(str(path), **kwargs)
            except (ImportError, OSError) as error:
                raise VendorReaderUnavailableError(
                    f"The {vendor} reader could not load its vendor runtime: {error}"
                ) from error

        if ending == ".d":
            from .Bruker.Bruker import bruker_data_kind

            bruker_kind = bruker_data_kind(path)
            if bruker_kind == "tsf":
                from .Bruker.Bruker import BrukerTSFImporter

                try:
                    return BrukerTSFImporter(str(path), **kwargs)
                except ImportError as error:
                    raise VendorReaderUnavailableError(
                        f"The Bruker reader could not load a zstd decompressor: {error}"
                    ) from error
            if bruker_kind == "tdf":
                from .Bruker.BrukerTDF import BrukerTDFImporter

                try:
                    return BrukerTDFImporter(str(path), **kwargs)
                except ImportError as error:
                    raise VendorReaderUnavailableError(str(error)) from error
            if bruker_kind == "baf":
                from .Bruker.BrukerBAF import Baf2SqlUnavailableError, BrukerBAFImporter

                try:
                    return BrukerBAFImporter(str(path), **kwargs)
                except Baf2SqlUnavailableError as error:
                    raise VendorReaderUnavailableError(
                        f"The Bruker BAF reader could not load baf2sql: {error}"
                    ) from error
            if not _is_windows_x64():
                raise _vendor_platform_error("Agilent")
            try:
                from .Agilent.Agilent import AgilentImporter

                return AgilentImporter(str(path), **kwargs)
            except (ImportError, OSError) as error:
                raise VendorReaderUnavailableError(
                    f"The Agilent reader could not load its vendor runtime: {error}"
                ) from error
        if ending == ".wiff":
            if not _is_windows_x64():
                raise _vendor_platform_error("Sciex")
            if not path.is_file():
                raise FileNotFoundError(file_path)
            try:
                from .Sciex.Sciex import SciexImporter

                return SciexImporter(str(path), **kwargs)
            except (ImportError, OSError) as error:
                raise VendorReaderUnavailableError(
                    f"The Sciex reader could not load its vendor runtime: {error}"
                ) from error
        if ending == ".wiff2":
            raise UnsupportedFormatError(
                f"Sciex .wiff2 files are not supported; open the matching .wiff file instead: {file_path}"
            )
        if ending == ".mzxml":
            return MZXMLImporter(str(path), **kwargs)
        if ending in {".mzml", ".mzml.gz", ".gz"}:
            return MZMLImporter(str(path), **kwargs)
        if ending in {".txt", ".dat", ".csv", ".tsv", ".xlsx", ".npz", ".bin"}:
            return SSI.SingleScanImporter(str(path), **kwargs)
        if ending in {".dmt", ".i2ms"}:
            return I2MSImporter(str(path))
        raise UnsupportedFormatError(f"unsupported file type {ending!r}: {file_path}")


def get_polarity(path):
    """Return the detected polarity, defaulting to ``'Positive'`` on read failure."""
    try:
        with ImporterFactory.create_importer(path) as importer:
            return importer.get_polarity() or "Positive"
    except Exception:
        return "Positive"
