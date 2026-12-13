# Formats and platforms

## Cross-platform formats

- mzML and indexed mzML.gz: LC-MS, MS/MS, CD-MS, and ion mobility through pymzML.
- mzXML: LC-MS, MS/MS, and CD-MS through pyteomics.
- TXT, DAT, CSV, and TSV: single spectra plus three-column ion-mobility and multi-column
  CD-MS data.
- XLSX: single spectra from the active worksheet's first two columns through openpyxl.
- NPZ: the `data` member may contain two or more columns.
- BIN: interleaved float64 m/z and intensity pairs.
- I2MS and DMT: SQLite ion-event databases.
- Bruker timsTOF `.d` folders acquired without TIMS (`analysis.tsf` + `analysis.tsf_bin`):
  read directly from the SQLite metadata and zstd-compressed frames, with no Bruker SDK.
  Profile spectra are returned by default; pass `spectrum_type="line"` for Bruker's
  centroided line spectra. Averaging sums profile frames on their shared digitizer grid.
  Install a zstd decoder with `python -m pip install "UniDecImporter[bruker]"` (Python 3.14+
  has one built in). m/z values use the file's calibration (model 1) with Bruker's
  per-frame temperature correction; averaged profiles use the intensity-weighted mean
  correction of the summed frames. Pass `ms_level=1` or `ms_level=2` to keep only those
  frames.
- Bruker timsTOF `.d` folders acquired with TIMS (`analysis.tdf` + `analysis.tdf_bin`):
  read through the MIT-licensed [tdfpy](https://pypi.org/project/tdfpy/) package, which
  decodes frames and applies the m/z and 1/K0 calibrations without a Bruker SDK. It needs
  Python 3.12+ and is installed by the `[bruker]` extra (except on Intel macOS, where its
  numba dependency has no wheels). Spectra and averages sum each frame over mobility; the
  ion-mobility methods return m/z, 1/K0 (V·s/cm²), and intensity, and
  `get_imms_avg_scan` sums frames on the native scan/TOF grid before binning. Intensities
  are normalised to a 100 ms accumulation, as in Bruker software. Only MS1 frames are
  exposed by default; pass `ms_level=None` for every frame or `ms_level=2` for MS/MS,
  whose isolation window `get_isolation_mz_width` reports.
- Agilent `.d` folders, which have no `analysis.*` file, still use the Agilent reader.

These readers are tested on Windows, macOS, and Linux. Continuous integration covers
x86-64 and ARM64: both architectures on macOS, plus native ARM64 jobs on Linux and
Windows. Open-format modules are imported without loading any vendor runtime.

## Windows vendor formats

Thermo RAW and Waters RAW require 64-bit x86 Windows. The factory distinguishes a Thermo
RAW file from a Waters RAW directory.

The Windows-only Thermo RawFileReader assemblies are bundled as data files under their
separate proprietary license. Waters and Agilent binaries are not redistributed; obtain
and license those SDKs from their vendors. The following variables override the bundled
Thermo location or configure a locally installed vendor SDK:

```powershell
$env:THERMO_RAW_FILE_READER_DIR = "C:\path\to\RawFileReader"
$env:MASSLYNX_RAW_DLL = "C:\path\to\MassLynxRaw.dll"
$env:AGILENT_DA_SDK_DIR = "C:\path\to\MassHunter\DataAnalysis"
```

Thermo and Agilent also require `pythonnet`; install it with
`python -m pip install "UniDecImporter[vendor]"` on Windows AMD64.
Waters companion DLLs should be placed beside `MassLynxRaw.dll` or otherwise be visible
to the Windows loader.

Bruker BAF `.d` folders (`analysis.baf`: solariX, scimaX and apex FTICR, and older maXis,
impact, micrOTOF and amaZon data) are read through Bruker's `baf2sql` library, which is not
redistributed. The reader looks for it in `BAF2SQL_DLL` (the library or its folder), then in
the private `vendor/Bruker` folder, then in a ProteoWizard installation, which ships
`baf2sql_c.dll`:

```powershell
$env:BAF2SQL_DLL = "C:\Program Files\ProteoWizard\ProteoWizard 3.0.x\baf2sql_c.dll"
```

Profile spectra (for FTICR, Bruker's Fourier-transformed spectrum) are returned by default;
pass `spectrum_type="line"` for Bruker's peak list, and `ms_level=1` or `ms_level=2` to keep
only those spectra. baf2sql builds an SQLite cache beside `analysis.baf`; by default the
reader copies the BAF files to a temporary folder first so nothing is written into the data
folder (pass `cache="inplace"` to keep and reuse `analysis.sqlite` in the `.d` folder). Any
recalibration in `Calibrator.ami` is applied unless `ignore_calibrator_ami=True`. The raw
FTICR transient (`fid`/`ser`) is not read.

Sciex `.wiff` files are read through Sciex's Clearcore2 data-access assemblies and the
`WiffReader.BlaisModel` wrapper (`BlaisWiff.dll`, `WiffReaderCOM.dll`), loaded with
pythonnet. None of these are redistributed. The reader looks for them in `SCIEX_WIFF_DIR`
(a folder), then in the private `vendor/Sciex` folder. Keep the folder on a local disk;
.NET will not load assemblies from a network share:

```powershell
$env:SCIEX_WIFF_DIR = "C:\VendorDLLs\Sciex"
```

The `.wiff.scan` file holding the spectra must sit next to the `.wiff`. By default the first
sample and its first full-scan (non-MRM) experiment are opened; pass `sample=` and
`experiment=` (zero-based) to choose others. Scans are the experiment's cycles, numbered
from 1, with retention times in minutes. Spectra are returned as Sciex's profile data.
`.wiff2` files are not read; open the matching `.wiff`. Tested on ZenoTOF 7600 intact-mAb
TOF-MS runs.

Agilent `.d` reads spectra and chromatograms through the MassHunter Data Access SDK.
Thermo, Waters, and Agilent readers request native base-peak chromatograms from their
vendor APIs. Open formats and readers without a native BPC calculate the maximum
intensity in each scan.
