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
  has one built in). m/z values use the file's calibration (model 1) without Bruker's
  small temperature compensation, so expect offsets of a few ppm. TIMS data
  (`analysis.tdf`) and BAF data (`analysis.baf`) raise `UnsupportedFormatError`.
  Agilent `.d` folders, which have no `analysis.*` file, still use the Agilent reader.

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

Agilent `.d` reads spectra and chromatograms through the MassHunter Data Access SDK.
Thermo, Waters, and Agilent readers request native base-peak chromatograms from their
vendor APIs. Open formats and readers without a native BPC calculate the maximum
intensity in each scan.
