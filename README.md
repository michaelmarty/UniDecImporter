# UniDecImporter

UniDecImporter is a standalone Python package for reading mass-spectrometry data into
NumPy arrays. It was extracted from UniDec, but has no runtime dependency on UniDec or
IsoDec.

The same high-level API covers single spectra, LC-MS, CD-MS, and ion-mobility MS:

```python
from UniDecImporter import get_importer

with get_importer("run.mzML") as reader:
    spectrum = reader.get_avg_scan(time_range=(2.0, 2.5))
    tic = reader.get_tic()
    bpc = reader.get_bpc()
```

## Installation

```shell
python -m pip install UniDecImporter
```

For Thermo RAW support on Windows x86-64, install the optional bridge too:

```shell
python -m pip install "UniDecImporter[thermo]"
```

For Bruker timsTOF `.d` folders on any platform, install the Bruker extra. It adds a
zstd decoder for TSF data (built in from Python 3.14) and, on Python 3.12+, the
[tdfpy](https://pypi.org/project/tdfpy/) package used for TIMS (TDF) data:

```shell
python -m pip install "UniDecImporter[bruker]"
```

Bruker BAF `.d` folders (`analysis.baf`, written by solariX/scimaX/apex FTICR and older
maXis, impact, micrOTOF and amaZon instruments) are read through Bruker's proprietary
`baf2sql` library, which is not redistributed. Install ProteoWizard (which ships
`baf2sql_c.dll`) or set `BAF2SQL_DLL` to the library or its folder.

Sciex `.wiff` files (TripleTOF, ZenoTOF, X500 and other Analyst/SCIEX OS instruments) are
read through Sciex's Clearcore2 assemblies and the BlaisWiff/WiffReaderCOM wrapper, loaded
with pythonnet (`[vendor]` extra). None of them are redistributed. Put them in the
git-ignored `vendor\Sciex` folder or set `SCIEX_WIFF_DIR` to their folder; keep the
`.wiff.scan` file next to the `.wiff`.

Python 3.10–3.13 is supported on Windows, macOS, and Linux. Open formats are tested on
x86-64 and ARM64 across these operating systems. The package includes Windows-only
Thermo .NET assemblies as data files, but importing and using open-format readers does
not load them.

> **Thermo proprietary software:** Installing or using the bundled Thermo RawFileReader
> assemblies means you accept Thermo's separate license, included in the distribution.
> End users may not redistribute those assemblies. Commercial exploitation requires
> Thermo's prior written consent. The BSD license covers this project's Python code, not
> the Thermo binaries. See [`THERMO_RAWFILEREADER_TERMS.md`](THERMO_RAWFILEREADER_TERMS.md).
>
> RawFileReader reading tool. Copyright © 2016 by Thermo Fisher Scientific, Inc. All
> rights reserved.

## Format support

| Format | Data types | Platforms | Reader dependency |
|---|---|---|---|
| mzML, indexed mzML.gz | LC-MS, MS/MS, CD-MS, IM-MS | Windows, macOS, Linux | pymzML |
| mzXML | LC-MS, MS/MS, CD-MS | Windows, macOS, Linux | pyteomics |
| TXT, DAT, CSV, TSV | Single scan, CD-MS, IM-MS | Windows, macOS, Linux | NumPy |
| XLSX | Single scan | Windows, macOS, Linux | openpyxl |
| NPZ, BIN | Single scan, CD-MS | Windows, macOS, Linux | NumPy |
| I2MS, DMT | CD-MS | Windows, macOS, Linux | Python sqlite3 |
| Thermo RAW | LC-MS, MS/MS, CD-MS | Windows x86-64 only | Thermo RawFileReader + pythonnet |
| Waters RAW directory | LC-MS, IM-MS | Windows x86-64 only | Waters MassLynx SDK |
| Agilent `.d` | LC-MS, MS/MS | Windows x86-64 only | Agilent MassHunter Data Access SDK + pythonnet |
| Bruker timsTOF `.d` (TSF, no TIMS) | LC-MS, profile and line spectra | Windows, macOS, Linux | Python sqlite3 + zstandard (`[bruker]` extra; stdlib on Python 3.14+) |
| Bruker timsTOF `.d` (TDF, TIMS) | LC-MS, IM-MS | Windows, macOS (ARM64), Linux; Python 3.12+ | tdfpy (`[bruker]` extra) |
| Bruker BAF `.d` (solariX/scimaX FTICR, maXis, impact, ...) | LC-MS, MS/MS, profile and line spectra | Windows x86-64 (Linux `libbaf2sql_c.so` untested) | Bruker baf2sql library (not bundled; ships with ProteoWizard) |
| Sciex `.wiff` (+ `.wiff.scan`) | LC-MS, profile spectra | Windows x86-64 only | Sciex Clearcore2 + BlaisWiff/WiffReaderCOM assemblies (not bundled) + pythonnet |

NPZ single-scan files must contain an array named `data`. Numeric arrays load without
pickle support. Legacy CD-MS files with object-backed `data` arrays are also supported,
but emit a warning because they require pickle deserialization; load those files only
from trusted sources.

The four Thermo RawFileReader assemblies are bundled under their separate proprietary
terms. Waters and Agilent SDK licenses do not permit this project to redistribute those
binaries, so users must obtain them separately. Set `THERMO_RAW_FILE_READER_DIR` to
override the bundled Thermo assembly directory, `MASSLYNX_RAW_DLL` to a licensed Waters
DLL, `AGILENT_DA_SDK_DIR` to a licensed Agilent Data Access assembly directory, or
`BAF2SQL_DLL` to Bruker's baf2sql library (or its folder), or `SCIEX_WIFF_DIR` to the Sciex
assembly folder. When unset, the Waters, Agilent, Bruker BAF and Sciex readers look in the
git-ignored `vendor\Waters`, `vendor\Agilent`, `vendor\Bruker` and `vendor\Sciex` folders
of a source checkout first; the BAF reader then tries a ProteoWizard installation. .NET
assemblies (Agilent, Sciex) must be on a local disk: .NET refuses to load them from a
network share.
Unsupported platforms and missing runtimes raise `VendorReaderUnavailableError` with an
actionable message.

## Core API

`get_importer(file_path, **options)` inspects the path and returns the appropriate
reader. `file_path` may be a string or path-like object; `options` are passed to the
format-specific reader. Unknown extensions raise `UnsupportedFormatError`, while an
unavailable proprietary SDK or platform raises `VendorReaderUnavailableError`.

All readers inherit from `UniDecImporter.Importer.Importer`. They expose `scans`
(ordered scan identifiers), `times` (retention times in minutes), `levels` (MS order
when available), and an inclusive `scan_range`. Ordinary spectra and chromatograms are
NumPy `N x 2` arrays. Specialized return shapes are noted below.

### Spectrum access

| Method | Description |
|---|---|
| `get_single_scan(scan)` | Return one spectrum as `N x 2` (`m/z`, intensity). |
| `get_all_scans()` | Load and return all spectra as a list in scan order. |
| `get_avg_scan(scan_range=None, time_range=None, sum_mode=False)` | Average spectra over an inclusive scan or retention-time range; set `sum_mode=True` to sum intensities. |
| `avg_fast(scan_range=None, time_range=None, sum_mode=False)` | Average spectra through the shared cached-data implementation. Most applications should call `get_avg_scan`. |
| `get_mz_localmax(mz, mz_tol)` | Find each scan's local peak near `mz`; `mz_tol` is in ppm. Return (`m/z`, intensity) rows and omit scans with no peak. |

Supplying `time_range` selects the nearest endpoint scans and takes precedence over a
simultaneously supplied `scan_range`. With neither argument, averaging uses the full
reader range.

### Scan metadata and coordinate conversion

| Method | Description |
|---|---|
| `get_polarity(scan=None)` | Return `"Positive"`, `"Negative"`, or a reader-specific unknown value. |
| `get_ms_order(scan=1)` | Return the scan's MS level; readers without level metadata default to `1`. |
| `get_max_scan()` | Return the final scan identifier. |
| `get_max_time()` | Return the final retention time in minutes. |
| `get_scan_index(scan)` | Convert a scan identifier to its array index. Identifiers outside the available range clamp to the first or last index. |
| `get_scan_time(scan)` | Return the retention time for a scan identifier. |
| `get_time_scan(time)` | Return the scan identifier nearest to a retention time in minutes. |
| `get_scans_from_times(time_range)` | Convert two retention times to an inclusive pair of scan identifiers. |
| `get_times_from_scans(scan_range)` | Return `[start, midpoint, end]` retention times for an inclusive scan range. |
| `scan_range_from_inputs(scan_range=None, time_range=None)` | Resolve either selection form and clamp it to the available scans. This is primarily useful to reader implementers. |
| `check_centroided()` | Estimate centroid/profile status from the first selected scan using a lag-one autocorrelation heuristic and update `reader.centroided`. |

### Chromatograms

TIC and EIC access require `reader.chrom_support`. `get_bpc()` is available through a
format-independent scan-based implementation, with native vendor chromatograms used
when supported:

| Method | Description |
|---|---|
| `get_tic()` | Return the total-ion chromatogram as `N x 2` (retention time, intensity). |
| `get_bpc()` | Return the base-peak chromatogram as `N x 2` (retention time, maximum scan intensity). |
| `get_bpi()` | Alias for `get_bpc()`. |
| `get_chrom(type="TIC", mz=None, mz_tol=1.0)` | Dispatch to TIC, BPC/BPI, or EIC/XIC chromatogram access. EIC/XIC requires `mz`; `mz_tol` is an absolute tolerance. |
| `index_scans(min_mz, bin_width)` | Build or replace the in-memory MS1 peak index used for extracted-ion chromatograms. |
| `get_eic(mass, mz_tol=1.0, rt_range=None)` | Return an extracted-ion chromatogram around `mass`; `mz_tol` is an absolute m/z tolerance and `rt_range` is optional. The default index is built automatically on first use. |

### CD-MS and ion mobility

Check `reader.cdms_support` and `reader.imms_support` before calling these methods:

| Method | Description |
|---|---|
| `get_cdms_data(scan_range=None)` | Return an `N x 5` array: m/z, intensity, scan, inverse injection time, and retention time. Some readers override the base metadata defaults. |
| `get_imms_scan(scan)` | Return one ion-mobility scan as `N x 3` (m/z, drift, intensity). The drift column uses the reader's native unit, such as 1/K0 (V·s/cm²) for Bruker TIMS. |
| `get_all_imms_scans()` | Load all ion-mobility scans in scan order. |
| `get_imms_avg_scan(scan_range=None, time_range=None, mzbins=1)` | Merge selected mobility scans into an `N x 3` array. `mzbins` sets the linear m/z bin width; a false-like value requests automatic spacing. |

Calling an unsupported specialized method raises `NotImplementedError`.

### Reader-specific options

`get_importer` forwards keyword arguments to the selected reader. The Bruker readers
accept:

| Reader | Option | Default | Meaning |
|---|---|---|---|
| Bruker TSF (`analysis.tsf`) | `spectrum_type` | `"profile"` | `"profile"` returns profile spectra (falls back to line spectra when the file has none); `"line"` returns Bruker's centroided line spectra. |
| Bruker TSF | `ms_level` | `None` | `1` or `2` keeps only frames of that MS level; `None` keeps every frame. |
| Bruker TIMS (`analysis.tdf`) | `ms_level` | `1` | MS1 frames only by default; `2` for PASEF/diaPASEF MS/MS frames, `None` for every frame. |
| Bruker BAF (`analysis.baf`) | `spectrum_type` | `"profile"` | `"profile"` returns Bruker's profile spectra (for FTICR, the Fourier-transformed spectrum); `"line"` returns Bruker's peak lists. |
| Bruker BAF | `ms_level` | `None` | `1` or `2` keeps only spectra of that MS level; `None` keeps every spectrum. |
| Bruker BAF | `cache` | `"temp"` | `"temp"` builds baf2sql's SQLite cache in a temporary copy so nothing is written into the `.d` folder; `"inplace"` builds and reuses `analysis.sqlite` in the `.d` folder. |
| Bruker BAF | `ignore_calibrator_ami` | `False` | `True` ignores a recalibration stored in `Calibrator.ami`. |
| Bruker BAF | `library_path` | `None` | Explicit path to Bruker's baf2sql library. |
| Sciex `.wiff` | `sample` | `None` | Zero-based sample index; `None` uses the first sample. |
| Sciex `.wiff` | `experiment` | `None` | Zero-based experiment index; `None` uses the first full-scan (non-MRM) experiment. |

Bruker TIMS readers return 1/K0 (V·s/cm²) in the drift column of ion-mobility arrays,
sum each frame over mobility for ordinary spectra, and report intensities normalised to a
100 ms accumulation. The mzML, Thermo, and Bruker TIMS readers also provide
`get_isolation_mz_width(scan)`, which returns the precursor isolation m/z and width of
an MS/MS scan (for Bruker TIMS, of the frame's first isolation window).

### Construction and resource management

`Importer.__init__(file_path, **kwargs)` initializes the shared state, but applications
should construct readers through `get_importer`. `close()` releases open files, database
connections, or vendor handles; the base implementation is a no-op. `__enter__()` and
`__exit__()` provide context-manager support, call `close()` on exit, and do not suppress
exceptions. Prefer `with` whenever practical:

```python
with get_importer("run.mzML") as reader:
    data = reader.get_avg_scan()
```

For a two-column single spectrum:

```python
from UniDecImporter import get_importer

reader = get_importer("spectrum.csv")
data = reader.get_avg_scan()
assert data.shape[1] == 2
```

For CD-MS:

```python
with get_importer("ions.dmt") as reader:
    events = reader.get_cdms_data()
    mz, intensity, scan, inverse_injection_time, time = events.T
```

## Development

```shell
git clone https://github.com/michaelmarty/UniDecImporter.git
cd UniDecImporter
python -m pip install -e ".[test]"
python -m pytest
```

The suite includes fast numerical/unit tests, cross-platform integration tests against
the bundled open formats, native ARM64 tests on Linux and Windows, and separately marked
Windows x86-64 vendor tests:

```shell
python -m pytest -m "not integration and not vendor"
python -m pytest -m "integration and not vendor"
python -m pytest -m vendor
```

See the [documentation](https://michaelmarty.github.io/UniDecImporter/),
[`PUBLISHING.md`](PUBLISHING.md), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
for full details.

## Change Log

### Version 1.3.0

Added a Sciex `.wiff` reader, so TripleTOF, ZenoTOF, X500 and other Sciex data open with
`get_importer`.

- Reads through Sciex's Clearcore2 assemblies and the BlaisWiff/WiffReaderCOM wrapper with
  pythonnet. The assemblies are not bundled; they are found through `SCIEX_WIFF_DIR` or the
  private `vendor/Sciex` folder, and must be on a local disk.
- Opens the first full-scan (non-MRM) experiment by default; `sample=` and `experiment=`
  choose others. Provides native TIC and EIC.
- `.wiff2` files raise a clear error pointing to the matching `.wiff`.
- Adds a CC0 ZenoTOF 7600 intact NISTmAb test file (PRIDE PXD054948) in `TestData/Sciex`.

### Version 1.2.0

Added a Bruker BAF reader (`analysis.baf`), so solariX, scimaX and apex FTICR data, as well
as older maXis, impact, micrOTOF and amaZon data, open with `get_importer`.
- Reads through Bruker's `baf2sql` library with `ctypes`. The library is not bundled; it is
  found through `BAF2SQL_DLL`, the private `vendor/Bruker` folder, or a ProteoWizard
  installation. A missing library raises `VendorReaderUnavailableError`.
- Profile spectra by default or Bruker's peak lists with `spectrum_type="line"`; `ms_level`
  filtering; TIC, BPC and EIC; precursor m/z of MS/MS spectra via `get_precursor_mz`.
- baf2sql's SQLite cache is built in a temporary copy by default, so nothing is written into
  the data folder (`cache="inplace"` keeps it in the `.d` folder).
- Tested on a native solariX XR FTICR spectrum from public CC0 MassIVE dataset MSV000097430.

### Version 1.1.0

Added Bruker timsTOF support, read directly from the `.d` folder with no Bruker SDK.
Install the optional dependencies with `python -m pip install "UniDecImporter[bruker]"`.
- TSF data (TIMS off): profile spectra by default or line spectra with
 `spectrum_type="line"`, with Bruker's per-frame temperature correction of the m/z
 calibration (about 20 ppm/K without it).
- TDF data (TIMS on) through the MIT-licensed `tdfpy` package (Python 3.12+): mobility-
 summed spectra, ion-mobility scans and averages on an m/z by 1/K0 grid, chromatograms,
 and MS/MS isolation windows. MS1 frames are used by default; pass `ms_level=None` for all.
- Both Bruker readers accept `ms_level` to select MS1 or MS2 frames.
- Tested on bundled real timsTOF data (TIMS LC-PASEF and MALDI TSF runs) from public CC0
 MassIVE datasets; see `TestData/Bruker/README.md`.

### Version 1.0.8

Fixed Thermo bug for resolution keyword.

### Version 1.0.7

Dramatically expanded unit test coverage across the package. 

Fixed bugs identifed along the way, including:
- Fixed mzML/mzXML averaging and summing across scan and retention-time ranges,
 including scan-number gaps and files larger than 1 GB.
- Kept scan IDs, retention times, and MS levels aligned when unreadable spectra
 are skipped; mzML now derives its TIC from scans if the stored chromatogram
 does not match the run.
- Fixed scan-specific polarity lookup in mzML/mzXML, defaulting to the first scan.
- Corrected mzML precursor isolation-width handling and added a 1 ms CD-MS
 injection-time fallback when the recorded value is missing or invalid.
- Thermo `get_cdms_data(scan_range=...)` now returns only the requested inclusive
 scan range, or an empty `0 x 5` array when no scans match.
- `correct_mzML_ID` and `gzip_files` now accept path-like objects, and
 `correct_mzML_ID` reads `.gz` input.
- `merge_spectra` no longer reverses descending m/z output, and averaging always
 resolves to an explicit scan range.
- Replaced developer scratch code in the reader modules' `__main__` blocks with small
 command-line summaries that take a file path.

### Version 1.0.6

Added in some additional testing scripts.

Created a vendors folder for DLLs from the vendors. You can add your DLLs here if you have them. You may need to unblock them to get it to work. Sciex and Bruker are provided for future testing but are not implemented. (Both now have readers.)

### Version 1.0.5

Added TSV and XLSX single-scan files containing m/z and intensity columns, with an
optional header row.

### Version 1.0.4

Added `get_bpc()` for base-peak chromatograms and `get_chrom()` for unified TIC, BPC,
and EIC dispatch. Thermo, Waters, and Agilent readers use
their native chromatogram APIs where available; other formats calculate the maximum
intensity in each scan. Added unit, integration, and paired-format consistency tests.

### Version 1.0.3

Fixes to Thermo centroid importing.

Added linux and Windows ARM builds, which won't support the full vendor formats but will work for open formats.

### Version 1.0.2

Well, we got too fancy and burned up a bunch of GitHub LFS bandwidth, so this version uses a smaller set of test files and removes Git LFS from the repository.

Improved test coverage for mzML, mzXML, and NPZ readers.

Harmonized sum vs average behavior to have average by default and sum only when `sum_mode=True`.

### Version 1.0.1

Fix to npz bug.

### Version 1.0.0

Initial release of standalone package.
