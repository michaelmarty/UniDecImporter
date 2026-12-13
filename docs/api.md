# Python API

## Factory and errors

`UniDecImporter.get_importer(file_path, **kwargs)` delegates to
`ImporterFactory.create_importer`. Unknown extensions raise `UnsupportedFormatError`.
Unavailable vendor platforms or runtimes raise `VendorReaderUnavailableError`.

`UniDecImporter.get_polarity(path)` is a convenience function that returns a polarity
string and preserves the historical positive fallback on read failure.

## Common reader state

- `scans`: ordered scan identifiers.
- `times`: retention times in minutes.
- `levels`: MS order where the format provides it.
- `scan_range`: inclusive minimum and maximum scan identifiers.
- `chrom_support`, `cdms_support`, `imms_support`: capability flags.

## Base `Importer` methods

### Spectra

- `get_single_scan(scan)` returns one `N x 2` m/z-intensity array.
- `get_all_scans()` returns a list of spectra in scan order.
- `get_avg_scan(scan_range=None, time_range=None, sum_mode=False)` averages an inclusive
  range; `sum_mode=True` sums intensities instead. A supplied time range takes precedence
  and is converted to its nearest endpoint scans.
- `avg_fast(scan_range=None, time_range=None, sum_mode=False)` is the shared cached-data averaging
  implementation used by format readers.
- `get_mz_localmax(mz, mz_tol)` returns local (`m/z`, intensity) peaks across scans,
  using a tolerance in ppm.

### Metadata and range conversion

- `get_polarity(scan=None)` returns the ion polarity.
- `get_ms_order(scan=1)` returns the MS level, defaulting to MS1 when unavailable.
- `get_max_scan()` and `get_max_time()` return the final scan identifier and retention
  time in minutes.
- `get_scan_index(scan)` maps an identifier to an array index and clamps values outside
  the available range; `get_scan_time(scan)` returns the corresponding time.
- `get_time_scan(time)` returns the scan nearest to a time in minutes.
- `get_scans_from_times(time_range)` converts times to inclusive scan endpoints.
- `get_times_from_scans(scan_range)` returns start, midpoint, and end times.
- `scan_range_from_inputs(scan_range=None, time_range=None)` resolves and clamps either
  selection form for reader implementations.
- `check_centroided()` updates and returns `centroided` using the historical lag-one
  autocorrelation heuristic.

### Chromatograms

- `get_tic()` returns `N x 2` retention-time/intensity data.
- `get_bpc()` returns `N x 2` retention-time/maximum-scan-intensity data. The base
  implementation calculates the maximum intensity in each scan and returns zero for an
  empty scan. Vendor readers may override it with an equivalent native chromatogram.
- `get_bpi()` is an alias for `get_bpc()`.
- `get_chrom(type="TIC", mz=None, mz_tol=1.0)` dispatches to `get_tic()`, `get_bpc()`,
  or `get_eic()`. `BPC` and `BPI` select the base-peak chromatogram; `EIC` and `XIC`
  require `mz` and use the absolute `mz_tol` value.
- `index_scans(min_mz, bin_width)` builds the in-memory MS1 peak index used by EICs.
- `get_eic(mass, mz_tol=1.0, rt_range=None)` returns an extracted-ion chromatogram using
  an absolute m/z tolerance and builds a default index on first use.

TIC, indexing, and EIC operations require `chrom_support`. BPC has a scan-based fallback
for every reader that implements `get_all_scans()`.

### CD-MS and ion mobility

- `get_cdms_data(scan_range=None)` returns `N x 5`: m/z, intensity, scan, inverse
  injection time, and retention time.
- `get_imms_scan(scan)` returns one `N x 3` m/z, drift-time, intensity array. The drift
  column is in the reader's native mobility unit: drift bins or time for Waters and mzML,
  1/K0 (V·s/cm²) for Bruker TIMS.
- `get_all_imms_scans()` returns every ion-mobility scan in order.
- `get_imms_avg_scan(scan_range=None, time_range=None, mzbins=1)` merges mobility scans;
  `mzbins` is the linear m/z bin width.

Check `cdms_support` or `imms_support` first. Unsupported operations raise
`NotImplementedError`.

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

### Lifetime

`Importer.__init__(file_path, **kwargs)` initializes common state, though callers
normally use the factory. `close()` releases resources. `__enter__()` returns the reader and
`__exit__()` closes it without suppressing exceptions, so all readers support `with`.

