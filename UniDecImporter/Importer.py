"""Shared interface and format-independent operations for mass-spectrometry readers."""

import time
import os
import numpy as np
from . import ImportTools as ud
from contextlib import closing
from copy import deepcopy
from .ImportTools import merge_spectra, merge_im_spectra, IndexedFile, IndexedScan
class Importer:
    """Base class for all UniDecImporter readers.

    Subclasses populate scan metadata and implement the format-specific spectrum access
    methods. Scan ranges used by this API are inclusive.
    """

    def __init__(self, file_path, **kwargs):
        """Initialize common reader state for *file_path*.

        Parameters
        ----------
        file_path : str or os.PathLike
            Existing data file or vendor-data directory.
        **kwargs
            Reader-specific options retained in :attr:`_params`.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(file_path)
        self._file_path = file_path
        self._params = kwargs
        self.ext = os.path.splitext(file_path)[1]
        self.filesize = os.stat(file_path).st_size
        self.scans = None
        self.times = None
        self.levels = None
        self.centroided = False
        self.polarity = "Positive"
        self.scan_range = None # Note, we will use inclusive scan range such that the last scan is self.scan_range[1]
        self.data = None
        self.immsdata = None
        self.cdms_support = False
        self.imms_support = False
        self.chrom_support = False
        self.centroid_threshold = 0.8
        self.thermo_support = False

        self.indexed_file = None


    def get_polarity(self, scan=None):
        """Return the ion polarity, optionally for a particular scan."""
        return self.polarity

    def get_ms_order(self, scan=1):
        """Return the MS level for *scan*, defaulting to MS1 when unavailable."""
        if self.levels is not None:
            index = self.get_scan_index(scan)
            return self.levels[index]
        else:
            return 1

    # list of all scans
    def get_all_scans(self):
        """Return all spectra as a list of ``N x 2`` m/z-intensity arrays."""
        raise NotImplementedError

    # averaged scans
    def get_avg_scan(self, scan_range=None, time_range=None, sum_mode=False):
        """Return an averaged spectrum, or summed intensities when *sum_mode* is true."""
        raise NotImplementedError

    # Single scan data
    def get_single_scan(self, scan):
        """Return one scan as an ``N x 2`` m/z-intensity array."""
        raise NotImplementedError

    def get_max_time(self):
        """Return the final retention time in minutes."""
        return self.times[-1]

    def get_max_scan(self):
        """Return the final scan identifier."""
        return self.scans[-1]

    def get_scans_from_times(self, time_range):
        """Convert a two-value retention-time range to inclusive scan identifiers."""
        mins = self.get_time_scan(time_range[0])
        if time_range[1] - time_range[0] > 0:
            maxs = self.get_time_scan(time_range[1])
            return [mins, maxs]
        else:
            return [mins, mins]

    def get_times_from_scans(self, scan_range):
        """Return start, midpoint, and end times for an inclusive scan range."""
        mint = self.get_scan_time(scan_range[0])
        if scan_range[1] - scan_range[0] > 1:
            maxt = self.get_scan_time(scan_range[1])
            avgt = (mint + maxt) / 2.
            return [mint, avgt, maxt]
        elif scan_range[1] - scan_range[0] == 0 or scan_range[1] - scan_range[0] == 1:
            maxt = self.get_scan_time(scan_range[1]+1)
            avgt = (mint + maxt) / 2.
            return [mint, avgt, maxt]
        else:
            # Assume it's a single scan
            return [mint, mint, mint]

    def get_tic(self):
        """Return the total-ion chromatogram as time and intensity columns."""
        if not self.chrom_support:
            print("TIC data not supported for this file type:", self._file_path)
            raise NotImplementedError("chromatograms are not supported by this reader")
        raise NotImplementedError

    def get_bpc(self):
        """Return the base-peak chromatogram as time and intensity columns.

        Readers with a native base-peak chromatogram should override this method.
        The format-independent implementation uses the maximum intensity in each
        scan and assigns zero to empty scans.
        """
        spectra = self.get_all_scans()
        intensities = []
        for spectrum in spectra:
            spectrum = np.asarray(spectrum)
            if spectrum.ndim == 2 and spectrum.shape[0] and spectrum.shape[1] >= 2:
                intensities.append(np.max(spectrum[:, 1]))
            else:
                intensities.append(0.0)
        return np.column_stack((np.asarray(self.times), intensities))

    def get_bpi(self):
        """Return the base-peak chromatogram as an alias for :meth:`get_bpc`."""
        return self.get_bpc()

    def get_chrom(self, type="TIC", mz=None, mz_tol=1.0):
        """Return a chromatogram selected by type.

        ``type`` accepts ``"TIC"``, ``"BPC"``/``"BPI"``, and
        ``"EIC"``/``"XIC"``. Extracted-ion chromatograms require ``mz``;
        ``mz_tol`` is the absolute m/z tolerance passed to :meth:`get_eic`.
        """
        chrom_type = str(type).upper()
        if chrom_type == "TIC":
            return self.get_tic()
        if chrom_type in {"BPC", "BPI"}:
            return self.get_bpc()
        if chrom_type in {"EIC", "XIC"}:
            if mz is None:
                raise ValueError(f"mz is required for {chrom_type} chromatograms")
            return self.get_eic(mz, mz_tol)
        raise ValueError(f"unsupported chromatogram type: {type}")

    def index_scans(self, min_mz, bin_width):
        """Build an in-memory MS1 peak index for extracted-ion chromatograms.

        Parameters are the lower m/z origin and positive bin width used by the index.
        Existing indexes are replaced.
        """
        if not self.chrom_support:
            print("Indexing not supported for this file type:", self._file_path)
            raise NotImplementedError("scan indexing is not supported by this reader")
        else:
            self.indexed_file = IndexedFile()
            scans = self.get_all_scans()
            for scan_number in self.scans:
                if self.get_ms_order(scan_number) == 1:
                    scan = scans[self.get_scan_index(scan_number)]
                    rt = self.get_scan_time(scan_number)
                    ind_scan = IndexedScan(scan, rt, scan_number, min_mz, bin_width)
                    self.indexed_file.indexed_scans.append(ind_scan)
        return

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram around *mass*.

        ``mz_tol`` is an absolute m/z tolerance and defaults to 1.0. ``rt_range``,
        when supplied, is a two-value retention-time range in minutes.
        """
        if not self.chrom_support:
            print("EIC data not supported for this file type:", self._file_path)
            raise NotImplementedError("chromatograms are not supported by this reader")
        else:
            if self.indexed_file is None:
                self.index_scans(0, 1)
            return self.indexed_file.extract_xic(mass, mz_tol, rt_range)

    def get_scan_time(self, scan):
        """Return the retention time in minutes for *scan*."""
        # Find index in self.scans
        index = self.get_scan_index(scan)
        t = self.times[index]
        return t

    def get_scan_index(self, scan):
        """Return the array index for *scan*, clamping outside identifiers to the ends."""
        if scan in self.scans:
            index = np.where(np.array(self.scans) == scan)[0][0]
        elif scan < self.scans[0]:
            index = 0
        elif scan > self.scans[-1]:
            index = len(self.scans) - 1
        else:
            index = np.searchsorted(self.scans, scan)
        return index

    def get_time_scan(self, time):
        """Return the scan identifier nearest to a retention time in minutes."""
        index = np.argmin(np.abs(self.times - time))
        scan = self.scans[index]
        return scan

    def check_centroided(self):
        """Estimate whether the first scan is centroided using intensity autocorrelation."""
        scan_data = self.get_single_scan(self.scan_range[0])
        ratio = ud.get_autocorr_ratio(scan_data)
        print(f"Autocorr ratio {round(ratio, 3)}")
        if ratio < self.centroid_threshold:
            self.centroided = True
        else:
            self.centroided = False
        return self.centroided

    def scan_range_from_inputs(self, scan_range=None, time_range=None):
        """Resolve and clamp scan/time selection inputs to an inclusive scan range.

        A supplied ``time_range`` takes precedence over ``scan_range``. If neither is
        supplied, the reader's complete :attr:`scan_range` is returned.
        """
        if scan_range is None and time_range is None:
            scan_range = self.scan_range
        elif time_range is not None:
            scan_range = self.get_scans_from_times(time_range)
            print("Getting times:", time_range)

        scan_range = np.array(scan_range)
        if scan_range[0] < np.amin(self.scans):
            scan_range[0] = np.amin(self.scans)
        if scan_range[0] > np.amax(self.scans):
            scan_range[0] = np.amax(self.scans)
        if scan_range[1] > np.amax(self.scans) or scan_range[1] < scan_range[0]:
            scan_range[1] = np.amax(self.scans)

        print("Scan Range:", scan_range)
        return scan_range

    def avg_fast(self, scan_range=None, time_range=None, sum_mode=False):
        """Average cached spectra, or sum them when *sum_mode* is true."""
        if self.data is None:
            self.get_all_scans()

        scan_range = self.scan_range_from_inputs(scan_range, time_range)

        data = deepcopy(self.data)
        if scan_range is not None:
            startindex = self.get_scan_index(scan_range[0])
            endindex = self.get_scan_index(scan_range[1])
            data = data[startindex:endindex + 1]
            print("Getting scans:", scan_range)
        else:
            print("Getting all scans, length:", len(self.scans))

        return self._average_cached(data, sum_mode)

    def _average_cached(self, data, sum_mode):
        if data is None or ud.isempty(data):
            print("Error: Empty Data Object")
            return None
        elif len(data) > 1:
            try:
                count = sum(len(spectrum) > 0 for spectrum in data)
                data = merge_spectra(data, type="Interpolate")
                if not sum_mode:
                    data[:, 1] /= count
            except Exception as e:
                print("Merge Spectra Error 2:", e)
                print(data)
        else:
            data = data[0]

        return data

    def _open_scan_selection(self, scan_range, time_range):
        if time_range is not None:
            scans, times = getattr(self, "_open_scan_metadata", (self.scans, self.times))
            start = scans[ud.nearestunsorted(times, time_range[0])]
            end = scans[ud.nearestunsorted(times, time_range[1])] if time_range[1] > time_range[0] else start
        elif scan_range is not None and scan_range[0] <= scan_range[1]:
            start, end = scan_range
        else:
            start, end = self.scan_range_from_inputs(scan_range)
        return set(self.scans[(self.scans >= start) & (self.scans <= end)])

    def _read_open_scans(self, selected, threshold=-1):
        """Yield selected scan IDs with their decoded data, skipping unavailable scans."""
        remaining = selected.copy()
        if not remaining:
            return
        with closing(self._iter_spectra()) as spectra:
            for scan_id, spectrum in spectra:
                if scan_id not in remaining:
                    continue
                remaining.remove(scan_id)
                try:
                    data = self._open_scan_array(spectrum, threshold=threshold)
                except Exception as error:
                    print(f"Failed to load scan {scan_id}: {error}")
                else:
                    yield scan_id, data
                if not remaining:
                    break

    def _load_open_scans(self, threshold):
        """Cache decoded spectra and keep their IDs, times, and MS levels aligned."""
        positions = {scan_id: index for index, scan_id in enumerate(self.scans)}
        data = []
        indices = []
        for scan_id, spectrum in self._read_open_scans(set(positions), threshold):
            indices.append(positions[scan_id])
            data.append(spectrum)
        if len(indices) < len(self.scans) and not hasattr(self, "_open_scan_metadata"):
            # Resolve retention times against the original index even after a scan is dropped.
            self._open_scan_metadata = self.scans, self.times
        self.scans = self.scans[indices]
        self.times = self.times[indices]
        self.levels = self.levels[indices]
        self.data = data
        return self.data

    def _avg_open_cached(self, scan_range, time_range, sum_mode):
        if not len(self.scans):
            return None
        selected = self._open_scan_selection(scan_range, time_range)
        if not selected:
            return None
        if self.data is None:
            self.get_all_scans()
        data = [scan for scan_id, scan in zip(self.scans, self.data) if scan_id in selected]
        return self._average_cached(deepcopy(data), sum_mode)

    def _avg_stream(self, scan_range, time_range, sum_mode):
        """Build the cached merge grid in one pass, then accumulate it in a second pass."""
        selected = self._open_scan_selection(scan_range, time_range)
        longest = np.empty((0, 2))
        start, end = np.inf, -np.inf
        read_count = 0
        nonempty_count = 0
        for _, data in self._read_open_scans(selected):
            read_count += 1
            if not len(data):
                continue
            nonempty_count += 1
            start = np.minimum(start, np.min(data[:, 0]))
            end = np.maximum(end, np.max(data[:, 0]))
            if len(data) > len(longest):
                longest = data

        if nonempty_count == 0:
            return None
        if read_count == 1:
            return longest

        axis = ud._spectrum_merge_axis(start, end, longest)
        template = np.column_stack((axis, np.zeros_like(axis)))
        for _, data in self._read_open_scans(selected):
            if len(data) > 2:
                template[:, 1] += ud.mergedata(template, data)[:, 1]
        if not sum_mode:
            template[:, 1] /= nonempty_count
        return template

    def get_cdms_data(self, scan_range=None):
        """Return CD-MS events as m/z, intensity, scan, inverse-time, and time columns."""
        if not self.cdms_support:
            print("CDMS data not supported for this file type:", self._file_path)
            raise NotImplementedError("CD-MS data are not supported by this reader")

        raw_dat = self.get_all_scans()
        mz = np.concatenate([d[:, 0] for d in raw_dat])
        intensity = np.concatenate([d[:, 1] for i, d in enumerate(raw_dat)])
        scans = np.ones(len(mz))  # Update this
        it = np.ones(len(mz))
        times = np.zeros(len(mz)) - 1

        data_array = np.transpose([mz, intensity, scans, it, times])

        return data_array

    def get_imms_avg_scan(self, scan_range=None, time_range=None, mzbins=1):
        """Merge ion-mobility scans into m/z, drift-time, and intensity columns.

        ``mzbins`` selects the linear m/z bin width; a false-like value requests the
        automatically estimated nonlinear axis.
        """
        if not self.imms_support:
            print("IMMS data not supported for this file type:", self._file_path)
            raise NotImplementedError("ion-mobility data are not supported by this reader")
        start_time = time.perf_counter()
        if self.immsdata is None:
            self.get_all_imms_scans()

        scan_range = self.scan_range_from_inputs(scan_range, time_range)

        data = deepcopy(self.immsdata)
        if scan_range is not None:
            startindex = self.get_scan_index(scan_range[0])
            endindex = self.get_scan_index(scan_range[1])
            data = data[startindex:endindex + 1]
            print("Getting scans:", scan_range)
        else:
            print("Getting all scans, length:", len(self.scans))

        if data is None or ud.isempty(data):
            print("Error: Empty Data Object")
            return None

        # Need to merge to get 2D from sparse array
        data = merge_im_spectra(data, mzbins=mzbins)
        # try:
        #     data = merge_im_spectra(data, mzbins=mzbins)
        # except Exception as e:
        #     concat = np.concatenate(data)
        #     sort = concat[concat[:, 0].argsort()]
        #     data = ud.removeduplicates(sort)
        #     print("Mark2", e)

        print("Import Time:", time.perf_counter() - start_time, "s")
        return data

    def get_imms_scan(self, s):
        """Return one ion-mobility scan as m/z, drift-time, and intensity columns."""
        if not self.imms_support:
            print("IMMS data not supported for this file type:", self._file_path)
            raise NotImplementedError("ion-mobility data are not supported by this reader")
        start_time = time.perf_counter()
        if self.immsdata is None:
            self.get_all_imms_scans()

        index = self.get_scan_index(s)
        data = self.immsdata[index]
        print("Import Time:", time.perf_counter() - start_time, "s")
        return data

    def get_all_imms_scans(self):
        """Load and return every ion-mobility scan in scan order."""
        if not self.imms_support:
            print("IMMS data not supported for this file type:", self._file_path)
            raise NotImplementedError("ion mobility data are not supported by this reader")

    def get_mz_localmax(self, mz, mz_tol):
        """Return local peak m/z and intensity pairs across scans.

        ``mz_tol`` is interpreted in parts per million around the target ``mz``.
        Scans without a peak in the window are omitted.
        """
        if self.data is None:
            self.get_all_scans()
        if self.data is None or ud.isempty(self.data):
            print("Error: Empty Data Object", self.data)
            return None
        window = mz * mz_tol / 1e6
        print(window)
        localmaxlist = []
        for d in self.data:
            localmax = ud.data_extract(d, mz, 1, window)
            if localmax == 0:
                continue
            localmaxpos = ud.data_extract(d, mz, 4, window)
            if localmaxpos == 0:
                continue
            localmaxlist.append([localmaxpos, localmax])
        return np.array(localmaxlist)


    def close(self):
        """Release resources held by the reader; the base implementation is a no-op."""
        return None

    def __enter__(self):
        """Return this reader when entering a context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Close the reader when leaving a context manager without suppressing errors."""
        self.close()
        return False


