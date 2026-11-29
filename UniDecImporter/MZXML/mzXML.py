"""Open-format mzXML reader built on pyteomics."""

from copy import deepcopy
import numpy as np
import time
from pyteomics import mzxml

from ..Importer import Importer


def get_data_from_spectrum(spectrum, threshold=-1):
    """Convert a pyteomics spectrum to a filtered m/z-intensity array."""
    impdat = np.transpose([spectrum['m/z array'], spectrum['intensity array']])
    impdat = impdat[impdat[:, 0] > 10]
    if threshold >= 0:
        impdat = impdat[impdat[:, 1] > threshold]
    return impdat


class MZXMLImporter(Importer):
    """
    Imports mzXML data files.

    Note: mzXML are 1 indexed, so the first scan is scan 1, not scan 0.
    """

    def __init__(self, path, **kwargs):
        """
        Imports mzXML file, adds the chromatogram into a single spectrum.
        :param path: .mzXML file path
        :param args: arguments (unused)
        :param kwargs: keywords (unused)
        :return: mzXMLimporter object
        """
        print("Reading mzXML:", path)
        super().__init__(path, **kwargs)
        self.msrun = mzxml.read(path)
        self.init_scans()

        self.cdms_support = True
        self.imms_support = False
        self.chrom_support = True

    def init_scans(self):
        """Read scan identifiers, retention times, and MS levels from the file."""
        self.times = []
        self.scans = []
        self.levels = []
        for i, spectrum in enumerate(self.msrun):
            try:
                level = spectrum["msLevel"]
                if level is None:
                    continue
                self.levels.append(level)
                t = spectrum["retentionTime"]
                id = spectrum["num"]
                self.times.append(float(t))
                self.scans.append(int(id))
            except Exception as e:
                print("Error Importing Data, Scan:", i, "Error:", e)

        self.times = np.array(self.times)
        self.scans = np.array(self.scans)
        self.levels = np.array(self.levels)
        self.scan_range = [np.amin(self.scans), np.amax(self.scans)]

    def get_single_scan(self, scan):
        """Return one mzXML scan as an m/z-intensity array."""
        # Iterate until we hit the desired scan, then return it, and reset the iterator
        # self.msrun.reset()
        # s = 0
        # # Iterate up until one scan minus the desired scan
        # while s < scan - 1:
        #     spectrum = self.msrun.next()
        #     s = int(spectrum['num'])
        spectrum = self.msrun.get_by_id(str(scan))
        # if int(spectrum['num']) != scan:
        #     raise ValueError(f"Scan {scan} not found in mzXML file")
        dat = get_data_from_spectrum(spectrum)
        # reset the reader
        # self.msrun.reset()
        return dat

    def avg_safe(self, scan_range=None, time_range=None, sum_mode=False):
        """Stream and merge selected scans without caching the complete run."""
        return self._avg_stream(scan_range, time_range, sum_mode)

    _open_scan_array = staticmethod(get_data_from_spectrum)

    def _iter_spectra(self):
        self.msrun.reset()
        try:
            for spectrum in self.msrun:
                yield int(spectrum["num"]), spectrum
        finally:
            self.msrun.reset()

    def get_all_scans(self, threshold=-1):
        """Load all readable scans, optionally filtering by intensity."""
        return self._load_open_scans(threshold)

    def get_avg_scan(self, scan_range=None, time_range=None, sum_mode=False):
        """
        Returns merged 1D MS data from mzML import
        :return: merged data
        """
        if self.filesize > 1e9 and self.data is None:
            data = self.avg_safe(scan_range, time_range, sum_mode=sum_mode)
        else:
            data = self._avg_open_cached(scan_range, time_range, sum_mode)
        return data

    def get_tic(self):
        """Return the total-ion chromatogram as retention-time/intensity rows."""
        tic = []
        print("Constructing TIC")
        self.msrun.reset()
        for i, s in enumerate(self.scans):
            spectrum = next(self.msrun)
            try:
                tot = float(spectrum['totIonCurrent'])
            except:
                tot = np.sum(spectrum['intensity array'])
            tic.append(tot)
        t = self.times
        ticdat = np.transpose([t, tic])
        return ticdat

    def get_polarity(self, scan=None):
        """Return the selected scan's polarity, defaulting to the first scan."""
        if scan is None or scan == -1:
            scans, _ = getattr(self, "_open_scan_metadata", (self.scans, self.times))
            scan = scans[0]
        polarity = self.msrun.get_by_id(str(scan)).get("polarity")
        if polarity == '+':
            print("Polarity: Positive")
            return "Positive"
        if polarity == '-':
            print("Polarity: Negative")
            return "Negative"
        else:
            print("Polarity: Unknown")
            return None

    def get_ms_order(self, scan=1):
        """Return the recorded MS level for *scan*."""
        index = self.get_scan_index(scan)
        ms_order = self.levels[index]
        return ms_order


    def close(self):
        """Close the pyteomics mzXML reader."""
        self.msrun.close()



if __name__ == "__main__":
    import time

    test = "Z:\\Group Share\\JGP\\js8b05641_si_001\\1500_scans_200K_16 fills-qb1.mzXML"
    tstart = time.perf_counter()
    d = MZXMLImporter(test)

    exit()
    d.get_single_scan(1000)
    print("Time:", time.perf_counter() - tstart)


    scan_range = [1, 1000]

    starttime = time.perf_counter()
    print(len(d.avg_fast(scan_range=scan_range)))
    print("Time:", time.perf_counter() - starttime)

    # test it again
    starttime = time.perf_counter()
    print(len(d.avg_fast(scan_range=scan_range)))
    print("Time:", time.perf_counter() - starttime)

    d = MZXMLImporter(test)
    startime = time.perf_counter()
    print(len(d.avg_safe(scan_range=scan_range)))
    print("Time:", time.perf_counter() - startime)

    # test it again
    startime = time.perf_counter()
    print(len(d.avg_safe(scan_range=scan_range)))
    print("Time:", time.perf_counter() - startime)
    exit()


    d.get_avg_scan(scan_range=[1, 5])
    print("Time:", time.perf_counter() - tstart)
    exit()

    d.get_tic()
