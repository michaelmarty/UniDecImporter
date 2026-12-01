"""High-level Thermo RAW importer backed by RawFileReader."""

import numpy as np

from ..Importer import Importer
from .RawFileReader import RawFileReader as rr


class ThermoImporter(Importer):
    """
    Imports Thermo data files.

    Note: Thermo scans are 1 indexed, so the first scan is scan 1, not scan 0.
    """
    def __init__(self, path, silent=False, **kwargs):
        """Open a Thermo RAW file and initialize scan metadata."""
        super().__init__(path, **kwargs)

        if not silent:
            print("Launching Thermo Importer. If it fails, try to unblock the zip before unzipping")
        print("Reading Thermo Data:", path)
        self.msrun = rr(path)
        self.init_scans()

        self.cdms_support = True
        self.imms_support = False
        self.chrom_support = True
        self.thermo_support = True

    def init_scans(self):
        """Load the scan range and retention times from RawFileReader."""
        self.scan_range = self.msrun.scan_range
        self.scans = np.arange(self.scan_range[0], self.scan_range[1] + 1)
        self.times = []
        for s in self.scans:
            self.times.append(self.msrun.scan_time_from_scan_name(s))

        self.times = np.array(self.times)
        print("Number of Scans", len(self.scans))

    def get_all_scans(self, threshold=-1):
        """Load all profile scans, optionally filtering by intensity."""
        self.data = []
        for s in self.scans:
            impdat = np.array(self.msrun.GetSpectrum(s))
            impdat = impdat[impdat[:, 0] > 10]
            if threshold >= 0:
                impdat = impdat[impdat[:, 1] > threshold]
            self.data.append(impdat)
        return self.data

    def get_all_centroid_scans(self, threshold=-1):
        """Load all centroid scans, optionally filtering by intensity."""
        self.data = []
        for s in self.scans:
            impdat = np.array(self.msrun.GetCentroidSpectrum(s))
            impdat = impdat[impdat[:, 0] > 10]
            if threshold >= 0:
                impdat = impdat[impdat[:, 1] > threshold]
            self.data.append(impdat)
        return self.data

    def get_single_scan(self, s):
        """Return one profile scan as an m/z-intensity array."""
        impdat = np.array(self.msrun.GetSpectrum(int(s)))
        impdat = impdat[impdat[:, 0] > 10]
        return impdat

    def grab_centroid_data(self, s):
        """Return one centroid scan as an m/z-intensity array."""
        impdat = np.array(self.msrun.GetCentroidSpectrum(int(s)))
        impdat = impdat[impdat[:, 0] > 10]
        return impdat

    def grab_all_centroid_dat(self):
        """Return Thermo's centroid spectrum for the averaged scan range."""
        data = np.array(self.msrun.GetAverageSpectrum(self.scan_range, centroid=True))
        return data[data[:, 0] > 10]

    def get_avg_scan(self, scan_range=None, time_range=None, sum_mode=False):
        """Return averaged intensities, or summed intensities when *sum_mode* is true."""
        scan_range = self.scan_range_from_inputs(scan_range, time_range)

        if scan_range[1] > scan_range[0]:
            print("Getting Data from Scans:", scan_range)
            scan_range = [scan_range[0], scan_range[1]]
            data = np.array(list(self.msrun.GetAverageSpectrum(scan_range)))
            if sum_mode:
                count = np.count_nonzero((self.scans >= scan_range[0]) & (self.scans <= scan_range[1]))
                data[:, 1] *= count
        else:
            print("Getting Data from Scan:", scan_range[0])
            impdat = self.get_single_scan(scan_range[0])
            data = impdat

        return data

    def get_tic(self):
        """Return the total-ion chromatogram."""
        return self.msrun.GetChromatogram()

    def get_bpc(self):
        """Return the base-peak chromatogram."""
        return self.msrun.GetBasePeakChromatogram()

    def get_eic(self, mass, mz_tol=1.0, rt_range=None):
        """Return an extracted-ion chromatogram for the selected time range."""
        mass_range = [mass-(mz_tol/2), mass+(mz_tol/2)]
        if rt_range is not None:
            min_idx = int(np.argmin(np.abs(self.times - rt_range[0])))
            max_idx = int(np.argmin(np.abs(self.times - rt_range[1])))
            scan_range = [self.scans[min_idx], self.scans[max_idx]]
        else:
            scan_range = [self.scans[0], self.scans[-1]]
        return self.msrun.Get_EIC(massrange=mass_range, scanrange=scan_range)

    def get_inj_time_array(self):
        """Return ion injection times aligned with the scan list."""
        return self._get_inj_time_array(self.scans)

    def _get_inj_time_array(self, scans):
        its = []
        for i, s in enumerate(scans):
            it, res, an1, an2 = self.msrun.get_scan_header(s)
            try:
                it = float(it)
            except:
                print("Error in scan header:", i, s, it)
                it = 1
            its.append(it)
        return np.array(its)

    def get_analog_voltage1(self):
        """Return the first analog-voltage header value for each scan."""
        vs = []
        for i, s in enumerate(self.scans):
            it, res, an1, an2 = self.msrun.get_scan_header(s)
            vs.append(an1)
        return np.array(vs)

    def get_analog_voltage2(self):
        """Return the second analog-voltage header value for each scan."""
        vs = []
        for i, s in enumerate(self.scans):
            it, res, an1, an2 = self.msrun.get_scan_header(s)
            vs.append(an2)
        return np.array(vs)

    def get_polarity(self, scan=1):
        """Return the polarity encoded in a scan event string."""
        # print(dir(self.msrun.source))
        scan_mode = self.msrun.source.GetScanEventStringForScanNumber(int(scan))
        if "+" in scan_mode:
            print("Polarity: Positive")
            return "Positive"
        if "-" in scan_mode[:10]:
            print("Polarity: Negative")
            return "Negative"
        print("Polarity: Unknown")
        return None

    def get_ms_order(self, scan=1):
        """Return the MS level reported by RawFileReader."""
        order = self.msrun.GetMSOrder(int(scan))
        return order

    def get_isolation_mz_width(self, s):
        """Return precursor m/z and isolation width for a reaction scan."""
        scanFilter = self.msrun.GetScanFilter(int(s))
        reaction = scanFilter.GetReaction(0)
        mz = reaction.PrecursorMass
        width = reaction.IsolationWidth
        return mz, width

    def get_cdms_data(self, scan_range=None):
        """Return injection-corrected CD-MS events for an inclusive scan range."""
        if scan_range is None:
            raw_dat = self.get_all_centroid_scans(threshold=0)
            scan_ids = self.scans
            scan_times = self.times
            it = 1. / self.get_inj_time_array()
        else:
            first, last = scan_range
            selected = (self.scans >= first) & (self.scans <= last)
            scan_ids = self.scans[selected]
            if not scan_ids.size:
                return np.empty((0, 5))
            scan_times = self.times[selected]
            raw_dat = []
            for scan in scan_ids:
                peaks = self.grab_centroid_data(scan)
                raw_dat.append(peaks[peaks[:, 1] > 0])
            it = 1. / self._get_inj_time_array(scan_ids)

        if not raw_dat:
            return np.empty((0, 5))
        # Each numeric metadata array has one entry per selected scan.
        peak_counts = [len(peaks) for peaks in raw_dat]
        peaks = np.concatenate(raw_dat)
        inverse_injection = np.repeat(it, peak_counts)
        return np.column_stack((
            peaks[:, 0],
            peaks[:, 1] * inverse_injection / 1000.,
            np.repeat(scan_ids, peak_counts),
            inverse_injection,
            np.repeat(scan_times, peak_counts),
        ))

    def close(self):
        """Close the Thermo RawFileReader handle."""
        self.msrun.Close()
        return


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Summarize the first Thermo RAW spectrum.")
    parser.add_argument("path", help="Thermo RAW file")
    args = parser.parse_args()

    with ThermoImporter(args.path, silent=True) as importer:
        scan = importer.scans[0]
        spectrum = importer.get_single_scan(scan)
        print(f"Scan {scan} spectrum: {len(spectrum)} m/z points")
