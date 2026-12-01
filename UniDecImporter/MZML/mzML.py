"""Open-format mzML reader built on pymzML."""

import gzip
import time
import numpy as np
import os
from copy import deepcopy
from .. import ImportTools as ud
import pymzml
from pymzml.utils.utils import index_gzip
import pymzml.obo
from ..Importer import Importer
import re

__author__ = 'Michael.Marty'


def gzip_files(mzml_path, out_path):
    """
    Create and indexed gzip mzML file from a plain mzML.
    """
    mzml_path = os.fspath(mzml_path)
    max_offset_len = os.path.getsize(mzml_path)
    with pymzml.run.Reader(mzml_path) as reader:
        max_spec_no = reader.get_spectrum_count() + 32

    index_gzip(
        mzml_path, out_path, max_idx=max_spec_no, idx_len=len(str(max_offset_len))
    )


def auto_gzip(mzml_path):
    """Create an indexed gzip copy of *mzml_path* and return its path."""
    out_path = os.fspath(mzml_path) + ".gz"
    gzip_files(mzml_path, out_path)
    return out_path


def get_data_from_spectrum(spectrum, threshold=-1, check_duplicates=False):
    """Convert a pymzML spectrum to a filtered m/z-intensity array."""
    if spectrum == None:
        return
    impdat = np.transpose([spectrum.mz, spectrum.i])
    if check_duplicates:
        mz = np.unique(impdat[:, 0])
        if len(mz) < len(impdat):
            # remove duplicates
            # Sort mz and intensities based on mz values
            sarray = impdat[np.argsort(impdat[:, 0])]
            # Sum intensities for duplicate mz values
            mz, starts = np.unique(sarray[:, 0], return_index=True)
            inten = [np.sum(sarray[starts[i]:starts[i + 1], 1]) for i in range(len(starts) - 1)]
            inten.append(np.sum(sarray[starts[-1]:, 1]))
            impdat = np.transpose([mz, inten])
            pass
    impdat = impdat[impdat[:, 0] > 10]
    if threshold >= 0:
        impdat = impdat[impdat[:, 1] > threshold]
    return impdat


def get_im_data_from_spectrum(spectrum, threshold=-1):
    """Convert a spectrum to filtered m/z, drift-time, and intensity rows."""
    array_params = spectrum._get_encoding_parameters("raw ion mobility array")
    dtarray = spectrum._decode(*array_params)

    impdat = np.transpose([spectrum.mz, dtarray, spectrum.i])

    impdat = impdat[impdat[:, 0] > 10]
    if threshold >= 0:
        impdat = impdat[impdat[:, 2] > threshold]
    return impdat


def get_inj_time(spectrum):
    """Return a spectrum's ion injection time, or one when unavailable."""
    element = spectrum.element
    it = 1
    for child in element.iter():
        if 'name' in child.attrib:
            if child.attrib['name'] == 'ion injection time':
                try:
                    it = float(child.attrib['value'])
                except (KeyError, ValueError):
                    it = 1
    return it


def search_by_id(obo, id):
    """Return selected descriptive fields for an accession in an OBO lookup."""
    key = "MS:{0}".format(id)
    return_value = ""
    for lookup in obo.lookups:
        if key in lookup:
            if obo.MS_tag_regex.match(key):
                for fn in FIELDNAMES:
                    if fn in lookup[key].keys():
                        return_value += "{0}\n".format(lookup[key][fn])
    return return_value

def correct_mzML_ID(mzmlpath, output_path=None):
    """
    Some mzML files have weird scan IDs, which pymzML cannot handle.
    This function creates a temporary mzML file with corrected integer IDs.
    """
    source = os.fspath(mzmlpath)
    compressed = source.lower().endswith(".gz")
    open_source = gzip.open if compressed else open
    if output_path is None:
        base = source if compressed else os.path.splitext(source)[0]
        output_path = base + "_corrected.mzML"
    with open_source(source, 'rt', encoding="utf-8") as fin, open(output_path, 'w', encoding="utf-8") as fout:
        for line in fin:
            if "<spectrum " not in line:
                fout.write(line)
                continue
            match = re.search(r'id="([^"]+)"', line)
            if match:
                # Find "index=" in the ID and extract the number after it
                index = re.search(r'index="(\d+)"', line)
                if index:
                    indexval = index.group(1)
                else:
                    raise Exception("Could not find index= in mzML id")
                int_id = int(indexval) + 1
                print(match.group(1), "->", int_id)
                line = line.replace(f'id="{match.group(1)}"', f'id="scan={int_id}"')
                print(line)
            fout.write(line)
    return os.fspath(output_path)

FIELDNAMES = ["id", "name", "def", "is_a"]


class MZMLImporter(Importer):
    """
    Imports mzML data files.

    Note: Some mzML files are 1 indexed, so the first scan is 1, not 0. Others are not, which is frustrating...
    """
    def __init__(self, path, *args, **kwargs):
        """Open an mzML file and initialize its scan metadata."""
        super().__init__(path, **kwargs)

        self._reader_path = path
        self.msrun = pymzml.run.Reader(self._reader_path)
        self.levels = None
        self.init_scans()

        self.cdms_support = True
        self.imms_support = True
        self.chrom_support = True
        print("Reading mzML file:", path)

    def _read_scan_metadata(self):
        times, scans, levels = [], [], []
        for spectrum in self.msrun:
            level = getattr(spectrum, 'ms_level', None)
            if level is None:
                continue
            try:
                time_minutes = float(spectrum.scan_time_in_minutes())
                scan_id = spectrum.ID
            except Exception:
                continue
            times.append(time_minutes)
            scans.append(scan_id)
            levels.append(level)
        return np.array(times, dtype=np.float32), np.array(scans), np.array(levels)

    def init_scans(self):
        """Index valid spectrum identifiers, retention times, and MS levels."""
        self.times, self.scans, self.levels = self._read_scan_metadata()
        # Check if self.scans is all the same, if so, call correct_mzML_ID
        if len(np.unique(self.scans)) < len(self.scans) and len(self.scans) > 1:
            # try:
            #     self.msrun = pymzml.run.Reader(test, index_regex=re.compile(b'"merged=(?P<ID>\d+)">(?P<offset>\d+)'))
            # except:
            #     pass
            self.msrun.close()
            print("Duplicate Scan IDs Detected. Attempting to correct mzML IDs.")
            corrected_path = correct_mzML_ID(self._file_path)
            self._reader_path = corrected_path
            self.msrun = pymzml.run.Reader(corrected_path)
            self.times, self.scans, self.levels = self._read_scan_metadata()
        self.scan_range = [int(self.scans.min()), int(self.scans.max())]
        self.reset_reader()

    def get_single_scan(self, scan):
        """Return one mzML scan as an m/z-intensity array."""
        try:
            data = get_data_from_spectrum(self._get_spectrum(scan))
        except Exception as e:
            print("Error in get_single_scan:", e)
            data = None
        return data

    def _get_spectrum(self, scan):
        """Get a spectrum by ID, falling back to sequential access for nonstandard IDs."""
        try:
            return self.msrun[int(scan)]
        except Exception as direct_error:
            self.reset_reader()
            target = str(scan)
            found = None
            for spectrum in self.msrun:
                if getattr(spectrum, "ms_level", None) is not None and str(spectrum.ID) == target:
                    found = spectrum
                    break
            self.reset_reader()
            if found is None:
                raise KeyError(f"spectrum {scan!r} was not found") from direct_error
            return found

    #This is the merging function
    def avg_safe(self, scan_range=None, time_range=None, sum_mode=False):
        """Stream and merge selected scans without caching the complete run."""
        return self._avg_stream(scan_range, time_range, sum_mode)

    _open_scan_array = staticmethod(get_data_from_spectrum)

    def _iter_spectra(self):
        self.reset_reader()
        try:
            for spectrum in self.msrun:
                yield spectrum.ID, spectrum
        finally:
            self.reset_reader()

    def reset_reader(self):
        """Reopen the pymzML reader at the beginning of the source."""
        self.msrun.close()
        self.msrun = pymzml.run.Reader(self._reader_path)

    def get_all_scans(self, threshold=-1):
        """Load all readable spectra, optionally filtering by intensity."""
        return self._load_open_scans(threshold)

    def get_avg_scan(self, scan_range=None, time_range=None, sum_mode=False):
        """
        Returns merged 1D MS data from mzML import
        :return: merged data
        """
        starttime = time.perf_counter()
        if self.filesize > 1e9 and self.data is None:
            data = self.avg_safe(scan_range, time_range, sum_mode=sum_mode)
        else:
            data = self._avg_open_cached(scan_range, time_range, sum_mode)
        print("Import Time:", time.perf_counter() - starttime)
        return data

    def get_tic(self):
        """Return the total-ion chromatogram as retention-time/intensity rows."""
        try:
            tic = self.msrun["TIC"]
            ticdat = np.transpose([tic.time, tic.i])
            # Decoding failures can shrink the scan cache to the length of an invalid TIC.
            indexed_scans, _ = getattr(self, "_open_scan_metadata", (self.scans, self.times))
            if len(ticdat) != len(indexed_scans) or len(ticdat) != len(self.scans):
                print("TIC size does not match the indexed and readable scan counts:",
                      len(ticdat), len(indexed_scans), len(self.scans))
                raise Exception
            if not np.isclose(ticdat[-1,0],  self.times[-1]):
                print("TIC end time not equal to scan end time")
                raise Exception
        except:
            print("Error getting TIC in mzML; trying to make it...")
            self.get_all_scans()
            print("Imported Data. Constructing TIC")
            tic = [np.sum(spectrum[:, 1]) for spectrum in self.data]
            t = self.times
            ticdat = np.transpose([t, tic])
            print("Done")
        return ticdat

    def get_property(self, s, name):
        """Return a named XML property from scan *s*."""
        element = self._get_spectrum(s).element
        it = 1
        for child in element.iter():
            if 'name' in child.attrib:
                if child.attrib['name'] == name:
                    it = child.attrib['value']
                    try:
                        it = float(it)
                    except:
                        it = 1
        return it

    def get_inj_time_array(self):
        """Return ion injection times aligned with the current scan list."""
        self.reset_reader()
        its = []
        scan_ids = {str(scan) for scan in self.scans}
        for spectrum in self.msrun:
            if getattr(spectrum, "ms_level", None) is None or str(spectrum.ID) not in scan_ids:
                continue
            its.append(get_inj_time(spectrum))
        self.reset_reader()
        return np.array(its, dtype=float)

    def get_all_imms_scans(self):
        """Load all spectra containing ion-mobility peak data."""
        self.reset_reader()
        positions = {scan: i for i, scan in enumerate(self.scans)}
        indices = []
        self.immsdata = []
        for spec in self.msrun:
            if spec.ID not in positions:
                continue
            try:
                impdat = get_im_data_from_spectrum(spec)
            except Exception as e:
                print(f"Error processing spectrum ID {spec.ID}: {e}")
                continue
            self.immsdata.append(impdat)
            indices.append(positions[spec.ID])

        if len(indices) != len(self.scans):
            self.data = None
            self.indexed_file = None
        self.times = self.times[indices]
        self.scans = self.scans[indices]
        self.levels = self.levels[indices]
        self.reset_reader()
        return self.immsdata

    def get_polarity(self, scan=None):
        """Return the selected spectrum's polarity, defaulting to the first scan."""
        if scan is None or scan == -1:
            scan = self.scans[0]
        # Directly access the scan at the provided index
        try:
            spec = self._get_spectrum(scan)
        except Exception as e:
            try:
                print(e)
                print("Error getting scan", scan, "trying to get scan", self.scans[1])
                scan = int(self.scans[1])
                spec = self._get_spectrum(scan)
            except Exception as e:
                print("Error getting scan", scan, e)
                print("Defaulting to positive polarity")
                return "Positive"  # Default to positive if error occurs
        if spec.element.find('./{*}cvParam[@accession="MS:1000129"]') is not None:
            print("Polarity: Negative")
            self.polarity = "Negative"
            return "Negative"
        if spec.element.find('./{*}cvParam[@accession="MS:1000130"]') is not None:
            print("Polarity: Positive")
            self.polarity = "Positive"
            return "Positive"
        return None


    def get_isolation_mz_width(self, s):
        """Return the first precursor m/z and full isolation width, defaulting to 3 m/z."""
        scan = self._get_spectrum(s)
        precursor = scan.element.find("./{*}precursorList/{*}precursor")
        if precursor is None:
            return None, None

        selected_ion = precursor.find(
            "./{*}selectedIonList/{*}selectedIon/{*}cvParam[@accession='MS:1000744']"
        )
        window = {
            param.get("accession"): param.get("value", "")
            for param in precursor.findall("./{*}isolationWindow/{*}cvParam")
        }
        selected_mz = selected_ion.get("value") if selected_ion is not None else None
        try:
            mz = float(selected_mz or window.get("MS:1000827", ""))
        except ValueError:
            return None, None

        try:
            width = float(window["MS:1000828"]) + float(window["MS:1000829"])
        except (KeyError, ValueError):
            width = 3
        return mz, width

    def get_cdms_data(self, scan_range=None):
        """Return injection-corrected CD-MS events for an inclusive scan range."""
        raw_dat = self.get_all_scans(threshold=0)
        if not raw_dat:
            return np.empty((0, 5))

        indices = np.arange(len(raw_dat))
        if scan_range is not None:
            selected = self._open_scan_selection(scan_range, None)
            indices = [i for i, scan in enumerate(self.scans) if scan in selected]
            if not indices:
                return np.empty((0, 5))

        peaks = np.concatenate([raw_dat[i] for i in indices])
        counts = [len(raw_dat[i]) for i in indices]
        scans = np.repeat(self.scans[indices], counts)
        it = np.repeat(1. / self.get_inj_time_array()[indices], counts)
        times = np.repeat(self.times[indices], counts)
        intensity = peaks[:, 1] * it / 1000.
        return np.column_stack((peaks[:, 0], intensity, scans, it, times))


    def close(self):
        """Close the pymzML reader."""
        self.msrun.close()

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Summarize averaged mzML spectra.")
    parser.add_argument("path", help="mzML or gzip-compressed mzML file")
    parser.add_argument("--ion-mobility", action="store_true", help="Also summarize ion mobility")
    args = parser.parse_args()

    with MZMLImporter(args.path) as importer:
        spectrum = importer.get_avg_scan()
        print(f"Average spectrum: {spectrum.shape[0]} m/z points")
        if args.ion_mobility:
            mobility = importer.get_imms_avg_scan()
            print(f"Ion mobility: {len(np.unique(mobility[:, 1]))} drift times")
