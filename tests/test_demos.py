import re
import runpy
import sys

import pytest

from conftest import require_real_data
from test_vendor_formats import open_vendor_or_skip


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore:.*found in sys.modules.*:RuntimeWarning:runpy")
@pytest.mark.parametrize(("module", "fixture", "options", "summary"), [
    pytest.param("MZML.mzML", "test_mzml.mzML", (), r"Average spectrum: [1-9]\d* m/z points",
                 id="mzml"),
    pytest.param("MZML.mzML", "IMMS/test_agilentimms_mzml.mzML", ("--ion-mobility",),
                 r"Ion mobility: [1-9]\d* drift times", id="mzml-ion-mobility"),
    pytest.param("MZXML.mzXML", "test_mzxml.mzXML", (),
                 r"Average spectrum: [1-9]\d* m/z points", id="mzxml"),
    pytest.param("I2MS.I2MS", "CDMS/test_dmt_cdms.dmt", (),
                 r"Average spectrum: [1-9]\d* m/z bins", id="dmt"),
    pytest.param("SingleScanImporter", "CDMS/test_npz_cdms.npz", (),
                 r"CD-MS events: [1-9]\d*", id="npz"),
    pytest.param("Thermo.RawFileReader", "test_thermo.RAW", (),
                 r"Scan 1 header: injection time [\d.]+ ms, resolution [\d.]+",
                 id="thermo-header", marks=pytest.mark.vendor),
    pytest.param("Thermo.Thermo", "test_thermo.RAW", (),
                 r"Scan 1 spectrum: [1-9]\d* m/z points", id="thermo", marks=pytest.mark.vendor),
    pytest.param("Waters.Waters", "test_waters.raw", (),
                 r"Scan 1 spectrum: [1-9]\d* m/z points", id="waters", marks=pytest.mark.vendor),
])
def test_standalone_demo(data_dir, monkeypatch, capsys, module, fixture, options, summary):
    path = require_real_data(data_dir / fixture)
    if module.startswith(("Thermo.", "Waters.")):
        open_vendor_or_skip(path, silent=True).close()

    name = f"UniDecImporter.{module}"
    monkeypatch.setattr(sys, "argv", [name, str(path), *options])

    runpy.run_module(name, run_name="__main__", alter_sys=True)

    assert re.search(f"^{summary}$", capsys.readouterr().out, re.MULTILINE)
