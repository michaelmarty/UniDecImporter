import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import UniDecImporter


@pytest.fixture
def agilent_sdk_spec():
    path = Path(UniDecImporter.__file__).with_name("Agilent") / "MZFILE.py"
    return importlib.util.spec_from_file_location("agilent_sdk_probe", path)


def test_agilent_sdk_reports_missing_pythonnet(agilent_sdk_spec, monkeypatch):
    monkeypatch.setitem(sys.modules, "clr", None)
    module = importlib.util.module_from_spec(agilent_sdk_spec)

    with pytest.raises(ImportError, match="extra \\(pythonnet\\)") as error:
        agilent_sdk_spec.loader.exec_module(module)

    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name == "clr"


def test_agilent_sdk_reports_assembly_load_failure(agilent_sdk_spec, monkeypatch, tmp_path):
    failure = OSError("assembly unavailable")
    add_reference = Mock(side_effect=failure)
    monkeypatch.setitem(sys.modules, "clr", SimpleNamespace(AddReference=add_reference))
    monkeypatch.setenv("AGILENT_DA_SDK_DIR", str(tmp_path))
    assembly = tmp_path / "MassSpecDataReader.dll"
    assembly.touch()
    module = importlib.util.module_from_spec(agilent_sdk_spec)

    with pytest.raises(OSError, match="MassHunter Data Access SDK.*AGILENT_DA_SDK_DIR") as error:
        agilent_sdk_spec.loader.exec_module(module)

    assert error.value.__cause__ is failure
    add_reference.assert_called_once_with(str(assembly))
