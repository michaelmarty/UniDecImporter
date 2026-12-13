# Third-party notices

UniDecImporter itself is distributed under the BSD 3-Clause License.
The BSD license does not apply to the bundled Thermo assemblies.

## Bruker test data

`TestData/Bruker` holds `analysis.*` files (and one `Calibrator.ami`) from the public
MassIVE datasets MSV000102755, MSV000101488 and MSV000097430, released under CC0 1.0
Universal. Sources are listed in
`TestData/Bruker/README.md`. Test data are not included in distributions.

## Sciex test data

`TestData/Sciex` holds one `.wiff`/`.wiff.scan` pair from the public PRIDE dataset
PXD054948 (Low, Bi et al., Anal. Chem. 2025, doi:10.1021/acs.analchem.4c06350), released
under CC0. Sources are listed in `TestData/Sciex/README.md`. Test data are not included in
distributions.

## Sciex data-access assemblies (optional, not bundled)

Sciex `.wiff` data are read with Sciex's proprietary Clearcore2 assemblies and the
BlaisWiff/WiffReaderCOM wrapper, loaded at run time from a user-supplied folder. They are
not bundled and remain governed by Sciex's license.

## Bruker baf2sql (optional, not bundled)

Bruker BAF data are read with Bruker's proprietary baf2sql library (`baf2sql_c.dll` /
`libbaf2sql_c.so`), loaded at run time from a user-supplied location. It is not bundled
and remains governed by Bruker's license.

## tdfpy (optional)

Bruker timsTOF TIMS data are read with the separately installed
[tdfpy](https://pypi.org/project/tdfpy/) package (MIT License, Copyright (c) 2023
Patrick Garrett). It is not bundled. The TSF reader's m/z temperature correction follows
the same published calibration model and is tested against tdfpy.

## Thermo RawFileReader

Thermo support uses Thermo Fisher Scientific's RawFileReader .NET assemblies and
`pythonnet`. The four RawFileReader assemblies used by this package are included in
wheels and source distributions under Thermo Fisher Scientific's separate proprietary
license. The authoritative license is included at
`UniDecImporter/Thermo/RawFileReaderLicense.doc`; a readable notice and the terms that
apply to package users are in `THERMO_RAWFILEREADER_TERMS.md`.

Installing or using the bundled assemblies constitutes acceptance of those terms.
Among other restrictions, end users may not redistribute the Thermo assemblies,
commercially exploit them or products incorporating them without Thermo's prior written
consent, reverse engineer them, or use Thermo trademarks to imply endorsement. These
restrictions apply only to the Thermo assemblies, not to UniDecImporter's BSD-licensed
Python source.

`THERMO_RAW_FILE_READER_DIR` may still be used to select another properly licensed
RawFileReader installation instead of the bundled copy.

RawFileReader reading tool. Copyright © 2016 by Thermo Fisher Scientific, Inc.
All rights reserved.

## Waters MassLynx SDK

Waters' MassLynx SDK EULA prohibits redistribution. Consequently,
`MassLynxRaw.dll`, `cdt.dll`, and the import library are **not included in wheels
or source distributions**. The EULA supplied with the original SDK is retained at
`vendor/Waters/Waters_MassLynxSDK_EULA.txt`.

Users must obtain their own licensed SDK and set `MASSLYNX_RAW_DLL` to the full
path of `MassLynxRaw.dll`.

## Agilent MassHunter Data Access SDK

Agilent support uses the proprietary MassHunter Data Access .NET assemblies. Those
assemblies are **not included in wheels or source distributions**. Users must obtain
and license them directly from Agilent, then set `AGILENT_DA_SDK_DIR` to their directory.

## Open-format dependencies

NumPy, pymzML, and pyteomics are installed as dependencies. Pythonnet is an
optional Thermo/Agilent/vendor dependency. Each remains governed by its respective license.
