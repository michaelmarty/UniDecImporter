# Licensing

UniDecImporter's Python code is BSD 3-Clause licensed. That license does not cover the
bundled Thermo RawFileReader assemblies.

Thermo RawFileReader, Waters MassLynx, and Agilent MassHunter Data Access are separate
proprietary products. The four Thermo RawFileReader assemblies are included in wheels and
source distributions under Thermo's separate license. Installing or using those bundled
assemblies constitutes acceptance of that license, including the prohibition on end-user
redistribution and the restriction on commercial exploitation without Thermo's prior
written consent. The authoritative license is packaged as
`UniDecImporter/Thermo/RawFileReaderLicense.doc`.

Waters and Agilent binaries remain excluded. Users must obtain them from their vendors
and comply with their licenses.

Sciex `.wiff` data are read through Sciex's proprietary Clearcore2 assemblies and the
BlaisWiff/WiffReaderCOM wrapper, which this project does not redistribute.

Bruker BAF data are read through Bruker's proprietary baf2sql library, which this project
does not redistribute. Users obtain it from Bruker or with ProteoWizard and comply with its
license.

Bruker timsTOF data are read without any Bruker software. TIMS (TDF) support uses the
MIT-licensed [tdfpy](https://pypi.org/project/tdfpy/) package, which is installed
separately through the `bruker` extra and is not bundled. The Bruker files in the
repository's `TestData/Bruker` come from public MassIVE datasets released under CC0 and
are not included in distributions.

The readable Thermo terms and complete third-party notices are documented in
[`THERMO_RAWFILEREADER_TERMS.md`](https://github.com/michaelmarty/UniDecImporter/blob/main/THERMO_RAWFILEREADER_TERMS.md)
and
[`THIRD_PARTY_NOTICES.md`](https://github.com/michaelmarty/UniDecImporter/blob/main/THIRD_PARTY_NOTICES.md).
