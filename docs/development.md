# Development

Clone the repository and install an editable environment:

```shell
git clone https://github.com/michaelmarty/UniDecImporter.git
cd UniDecImporter
python -m pip install -e ".[test]"
python -m pytest
```

On a licensed Windows vendor-reader workstation, install
`python -m pip install -e ".[test,vendor]"` before running the vendor-marked tests.

The tests are grouped as follows:

- unmarked tests cover numerical helpers, factory dispatch, batch parsing, error paths,
  and generated small files;
- `integration` tests read the full bundled data from every open format;
- open-format tests run on x86-64 and ARM64, including native Linux and Windows ARM64
  runners;
- `vendor` tests require Windows x86-64; Waters and Agilent also require a locally
  licensed SDK;
- `local_data` tests read real acquisitions kept outside the repository and skip unless
  their environment variable is set. `UNIDEC_BRUKER_TSF` points to a Bruker TSF `.d`
  folder; the checks were written against `20240718_NISTmAb_5mgml_CE-MS_1.d` from the
  public MassIVE dataset MSV000098656:

  ```powershell
  $env:UNIDEC_BRUKER_TSF = "C:\path\to\20240718_NISTmAb_5mgml_CE-MS_1.d"
  python -m pytest -m local_data
  ```

Build strict documentation with:

```shell
python -m pip install -e ".[docs]"
python -m mkdocs build --strict
```

Build distributions with:

```shell
python -m pip install -e ".[release]"
python -m build
python -m twine check dist/*
```

The distribution includes only the four approved Thermo RawFileReader DLLs. It excludes
test data and all Waters and Agilent binaries. See `PUBLISHING.md` for the release
checklist.
