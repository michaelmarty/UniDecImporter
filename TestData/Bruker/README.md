# Bruker test data

Unmodified `analysis.*` files from four public MassIVE datasets, released under
CC0 1.0 Universal (public domain). Method folders and other files in the original `.d`
folders are omitted; the readers only use `analysis.*` (plus `Calibrator.ami` for BAF).

| Folder | Source | Instrument | Data |
|---|---|---|---|
| `PEG8000_0.1_P1-D-3_1_8202.d` | [MSV000102755](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000102755), "CCS analysis of PEG standards with timsTOF Pro 2", `raw/Harsha_PEG/` | timsTOF Pro 2 | TDF (TIMS), LC-PASEF, 1,258 frames (MS1 and MS2), 5 min, positive |
| `Ecoli_K12_DHB_neg_0_F2_MS.d` | [MSV000101488](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000101488), "2025_LipidA_Vfischeri_Vcholerae_Ecoli", `raw/20250710_LipidA/` | timsTOF fleX | TSF, MALDI, one MS1 frame, negative |
| `20250731_MS2_1310_Ecoli_MeOH_DCM_DHB_0_D10_MSMS1310.7544.d` | MSV000101488, `raw/20250731_LipidA_DHB/` | timsTOF fleX | TSF, MALDI, one MS2 frame (precursor m/z 1310.75), positive |
| `AMPK_Native_MS1_R2.d` | [MSV000097430](https://massive.ucsd.edu/ProteoSAFe/dataset.jsp?accession=MSV000097430), "Structural Heterogeneity of Proteoform-Ligand Complexes in AMP-Activated Protein Kinase", `raw/NativeTDMS/MS1/` | solariX XR FTICR | BAF, native MS1 of the AMPK heterotrimer, one averaged spectrum (m/z 200-10000), positive. Needs Bruker's baf2sql library. |
