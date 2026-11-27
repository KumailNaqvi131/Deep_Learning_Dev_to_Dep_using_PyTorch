# Chapter 10: Combining data sources into a unified dataset

Step 1 of the project plan: turn raw CT files and two messy CSV files into a PyTorch `Dataset` of fixed-size, centred candidate crops.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | `getCandidateInfoList`: merging `candidates.csv` and `annotations.csv`, fuzzy centre matching, `CandidateInfoTuple`, sorting | 10.2 | `01_parse_annotations.py` |
| 2 | The `Ct` class, reading `.mhd`/`.raw`, Hounsfield units and clipping | 10.3 | `02_load_ct_hounsfield_units.py` |
| 3 | Patient coordinates (XYZ, mm) vs array coordinates (IRC, voxels), `xyz2irc`/`irc2xyz`, `getRawCandidate` | 10.4 | `03_patient_coordinates.py` |
| 4 | `LunaDataset`: caching, `__getitem__`, train/validation split, rendering samples | 10.5 | `04_luna_dataset.py` |

The scripts build on each other. `03` and `04` import the functions written in `01` and `03`. The final version of this code, with the additions from Chapters 12-14, is in [`common/luna_dsets.py`](../common/luna_dsets.py).

## Run

```bash
cd Chapter_10_Unified_Dataset
python 01_parse_annotations.py
python 02_load_ct_hounsfield_units.py
python 03_patient_coordinates.py
python 04_luna_dataset.py
```

Images of the crops are saved to `outputs/`.

## Changes from the book
- `SimpleITK` is optional. `common/luna_util.read_mhd` uses it when installed and otherwise falls back to a small NumPy reader for uncompressed `.mhd` files.
- The book caches crops on disk with `diskcache` because real CTs are hundreds of MB. The synthetic CTs are small, so whole CTs are cached in memory with `functools.lru_cache`.
- Paths come from `LUNA_DIR` (default `data/luna`) instead of `data-unversioned/part2/luna`.

## Key takeaways
- Isolate data cleaning (`getCandidateInfoList`) from training code.
- Know your units: clip HU to -1000..1000, and convert millimetres to voxels with the scan's metadata.
- Voxels are usually not cubes (about 0.8 × 0.8 × 2.5 mm), so 3D crops look squashed along the index axis.
- A `Dataset` only needs `__len__` and `__getitem__`, which returns tensors.
