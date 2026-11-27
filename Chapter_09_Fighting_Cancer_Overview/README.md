# Chapter 9: Using PyTorch to fight cancer

Part 2 of the book is one large project: finding lung nodules in CT scans and deciding whether they are malignant. This chapter introduces the medical problem, CT scans, the five-step plan and the LUNA dataset. It contains no model code.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | What a CT scan is: voxels, Hounsfield units, non-cubic voxels, how small nodules are, the 5-step plan | 9.1-9.4.2 | `01_ct_scan_basics.py` |
| 2 | The LUNA data: subsets, `.mhd`/`.raw` files, `candidates.csv`, `annotations.csv`, class imbalance | 9.4.3-9.4.4 | `02_luna_dataset_overview.py` |

## The data used in Part 2

The real LUNA 2016 data is about 120 GB. To keep everything runnable on a laptop, the first Part 2 script you run generates a **synthetic LUNA look-alike** in `data/luna/`: 30 CT scans (about 100 MB), about 100 nodules and about 12,000 candidates. It uses the same file formats and CSV columns as the real data. The scans contain a body, two lungs, a spine, blood vessels and nodules (lumpy malignant ones, smooth or calcified benign ones). As in LUNA, negatives outnumber nodules about 100 to 1, and candidate centres don't exactly match annotation centres.

To use the **real data**:
1. Download `subset0.zip` … `subset9.zip`, `candidates.csv` and `annotations.csv` from https://luna16.grand-challenge.org (one subset is enough to try the code).
2. Unzip everything into one folder, for example `/data/luna/subset0/...`.
3. `export LUNA_DIR=/data/luna`
4. For Chapter 14's malignancy model, also put `annotations_with_malignancy.csv` from the book's repository (`data/part2/luna/`) into that folder.

Real CTs are 100-500 MB each, so increase the training epochs and expect long runs. The book trains for hours.

## Run

```bash
cd Chapter_09_Fighting_Cancer_Overview
python 01_ct_scan_basics.py
python 02_luna_dataset_overview.py
```

## Key takeaways
- A nodule takes up about 0.01% of the voxels in a scan. Feeding whole CTs to a network won't work, so the problem is split into steps.
- The five steps: data loading → segmentation → grouping → nodule classification → malignancy diagnosis.
- Know your data: HU values, voxel sizes, class imbalance. Each one affects the code in the next chapters.
