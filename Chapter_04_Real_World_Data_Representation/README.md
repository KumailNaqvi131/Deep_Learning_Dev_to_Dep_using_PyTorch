# Chapter 4: Real-world data representation using tensors

How to turn different kinds of data into tensors: photos, 3D CT scans, spreadsheets, time series and text.

## Topics and code

| # | Topic | Book section | File |
|---|-------|--------------|------|
| 1 | Images: loading, HWC→CHW with `permute`, batches, normalisation | 4.1 | `01_images.py` |
| 2 | Volumetric data: a CT scan as C×D×H×W | 4.2 | `02_volumetric_data.py` |
| 3 | Tabular data (wine quality): loading CSV, scores, one-hot with `scatter_`, normalising, finding thresholds | 4.3 | `03_tabular_wine_data.py` |
| 4 | Time series (bike sharing): `view` into days, N×C×L layout, one-hot weather, rescaling | 4.4 | `04_time_series_bike_sharing.py` |
| 5 | Text: one-hot characters and whole words | 4.5.1-4.5.3 | `05_text_one_hot.py` |
| 6 | Text embeddings, `nn.Embedding`, embeddings for any categorical data | 4.5.4-4.5.5 | `06_text_embeddings.py` |

## Data
Everything runs offline. Small files in the original formats are generated in `data/p1ch4/`:

| Book data | Default here | Use the real file |
|---|---|---|
| `bobby.jpg`, `image-cats/` | generated cartoon cats | `01_images.py --image-dir DIR` |
| DICOM CT volume | a synthetic CT (`.mhd`, same as Part 2) | `02_volumetric_data.py --dicom-dir DIR` (needs `imageio`, `pydicom`) |
| `winequality-white.csv` | synthetic, same columns and score distribution | `03_tabular_wine_data.py --csv FILE` |
| `hour-fixed.csv` | synthetic, same 17 columns, 730 days | `04_time_series_bike_sharing.py --csv FILE` |
| `1342-0.txt` (Pride and Prejudice) | a short public-domain excerpt | `05_text_one_hot.py --text FILE` |

Because the wine and bike data are synthetic, the numbers you get differ from the book's, but the code and the ideas are the same.

## Run

```bash
cd Chapter_04_Real_World_Data_Representation
python 01_images.py
python 02_volumetric_data.py
python 03_tabular_wine_data.py
python 04_time_series_bike_sharing.py
python 05_text_one_hot.py
python 06_text_embeddings.py
```

## Key takeaways
- PyTorch layouts: images N×C×H×W, volumes N×C×D×H×W, time series N×C×L.
- Use `scatter_` (or `F.one_hot`) for one-hot encoding. Integer labels go through `unsqueeze(1)` first.
- Normalise features to mean 0 and std 1 (or to a 0..1 range) before training.
- `view` reshapes for free when the memory layout allows it.
- Embeddings replace huge one-hot vectors with short learned vectors.
