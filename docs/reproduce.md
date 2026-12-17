# Reproduction guide

[Project overview](../README.md) · [Training guide](training.md) · [Method](method.md)

## Quick offline checks

From the source root in a fresh Python environment, install the package and study dependencies. Tests do not need the external scan files or a GPU.

```console
python -m pip install ".[study,zarr]"
python -m unittest discover -s tests -v
python -m study.benchmark
```

The release was checked on Windows with Python 3.12, NumPy 2.5.5, Pillow 13.0.0, SciPy 1.18.1, Zarr 2.18.7 and numcodecs 0.15.2. The deployment package needs only NumPy and Pillow for cropped masks. The study modules run from the source checkout.

The benchmark compares the default reader against a reference that reopens the node TIFF and recomputes four-corner validity for every crop. It first requires pixel equality at all 276 planned locations, then times five warm passes. A development run measured 222.31 ms per reference pass and 10.25 ms per cached pass. This isolates repeated mask access. Disk caches, processors and training loaders will affect throughput.

## Rebuild from the public archive

The [input manifest](../evidence/inputs.json) covers 746 objects totaling 585,982,181 bytes. The fetcher checks sizes and SHA-256, reuses matching files and stops on changed data. Existing output folders are rejected by the rebuild command. The other study commands write the named result tables inside the output folder.

```console
python -m study.inputs raw --fetch
python -m study.inputs raw
python -m study.rebuild raw reproduced
python -m study.paired raw reproduced
python -m study.uniform raw reproduced
python -m study.offsets raw reproduced
python -m study.compare reproduced
```

For offline reproduction, point all commands at a populated cache and omit the first line. The historical missing chunks are recorded in [paired exclusions](../evidence/excluded.json) and [uniform exclusions](../evidence/uniform-missing.json). Missing chunks remain excluded even if the public store subsequently adds them. An unexpected missing pinned file fails verification.

- `rebuild` repeats the geometry analysis, injection tests and mesh registration. It checks all 69 decoded TIFF arrays and all 23 registration records against the packaged data. TIFF compression can vary across library versions.
- `paired` and `uniform` regenerate the two tile plans from geometry and compare them with the saved coordinates before scoring. Both use the verified masks. Zarr chunk coordinates in the tables are in units of 128 pixels.
- `offsets` fits twenty small classifiers across four spatial folds and saves coefficients, fold sizes and per-tile results. Random draws use a fixed seed. No pretrained model or external labels are needed.
- `compare` checks the tables and summaries against the shipped results with floating-point tolerance. The [plot script](../study/chart.py) regenerates the chart from the shipped uniform table.

## Audit trail

| Experiment | Selection and design | Results |
| --- | --- | --- |
| Geometry | [Detector](../study/geometry.py) · [Registration](../study/rebuild.py) | [All segments](../evidence/results.csv) · [Controls](../evidence/control.csv) · [Insertions](../evidence/injections.json) |
| Paired CT | [Protocol](../evidence/protocol.txt) · [Coordinates](../evidence/pairs.json) | [Summary](../evidence/summary.json) · [Pairs](../evidence/pairs.csv) · [Segments](../evidence/contrast.csv) |
| Uniform CT | [Protocol](../evidence/uniform-protocol.txt) · [Coordinates](../evidence/uniform.json) | [Summary](../evidence/uniform-summary.json) · [Segments](../evidence/uniform.csv) |
| Offset classification | [Protocol](../evidence/offset-protocol.txt) · [Folds](../evidence/offset-folds.csv) | [Per tile](../evidence/offset-tiles.csv) · [Summary](../evidence/offset-summary.csv) · [Coefficients](../evidence/offset-coefficients.json) |

The CT examples in the README use the first complete pair in each of segments `20250611132918`, `20250716055228` and `20250716055236`. The upper image is depth 30 and the strip is row 64 over all depths. For display, subtract 25, multiply by 1.85 and clamp to the byte range. All measurements use the original 8-bit values.

## Inspect another compatible TIFXYZ pair

```console
python -m study.geometry path/to/original.tifxyz path/to/normalized.tifxyz new_masks
```

Each folder must contain single-channel `x.tif`, `y.tif` and `z.tif` in the same physical frame. Use only the matching six-step family. The script rejects weak or nonspecific signatures and writes node grids for inspection. It cannot certify an arbitrary render. Establish XYZ equality, pitch and canvas geometry separately before using a new grid for training.
