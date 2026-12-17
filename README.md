# Training masks for PHerc. 500 P2

Exclude suspect surface geometry from an ink model’s loss while keeping the rest of a segment available for training. This CPU package includes **23 registered masks**, a Python reader and lossless PNG, TIFF and Zarr exports. Trying a tile requires no scan download.

The tool looks for a six-step bilinear pattern in the original mesh, projects it into the normalized mesh in 3D and checks the result against the public render. The patterns indicate possible interpolation. Historical edit labels are unavailable.

[Training guide](docs/training.md) · [Method and limitations](docs/method.md) · [Reproduce the study](docs/reproduce.md) · [Segment results](evidence/uniform.csv)

## Try two tiles

Use Python 3.11 or newer. Run from the repository root.

```console
python -m pip install .
pherc-masks list
pherc-masks tile 20250611132918 retained.tif --xywh 1280 5760 128 128
pherc-masks tile 20250611132918 excluded.png --xywh 1152 5376 128 128
```

The first crop retains 16,384 pixels and the second retains zero. The coordinates are level-zero **x, y, width, height**. Files encode eligible locations as 255 and excluded locations as 0. Never convert exclusions into negative ink labels.

Use volume `20250528085330` at **4.317 µm**, level 0. Other grids need independent registration. This package cannot identify a different scan from its dimensions alone.

```python
import numpy as np
from pherc_masks import TrainingMask

mask = TrainingMask.open("20250611132918", mode="coverage")
mask.check_render((61, 10900, 7060))
valid = np.ones((128, 128), dtype=bool)  # Replace with the annotation validity map.
use = mask.supervision(1280, 5760, valid)
print(use.shape, int(use.sum()))  # (128, 128) 16384
```

For an entire render, install the Zarr extra and export a compressed YX array.

```console
python -m pip install ".[zarr]"
pherc-masks zarr 20250611132918 selection.zarr --mode coverage
```

## Which mode should I use?

**Coverage** requires all four corners of a render face to be matched and free of the interpolation signature. **Strict**, the default, additionally requires one node of clearance around every corner. Both reject extrapolated edge strips.

| Training selection | Usable profiles kept | Average CT contrast | Segments above unfiltered mean |
| --- | ---: | ---: | ---: |
| All usable profiles | 4,330,430 (100%) | 31.63 | Reference |
| Random, matched to strict counts per segment | 1,923,200 (44.4%) | 31.62 | See [table](evidence/uniform.csv) |
| Coverage | 2,225,136 (51.4%) | 35.25 | 22 / 23 |
| Strict | 1,923,200 (44.4%) | 35.34 | 20 / 23 |

**Coverage kept 301,936 additional profiles** at a cost of 0.09 intensity units relative to strict in this sample. Start there when labels are scarce. Use strict to test a wider clearance around uncertain geometry. Keep unfiltered inference available for comparison.

We selected 276 new tile coordinates using mesh support alone and scored the 266 available public CT chunks. The comparison excludes all-zero profiles and gives each segment equal weight. The strict mean rose 11.7% relative to all usable profiles. **This is a surface contrast result. An improvement in ink recognition remains untested.**

![Per-segment changes for all 23 segments, with three negative results](figures/contrast.svg)

## Does it affect learning?

A small three-way classifier learned to recognize artificial shifts of five slices in real CT profiles. Four test folds separated training and test tiles along physical Z, with an additional 128-voxel gap. All methods used the same test profiles.

| Selection for training | Accuracy on all 266 held-out tiles |
| --- | ---: |
| All profiles | 48.87% |
| Matched random profiles | 48.86% |
| Highest centered CT contrast | 48.43% |
| Coverage, subsampled | 48.94% |
| Strict | 49.00% |

The strict advantage over matched random sampling was only **0.15 percentage points** before rounding. The experiment demonstrates how to use the masks with a fixed training budget. Its target is a synthetic displacement. There are no ink labels in this comparison. [Fold sizes](evidence/offset-folds.csv) · [Per-tile scores](evidence/offset-tiles.csv) · [Training code](study/offsets.py)

## What do the selections look like?

These are real CT crops. The upper square shows the center plane. The strip beneath shows the depth section through the middle row. The left member has an interpolation signature. The right member passes strict selection. All panels use the same brightness scale.

![Three pairs of CT crops with flagged samples on the left and retained samples on the right](figures/profiles.png)

This separate, deliberately paired experiment compares pure regions. Across 81 complete pairs, mean tile contrast was **24.54 retained versus 9.07 flagged**. Two of 23 segments went in the opposite direction, including the segment in the middle row. Eleven missing flagged chunks were excluded without replacement. The paired and uniform experiments use different sampling and aggregation rules. [Pair results](evidence/pairs.csv) · [Missing chunks](evidence/excluded.json)

## Validation and reuse

- All 23 normalized XYZ grids matched the published 4.317 µm meshes. The reader verifies the mask digest and registration metadata on first load.
- The detector matched 24,232 of 58,665 complete interiors, zero of 55,297 shifted interiors, and zero of 2,983 comparison interiors. It recovered 1,419 controlled replacements.
- The [offline test suite](tests) covers both selection modes, sparse surfaces, competing sheets, corrupt files, tile boundaries, sampling plans and a complete Zarr round trip.
- The [reproduction guide](docs/reproduce.md) includes the 746 pinned public objects and an offline path for an existing cache.

Code and original documentation are [MIT licensed](LICENSE). The [Vesuvius Challenge source data](https://scrollprize.org/data_browser/PHerc0500P2), derived masks, CT results and figures carry [CC BY-NC 4.0 terms](DATA-LICENSE.md). The implementation, experiments and documentation were prepared with AI assistance. No word reading or historical edit attribution is claimed.
