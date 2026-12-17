# Incorporate the masks in a training loader

[Project overview](../README.md) · [Geometry](method.md) · [Reproduction](reproduce.md)

## Match the coordinates first

Use the exact PHerc. 500 P2 surface volume for a listed segment. The archive uses volume **20250528085330**, pitch **4.317 µm**, level **0**, and array order **Z, Y, X**. `pherc-masks list` prints widths and heights. `TrainingMask.open` takes a 14-digit segment key as a string, such as `"20250611132918"`. Keep this key with the original data through preprocessing.

- `tile(x, y, width, height)` returns a new Boolean YX array. Coordinates start at zero in the upper left. The right and bottom bounds are exclusive.
- `supervision(x, y, label_valid)` takes a two-dimensional Boolean annotation-validity mask for that window. A negative ink annotation can be valid. Missing annotations must be false.
- `check_render(shape, xyz_sha256=...)` checks the expected ZYX dimensions and, if supplied, the mesh digest. The digest is SHA-256 of the C-contiguous H × W × 3 array of XYZ, stored as little-endian float32. A dimension match alone cannot distinguish two same-sized surfaces.
- `eligible_pixels` counts selected pixels on the full canvas before considering the annotation map or missing CT data.

The reader caches compact face arrays per process. It expands only the requested crop. A 128 × 128 crop occupies 16 KiB as a Boolean array. Call `open` once per segment or let the in-process cache handle repeated requests.

## Apply a loss in NumPy

This example exercises both a retained and a fully excluded patch. The loss values and validity map are illustrative. Replace them with real unreduced losses and the loader’s validity array.

```python
import numpy as np
from pherc_masks import TrainingMask

selection = TrainingMask.open("20250611132918", mode="strict")

def reduce_tile(loss_yx, annotated, x, y):
    if loss_yx.shape != annotated.shape:
        raise ValueError("Loss and annotation validity must align")
    use = selection.supervision(x, y, annotated)
    if not use.any():
        return None
    return float(loss_yx[use].mean())

valid = np.ones((128, 128), dtype=bool)
valid[:8] = False
loss = np.ones((128, 128), dtype=np.float32)
assert reduce_tile(loss, valid, 1280, 5760) == 1.0
assert reduce_tile(loss, valid, 1152, 5376) is None
```

## Apply a loss in PyTorch

The optional example assumes one binary segmentation sample with 2D logits, targets and validity, all on the same device. PyTorch is supplied by the training project. Select valid targets before computing the loss so ignored NaNs cannot enter the gradient.

```python
import torch
import torch.nn.functional as F
from pherc_masks import TrainingMask

def masked_bce(logits, targets, annotated, segment, x, y):
    if logits.ndim != 2 or logits.shape != targets.shape or logits.shape != annotated.shape:
        raise ValueError("Expected matching two-dimensional YX tensors")
    if annotated.dtype != torch.bool:
        raise TypeError("Use the Boolean annotation-validity map")
    h, w = logits.shape
    chosen = TrainingMask.open(segment, mode="coverage").tile(x, y, w, h)
    use = annotated & torch.as_tensor(chosen, device=logits.device)
    if not use.any():
        return None
    return F.binary_cross_entropy_with_logits(logits[use], targets[use].to(logits.dtype))
```

For pixel-weighted batches, accumulate the selected loss sums and counts across samples and divide once. Skip batches with no eligible annotations. Crop all masks on the native grid before augmentation. Apply identical rotations, flips and nearest-neighbor label transforms to the selection. A margin of one mesh node cannot shield an entire large receptive field.

## Export a reusable mask

```console
pherc-masks tile 20250611132918 crop.tif --xywh 1280 5760 128 128 --mode coverage
pherc-masks zarr 20250611132918 training.zarr --chunk 512 --mode strict
```

The Zarr export is a single two-dimensional, chunked Zarr v2 array. It contains unsigned bytes, sparse zeros and Zlib-compressed chunks. Its attributes include the segment, source volume, grid, level, mode and XYZ digest. The PNG and TIFF commands export a lossless crop. All three reject existing output paths.

```python
import zarr
from pherc_masks import TrainingMask

array = zarr.open_array("training.zarr", mode="r")
selection = TrainingMask.open(array.attrs["segment"], mode=array.attrs["mode"])
selection.check_render((61, *array.shape), xyz_sha256=array.attrs["sha256_xyz"])
assert (array[5760:5888, 1280:1408] == 255).all()
```

## Run a fair comparison

Keep the data split fixed in physical coordinates. Segments can overlap, so a random split by segment ID can leak tissue between sets. Compare ordinary sampling with a per-segment random subset at the same supervision budget as each mask. Track the number of retained labels, class balance, missing data and test coverage. Evaluate on the full test set, including the areas the selector would exclude. Report ink precision and recall only against independent ink annotations.

The package supplies both modes for this experiment. The [offset demonstration](../study/offsets.py) illustrates the split and count matching using synthetic offsets. It does not establish either mode as the best choice for ink training.
