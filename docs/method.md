# Inferring interpolation on PHerc. 500 P2

[Overview](../README.md) · [Training use](training.md) · [Reproduction](reproduce.md)

## The question

A surface render follows a reconstructed mesh through the scan. Where geometry was interpolated across a gap, the plane labeled as the papyrus surface can pass through a different structure. A learner can then see the wrong CT context for a valid annotation. Can we recognize some of these places from the archived coordinates and decline to supervise them?

The implementation addresses a specific family of 23 segments with names ending in `inp_hr`. The [June 2025 surface helper](https://github.com/ScrollPrize/villa/blob/8f394126553fe31014d24ab21880f3110bb43d18/volume-cartographer/core/src/SurfaceHelpers.cpp#L2176-L2197) contains a bilinear fallback. The [output naming logic](https://github.com/ScrollPrize/villa/blob/8f394126553fe31014d24ab21880f3110bb43d18/volume-cartographer/core/src/SurfaceHelpers.cpp#L2371-L2383) associates this family with interpolation. Two comparison meshes record a step of six. The archived XYZ grids show six-node periodicity. These facts motivate the test. They do not identify the exact settings or binary used to generate each mesh.

## 1. Detect the signature

We divide the original TIFXYZ grid into cells at phase (0, 0) and stride six. The central 5 × 5 samples are separated from shared grid edges. Every XYZ component must be finite and nonnegative.

For each interior, let `P(i,j)` be the position vector at row `i`, column `j`, with indices 0 through 4. Bilinear interpolation of the four interior corners predicts the other 21 samples. A match requires both of these inequalities.

- The maximum Euclidean distance from the bilinear prediction is at most **0.004 source voxels**.
- The largest norm of the second difference `P(i+1,j) − 2P(i,j) + P(i−1,j)`, including the analogous column direction, is at most **0.004 source voxels**.

The threshold was selected after examining examples. At tolerances 0.002, 0.004 and 0.008, the counts were 19,199, 24,232 and 24,232. The phase-shift control moves the grid three nodes along both axes. Synthetic insertions replace selected comparison interiors using four coarse-grid corners and float32 rounding.

| Control | Matches | Eligible |
| --- | ---: | ---: |
| Original grid | 24,232 | 58,665 |
| Shifted grid | 0 | 55,297 |
| Two meshes without the suffix | 0 | 2,983 |
| Known inserted patches recovered | 1,419 | 1,419 |

A planar patch or other resampling operation can match this pattern. A later edit can erase the signature. The controls test a specific mathematical pattern and cannot estimate real historical precision or recall.

## 2. Transfer labels between meshes

Source nodes on the boundary of a matching coarse cell receive the same flag. Missing nodes stay invalid. Complete unflagged nodes touching incomplete support are marked uncertain.

For every valid target vertex, a KD-tree locates the nearest source node and up to seven neighbors. A nonlocal neighbor more than two rows or columns away and within four voxels of the best distance causes abstention. The code checks the four faces adjacent to the nearest node, tests both triangle diagonals, rejects degenerate triangles and requires the projection to fall within the triangle to barycentric tolerance 0.001.

The nearest vertex must be within 22 source voxels and the projection residual at most 0.5 voxels. A face with a flagged corner is flagged. A clear face needs four clear corners. Other valid faces remain uncertain.

| TIFF code | Interpretation |
| ---: | --- |
| 0 | Missing or invalid XYZ |
| 1 | Supported, no detected signature |
| 2 | Signature or shared boundary |
| 3 | Incomplete, ambiguous or unmapped |

Of 2,269,494 valid normalized nodes, 2,215,432 passed the correspondence checks. The mapped signature class covers 1,023,789 nodes. The strict mask retains 964,581 nodes after a one-node erosion. The outer image border counts as excluded.

## 3. Select render pixels

The release checks the normalized XYZ values against each public 4.317 µm mesh, the native canvas and the 0.05 scale declared by the normalized TIFXYZ. At one mesh interval per 20 pixels, pixel `(x,y)` is assigned to the face starting at column `x // 20` and row `y // 20`. Four nodes must be eligible. The last 20-pixel strip on the bottom and right has no complete bounding face and stays off.

Across 23 canvases the strict selection contains 884,076 faces, or 353,630,400 pixels. Coverage contains 1,045,177 faces, or 418,070,800 pixels. These are counts in render space. They may include repeated physical tissue, empty CT samples or unlabeled areas. Users must intersect with their own valid-data masks.

## 4. Compare selections on CT

**Paired comparison.** Choose up to four flagged 128 × 128 tiles per segment with one node of clearance. Enforce a minimum six-tile spacing between flagged centers and pair each with the nearest unused strict tile within 15 tile widths. The score is the absolute difference between the tile-wide means over planes 25–29 and 31–35, with plane 30 at the center. All plane numbers start at zero. Eleven flagged tiles were missing, leaving 81 complete pairs. The median segment gain was 15.70. The two reversals were `20250716055228` and `20250716055229`. Restricting to the 75 pairs with nonzero data somewhere in every profile gave 24.31 versus 9.73. The sign statistic is descriptive because physical regions can overlap.

**Uniform comparison.** Select 12 tiles per segment without replacement using valid node support. Exclude the previous pair locations and the eight neighboring tiles around each. No CT values or distinctions among valid node classes enter selection. Ten of 276 chunks were unavailable and were omitted. For each usable profile, take the absolute difference between its two five-plane means before averaging. Give every segment the same weight. The all-profile mean is also the expected value for a uniformly random subset of fixed size within each segment. One such random draw is reported as a second check.

Strict selection reduced contrast on `20250611153347`, `20250611161415` and `20250716055232`. The largest decrease was 2.53 levels. The complete [segment table](../evidence/uniform.csv) uses the term `relaxed` for coverage and `selected` for strict. The paired and uniform statistics differ in how they aggregate profiles.

**Learning demonstration.** Sample every fourth profile along each tile axis, beginning at offset two. Use the three windows centered on depth 25, 30 and 35 to classify artificial displacements. Each example is a standardized 21-value profile. Solve ridge regression on one-hot labels. Fit each arm separately. Restrict the random, coverage and highest-contrast arms to the strict training count per segment. Evaluate every method on all usable sampled test profiles. Equal weighting of the 266 test tiles limits the influence of any single tile. Each fold excludes training tiles whose supporting Z interval comes within 128 source voxels of the test interval. [Fold boundaries and sample counts](../evidence/offset-folds.csv) are provided.

The offset experiment was designed after the contrast study. The classifier learns a synthetic shift relative to the nominal render center. It cannot verify the true papyrus surface. None of these experiments establishes ink accuracy, legibility, novelty of a reading or transfer to another scroll.
