# 3DGS-Decimate

A Python implementation of radius-based spatial thinning and merging for 3D Gaussian Splatting (3DGS) data. Reduces Gaussian count while preserving visual quality through intelligent weighted merging.

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

## Features

- **Radius-based spatial thinning** — Merge nearby Gaussians using spatial distance constraints
- **Hash grid acceleration** — O(N log N) time complexity, suitable for million-scale datasets
- **Quality-preserving merges** — Weighted aggregation of position, color, opacity, scale, and rotation
- **Similarity filtering** — Only merge Gaussians with similar appearance (color/orientation)
- **Importance protection** — Preserve the most visually important Gaussians
- **Numerically stable** — No covariance decomposition or KL-divergence computation

## Installation

```bash
pip install numpy plyfile
```

Or using the requirements file:

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Basic usage (50% reduction typical)
python decimate.py input.ply output.ply --radius 0.01

# High quality preset
python decimate.py input.ply output.ply -r 0.005 -s 0.7 -m 4 -p 15 -v

# Aggressive compression
python decimate.py input.ply output.ply -r 0.02 -s 0.3 -m 12 -p 5
```

## Parameters

| Flag | Name | Default | Description |
|------|------|---------|-------------|
| `-r` | `--radius` | 0.01 | Minimum spatial separation. Larger = more aggressive merging |
| `-k` | `--scale-bound` | 2.0 | Scale inflation limit. Lower = less blurring |
| `-s` | `--similarity` | 0.5 | Similarity threshold (0-1). Higher = only merge very similar Gaussians |
| `-m` | `--max-merge` | 8 | Max Gaussians merged at once. Lower = finer detail preservation |
| `-p` | `--protect` | 10.0 | Protect top N% important Gaussians from merging |
| `-v` | `--verbose` | false | Print detailed progress |
| `-q` | `--quiet` | false | Suppress all output |

### Parameter Tuning Guide

**For higher quality (less compression):**
- Decrease radius (`-r 0.003`)
- Increase similarity threshold (`-s 0.7` or higher)
- Decrease max merge count (`-m 4`)
- Increase protection (`-p 15` or higher)

**For more compression (lower quality):**
- Increase radius (`-r 0.02`)
- Decrease similarity threshold (`-s 0.3`)
- Increase max merge count (`-m 12`)
- Decrease protection (`-p 5`)

## Algorithm

This implementation follows the radius-based spatial thinning scheme:

### Core Pipeline

1. **Importance Sorting** — Rank Gaussians by `opacity × scale` to prioritize high-contribution primitives
2. **Spatial Hash Grid** — Partition space into cells of size `r` for O(1) neighbor lookups
3. **Radius Query** — Search 3×3×3 neighboring cells for candidates within distance `r`
4. **Similarity Filter** — Only merge Gaussians with similar color and orientation
5. **Weighted Merge** — Aggregate parameters using opacity-weighted formulas
6. **Scale Constraint** — Enforce upper bounds to prevent inflation

### Merge Formulas

**Position** (weighted centroid):
```
x_new = Σ(wᵢ · xᵢ) / Σ(wᵢ)
```

**Color/SH Features** (weighted average):
```
f_new = Σ(wᵢ · fᵢ) / Σ(wᵢ)
```

**Opacity** (cumulative occlusion):
```
α_new = 1 - ∏(1 - αᵢ)
```

**Scale** (variance-based with upper bound):
```
σ²_new = σ²_position + σ²_original
σ_new = min(√σ²_new, k · weighted_avg_scale)
```

**Rotation** (hemisphere-aligned quaternion average):
```
q_new = normalize(Σ(wᵢ · align(qᵢ, q_ref)))
```

Where weights `wᵢ = αᵢ` (opacity).

## Complexity

| Operation | Time | Space |
|-----------|------|-------|
| Sorting | O(N log N) | O(N) |
| Hash grid | O(N) | O(N) |
| Merging | O(N) | O(N) |
| **Total** | **O(N log N)** | **O(N)** |

Tested on datasets up to 5M Gaussians.

## File Format

Supports standard 3DGS PLY format with:
- Position: `x, y, z`
- Color: `f_dc_0, f_dc_1, f_dc_2`
- Spherical harmonics: `f_rest_0, ..., f_rest_N`
- Opacity: `opacity` (logit space)
- Scale: `scale_0, scale_1, scale_2` (log space)
- Rotation: `rot_0, rot_1, rot_2, rot_3` (quaternion wxyz)

## Example Output

```
$ python decimate.py scene.ply output.ply -r 0.008 -s 0.6 -m 6 -p 10 -v

Loading scene.ply...
Loaded in 0.55s
SH coefficients: 45
Input: 851,722 Gaussians
Radius threshold: 0.008
Similarity threshold: 0.6
Max merge count: 6
Protecting top 10.0% important Gaussians
Importance sorting: 0.05s
Protected Gaussians: 85,172
Hash grid construction: 0.42s
Thinning & merging: 8.31s
Merged 412,847 Gaussians into neighbors
Rejected 89,423 merges due to low similarity
Output: 438,875 Gaussians (48.5% reduction)
Saving output.ply...
Done: 851,722 -> 438,875 Gaussians (48.5% reduction)
Total time: 9.84s
```

## Python API

```python
from decimate import load_ply, save_ply, decimate_gaussians

# Load
data = load_ply("input.ply")

# Decimate
result = decimate_gaussians(
    data,
    radius=0.01,
    scale_bound_factor=2.0,
    similarity_threshold=0.5,
    max_merge_count=8,
    protect_top_percent=10.0,
    verbose=True
)

# Save
save_ply("output.ply", result)
```

## Use Cases

- **Storage compression** — Reduce PLY file sizes for distribution
- **Preprocessing** — Prepare large scenes for web viewers
- **LOD generation** — Create level-of-detail hierarchies by increasing radius progressively
- **Memory optimization** — Fit large scenes into GPU memory

## References

Based on the algorithm described in [dvt3d/3dgs-decimate](https://github.com/dvt3d/3dgs-decimate).

## License

MIT License
