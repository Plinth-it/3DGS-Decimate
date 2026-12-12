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

For faster `--auto` estimates, optionally run `pip install scipy`. The estimator
builds one nearest-neighbor index for large samples when SciPy is installed.
Small jobs can avoid loading SciPy by scanning the cloud in NumPy chunks.
The NumPy path also works without SciPy. Both use the same deterministic sample.
Automatic estimation requires at least two points and a positive median
nearest-neighbor distance. For a cloud dominated by duplicate positions,
choose a positive manual `--radius` in scene units.

## Quick Start

```bash
# Auto-detect radius (recommended for unknown scenes)
python decimate.py input.ply output.ply --auto

# Manual radius for fine-tuning
python decimate.py input.ply output.ply --radius 0.01

# High quality preset
python decimate.py input.ply output.ply -r 0.005 -s 0.7 -m 4 -p 15 -v

# Aggressive compression
python decimate.py input.ply output.ply -r 0.02 -s 0.3 -m 12 -p 5
```

## Parameters

| Flag | Name | Default | Description |
|------|------|---------|-------------|
| `-a` | `--auto` | false | Auto-detect radius based on scene scale (recommended) |
| | `--auto-factor` | 2.0 | Multiplier for auto-radius. Higher = more aggressive |
| `-r` | `--radius` | 0.01 | Manual radius threshold. Larger = more aggressive merging |
| `-k` | `--scale-bound` | 2.0 | Scale inflation limit. Lower = less blurring |
| `-s` | `--similarity` | 0.5 | Similarity threshold (0-1). Higher = only merge very similar Gaussians |
| `-m` | `--max-merge` | 8 | Max Gaussians merged at once. Lower = finer detail preservation |
| `-p` | `--protect` | 10.0 | Protect top N% important Gaussians from merging |
| `-v` | `--verbose` | false | Print detailed progress |
| `-q` | `--quiet` | false | Suppress all output |

### Scene Scale and Auto-Radius

Different 3DGS scenes can have vastly different coordinate scales:

| Scene Type | Typical Bounding Box | Median NN Distance | Suggested Radius |
|------------|---------------------|-------------------|------------------|
| Single object (normalized) | ~1-3 units | ~0.002 | 0.005–0.01 |
| Room-scale scene | ~10-50 units | ~0.01-0.05 | 0.02–0.1 |
| Large outdoor scene | ~100-500 units | ~0.05-0.2 | 0.1–0.4 |

**The `--auto` flag** samples your point cloud and estimates an appropriate radius automatically:

```bash
# Let the tool figure out the right radius
python decimate.py large_scene.ply output.ply --auto -v

# Output shows:
# Auto-radius estimation (sample of 1000):
#   Nearest neighbor distances: min=0.003, median=0.061, max=2.58
#   Auto radius (2.0x median): 0.122
```

**When to use `--auto`:**
- Working with scenes of unknown scale
- Processing scenes from different sources
- Large outdoor captures (drone, street-level)

**When to use manual `--radius`:**
- Fine-tuning after initial auto run
- Consistent pipeline with known scene scales
- Normalized single-object captures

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
$ python decimate.py large_scene.ply output.ply --auto -v

Loading large_scene.ply...
Loaded in 2.54s
SH coefficients: 45
Auto-radius estimation (sample of 1000):
  Nearest neighbor distances: min=0.002744, median=0.061070, max=2.582474
  Auto radius (2.0x median): 0.122140
Auto-detected radius: 0.122140
Input: 2,999,931 Gaussians
Radius threshold: 0.122
Similarity threshold: 0.5
Max merge count: 8
Protecting top 10.0% important Gaussians
Importance sorting: 0.22s
Protected Gaussians: 299,993
Hash grid construction: 2.24s
Thinning & merging: 75.67s
Merged 1,020,468 Gaussians into neighbors
Rejected 2,864,233 merges due to low similarity
Output: 1,979,463 Gaussians (34.0% reduction)
Saving output.ply...
Done: 2,999,931 -> 1,979,463 Gaussians (34.0% reduction)
Total time: 108.94s
```

## Python API

```python
from decimate import load_ply, save_ply, decimate_gaussians, estimate_auto_radius

# Load
data = load_ply("input.ply")

# Option 1: Auto-detect radius (recommended for unknown scenes)
radius = estimate_auto_radius(data['positions'], multiplier=2.0, verbose=True)

# Option 2: Manual radius
# radius = 0.01

# Decimate
result = decimate_gaussians(
    data,
    radius=radius,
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
