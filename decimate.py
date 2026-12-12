#!/usr/bin/env python3
"""
3DGS Decimate - Radius-based Spatial Thinning & Merge for 3D Gaussian Splatting

Implements the algorithm described in https://github.com/dvt3d/3dgs-decimate
Reduces Gaussian count while preserving visual quality through weighted merging.
"""

import argparse
import sys
import numpy as np
from collections import defaultdict
from pathlib import Path
from plyfile import PlyData, PlyElement
import time


# =============================================================================
# PLY I/O for 3D Gaussian Splatting
# =============================================================================

def load_ply(path: str) -> dict:
    """
    Load a 3DGS PLY file and return structured arrays.

    Standard 3DGS PLY format contains:
    - x, y, z: position
    - nx, ny, nz: normals (often unused)
    - f_dc_0, f_dc_1, f_dc_2: DC color components
    - f_rest_0 ... f_rest_N: spherical harmonics coefficients
    - opacity: opacity (logit space)
    - scale_0, scale_1, scale_2: log-space scales
    - rot_0, rot_1, rot_2, rot_3: quaternion (w, x, y, z)
    """
    plydata = PlyData.read(path)
    vertex = plydata['vertex']

    # Extract positions
    positions = np.stack([
        np.asarray(vertex['x']),
        np.asarray(vertex['y']),
        np.asarray(vertex['z'])
    ], axis=1).astype(np.float32)

    # Extract DC color features
    f_dc = np.stack([
        np.asarray(vertex['f_dc_0']),
        np.asarray(vertex['f_dc_1']),
        np.asarray(vertex['f_dc_2'])
    ], axis=1).astype(np.float32)

    # Extract spherical harmonics (rest of features)
    # Find all f_rest_* properties
    sh_features = []
    i = 0
    while f'f_rest_{i}' in vertex.data.dtype.names:
        sh_features.append(np.asarray(vertex[f'f_rest_{i}']))
        i += 1

    if sh_features:
        f_rest = np.stack(sh_features, axis=1).astype(np.float32)
    else:
        f_rest = np.zeros((len(positions), 0), dtype=np.float32)

    # Extract opacity (stored in logit space)
    opacity_logit = np.asarray(vertex['opacity']).astype(np.float32)
    # Numerically stable sigmoid: clip to prevent overflow
    opacity_logit_clipped = np.clip(opacity_logit, -80, 80)
    opacity = (1.0 / (1.0 + np.exp(-opacity_logit_clipped))).astype(np.float32)

    # Extract scales (stored in log space)
    scales_log = np.stack([
        np.asarray(vertex['scale_0']),
        np.asarray(vertex['scale_1']),
        np.asarray(vertex['scale_2'])
    ], axis=1).astype(np.float32)
    scales = np.exp(scales_log)

    # Extract rotations (quaternion: w, x, y, z)
    rotations = np.stack([
        np.asarray(vertex['rot_0']),
        np.asarray(vertex['rot_1']),
        np.asarray(vertex['rot_2']),
        np.asarray(vertex['rot_3'])
    ], axis=1).astype(np.float32)
    # Normalize quaternions
    rotations = rotations / (np.linalg.norm(rotations, axis=1, keepdims=True) + 1e-8)

    return {
        'positions': positions,
        'f_dc': f_dc,
        'f_rest': f_rest,
        'opacity': opacity,
        'opacity_logit': opacity_logit,
        'scales': scales,
        'scales_log': scales_log,
        'rotations': rotations,
        'num_sh_coeffs': f_rest.shape[1]
    }


def save_ply(path: str, data: dict):
    """Save Gaussian data back to PLY format."""
    n = len(data['positions'])

    # Convert back to storage formats
    opacity_logit = np.log(data['opacity'] / (1.0 - data['opacity'] + 1e-8))
    scales_log = np.log(data['scales'] + 1e-8)

    # Build structured array
    dtype = [
        ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
        ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
        ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
    ]

    # Add SH coefficients
    for i in range(data['f_rest'].shape[1]):
        dtype.append((f'f_rest_{i}', 'f4'))

    dtype.extend([
        ('opacity', 'f4'),
        ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
        ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'),
    ])

    elements = np.zeros(n, dtype=dtype)

    elements['x'] = data['positions'][:, 0]
    elements['y'] = data['positions'][:, 1]
    elements['z'] = data['positions'][:, 2]
    elements['nx'] = 0
    elements['ny'] = 0
    elements['nz'] = 0
    elements['f_dc_0'] = data['f_dc'][:, 0]
    elements['f_dc_1'] = data['f_dc'][:, 1]
    elements['f_dc_2'] = data['f_dc'][:, 2]

    for i in range(data['f_rest'].shape[1]):
        elements[f'f_rest_{i}'] = data['f_rest'][:, i]

    elements['opacity'] = opacity_logit
    elements['scale_0'] = scales_log[:, 0]
    elements['scale_1'] = scales_log[:, 1]
    elements['scale_2'] = scales_log[:, 2]
    elements['rot_0'] = data['rotations'][:, 0]
    elements['rot_1'] = data['rotations'][:, 1]
    elements['rot_2'] = data['rotations'][:, 2]
    elements['rot_3'] = data['rotations'][:, 3]

    vertex_element = PlyElement.describe(elements, 'vertex')
    PlyData([vertex_element]).write(path)


# =============================================================================
# Spatial Hash Grid
# =============================================================================

class SpatialHashGrid:
    """
    Hash grid for efficient radius-based neighbor queries.
    Cell size equals radius threshold r, so neighbors are within 3x3x3 cells.
    """

    def __init__(self, positions: np.ndarray, cell_size: float):
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("Radius must be finite and positive")
        self.cell_size = cell_size
        self.positions = positions

        # Compute cell indices for all positions
        self.cell_indices = np.floor(positions / cell_size).astype(np.int32)

        # Build hash map: cell_key -> list of point indices
        self.grid = defaultdict(list)
        for idx, cell in enumerate(self.cell_indices):
            key = tuple(cell)
            self.grid[key].append(idx)

    def query_radius(self, point_idx: int, radius: float) -> list:
        """
        Find all points within radius of the given point.
        Only searches the 3x3x3 neighboring cells.
        """
        center_cell = self.cell_indices[point_idx]
        center_pos = self.positions[point_idx]
        radius_sq = radius * radius

        neighbors = []

        # Search 3x3x3 neighborhood
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    cell_key = (
                        center_cell[0] + dx,
                        center_cell[1] + dy,
                        center_cell[2] + dz
                    )

                    for idx in self.grid.get(cell_key, []):
                        if idx != point_idx:
                            diff = self.positions[idx] - center_pos
                            dist_sq = np.dot(diff, diff)
                            if dist_sq <= radius_sq:
                                neighbors.append(idx)

        return neighbors


# =============================================================================
# Auto Radius Estimation
# =============================================================================

def _chunked_neighbor_distances(positions, sample_idx):
    """Keep the NumPy-only path bounded to one chunk per sample."""
    distances = []
    for idx in sample_idx:
        nearest = np.inf
        for start in range(0, len(positions), 10000):
            chunk = positions[start:start + 10000]
            dists = np.sqrt(np.sum((chunk - positions[idx]) ** 2, axis=1))
            if start <= idx < start + len(chunk):
                dists[idx - start] = np.inf
            nearest = min(nearest, np.min(dists))
        distances.append(nearest)
    return np.asarray(distances)


# For small one-off CLI jobs, importing SciPy can cost more than the entire scan.
_MIN_PAIRS_FOR_COLD_IMPORT = 10_000_000


def _sample_neighbor_distances(positions, sample_idx):
    """Distance to the nearest other point, including coincident points."""
    if (len(positions) * len(sample_idx) < _MIN_PAIRS_FOR_COLD_IMPORT
            and "scipy.spatial" not in sys.modules):
        return _chunked_neighbor_distances(positions, sample_idx)
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return _chunked_neighbor_distances(positions, sample_idx)

    sample = positions[sample_idx]
    # One result is the sample itself. For ties both distances are zero.
    _, indices = cKDTree(positions).query(sample, k=2)
    if np.any(indices[:, 1] >= len(positions)):
        raise ValueError("Point distances exceed the supported range")
    # Use the same dtype and arithmetic as the original float32 PLY path.
    return np.sqrt(np.sum((positions[indices[:, 1]] - sample) ** 2, axis=1))


def estimate_auto_radius(
    positions: np.ndarray,
    sample_size: int = 1000,
    multiplier: float = 2.0,
    verbose: bool = False
) -> float:
    """
    Estimate an appropriate merge radius based on nearest neighbor distances.

    Samples the point cloud and computes median nearest neighbor distance,
    then multiplies by a factor to get the merge radius.

    Args:
        positions: Nx3 array of Gaussian positions
        sample_size: Number of points to sample for estimation
        multiplier: Factor to multiply median distance by (default 2.0)
        verbose: Print statistics

    Returns:
        Estimated radius for merging
    """
    n = len(positions)
    if n < 2:
        raise ValueError("Auto radius requires at least two points")
    if not isinstance(sample_size, (int, np.integer)) or sample_size < 1:
        raise ValueError("Sample size must be a positive integer")
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Auto radius multiplier must be finite and positive")
    if not np.isfinite(positions).all():
        raise ValueError("Positions must be finite")

    # Match the original sample without reseeding the caller's global RNG.
    sample_size = min(sample_size, n)
    sample_idx = np.random.RandomState(42).choice(n, sample_size, replace=False)
    min_dists = _sample_neighbor_distances(positions, sample_idx)
    median_dist = np.median(min_dists)
    radius = median_dist * multiplier
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Cannot infer a positive radius from these points. "
                         "For coincident positions, specify --radius explicitly.")

    if verbose:
        print(f"Auto-radius estimation (sample of {sample_size}):")
        print(f"  Nearest neighbor distances: min={min_dists.min():.6f}, "
              f"median={median_dist:.6f}, max={min_dists.max():.6f}")
        print(f"  Auto radius ({multiplier}x median): {radius:.6f}")

    return radius


# =============================================================================
# Gaussian Merging Operations
# =============================================================================

def compute_importance(opacity: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """
    Compute importance score for each Gaussian.
    Higher opacity and larger scale = more important.
    """
    # Use geometric mean of scales as size factor
    scale_factor = np.cbrt(scales[:, 0] * scales[:, 1] * scales[:, 2])
    return opacity * scale_factor


def merge_positions(positions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted centroid: x_new = Σ(w_i * x_i) / Σ(w_i)"""
    w_sum = np.sum(weights)
    return np.sum(positions * weights[:, np.newaxis], axis=0) / w_sum


def merge_features(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted average for linear features (color, SH)."""
    w_sum = np.sum(weights)
    return np.sum(features * weights[:, np.newaxis], axis=0) / w_sum


def merge_opacity(opacities: np.ndarray) -> float:
    """
    Cumulative occlusion: α_new = 1 - Π(1 - α_i)
    This preserves opacity semantics better than linear averaging.
    """
    return 1.0 - np.prod(1.0 - opacities)


def merge_scales(
    positions: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
    merged_pos: np.ndarray,
    scale_bound_factor: float = 2.0
) -> np.ndarray:
    """
    Merge scales accounting for spatial dispersion.
    σ²_new = variance_from_positions + weighted_avg_of_original_scales²
    With upper bound to prevent inflation.
    """
    w_sum = np.sum(weights)

    # Position dispersion variance
    diff = positions - merged_pos
    pos_variance = np.sum(weights[:, np.newaxis] * (diff ** 2), axis=0) / w_sum

    # Weighted average of original scales squared
    scale_variance = np.sum(weights[:, np.newaxis] * (scales ** 2), axis=0) / w_sum

    # Combined variance
    total_variance = pos_variance + scale_variance
    merged_scale = np.sqrt(total_variance)

    # Upper bound constraint
    weighted_avg_scale = np.sum(weights[:, np.newaxis] * scales, axis=0) / w_sum
    upper_bound = scale_bound_factor * weighted_avg_scale
    merged_scale = np.minimum(merged_scale, upper_bound)

    return merged_scale


def merge_rotations(rotations: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Merge quaternions with hemisphere alignment.
    1. Align all quaternions to same hemisphere as reference
    2. Weighted average
    3. Normalize
    """
    # Use first quaternion as reference
    q_ref = rotations[0]

    # Hemisphere alignment: flip quaternions that point opposite direction
    aligned = []
    for q in rotations:
        if np.dot(q, q_ref) < 0:
            aligned.append(-q)
        else:
            aligned.append(q)
    aligned = np.array(aligned)

    # Weighted average
    w_sum = np.sum(weights)
    q_avg = np.sum(aligned * weights[:, np.newaxis], axis=0) / w_sum

    # Normalize
    q_avg = q_avg / (np.linalg.norm(q_avg) + 1e-8)

    return q_avg


# =============================================================================
# Similarity Functions
# =============================================================================

def color_similarity(color1: np.ndarray, color2: np.ndarray) -> float:
    """
    Compute color similarity between two DC color vectors.
    Returns value in [0, 1] where 1 = identical.
    """
    diff = np.linalg.norm(color1 - color2)
    # Normalize by typical color range (SH DC coefficients are usually in [-1, 1])
    return np.exp(-diff * 2.0)


def rotation_similarity(q1: np.ndarray, q2: np.ndarray) -> float:
    """
    Compute rotation similarity between two quaternions.
    Returns value in [0, 1] where 1 = identical orientation.
    """
    # Quaternion dot product gives cos(theta/2) where theta is rotation angle
    dot = abs(np.dot(q1, q2))
    return dot  # Already in [0, 1]


def compute_similarity(
    idx: int,
    neighbor_idx: int,
    f_dc: np.ndarray,
    rotations: np.ndarray,
    color_weight: float = 0.7,
    rotation_weight: float = 0.3
) -> float:
    """
    Compute overall similarity between two Gaussians.
    Combines color and rotation similarity.
    """
    c_sim = color_similarity(f_dc[idx], f_dc[neighbor_idx])
    r_sim = rotation_similarity(rotations[idx], rotations[neighbor_idx])
    return color_weight * c_sim + rotation_weight * r_sim


# =============================================================================
# Main Decimation Algorithm
# =============================================================================

def decimate_gaussians(
    data: dict,
    radius: float,
    scale_bound_factor: float = 2.0,
    similarity_threshold: float = 0.5,
    max_merge_count: int = 8,
    protect_top_percent: float = 10.0,
    verbose: bool = True
) -> dict:
    """
    Main decimation algorithm implementing radius-based spatial thinning & merge.

    Args:
        data: Dictionary containing Gaussian parameters from load_ply()
        radius: Minimum spatial separation threshold
        scale_bound_factor: Upper bound multiplier for merged scales (k)
        similarity_threshold: Minimum similarity [0-1] required to merge (higher = stricter)
        max_merge_count: Maximum Gaussians to merge at once (prevents over-blurring)
        protect_top_percent: Top N% most important Gaussians won't be merged into others
        verbose: Print progress info

    Returns:
        Dictionary with merged Gaussian parameters
    """
    positions = data['positions']
    f_dc = data['f_dc']
    f_rest = data['f_rest']
    opacity = data['opacity']
    scales = data['scales']
    rotations = data['rotations']

    n_original = len(positions)

    if verbose:
        print(f"Input: {n_original:,} Gaussians")
        print(f"Radius threshold: {radius}")
        print(f"Similarity threshold: {similarity_threshold}")
        print(f"Max merge count: {max_merge_count}")
        print(f"Protecting top {protect_top_percent}% important Gaussians")

    # Step 1: Compute importance and sort
    t0 = time.time()
    importance = compute_importance(opacity, scales)
    sorted_indices = np.argsort(-importance)  # Descending order

    # Determine protected Gaussians (top N% by importance)
    n_protected = int(n_original * protect_top_percent / 100.0)
    protected_set = set(sorted_indices[:n_protected].tolist())

    if verbose:
        print(f"Importance sorting: {time.time() - t0:.2f}s")
        print(f"Protected Gaussians: {n_protected:,}")

    # Step 2: Build spatial hash grid
    t0 = time.time()
    grid = SpatialHashGrid(positions, radius)

    if verbose:
        print(f"Hash grid construction: {time.time() - t0:.2f}s")

    # Step 3: Thinning & Merging
    t0 = time.time()

    processed = np.zeros(n_original, dtype=bool)

    # Output lists
    out_positions = []
    out_f_dc = []
    out_f_rest = []
    out_opacity = []
    out_scales = []
    out_rotations = []

    merge_count = 0
    similarity_rejected = 0

    for idx in sorted_indices:
        if processed[idx]:
            continue

        # If this is a protected Gaussian, keep it as-is (don't merge others into it)
        if idx in protected_set:
            out_positions.append(positions[idx])
            out_f_dc.append(f_dc[idx])
            out_f_rest.append(f_rest[idx])
            out_opacity.append(opacity[idx])
            out_scales.append(scales[idx])
            out_rotations.append(rotations[idx])
            processed[idx] = True
            continue

        # Find neighbors within radius
        neighbors = grid.query_radius(idx, radius)

        # Filter to unprocessed neighbors only (exclude protected ones from being merged away)
        neighbors = [n for n in neighbors if not processed[n] and n not in protected_set]

        # Filter by similarity threshold
        similar_neighbors = []
        for n in neighbors:
            sim = compute_similarity(idx, n, f_dc, rotations)
            if sim >= similarity_threshold:
                similar_neighbors.append((n, sim))
            else:
                similarity_rejected += 1

        # Sort by similarity (highest first) and limit count
        similar_neighbors.sort(key=lambda x: x[1], reverse=True)
        similar_neighbors = [n for n, _ in similar_neighbors[:max_merge_count - 1]]  # -1 for idx itself

        if not similar_neighbors:
            # No similar neighbors: keep this Gaussian as-is
            out_positions.append(positions[idx])
            out_f_dc.append(f_dc[idx])
            out_f_rest.append(f_rest[idx])
            out_opacity.append(opacity[idx])
            out_scales.append(scales[idx])
            out_rotations.append(rotations[idx])
            processed[idx] = True
        else:
            # Merge this Gaussian with its similar neighbors
            merge_indices = [idx] + similar_neighbors
            merge_count += len(similar_neighbors)

            # Extract data for merge group
            m_positions = positions[merge_indices]
            m_f_dc = f_dc[merge_indices]
            m_f_rest = f_rest[merge_indices]
            m_opacity = opacity[merge_indices]
            m_scales = scales[merge_indices]
            m_rotations = rotations[merge_indices]

            # Weights based on opacity
            weights = m_opacity.copy()
            weights = np.maximum(weights, 0.01)  # Prevent zero weights

            # Perform merges
            new_pos = merge_positions(m_positions, weights)
            new_f_dc = merge_features(m_f_dc, weights)
            new_f_rest = merge_features(m_f_rest, weights) if m_f_rest.shape[1] > 0 else m_f_rest[0]
            new_opacity = merge_opacity(m_opacity)
            new_scales = merge_scales(m_positions, m_scales, weights, new_pos, scale_bound_factor)
            new_rotations = merge_rotations(m_rotations, weights)

            out_positions.append(new_pos)
            out_f_dc.append(new_f_dc)
            out_f_rest.append(new_f_rest)
            out_opacity.append(new_opacity)
            out_scales.append(new_scales)
            out_rotations.append(new_rotations)

            # Mark all as processed
            for i in merge_indices:
                processed[i] = True

    if verbose:
        print(f"Thinning & merging: {time.time() - t0:.2f}s")
        print(f"Merged {merge_count:,} Gaussians into neighbors")
        print(f"Rejected {similarity_rejected:,} merges due to low similarity")

    # Convert to arrays
    result = {
        'positions': np.array(out_positions, dtype=np.float32),
        'f_dc': np.array(out_f_dc, dtype=np.float32),
        'f_rest': np.array(out_f_rest, dtype=np.float32),
        'opacity': np.array(out_opacity, dtype=np.float32),
        'scales': np.array(out_scales, dtype=np.float32),
        'rotations': np.array(out_rotations, dtype=np.float32),
    }

    n_output = len(result['positions'])
    reduction = (1 - n_output / n_original) * 100

    if verbose:
        print(f"Output: {n_output:,} Gaussians ({reduction:.1f}% reduction)")

    return result


# =============================================================================
# CLI Interface
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='3DGS Decimate - Radius-based spatial thinning for 3D Gaussian Splatting',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect radius (recommended for unknown scenes)
  %(prog)s input.ply output.ply --auto

  # Auto with more aggressive factor
  %(prog)s input.ply output.ply --auto --auto-factor 3.0

  # Manual radius (for fine-tuning)
  %(prog)s input.ply output.ply --radius 0.01

  # High quality (conservative merging)
  %(prog)s input.ply output.ply -r 0.005 -s 0.7 -m 4 -p 15

  # Aggressive compression
  %(prog)s input.ply output.ply -r 0.02 -s 0.3 -m 12 -p 5
        """
    )

    parser.add_argument('input', type=str, help='Input PLY file (3DGS format)')
    parser.add_argument('output', type=str, help='Output PLY file')
    parser.add_argument(
        '-r', '--radius',
        type=float,
        default=None,
        help='Radius threshold for merging. Larger = more aggressive decimation. '
             'If not specified and --auto is not set, defaults to 0.01.'
    )
    parser.add_argument(
        '-a', '--auto',
        action='store_true',
        help='Auto-detect radius based on scene scale (recommended for unknown scenes).'
    )
    parser.add_argument(
        '--auto-factor',
        type=float,
        default=2.0,
        help='Multiplier for auto-radius (default: 2.0). Higher = more aggressive.'
    )
    parser.add_argument(
        '-k', '--scale-bound',
        type=float,
        default=2.0,
        help='Scale upper bound factor (default: 2.0). Prevents scale inflation during merging.'
    )
    parser.add_argument(
        '-s', '--similarity',
        type=float,
        default=0.5,
        help='Similarity threshold 0-1 (default: 0.5). Higher = stricter, only merge very similar Gaussians.'
    )
    parser.add_argument(
        '-m', '--max-merge',
        type=int,
        default=8,
        help='Max Gaussians to merge at once (default: 8). Lower = less blurring.'
    )
    parser.add_argument(
        '-p', '--protect',
        type=float,
        default=10.0,
        help='Protect top N%% most important Gaussians from being merged (default: 10).'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Print detailed progress information'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress all output except errors'
    )

    args = parser.parse_args()

    verbose = args.verbose and not args.quiet

    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        return 1

    if args.radius is not None and (not np.isfinite(args.radius) or args.radius <= 0):
        print("Error: Radius must be positive")
        return 1

    # Load
    if not args.quiet:
        print(f"Loading {args.input}...")

    t_start = time.time()
    data = load_ply(args.input)

    if verbose:
        print(f"Loaded in {time.time() - t_start:.2f}s")
        print(f"SH coefficients: {data['num_sh_coeffs']}")

    # Determine radius
    radius = args.radius if args.radius is not None else 0.01
    if args.auto:
        try:
            radius = estimate_auto_radius(
                data['positions'],
                multiplier=args.auto_factor,
                verbose=verbose
            )
        except ValueError as error:
            print(f"Error: {error}")
            return 1
        if not args.quiet:
            print(f"Auto-detected radius: {radius:.6f}")

    # Decimate
    result = decimate_gaussians(
        data,
        radius=radius,
        scale_bound_factor=args.scale_bound,
        similarity_threshold=args.similarity,
        max_merge_count=args.max_merge,
        protect_top_percent=args.protect,
        verbose=verbose
    )

    # Save
    if not args.quiet:
        print(f"Saving {args.output}...")

    t_save = time.time()
    save_ply(args.output, result)

    if verbose:
        print(f"Saved in {time.time() - t_save:.2f}s")

    if not args.quiet:
        n_in = len(data['positions'])
        n_out = len(result['positions'])
        print(f"Done: {n_in:,} -> {n_out:,} Gaussians ({(1-n_out/n_in)*100:.1f}% reduction)")
        print(f"Total time: {time.time() - t_start:.2f}s")

    return 0


if __name__ == '__main__':
    exit(main())
