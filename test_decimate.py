#!/usr/bin/env python3
"""
Test script to verify the decimation pipeline with synthetic Gaussian data.
"""

import numpy as np
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys

# Add current dir to path
sys.path.insert(0, str(Path(__file__).parent))

from decimate import load_ply, save_ply, decimate_gaussians, estimate_auto_radius


def create_synthetic_gaussians(n: int = 10000, num_sh: int = 45) -> dict:
    """Create synthetic Gaussian data for testing."""
    np.random.seed(42)

    # Create clustered positions (some will merge, some won't)
    n_clusters = n // 10
    cluster_centers = np.random.randn(n_clusters, 3) * 2

    positions = []
    for center in cluster_centers:
        # Add 10 points near each cluster center
        cluster_points = center + np.random.randn(10, 3) * 0.005  # Very close together
        positions.append(cluster_points)

    positions = np.vstack(positions).astype(np.float32)

    # Random features
    f_dc = np.random.rand(n, 3).astype(np.float32) * 0.5
    f_rest = np.random.randn(n, num_sh).astype(np.float32) * 0.01
    opacity = np.random.rand(n).astype(np.float32) * 0.8 + 0.1  # 0.1 to 0.9
    scales = np.abs(np.random.randn(n, 3).astype(np.float32)) * 0.01 + 0.001

    # Random normalized quaternions
    rotations = np.random.randn(n, 4).astype(np.float32)
    rotations = rotations / (np.linalg.norm(rotations, axis=1, keepdims=True) + 1e-8)

    return {
        'positions': positions,
        'f_dc': f_dc,
        'f_rest': f_rest,
        'opacity': opacity,
        'scales': scales,
        'rotations': rotations,
        'num_sh_coeffs': num_sh
    }


def test_ply_roundtrip():
    """Test PLY save/load roundtrip."""
    print("Testing PLY roundtrip...")

    data = create_synthetic_gaussians(1000, num_sh=45)

    with tempfile.NamedTemporaryFile(suffix='.ply', delete=False) as f:
        temp_path = f.name

    try:
        save_ply(temp_path, data)
        loaded = load_ply(temp_path)

        # Check shapes match
        assert loaded['positions'].shape == data['positions'].shape
        assert loaded['f_dc'].shape == data['f_dc'].shape
        assert loaded['f_rest'].shape == data['f_rest'].shape
        assert loaded['opacity'].shape == data['opacity'].shape
        assert loaded['scales'].shape == data['scales'].shape
        assert loaded['rotations'].shape == data['rotations'].shape

        # Check values are close (some precision loss expected)
        assert np.allclose(loaded['positions'], data['positions'], atol=1e-5)
        assert np.allclose(loaded['f_dc'], data['f_dc'], atol=1e-5)

        print("  ✓ PLY roundtrip passed")

    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_decimation():
    """Test decimation algorithm."""
    print("Testing decimation...")

    data = create_synthetic_gaussians(10000, num_sh=45)

    # Decimate with radius that should merge clustered points
    result = decimate_gaussians(data, radius=0.01, verbose=False)

    n_in = len(data['positions'])
    n_out = len(result['positions'])

    # Should have fewer Gaussians
    assert n_out < n_in, f"Expected reduction, got {n_in} -> {n_out}"

    # Should have expected keys
    for key in ['positions', 'f_dc', 'f_rest', 'opacity', 'scales', 'rotations']:
        assert key in result, f"Missing key: {key}"

    # Opacity should be in valid range
    assert np.all(result['opacity'] >= 0) and np.all(result['opacity'] <= 1), \
        "Opacity out of range"

    # Rotations should be normalized
    rot_norms = np.linalg.norm(result['rotations'], axis=1)
    assert np.allclose(rot_norms, 1.0, atol=1e-5), "Quaternions not normalized"

    reduction = (1 - n_out / n_in) * 100
    print(f"  ✓ Decimation passed: {n_in:,} -> {n_out:,} ({reduction:.1f}% reduction)")


def test_decimation_radius_effect():
    """Test that larger radius = more decimation."""
    print("Testing radius effect...")

    data = create_synthetic_gaussians(5000, num_sh=15)

    r1 = decimate_gaussians(data, radius=0.005, verbose=False)
    r2 = decimate_gaussians(data, radius=0.02, verbose=False)
    r3 = decimate_gaussians(data, radius=0.05, verbose=False)

    n1, n2, n3 = len(r1['positions']), len(r2['positions']), len(r3['positions'])

    assert n1 > n2 > n3, f"Larger radius should give more reduction: {n1} > {n2} > {n3}"

    print(f"  ✓ Radius effect correct: r=0.005->{n1}, r=0.02->{n2}, r=0.05->{n3}")


def test_full_pipeline():
    """Test full CLI pipeline with files."""
    print("Testing full pipeline...")

    data = create_synthetic_gaussians(5000, num_sh=45)

    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = Path(tmpdir) / "input.ply"
        output_path = Path(tmpdir) / "output.ply"

        # Save input
        save_ply(str(input_path), data)
        assert input_path.exists()

        # Load, decimate, save
        loaded = load_ply(str(input_path))
        result = decimate_gaussians(loaded, radius=0.01, verbose=False)
        save_ply(str(output_path), result)

        assert output_path.exists()

        # Verify output can be loaded
        final = load_ply(str(output_path))
        assert len(final['positions']) < len(data['positions'])

    print("  ✓ Full pipeline passed")


def test_auto_radius():
    """Both paths match a direct reference and leave the global RNG alone."""
    data = create_synthetic_gaussians(500)
    for dtype in (np.float32, np.float64):
        positions = data['positions'].astype(dtype)
        positions[1] = positions[0]
        indices = np.random.RandomState(42).choice(len(positions), 87, replace=False)
        distances = np.linalg.norm(positions[indices, None] - positions, axis=2)
        distances[np.arange(len(indices)), indices] = np.inf
        expected = np.median(distances.min(axis=1)) * 2.0

        state = np.random.get_state()
        with patch("decimate._MIN_PAIRS_FOR_COLD_IMPORT", 0):
            actual = estimate_auto_radius(positions, sample_size=87)
        assert np.array_equal(state[1], np.random.get_state()[1])
        assert state[2:] == np.random.get_state()[2:]
        with patch.dict(sys.modules, {"scipy.spatial": None}):
            fallback = estimate_auto_radius(positions, sample_size=87)
        assert actual == expected == fallback
        assert estimate_auto_radius(positions, sample_size=87) == actual

    # Crossing the chunk boundary must still exclude only the sampled index.
    line = np.zeros((10001, 3))
    line[:, 0] = np.arange(len(line))
    with patch.dict(sys.modules, {"scipy.spatial": None}):
        assert estimate_auto_radius(line, sample_size=7) == 2.0

    # Coincident points contribute zero instead of being silently dropped.
    points = np.array([[0., 0, 0], [0., 0, 0], [2., 0, 0], [9., 0, 0]])
    with patch.dict(sys.modules):
        sys.modules.pop("scipy.spatial", None)
        assert estimate_auto_radius(points) == 2.0
        assert "scipy.spatial" not in sys.modules
    assert estimate_auto_radius(points) == 2.0
    print("  Auto radius matches reference and NumPy fallback")


def test_invalid_radius():
    for positions in (np.empty((0, 3)), np.zeros((1, 3)), np.zeros((10, 3)),
                      np.array([[0., 0, 0], [1., np.nan, 0]])):
        with np.testing.assert_raises(ValueError):
            estimate_auto_radius(positions)

    data = create_synthetic_gaussians(10)
    for invalid in (0, -1, np.inf, np.nan):
        with np.testing.assert_raises(ValueError):
            estimate_auto_radius(data["positions"], multiplier=invalid)
        with np.testing.assert_raises(ValueError):
            decimate_gaussians(data, radius=invalid)
    with np.testing.assert_raises(ValueError):
        estimate_auto_radius(data["positions"], sample_size=0)
    print("  Invalid radii and degenerate samples rejected")


def main():
    print("=" * 50)
    print("3DGS Decimate - Test Suite")
    print("=" * 50)
    print()

    try:
        test_ply_roundtrip()
        test_decimation()
        test_decimation_radius_effect()
        test_full_pipeline()
        test_auto_radius()
        test_invalid_radius()

        print()
        print("=" * 50)
        print("All tests passed! ✓")
        print("=" * 50)
        return 0

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())
