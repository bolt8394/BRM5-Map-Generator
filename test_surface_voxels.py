"""Tests for the triangle (surface / shell) voxeliser."""
import numpy as np
import pytest

from stl_import import (
    _triangle_hits_cubes,
    greedy_boxes,
    import_stl,
    voxelize,
    voxelize_surface,
)
from validation import ValidationError


def sample_triangle(tri, n=60):
    """Dense points covering the triangle, including its edges and corners."""
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            u, v = i / n, j / n
            pts.append(tri[0] + u * (tri[1] - tri[0]) + v * (tri[2] - tri[0]))
    return np.array(pts)


def cube_triangles():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    idx = [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
        (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]
    return np.array([[v[i] for i in tri] for tri in idx])


def min_box_distance(points, centre, half):
    """Smallest distance from any of ``points`` to the axis-aligned cube."""
    d = np.maximum(np.abs(points - centre) - half, 0.0)
    return float(np.linalg.norm(d, axis=1).min())


@pytest.mark.parametrize("seed", range(10))
def test_surface_voxels_match_a_brute_force_check(seed):
    rng = np.random.default_rng(seed)
    tris = rng.uniform(0, 10, size=(4, 3, 3))
    div = 8
    grid = voxelize_surface(tris, div)
    v, lo = grid.voxel, grid.origin
    samples = np.vstack([sample_triangle(t) for t in tris])
    # coverage: every point of every triangle lies in a filled voxel
    idx = np.clip(np.floor((samples - lo) / v - 1e-9).astype(int), 0, np.array(grid.filled.shape) - 1)
    near = np.zeros(len(samples), dtype=bool)
    for dx in (-1, 0, 1):  # a point exactly on a voxel face may belong to either neighbour
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                j = np.clip(idx + [dx, dy, dz], 0, np.array(grid.filled.shape) - 1)
                inside = np.all(np.abs(samples - (lo + (j + 0.5) * v)) <= v / 2 + 1e-9, axis=1)
                near |= inside & grid.filled[j[:, 0], j[:, 1], j[:, 2]]
    assert near.all()
    # tightness: every filled voxel really is touched by a triangle (within the sampling resolution)
    spacing = 15.0 / 60  # longest triangle side / n
    for i, j, k in np.argwhere(grid.filled):
        centre = lo + (np.array([i, j, k]) + 0.5) * v
        assert min_box_distance(samples, centre, v / 2) <= spacing


def test_single_triangle_makes_a_thin_shell():
    tri = np.array([[[0, 0, 0], [10, 0, 0], [0, 0, 10]]], float)  # flat on the ground
    grid = voxelize_surface(tri, 10)
    assert grid.filled.shape == (10, 1, 10)
    # Voxels with i+k <= 9 are crossed by the triangle (55); the 9 with i+k == 10 only touch the
    # hypotenuse at one corner.  Touching counts, so the shell is watertight rather than minimal.
    assert grid.filled.sum() == 55 + 9
    assert grid.filled[0, 0, 9] and grid.filled[9, 0, 0] and not grid.filled[9, 0, 9]
    assert not voxelize(tri, 10).filled.any()  # the solid voxeliser cannot do this at all


def test_open_mesh_works_and_closed_mesh_gives_a_hollow_shell():
    cube = cube_triangles()
    shell = voxelize_surface(cube, 6).filled
    solid = voxelize(cube, 6).filled
    assert shell.shape == solid.shape == (6, 6, 6)
    assert shell.sum() == 6 ** 3 - 4 ** 3  # hollow: only the outside layer
    assert solid.sum() == 6 ** 3
    assert not shell[1:-1, 1:-1, 1:-1].any()  # interior stays empty
    open_cube = cube[:-2]  # remove one face -> no longer watertight, still fine
    assert voxelize_surface(open_cube, 6).filled.sum() < shell.sum()


def test_sliver_and_degenerate_triangles():
    flat = np.array([[0, 0, 0], [5, 0, 0], [10, 0, 0]], float)  # collinear: zero area
    real = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0]], float)
    assert not _triangle_hits_cubes(flat, np.array([[1.0, 0, 0]]), 1.0).any()
    grid = voxelize_surface(np.array([flat, real]), 5)
    assert grid.filled.any()


def test_triangle_exactly_on_a_voxel_face_still_counts():
    tri = np.array([[[0, 2, 0], [10, 2, 0], [0, 2, 10]], [[0, 0, 0], [1, 0, 0], [0, 4, 0]]], float)
    grid = voxelize_surface(tri, 5)  # voxel edge 2: the first triangle lies exactly between two layers
    assert grid.filled[:, 0:2, :].any()
    assert grid.filled[0, 1, 0]


def test_import_stl_shell_mode_gives_boxes_that_cover_exactly_the_shell():
    result = import_stl(triangles=cube_triangles(), divisions=6, target_size=12.0, up_axis="y",
                        max_parts=500, surface_only=True)
    assert result.voxels == 6 ** 3 - 4 ** 3
    volume = sum(sx * sy * sz for (sx, sy, sz), _ in result.parts)
    assert np.isclose(volume, result.voxels * 2.0 ** 3)
    assert any("shell" in n for n in result.notes)
    solid = import_stl(triangles=cube_triangles(), divisions=6, target_size=12.0, up_axis="y", max_parts=500)
    assert solid.voxels == 216 and len(solid.parts) == 1


def test_shell_import_respects_the_part_cap_and_bad_input():
    with pytest.raises(ValidationError, match="above the cap"):
        import_stl(triangles=cube_triangles(), divisions=12, up_axis="y", max_parts=3, surface_only=True)
    with pytest.raises(ValidationError):
        voxelize_surface(cube_triangles(), 0)
    with pytest.raises(ValidationError):
        voxelize_surface(np.zeros((1, 3, 3)), 4)  # a point has no size
    with pytest.raises(ValidationError, match="zero area"):
        import_stl(triangles=np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 0], [1, 1, 0], [2, 1, 0]]], float),
                   up_axis="y", surface_only=True)
