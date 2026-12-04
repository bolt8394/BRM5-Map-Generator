"""Tests for the triangle-count reduction (quadric edge collapse)."""
import time

import numpy as np
import pytest

from mesh_simplify import precluster, simplify_triangles, weld_vertices
from validation import ValidationError


# ------------------------------------------------------------------ helpers
def icosphere(sub):
    p = (1 + 5 ** 0.5) / 2
    V = [(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p),
         (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5),
         (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        cache, new = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = new
    return np.array(V)[np.array(F)]


def grid_mesh(n, size=10.0, z=None):
    """Flat n x n quad grid in the XY plane (2 n^2 triangles); ``z`` optionally a height function."""
    xs = np.linspace(0, size, n + 1)
    tris = []
    for i in range(n):
        for j in range(n):
            p = [(xs[i], xs[j]), (xs[i + 1], xs[j]), (xs[i + 1], xs[j + 1]), (xs[i], xs[j + 1])]
            p = [(x, y, 0.0 if z is None else z(x, y)) for x, y in p]
            tris += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
    return np.array(tris, float)


def euler_characteristic(tris):
    v, f = weld_vertices(tris)
    e = {tuple(sorted(pair)) for face in f for pair in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0]))}
    return len(v) - len(e) + len(f)


def edge_counts(tris):
    _, f = weld_vertices(tris)
    counts = {}
    for face in f:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            counts[tuple(sorted((a, b)))] = counts.get(tuple(sorted((a, b))), 0) + 1
    return counts


def total_area(tris):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return 0.5 * float(np.linalg.norm(n, axis=1).sum())


def signed_volume(tris):
    return float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0)


# ------------------------------------------------------------------ welding
def test_weld_cube_soup_to_8_vertices():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    idx = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
           (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    soup = np.array([[v[i] for i in t] for t in idx])
    verts, faces = weld_vertices(soup)
    assert len(verts) == 8 and len(faces) == 12


def test_weld_drops_degenerate_and_duplicate_triangles():
    t = np.array([
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],  # duplicate
        [[0, 0, 0], [1, 0, 0], [1, 0, 0]],  # repeated corner
        [[0, 0, 0], [0, 1, 0], [1, 0, 0]],  # same corners, other winding
    ], float)
    _, faces = weld_vertices(t)
    assert len(faces) == 1


# ------------------------------------------------------------------ closed meshes
@pytest.mark.parametrize("target", [500, 100, 40, 12])
def test_sphere_reaches_target_and_stays_a_closed_surface(target):
    sphere = icosphere(3)  # 1280 triangles
    out = simplify_triangles(sphere, target)
    assert len(out) == target
    assert euler_characteristic(out) == 2  # still a sphere topologically
    assert set(edge_counts(out).values()) == {2}  # every edge shared by exactly two faces (watertight)
    # no inversion, and a plausible volume: a coarse polyhedron cannot fill a sphere (an icosahedron
    # inscribed in the unit sphere holds only 61 % of it), so only a sanity band is checked
    ratio = signed_volume(out) / signed_volume(sphere)
    assert 0.55 < ratio < 1.1


def test_sphere_error_is_small_and_grows_as_the_target_shrinks():
    sphere = icosphere(3)
    spread = []
    for target in (400, 100, 24):
        verts, _ = weld_vertices(simplify_triangles(sphere, target))
        r = np.linalg.norm(verts, axis=1)
        spread.append(float(np.abs(r - 1.0).max()))
    assert spread[0] < 0.02 and spread[1] < 0.06
    assert spread[0] < spread[1] < spread[2]


def test_winding_is_preserved():
    sphere = icosphere(3)
    out = simplify_triangles(sphere, 100)
    centre = out.mean(axis=(0, 1))
    n = np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0])
    outward = np.einsum("ij,ij->i", n, out.mean(axis=1) - centre)
    assert (outward > 0).all()  # the sphere's faces still point outwards


def test_closed_mesh_never_collapses_below_a_tetrahedron():
    out = simplify_triangles(icosphere(2), 1)
    assert len(out) >= 4
    assert euler_characteristic(out) == 2


def test_nothing_happens_when_already_below_target():
    sphere = icosphere(1)
    assert simplify_triangles(sphere, len(sphere)) is sphere
    assert simplify_triangles(sphere, 10_000) is sphere


# ------------------------------------------------------------------ open meshes
def test_flat_grid_collapses_losslessly_with_its_outline_intact():
    grid = grid_mesh(10)  # 200 triangles, a 10 x 10 square
    out = simplify_triangles(grid, 2)
    assert len(out) == 2
    assert total_area(out) == pytest.approx(100.0)
    assert np.abs(out[:, :, 2]).max() < 1e-9  # still flat
    corners = {(x, y) for x in (0.0, 10.0) for y in (0.0, 10.0)}
    verts, _ = weld_vertices(out)
    assert {(round(a, 6), round(b, 6)) for a, b, _ in verts} == corners


def test_boundary_vertices_do_not_move():
    bump = grid_mesh(12, z=lambda x, y: 2.0 * np.sin(x / 3.0) * np.cos(y / 3.0))
    out = simplify_triangles(bump, 60)
    assert len(out) <= 60 + 2
    verts, faces = weld_vertices(out)
    # every vertex on the square's outline must sit exactly where one was before
    original, _ = weld_vertices(bump)
    on_edge = lambda p: np.isclose(p[0], 0) or np.isclose(p[0], 10) or np.isclose(p[1], 0) or np.isclose(p[1], 10)
    before = {tuple(np.round(p, 6)) for p in original if on_edge(p)}
    for p in verts:
        if on_edge(p):
            assert tuple(np.round(p, 6)) in before
    assert euler_characteristic(out) == 1  # still one disc


def test_single_triangle_and_two_triangle_quad_are_left_alone_or_valid():
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    assert simplify_triangles(tri, 1) is tri
    quad = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
    out = simplify_triangles(quad, 1)
    assert len(out) >= 1 and total_area(out) > 0


# ------------------------------------------------------------------ error limit
def test_max_error_limits_how_far_it_goes():
    sphere = icosphere(3)
    tight = simplify_triangles(sphere, max_error=0.002)
    loose = simplify_triangles(sphere, max_error=0.05)
    assert len(sphere) > len(tight) > len(loose) >= 4
    for out, limit in ((tight, 0.002), (loose, 0.05)):
        verts, _ = weld_vertices(out)
        r = np.linalg.norm(verts, axis=1)
        # the limit is an RMS distance as a fraction of the 2-wide bounding box; single vertices may
        # deviate somewhat more, but stay within about twice that distance
        assert np.abs(r - 1.0).max() < limit * 2.0 * 2


def test_max_error_with_no_target_removes_redundant_triangles_only():
    grid = grid_mesh(8)
    out = simplify_triangles(grid, max_error=1e-6)
    assert len(out) == 2  # all 128 triangles were redundant: the surface is flat


def test_target_and_error_together_stop_at_whichever_comes_first():
    sphere = icosphere(3)
    assert len(simplify_triangles(sphere, 100, max_error=0.0001)) > 100  # error limit hit first
    assert len(simplify_triangles(sphere, 900, max_error=0.5)) == 900  # target hit first


# ------------------------------------------------------------------ orientation / position independence
def test_result_quality_is_independent_of_scale_and_position():
    # A sphere is so symmetric that many collapses tie on cost, and floating point noise breaks the
    # ties differently after scaling, so the exact vertices are not compared, only their quality.
    sphere = icosphere(3)
    shift = np.array([1e4, -3e3, 7e2])
    a = simplify_triangles(sphere, 100)
    b = (simplify_triangles(sphere * 500.0 + shift, 100) - shift) / 500.0
    assert len(a) == len(b) == 100
    assert signed_volume(b) == pytest.approx(signed_volume(a), rel=0.05)
    for out in (a, b):
        verts, _ = weld_vertices(out)
        assert np.abs(np.linalg.norm(verts, axis=1) - 1.0).max() < 0.06
        assert euler_characteristic(out) == 2


def test_the_same_input_always_gives_the_same_output():
    sphere = icosphere(3)
    assert np.array_equal(simplify_triangles(sphere, 100), simplify_triangles(sphere, 100))


# ------------------------------------------------------------------ pre-clustering and speed
def test_precluster_keeps_at_least_the_wanted_faces_and_a_sane_shape():
    sphere = icosphere(4)  # 5120
    verts, faces = weld_vertices((sphere + 1.0) / 2.0)
    v, f = precluster(verts, faces, 1500)
    assert 1500 <= len(f) < len(faces)
    assert np.abs(np.linalg.norm(v - 0.5, axis=1) - 0.5).max() < 0.08


def test_large_meshes_use_the_fast_path_and_finish_quickly():
    sphere = icosphere(5)  # 20480 triangles
    t0 = time.time()
    out = simplify_triangles(sphere, 200, pre_limit=3000)  # force the pre-clustering path
    assert time.time() - t0 < 30
    assert 200 <= len(out) <= 260  # target is a goal; clustering can leave a few locked spots
    verts, _ = weld_vertices(out)
    assert np.abs(np.linalg.norm(verts, axis=1) - 1.0).max() < 0.08


# ------------------------------------------------------------------ bad input
def test_bad_input_is_rejected():
    sphere = icosphere(1)
    with pytest.raises(ValidationError):
        simplify_triangles(sphere)  # neither target nor error
    with pytest.raises(ValidationError):
        simplify_triangles(sphere, 0)
    with pytest.raises(ValidationError):
        simplify_triangles(sphere, 10.5)
    with pytest.raises(ValidationError):
        simplify_triangles(sphere, 10, max_error=-1.0)
    with pytest.raises(ValidationError):
        simplify_triangles(np.zeros((0, 3, 3)), 10)
    with pytest.raises(ValidationError):
        simplify_triangles(np.zeros((4, 3, 3)), 2)  # no size at all
    collinear = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 0, 0], [1, 0, 0], [3, 0, 0]]], float)
    with pytest.raises(ValidationError):
        simplify_triangles(collinear, 1)  # every triangle degenerate


# ------------------------------------------------------------------ dialog input parsing
def test_parse_reduction_inputs():
    from mesh_simplify import parse_reduction_inputs

    assert parse_reduction_inputs("150", "0") == (150, None)
    assert parse_reduction_inputs("0", "0") == (None, None)
    assert parse_reduction_inputs(" 0 ", "2.5") == (None, pytest.approx(0.025))
    assert parse_reduction_inputs("40.0", "1") == (40, pytest.approx(0.01))
    for bad in (("-1", "0"), ("2.5", "0"), ("abc", "0"), ("10", "-1"), ("", "0"), ("10", "nan")):
        with pytest.raises(ValidationError):
            parse_reduction_inputs(*bad)


# ------------------------------------------------------------------ importers
def test_reduce_triangles_helper_notes_and_noops():
    from mesh_simplify import reduce_triangles

    sphere = icosphere(3)
    same, note = reduce_triangles(sphere, None, None)
    assert same is sphere and note is None
    same, note = reduce_triangles(sphere, 0, 0.0)
    assert same is sphere and note is None
    same, note = reduce_triangles(sphere, 5000, None)  # already below the target
    assert same is sphere and note is None
    out, note = reduce_triangles(sphere, 100, None)
    assert len(out) == 100 and note == "reduced 1280 -> 100 triangles"
    out, note = reduce_triangles(sphere, 100, 0.0001)  # error limit so tight that nothing may collapse
    assert out is sphere and "no triangles could be removed" in note
    out, note = reduce_triangles(sphere, 100, 0.002)  # error limit stops it part-way (280 triangles)
    assert 100 < len(out) < 1280 and "not reachable" in note
    same, note = reduce_triangles(sphere, 5000, 0.01)  # below the target: still a clean no-op
    assert same is sphere and note is None


def test_wedge_import_needs_reduction_to_fit_the_cap():
    from triangle_wedges import import_triangles

    sphere = icosphere(3)  # 1280 triangles -> far more than 300 wedges
    with pytest.raises(ValidationError, match="Reduce to N triangles"):
        import_triangles(triangles=sphere, up_axis="y", max_parts=300)
    result = import_triangles(triangles=sphere, up_axis="y", max_parts=300, reduce_to=140)
    assert result.triangles == 140
    assert 140 <= len(result.parts) <= 300
    assert result.notes[0] == "reduced 1280 -> 140 triangles"
    # the decimated surface still has the sphere's overall size
    assert result.overall_size == pytest.approx((40.0, 40.0, 40.0), rel=0.06)


def test_wedge_import_orientations_stay_exact_after_reduction():
    from config import WEDGE, AppConfig
    from command_generator import generate_commands
    from model import Model, resolve_model
    from rotation import euler_to_matrix
    from triangle_wedges import import_triangles

    result = import_triangles(triangles=icosphere(3), up_axis="y", max_parts=300, reduce_to=120, thickness=0.3)
    cfg = AppConfig()
    model = Model(cfg)
    model.add_many(WEDGE, [dict(size=w.size, position=w.position, orientation=w.orientation) for w in result.parts])
    commands = generate_commands(model)
    assert len(commands) == 4 * len(result.parts)
    for r, w in zip(resolve_model(model), result.parts):
        assert np.allclose(euler_to_matrix(*r.rotation, cfg.rotation), w.orientation, atol=1e-9)


def test_voxel_import_with_reduction():
    from stl_import import import_stl

    sphere = icosphere(3)
    plain = import_stl(triangles=sphere, divisions=16, target_size=32.0, up_axis="y", max_parts=5000, surface_only=True)
    cut = import_stl(triangles=sphere, divisions=16, target_size=32.0, up_axis="y", max_parts=5000,
                     surface_only=True, reduce_to=80)
    assert cut.triangles == 80 and plain.triangles == 1280
    assert cut.notes[0] == "reduced 1280 -> 80 triangles"
    assert cut.overall_size == plain.overall_size or max(cut.overall_size) > 28
    assert plain.voxels > 0 and cut.voxels > 0
    with pytest.raises(ValidationError):
        import_stl(triangles=sphere, divisions=16, up_axis="y", reduce_to=-3)  # would otherwise be silently ignored


def test_progress_covers_both_phases_in_order():
    from triangle_wedges import import_triangles

    seen = []
    import_triangles(triangles=icosphere(3), up_axis="y", max_parts=300, reduce_to=100, progress=seen.append)
    assert seen and all(0.0 <= f <= 1.0 for f in seen)
    assert seen == sorted(seen)  # never goes backwards between the reduce phase and the wedge phase
    assert seen[-1] == pytest.approx(1.0)


def test_max_error_means_the_same_distance_on_coarse_and_dense_meshes():
    # The limit is a distance, so a mesh with 4x smaller triangles must not drift further from the surface.
    deviations = []
    for sub in (2, 3, 4):
        verts, _ = weld_vertices(simplify_triangles(icosphere(sub), max_error=0.01))
        deviations.append(float(np.abs(np.linalg.norm(verts, axis=1) - 1.0).max()))
    assert max(deviations) < 0.01 * 2.0 * 2
    assert max(deviations) / min(deviations) < 2.5
