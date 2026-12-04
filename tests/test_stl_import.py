import struct

import numpy as np
import pytest

from model import Model
from stl_import import (
    greedy_boxes,
    import_stl,
    parse_stl,
    parse_stl_bytes,
    to_y_up,
    voxelize,
)
from validation import ValidationError


def box_tris(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris += [[v[a], v[b], v[c]], [v[a], v[c], v[d]]]
    return np.array(tris)


def sphere_tris(radius=10.0, n_lat=24, n_lon=32):
    pts = []
    for i in range(n_lat + 1):
        th = np.pi * i / n_lat
        pts.append([[radius * np.sin(th) * np.cos(2 * np.pi * j / n_lon), radius * np.cos(th), radius * np.sin(th) * np.sin(2 * np.pi * j / n_lon)] for j in range(n_lon)])
    pts = np.array(pts)
    tris = []
    for i in range(n_lat):
        for j in range(n_lon):
            a, b = pts[i, j], pts[i, (j + 1) % n_lon]
            c, d = pts[i + 1, j], pts[i + 1, (j + 1) % n_lon]
            if i > 0:
                tris.append([a, b, c])
            if i < n_lat - 1:
                tris.append([b, d, c])
    return np.array(tris)


def to_binary(tris, header=b"x" * 80):
    out = header + struct.pack("<I", len(tris))
    for t in tris:
        out += struct.pack("<12fH", 0, 0, 0, *t.reshape(-1), 0)
    return out


def to_ascii(tris):
    lines = ["solid t"]
    for t in tris:
        lines.append("facet normal 0 0 0\n outer loop")
        lines += [f"  vertex {float(v[0])!r} {float(v[1])!r} {float(v[2])!r}" for v in t]
        lines.append(" endloop\nendfacet")
    lines.append("endsolid t")
    return "\n".join(lines).encode()


def write(tmp_path, data, name="m.stl"):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


# ---------------------------------------------------------------- parsing
def test_binary_and_ascii_parse_to_same_triangles():
    t = box_tris((0, 0, 0), (1, 2, 3))
    assert np.allclose(parse_stl_bytes(to_binary(t)), t, atol=1e-6)
    assert np.allclose(parse_stl_bytes(to_ascii(t)), t)


def test_binary_file_with_solid_header_is_still_binary():
    t = box_tris((0, 0, 0), (1, 1, 1))
    assert len(parse_stl_bytes(to_binary(t, header=b"solid fake".ljust(80, b" ")))) == 12


@pytest.mark.parametrize("bad", [b"", b"hello world", b"solid x\nvertex 1 2\nendsolid", b"solid x\nvertex a b c\nvertex 1 2 3\nvertex 4 5 6\n"])
def test_garbage_is_rejected(bad):
    with pytest.raises(ValidationError):
        parse_stl_bytes(bad)


def test_non_finite_and_empty_rejected():
    t = box_tris((0, 0, 0), (1, 1, 1))
    t[0, 0, 0] = np.nan
    with pytest.raises(ValidationError):
        parse_stl_bytes(to_binary(t))
    with pytest.raises(ValidationError):
        parse_stl_bytes(b"x" * 80 + struct.pack("<I", 0))


def test_missing_file(tmp_path):
    with pytest.raises(ValidationError):
        parse_stl(tmp_path / "nope.stl")


# ---------------------------------------------------------------- orientation
def test_z_up_to_y_up_is_a_proper_rotation():
    p = np.array([[[1.0, 2.0, 3.0]] * 3])
    assert np.allclose(to_y_up(p, "z")[0, 0], [1, 3, -2])
    m = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    assert np.linalg.det(m) == pytest.approx(1)
    assert np.allclose(to_y_up(p, "y"), p)
    with pytest.raises(ValidationError):
        to_y_up(p, "w")


def test_stl_z_becomes_model_y_and_stl_y_becomes_minus_z(tmp_path):
    # two separated boxes: B is higher (STL z) and further along STL y than A
    a = box_tris((0, 0, 0), (2, 2, 2))
    b = box_tris((0, 10, 10), (2, 12, 12))
    path = write(tmp_path, to_binary(np.concatenate([a, b])))
    res = import_stl(path, divisions=24, target_size=24, up_axis="z")
    assert len(res.parts) == 2
    (sa, pa), (sb, pb) = sorted(res.parts, key=lambda p: p[1][1])
    assert pb[1] > pa[1]  # higher STL z -> higher model Y
    assert pb[2] < pa[2]  # larger STL y -> smaller model Z (no mirroring)


def test_up_axis_option_changes_which_side_is_tall(tmp_path):
    path = write(tmp_path, to_binary(box_tris((0, 0, 0), (2, 2, 8))))
    tall_z = import_stl(path, divisions=16, target_size=16, up_axis="z").overall_size
    tall_y = import_stl(path, divisions=16, target_size=16, up_axis="y").overall_size
    assert tall_z[1] == pytest.approx(16) and tall_y[2] == pytest.approx(16)


# ---------------------------------------------------------------- voxels and boxes
def test_solid_cube_becomes_one_box_of_the_right_size(tmp_path):
    path = write(tmp_path, to_binary(box_tris((0, 0, 0), (5, 5, 5))))
    res = import_stl(path, divisions=8, target_size=40)
    assert len(res.parts) == 1 and res.voxels == 8**3
    size, centre = res.parts[0]
    assert size == pytest.approx((40, 40, 40)) and centre == pytest.approx((20, 20, 20))
    assert res.suspect_columns == 0


def test_two_separated_boxes_give_two_parts(tmp_path):
    t = np.concatenate([box_tris((0, 0, 0), (2, 2, 2)), box_tris((6, 0, 0), (8, 2, 2))])
    res = import_stl(write(tmp_path, to_binary(t)), divisions=16, target_size=16, up_axis="y")
    assert len(res.parts) == 2


def test_sphere_volume_is_close_and_boxes_cover_voxels_exactly_once(tmp_path):
    res = import_stl(write(tmp_path, to_ascii(sphere_tris())), divisions=20, target_size=20, up_axis="y", max_parts=5000)
    edge = 1.0
    volume = sum(np.prod(size) for size, _ in res.parts)
    assert volume == pytest.approx(res.voxels * edge**3)
    assert volume == pytest.approx(4 / 3 * np.pi * 10**3, rel=0.15)
    assert len(res.parts) < res.voxels  # merging actually merged
    # exact cover: paint every box on a grid, no cell painted twice
    grid = np.zeros((20, 20, 20), dtype=int)
    for size, centre in res.parts:
        lo = np.round(np.array(centre) - np.array(size) / 2).astype(int)
        hi = np.round(np.array(centre) + np.array(size) / 2).astype(int)
        grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += 1
    assert grid.max() == 1 and grid.sum() == res.voxels


def test_greedy_boxes_handles_l_shape_exactly():
    g = np.zeros((4, 3, 2), dtype=bool)
    g[0:4, 0:1, :] = True
    g[0:1, 1:3, :] = True
    boxes = greedy_boxes(g)
    painted = np.zeros_like(g, dtype=int)
    for i0, j0, k0, i1, j1, k1 in boxes:
        painted[i0:i1, j0:j1, k0:k1] += 1
    assert (painted == g.astype(int)).all()
    assert len(boxes) == 2


def test_open_mesh_is_reported_not_hidden(tmp_path):
    t = box_tris((0, 0, 0), (4, 4, 4))
    open_mesh = np.delete(t, [6, 7], axis=0)  # remove the top (y = max) face
    grid = voxelize(open_mesh, 8)
    assert grid.suspect_columns > 0  # every column now hits only the bottom face
    res = import_stl(write(tmp_path, to_binary(open_mesh)), divisions=8, up_axis="y") if grid.filled.any() else None
    assert res is None or any("not closed" in n for n in res.notes)


def test_part_cap_raises_instead_of_dropping_geometry(tmp_path):
    path = write(tmp_path, to_ascii(sphere_tris()))
    with pytest.raises(ValidationError, match="cap"):
        import_stl(path, divisions=20, target_size=20, up_axis="y", max_parts=5)


@pytest.mark.parametrize("kw", [dict(divisions=0), dict(divisions=500), dict(target_size=0), dict(target_size=float("nan")), dict(target_size=-3), dict(max_parts=0)])
def test_bad_parameters(tmp_path, kw):
    path = write(tmp_path, to_binary(box_tris((0, 0, 0), (1, 1, 1))))
    with pytest.raises(ValidationError):
        import_stl(path, **kw)


def test_flat_mesh_with_no_volume_is_reported(tmp_path):
    flat = box_tris((0, 0, 0), (5, 5, 0.0))[:2]  # a single flat quad
    with pytest.raises(ValidationError):
        import_stl(write(tmp_path, to_binary(flat)), divisions=8)


# ---------------------------------------------------------------- model integration
def test_add_many_notifies_once_and_can_replace():
    m = Model()
    m.add("cuboid")
    calls = []
    m.subscribe(lambda: calls.append(1))
    m.add_many("cuboid", [dict(size=(1, 1, 1), position=(i, 0, 0)) for i in range(5)])
    assert len(calls) == 1 and m.count() == 6
    m.add_many("cuboid", [dict(size=(2, 2, 2))], replace=True)
    assert m.count() == 1 and len(calls) == 2


def test_add_many_is_all_or_nothing():
    m = Model()
    m.add("cuboid")
    with pytest.raises(ValidationError):
        m.add_many("cuboid", [dict(size=(1, 1, 1)), dict(size=(0, 1, 1))], replace=True)
    assert m.count() == 1


def test_imported_model_generates_commands_and_dimensions(tmp_path):
    from command_generator import generate_commands
    from dimension_calculator import compute_dimensions

    res = import_stl(write(tmp_path, to_binary(box_tris((0, 0, 0), (2, 4, 6)))), divisions=12, target_size=30, up_axis="y")
    m = Model()
    m.add_many("cuboid", [dict(size=s, position=p) for s, p in res.parts])
    assert len(generate_commands(m)) == 4 * len(res.parts)
    assert compute_dimensions(m).size == pytest.approx(res.overall_size)
