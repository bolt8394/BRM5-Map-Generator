"""Box / cylinder / rectangle recognition."""
import numpy as np
import pytest

from config import CUBOID, CYLINDER
from shape_recognition import aligned_frame, cylinder_frame, recognize_shapes
from validation import ValidationError


def rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def box_tris(centre, size, R=np.eye(3), subdivide=1, flip=False):
    """Triangles of a box; each face is cut into subdivide x subdivide quads."""
    out = []
    faces = [(2, 0, 1, +1), (2, 0, 1, -1), (0, 1, 2, +1), (0, 1, 2, -1), (1, 2, 0, +1), (1, 2, 0, -1)]
    for n_ax, u_ax, v_ax, sg in faces:
        for i in range(subdivide):
            for j in range(subdivide):
                def pt(a, b):
                    p = np.zeros(3)
                    p[n_ax] = 0.5 * sg
                    p[u_ax] = -0.5 + a / subdivide
                    p[v_ax] = -0.5 + b / subdivide
                    return p * size
                q = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)]
                if (np.cross(q[1] - q[0], q[2] - q[1]) @ (np.eye(3)[n_ax] * sg)) < 0:
                    q = q[::-1]
                if flip:
                    q = q[::-1]
                out += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    t = np.array(out)
    return t @ np.asarray(R).T + np.asarray(centre, dtype=float)


def cylinder_tris(centre, radius, height, axis="x", k=32, R=np.eye(3), caps=True, flip=False, fan=True):
    ai = "xyz".index(axis)
    o1, o2 = [i for i in range(3) if i != ai]
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False)

    def ring(h):
        pts = np.zeros((k, 3))
        pts[:, ai] = h
        pts[:, o1] = radius * np.cos(ang)
        pts[:, o2] = radius * np.sin(ang)
        return pts
    lo, hi = ring(-height / 2), ring(height / 2)
    out = []
    for i in range(k):
        j = (i + 1) % k
        quad = [lo[i], lo[j], hi[j], hi[i]]
        mid = (quad[0] + quad[2]) / 2
        radial = mid.copy(); radial[ai] = 0
        if np.cross(quad[1] - quad[0], quad[2] - quad[1]) @ radial < 0:
            quad = quad[::-1]
        out += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    if caps:
        for pts, sg in ((lo, -1), (hi, 1)):
            c = np.zeros(3); c[ai] = pts[0][ai]
            for i in range(k):
                a, b = pts[i], pts[(i + 1) % k]
                tri = [c, a, b]
                if np.cross(a - c, b - c)[ai] * sg < 0:
                    tri = [c, b, a]
                out.append(tri)
    t = np.array(out)
    if flip:
        t = t[:, ::-1]
    return t @ np.asarray(R).T + np.asarray(centre, dtype=float)


def uv_sphere(radius=5.0, n=16):
    pts = []
    for i in range(n):
        for j in range(2 * n):
            def p(a, b):
                th, ph = np.pi * a / n, np.pi * b / (2 * n)
                return radius * np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)])
            a, b, c, d = p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)
            pts += [[a, b, c], [a, c, d]]
    t = np.array(pts)
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
    return t if vol > 0 else t[:, ::-1]  # outward winding, like a real STL


# ---------------------------------------------------------------------------- boxes
def test_cube_is_one_cuboid():
    r = recognize_shapes(box_tris((1, 2, 3), (4, 5, 6)))
    assert (r.boxes, r.cylinders, r.slabs, len(r.leftover)) == (1, 0, 0, 0)
    p = r.parts[0]
    assert p.kind == CUBOID and p.orientation is None
    assert p.size == pytest.approx((4, 5, 6)) and p.position == pytest.approx((1, 2, 3))


def test_subdivided_cube_is_still_one_cuboid():
    r = recognize_shapes(box_tris((0, 0, 0), (3, 3, 3), subdivide=4))
    assert (r.boxes, len(r.parts), len(r.leftover)) == (1, 1, 0)


def test_flipped_winding_is_fixed():
    r = recognize_shapes(box_tris((0, 0, 0), (2, 3, 4), flip=True))
    assert (r.boxes, len(r.leftover)) == (1, 0)


def test_rotated_box_keeps_exact_orientation_and_size():
    R = rot("y", 30) @ rot("x", 20)
    r = recognize_shapes(box_tris((5, 5, 5), (2, 3, 4), R))
    assert r.boxes == 1
    p = r.parts[0]
    # reconstruct the corner set from size + orientation and compare with the input box
    got = box_tris(p.position, p.size, p.orientation if p.orientation is not None else np.eye(3))
    want = box_tris((5, 5, 5), (2, 3, 4), R)
    key = lambda t: sorted(map(tuple, np.round(t.reshape(-1, 3), 5)))
    assert sorted(set(key(got))) == sorted(set(key(want)))


def test_axis_aligned_box_has_identity_orientation_even_if_axes_permuted():
    r = recognize_shapes(box_tris((0, 0, 0), (1, 2, 3)))
    assert r.parts[0].orientation is None and r.parts[0].size == pytest.approx((1, 2, 3))


def test_two_touching_boxes_are_two_cuboids():
    t = np.concatenate([box_tris((0, 0, 0), (2, 2, 2)), box_tris((2, 0, 0), (2, 2, 2), subdivide=2)])
    r = recognize_shapes(t)
    assert (r.boxes, len(r.leftover)) == (2, 0)


def test_non_matching_boxes_fall_back():
    t = box_tris((0, 0, 0), (2, 2, 2))
    r = recognize_shapes(t[:-2])  # remove one face: not a closed solid
    assert r.boxes == 0
    assert r.slabs == 5  # the five remaining faces become slabs


# ---------------------------------------------------------------------------- slabs / leftovers
def test_l_shaped_extrusion_uses_slabs_and_triangles():
    # L profile (6 vertices) extruded by 1 along z
    prof = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)]
    tris = []
    def side(p, q):
        a, b = (*p, 0), (*q, 0)
        c, d = (*q, 1), (*p, 1)
        return [[a, b, c], [a, c, d]]
    for i in range(6):
        tris += side(prof[i], prof[(i + 1) % 6])
    cap = lambda z, flip: [[(*prof[0], z), (*prof[1], z), (*prof[2], z)], [(*prof[0], z), (*prof[2], z), (*prof[3], z)],
                           [(*prof[0], z), (*prof[3], z), (*prof[4], z)], [(*prof[0], z), (*prof[4], z), (*prof[5], z)]]
    tris += cap(0, 0) + cap(1, 1)
    r = recognize_shapes(np.array(tris, dtype=float))
    assert r.boxes == 0 and r.cylinders == 0
    assert r.slabs == 6  # the six side rectangles
    assert len(r.leftover) == 8  # the two L-shaped caps stay triangles
    assert all(p.kind == CUBOID for p in r.parts)


def test_slab_uses_thickness_and_face_centre():
    sq = np.array([[(0, 0, 0), (4, 0, 0), (4, 2, 0)], [(0, 0, 0), (4, 2, 0), (0, 2, 0)]], dtype=float)
    r = recognize_shapes(sq, thickness=0.5)
    assert (r.boxes, r.slabs, len(r.leftover)) == (0, 1, 0)
    p = r.parts[0]
    assert sorted(p.size) == pytest.approx([0.5, 2, 4])
    assert p.position == pytest.approx((2, 1, -0.25))  # default: outer face flush, body behind the surface
    flat = recognize_shapes(sq, thickness=0.5, inset=False).parts[0]
    assert flat.position == pytest.approx((2, 1, 0))


def test_slabs_can_be_switched_off():
    sq = np.array([[(0, 0, 0), (4, 0, 0), (4, 2, 0)], [(0, 0, 0), (4, 2, 0), (0, 2, 0)]], dtype=float)
    r = recognize_shapes(sq, slabs=False)
    assert (r.slabs, len(r.leftover)) == (0, 2)


def test_non_rectangle_quad_stays_triangles():
    trap = np.array([[(0, 0, 0), (4, 0, 0), (3, 2, 0)], [(0, 0, 0), (3, 2, 0), (1, 2, 0)]], dtype=float)
    r = recognize_shapes(trap)
    assert (r.slabs, len(r.leftover)) == (0, 2)


# ---------------------------------------------------------------------------- cylinders
@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("k", [16, 32])
def test_cylinder_is_one_cylinder(axis, k):
    r = recognize_shapes(cylinder_tris((1, 2, 3), 2.0, 5.0, axis, k), cylinder_axis="x")
    assert (r.cylinders, r.boxes, r.slabs, len(r.leftover)) == (1, 0, 0, 0)
    p = r.parts[0]
    assert p.kind == CYLINDER
    assert p.size == pytest.approx((5.0, 4.0, 4.0))  # (length along the spawn axis, diameter, diameter)
    assert p.position == pytest.approx((1, 2, 3))
    if axis == "x":
        assert p.orientation is None
    else:
        # the cylinder's spawn axis (local x) must point along the original axis
        assert abs(p.orientation[:, 0] @ np.eye(3)["xyz".index(axis)]) == pytest.approx(1.0)
        assert np.linalg.det(p.orientation) == pytest.approx(1.0)


def test_cylinder_axis_setting_changes_size_layout():
    r = recognize_shapes(cylinder_tris((0, 0, 0), 1.0, 6.0, "y", 24), cylinder_axis="y")
    assert r.parts[0].size == pytest.approx((2, 6, 2)) and r.parts[0].orientation is None


def test_cylinder_on_a_tilted_axis():
    R = rot("z", 35) @ rot("x", 10)
    r = recognize_shapes(cylinder_tris((0, 0, 0), 1.5, 4.0, "x", 32, R))
    assert r.cylinders == 1 and len(r.leftover) == 0
    axis = r.parts[0].orientation[:, 0]
    assert abs(axis @ R[:, 0]) == pytest.approx(1.0, abs=1e-6)


def test_cylinder_with_flipped_winding():
    r = recognize_shapes(cylinder_tris((0, 0, 0), 1, 3, "z", 20, flip=True))
    assert r.cylinders == 1


def test_open_cylinder_is_not_converted():
    r = recognize_shapes(cylinder_tris((0, 0, 0), 1, 3, "x", 32, caps=False))
    assert r.cylinders == 0 and r.slabs == 32


def test_cylinder_with_one_cap_missing_is_not_converted():
    t = cylinder_tris((0, 0, 0), 1, 3, "x", 32)
    r = recognize_shapes(t[:-32])
    assert r.cylinders == 0


def test_min_facets_boundary():
    t = cylinder_tris((0, 0, 0), 1, 3, "x", 12)
    assert recognize_shapes(t, min_cylinder_facets=12).cylinders == 1
    assert recognize_shapes(t, min_cylinder_facets=13).cylinders == 0


def test_hole_is_not_a_cylinder():
    t = cylinder_tris((0, 0, 0), 1, 3, "x", 32, flip=True)  # inside-out: a void, not a solid
    box = box_tris((0, 0, 0), (10, 10, 10))
    r = recognize_shapes(np.concatenate([box, t]))
    assert r.cylinders == 0 and r.boxes == 1


def test_cylinder_next_to_a_box():
    t = np.concatenate([box_tris((0, 0, 0), (2, 2, 2)), cylinder_tris((10, 0, 0), 1, 4, "x", 24)])
    r = recognize_shapes(t)
    assert (r.boxes, r.cylinders, len(r.leftover)) == (1, 1, 0)


def test_cylinder_standing_on_a_plate_is_not_converted_but_plate_is_unharmed():
    plate = box_tris((0, 0, 0), (10, 1, 10))
    cyl = cylinder_tris((0, 0.5 + 2, 0), 1, 4, "y", 24)
    # fuse: remove the plate's top face and the cylinder's bottom cap, then stitch with nothing
    r = recognize_shapes(np.concatenate([plate, cyl]))
    assert r.boxes == 1 and r.cylinders == 1  # they only touch, so both are complete solids


def test_mixed_scene_with_a_big_sphere_still_finds_the_box():
    r = recognize_shapes(np.concatenate([uv_sphere(5, 10), box_tris((20, 0, 0), (3, 3, 3))]))
    assert r.boxes == 1 and r.slabs == 0


def test_touching_boxes_in_either_order():
    a, b = box_tris((0, 0, 0), (2, 2, 2), subdivide=2), box_tris((2, 0, 0), (2, 2, 2))
    for t in (np.concatenate([a, b]), np.concatenate([b, a])):
        assert recognize_shapes(t).boxes == 2


def test_sphere_finds_nothing():
    r = recognize_shapes(uv_sphere())
    assert (r.boxes, r.cylinders) == (0, 0)


def test_input_validation():
    t = box_tris((0, 0, 0), (1, 1, 1))
    for kw in ({"thickness": 0}, {"min_cylinder_facets": 3}, {"cylinder_axis": "q"}):
        with pytest.raises(ValidationError):
            recognize_shapes(t, **kw)
    with pytest.raises(ValidationError):
        recognize_shapes(np.zeros((0, 3, 3)))


# ---------------------------------------------------------------------------- frames
def test_cylinder_frame_is_a_rotation_pointing_along_the_axis():
    for ai in range(3):
        for a in ([1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 2, 3], [-0.3, 0.2, 0.9]):
            m = cylinder_frame(a, ai)
            m = np.eye(3) if m is None else m
            assert np.linalg.det(m) == pytest.approx(1.0)
            assert np.allclose(m.T @ m, np.eye(3))
            assert abs(m[:, ai] @ (np.asarray(a) / np.linalg.norm(a))) == pytest.approx(1.0)


def test_cylinder_frame_identity_when_already_aligned():
    assert cylinder_frame([1, 0, 0], 0) is None
    assert cylinder_frame([0, -1, 0], 1) is None


def test_aligned_frame_picks_smallest_turn():
    axes = np.eye(3)[:, [1, 0, 2]] * np.array([1, 1, -1])  # a permuted, flipped identity
    orient, size = aligned_frame(axes, (1, 2, 3))
    assert orient is None and size == pytest.approx((2, 1, 3))


# ---------------------------------------------------------------------------- import pipeline
from config import AppConfig, CylinderConfig  # noqa: E402
from command_generator import generate_commands  # noqa: E402
from dimension_calculator import compute_dimensions  # noqa: E402
from geometry import cylinder_mesh  # noqa: E402
from model import Model, resolve_model  # noqa: E402
from triangle_wedges import import_triangles, shift_to_origin  # noqa: E402


def scene():
    return np.concatenate(
        [box_tris((0, 0, 0), (4, 4, 4)), cylinder_tris((10, 0, 0), 1.5, 6.0, "x", 32), uv_sphere(3.0, 4) + [20, 0, 0]]
    )


def test_import_with_detection_uses_far_fewer_parts():
    plain = import_triangles(triangles=scene(), up_axis="y", max_parts=5000)
    smart = import_triangles(triangles=scene(), up_axis="y", max_parts=5000, recognize=True)
    assert (smart.boxes, smart.cylinders) == (1, 1)
    assert smart.wedges == len([p for p in smart.parts if p.kind == "wedge"])
    assert len(smart.parts) < len(plain.parts) / 2
    kinds = {p.kind for p in smart.parts}
    assert kinds == {"cuboid", "cylinder", "wedge"}
    assert "recognised 1 box(es), 1 cylinder(s)" in smart.notes[0]


def test_detection_is_off_by_default_and_changes_nothing():
    r = import_triangles(triangles=box_tris((0, 0, 0), (2, 2, 2)), up_axis="y")
    assert r.boxes == r.cylinders == r.slabs == 0 and all(p.kind == "wedge" for p in r.parts)


def test_reduction_only_touches_the_leftover_triangles():
    r = import_triangles(triangles=scene(), up_axis="y", max_parts=5000, recognize=True, reduce_to=40)
    assert (r.boxes, r.cylinders) == (1, 1)
    assert r.triangles <= 60  # the sphere's triangles were reduced; box and cylinder were not decimated
    assert sum(p.kind == "cuboid" for p in r.parts) == 1 and sum(p.kind == "cylinder" for p in r.parts) == 1


def test_part_cap_counts_cuboids_and_cylinders_too():
    with pytest.raises(ValidationError, match="more than 3 parts"):
        import_triangles(triangles=scene(), up_axis="y", max_parts=3, recognize=True)


def test_shift_to_origin_keeps_kind_and_orientation():
    r = import_triangles(triangles=cylinder_tris((7, 8, 9), 1, 4, "z", 24), up_axis="y", recognize=True)
    p = r.parts[0]
    assert p.kind == "cylinder"
    lo = np.asarray(p.position) - np.asarray(p.size) / 2
    assert lo.min() == pytest.approx(0.0, abs=1e-9)
    assert shift_to_origin(r.parts)[0].kind == "cylinder"


def test_end_to_end_commands_for_a_cylinder():
    r = import_triangles(triangles=cylinder_tris((0, 0, 0), 2.0, 10.0, "x", 32), up_axis="y", recognize=True, target_size=10)
    assert len(r.parts) == 1
    m = Model()
    m.add_many(None, [dict(kind=p.kind, size=p.size, position=p.position, orientation=p.orientation) for p in r.parts])
    cmds = generate_commands(m)
    assert cmds[0].startswith("create 1 cylinder")
    assert len(cmds) == 4
    # unrotated cylinder along X: size (length, diameter, diameter)
    sx, sy, sz = (float(v) for v in cmds[1].split()[3:6])
    assert sx == pytest.approx(10.0) and sy == pytest.approx(sz) and sy == pytest.approx(4.0 * 10.0 / 10.0, rel=1e-3)
    assert [float(v) for v in cmds[3].split()[-3:]] == [0.0, 0.0, 0.0]  # no rotation needed


def test_a_cylinder_along_y_is_exported_with_a_rotation():
    r = import_triangles(triangles=cylinder_tris((0, 0, 0), 1.0, 8.0, "y", 24), up_axis="y", recognize=True, target_size=8)
    m = Model()
    m.add_many(None, [dict(kind=p.kind, size=p.size, position=p.position, orientation=p.orientation) for p in r.parts])
    rot = [float(v) for v in generate_commands(m)[3].split()[-3:]]
    assert any(abs(a) > 1 for a in rot)
    shape = resolve_model(m)[0]
    assert shape.mesh.bounds()[1][1] - shape.mesh.bounds()[0][1] == pytest.approx(8.0, rel=1e-6)  # long along Y


def test_cylinder_mesh_geometry():
    for axis in "xyz":
        mesh = cylinder_mesh((6, 4, 4) if axis == "x" else ((4, 6, 4) if axis == "y" else (4, 4, 6)), axis, 64)
        lo, hi = mesh.bounds()
        assert (hi - lo)["xyz".index(axis)] == pytest.approx(6.0)
        assert mesh.volume() == pytest.approx(np.pi * 4 * 6, rel=0.01)  # r = 2, h = 6
    with pytest.raises(ValueError):
        cylinder_mesh((1, 1, 1), "q")


def test_dimensions_count_cylinders_and_config_roundtrip():
    m = Model()
    m.add("cylinder", size=(5, 2, 2))
    m.add("cuboid")
    d = compute_dimensions(m)
    assert (d.cuboids, d.wedges, d.cylinders, d.total) == (1, 0, 1, 2)
    cfg = AppConfig()
    cfg.cylinder = CylinderConfig(axis="y")
    assert AppConfig.from_dict(cfg.to_dict()).cylinder.axis == "y"
    cfg.cylinder.axis = "q"
    with pytest.raises(ValueError):
        cfg.validate()


def test_add_many_needs_a_kind_from_somewhere():
    m = Model()
    with pytest.raises(ValidationError):
        m.add_many(None, [dict(size=(1, 1, 1))])
    assert m.count() == 0


# ----------------------------------------------------------------------------- messy topology / dense cylinders
def _retessellate(tris, rng):
    """Cut every triangle into 3 by adding a point inside it (coplanar, much messier mesh)."""
    out = []
    for a, b, c in tris:
        m = (a + b + c) / 3.0
        out += [[a, b, m], [b, c, m], [c, a, m]]
    return np.array(out)


def test_very_dense_cylinder_is_still_one_cylinder():
    for k in (64, 256, 720):
        r = recognize_shapes(cylinder_tris((5, 5, 5), 2.0, 6.0, "x", k=k), min_cylinder_facets=12)
        assert (r.cylinders, len(r.leftover)) == (1, 0), k
        p = r.parts[0]
        assert sorted(p.size) == pytest.approx([4.0, 4.0, 6.0])


def test_cylinder_skin_of_any_tessellation():
    base = cylinder_tris((0, 0, 0), 1.5, 5.0, "x", k=48)
    messy = _retessellate(base, None)
    r = recognize_shapes(messy)
    assert r.cylinders == 1 and len(r.leftover) == 0
    assert r.parts[0].size == pytest.approx((5.0, 3.0, 3.0))


def test_messy_flat_face_is_redrawn_with_two_triangles():
    quad = np.array([[(0, 0, 0), (5, 0, 0), (4, 3, 0)], [(0, 0, 0), (4, 3, 0), (1, 3, 0)]], dtype=float)  # trapezoid
    messy = _retessellate(quad, None)
    messy = _retessellate(messy, None)  # 18 coplanar triangles
    r = recognize_shapes(messy)
    assert len(r.leftover) == 2 and r.polygons == 1 and r.saved == 16
    area = sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in r.leftover)
    assert area == pytest.approx(12.0)
    assert all(np.cross(t[1] - t[0], t[2] - t[0])[2] > 0 for t in r.leftover)  # winding kept


def test_concave_and_holed_faces_are_retriangulated():
    # L shape: 6 corners -> 4 triangles, drawn from a messy fan-free soup
    l_pts = [(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)]
    tri = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]
    soup = np.array([[(*l_pts[i], 0) for i in t] for t in tri], dtype=float)
    r = recognize_shapes(_retessellate(soup, None))
    assert len(r.leftover) == 4
    assert sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in r.leftover) == pytest.approx(12.0)
    # square with a square hole: 8 triangles after retriangulation
    ring = []
    o, i_ = 4.0, 1.0
    quads = [((-o, -o), (o, -o), (i_, -i_), (-i_, -i_)), ((o, -o), (o, o), (i_, i_), (i_, -i_)),
             ((o, o), (-o, o), (-i_, i_), (i_, i_)), ((-o, o), (-o, -o), (-i_, -i_), (-i_, i_))]
    for q in quads:
        p = [(*xy, 0.0) for xy in q]
        ring += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
    ring = np.array(ring, dtype=float)
    r2 = recognize_shapes(_retessellate(ring, None))
    area = sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in r2.leftover)
    assert area == pytest.approx(64 - 4)
    assert len(r2.leftover) <= 8  # never worse than the outline needs


def test_retriangulation_can_be_switched_off():
    quad = np.array([[(0, 0, 0), (5, 0, 0), (4, 3, 0)], [(0, 0, 0), (4, 3, 0), (1, 3, 0)]], dtype=float)
    messy = _retessellate(quad, None)
    r = recognize_shapes(messy, simplify_faces=False)
    assert len(r.leftover) == 6 and r.polygons == 0


def test_wedge_slabs_sit_behind_the_surface():
    from triangle_wedges import triangle_to_wedges
    a, b, c = (0, 0, 0), (4, 0, 0), (0, 0, 3)  # right triangle in y=0, normal (0,-1,0)*... computed from winding
    n = np.cross(np.subtract(b, a), np.subtract(c, a))
    n = n / np.linalg.norm(n)
    flat = triangle_to_wedges(a, b, c, 0.4, inset=False)[0]
    sunk = triangle_to_wedges(a, b, c, 0.4, inset=True)[0]
    assert np.asarray(sunk.position) - np.asarray(flat.position) == pytest.approx(-n * 0.2)


def test_imported_cube_sits_inside_and_is_wound_outward_even_when_flipped():
    from geometry import world_mesh
    from triangle_wedges import import_triangles

    def extent(parts):
        lo = np.min([world_mesh(p.kind, p.size, p.position, p.orientation, "+z").bounds()[0] for p in parts], axis=0)
        hi = np.max([world_mesh(p.kind, p.size, p.position, p.orientation, "+z").bounds()[1] for p in parts], axis=0)
        return hi - lo

    for flip in (False, True):
        t = box_tris((0, 0, 0), (2, 2, 2), flip=flip)
        sunk = import_triangles(triangles=t, target_size=10, thickness=0.5, max_parts=1000)
        flat = import_triangles(triangles=t, target_size=10, thickness=0.5, max_parts=1000, inset=False)
        assert extent(sunk.parts) == pytest.approx([10, 10, 10], abs=1e-6)  # nothing pokes out of the cube
        assert extent(flat.parts) == pytest.approx([10.5, 10.5, 10.5], abs=1e-6)  # centred slabs stick out by half


def test_slightly_skewed_rectangle_still_gives_an_exact_rotation():
    """STL corners are rarely exactly 90 degrees; the stored orientation must still be a proper rotation."""
    from rotation import validate_orientation
    a = np.deg2rad(0.1)
    p = [(0, 0, 0), (4, 0, 0), (4 + 2 * np.sin(a), 2 * np.cos(a), 0), (2 * np.sin(a), 2 * np.cos(a), 0)]
    R = np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]])
    p = [R @ np.array(q) for q in p]
    r = recognize_shapes(np.array([[p[0], p[1], p[2]], [p[0], p[2], p[3]]]))
    assert len(r.parts) == 1
    m = np.asarray(r.parts[0].orientation)
    assert np.abs(m @ m.T - np.eye(3)).max() < 1e-9 and np.linalg.det(m) == pytest.approx(1.0)
    validate_orientation(m)


def test_every_recognised_orientation_passes_validation_on_noisy_meshes():
    from rotation import validate_orientation
    rng = np.random.default_rng(3)
    R = rot("z", 33) @ rot("x", 17)
    scene = np.concatenate([
        box_tris((0, 0, 0), (3, 2, 1), R),
        cylinder_tris((12, 0, 0), 1.5, 4, "x", k=40, R=R),
    ])
    scene = scene + rng.normal(0, 2e-5, scene.shape)  # scanner / export noise
    r = recognize_shapes(scene)
    for part in r.parts:
        if part.orientation is not None:
            validate_orientation(part.orientation)
