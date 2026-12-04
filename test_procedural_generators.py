import math

import numpy as np
import pytest

import terrain_generator as tg
from config import CUBOID
from model import Model
from procedural_generators import (
    BuildingParams,
    RoadParams,
    generate_building_specs,
    generate_road_specs,
    parse_waypoints,
)
from validation import ValidationError


def test_parse_waypoints_accepts_commas_spaces_and_ignores_comments():
    assert parse_waypoints("# start\n0, 0\n10 0\n10; 20") == ((0.0, 0.0), (10.0, 0.0), (10.0, 20.0))


def test_parse_waypoints_rejects_bad_or_insufficient_points():
    with pytest.raises(ValidationError):
        parse_waypoints("0, 0\n1, 2, 3")
    with pytest.raises(ValidationError):
        parse_waypoints("0, 0\n0, 0")


def test_road_generator_segments_straight_and_curved_paths():
    specs = generate_road_specs(RoadParams(
        points=((0, 0), (30, 0), (30, 20)), width=8, thickness=0.5, max_segment_length=10,
        markings=False,
    ))
    # One slab per straight leg plus one corner join pad; no fixed-length subdivision.
    assert len(specs) == 3
    assert all(spec["kind"] == CUBOID for spec in specs)
    assert all(spec["size"][1] == pytest.approx(0.5) for spec in specs)
    assert all(spec["position"][1] == pytest.approx(-0.25) for spec in specs)
    # First segment follows +X; the second leg follows +Z.
    assert np.allclose(specs[0]["orientation"] @ np.array([1.0, 0.0, 0.0]), [1, 0, 0], atol=1e-8)
    assert np.allclose(specs[1]["orientation"] @ np.array([1.0, 0.0, 0.0]), [0, 0, 1], atol=1e-8)
    assert specs[2]["size"] == pytest.approx((8, 0.5, 8))


def test_road_generator_rejects_part_explosion():
    points = tuple((float(i), float(i % 2) * 10.0) for i in range(12))
    params = RoadParams(points=points, max_parts=10, markings=False)
    with pytest.raises(ValidationError, match="more than 10 parts"):
        generate_road_specs(params)


def test_straight_road_uses_one_surface_part_even_with_collinear_waypoints():
    specs = generate_road_specs(RoadParams(
        points=((0, 0), (10, 0), (20, 0), (55, 0)), markings=False
    ))
    assert len(specs) == 1
    assert specs[0]["size"][0] == pytest.approx(55.055)
    assert specs[0]["position"] == pytest.approx((27.5, -0.3, 0.0))


def test_road_origin_offset_moves_path_in_xyz():
    specs = generate_road_specs(RoadParams(
        points=((0, 0), (20, 0)), surface_y=3, origin=(100, 12, -40), markings=False
    ))
    assert specs[0]["position"] == pytest.approx((110, 14.7, -40))


def test_road_markings_add_white_lane_dividers_and_edge_lines():
    specs = generate_road_specs(RoadParams(points=((0, 0), (30, 0)), width=10,
                                          max_segment_length=30, lane_count=2))
    white = [s for s in specs if s["color"] == (245, 245, 240)]
    assert len(white) >= 5  # two solid edges and multiple broken centre-line dashes
    assert all(s["position"][1] > 0 for s in white)


def test_road_waypoints_can_follow_an_outer_edge_instead_of_the_centreline():
    centre = generate_road_specs(RoadParams(points=((0, 0), (20, 0)), width=8,
                                           markings=False, path_alignment="centreline"))
    left = generate_road_specs(RoadParams(points=((0, 0), (20, 0)), width=8,
                                         markings=False, path_alignment="left_edge"))
    right = generate_road_specs(RoadParams(points=((0, 0), (20, 0)), width=8,
                                          markings=False, path_alignment="right_edge"))
    assert centre[0]["position"][2] == pytest.approx(0)
    assert left[0]["position"][2] == pytest.approx(-4)
    assert right[0]["position"][2] == pytest.approx(4)


def test_road_edge_markings_mitre_to_a_common_outer_corner():
    specs = generate_road_specs(RoadParams(points=((0, 0), (20, 0), (20, 20)),
                                          width=8, max_segment_length=50))
    edge_lines = [s for s in specs if s["color"] == (245, 245, 240) and s["size"][2] == pytest.approx(0.18)]
    # The two left-edge line pieces share the computed 90-degree mitre at approximately (16.09, 3.91).
    ends = []
    for s in edge_lines:
        ends.extend([(s["position"][0] - (s["orientation"] @ np.array([1, 0, 0]))[0] * s["size"][0] / 2,
                      s["position"][2] - (s["orientation"] @ np.array([1, 0, 0]))[2] * s["size"][0] / 2),
                     (s["position"][0] + (s["orientation"] @ np.array([1, 0, 0]))[0] * s["size"][0] / 2,
                      s["position"][2] + (s["orientation"] @ np.array([1, 0, 0]))[2] * s["size"][0] / 2)])
    assert any(math.dist(p, (16.09, 3.91)) < 0.03 for p in ends)


def test_building_generator_produces_valid_modular_specs_and_doorway():
    specs = generate_building_specs(BuildingParams(room_layout="center_fed"))
    assert len(specs) > 10
    assert all(s["kind"] == CUBOID for s in specs)
    assert all(min(s["size"]) > 0 for s in specs)
    # Ground-floor front wall is split around the doorway: two side panels + lintel.
    front_wall = [s for s in specs if s["size"][2] == pytest.approx(1.0)
                  and s["position"][2] == pytest.approx(-12 + 0.5)
                  and s["position"][1] < 12]
    assert len(front_wall) == 3
    # Model validation accepts the generated output as a single bulk addition.
    model = Model()
    created = model.add_many(None, specs)
    assert len(created) == len(specs)


@pytest.mark.parametrize("layout", ["center_fed", "corner_fed", "random", "mixed"])
def test_building_room_layouts_are_valid_model_specs_and_reproducible(layout):
    params = BuildingParams(room_layout=layout, room_seed=71, floors=3)
    first = generate_building_specs(params)
    second = generate_building_specs(params)
    assert first == second
    assert len(first) > 20
    assert all(s["kind"] == CUBOID and min(s["size"]) > 0 for s in first)
    model = Model()
    assert len(model.add_many(None, first)) == len(first)


def test_random_building_layout_can_select_both_plan_types():
    # Distinct seeds should be able to choose either random plan.
    from procedural_generators import _make_room_plan
    plans = {_make_room_plan(BuildingParams(room_seed=seed))[1] for seed in range(20)}
    assert plans == {"center_fed", "corner_fed"}


def test_mixed_room_layout_uses_both_plan_types_across_floors_deterministically():
    from procedural_generators import _make_floor_room_plans, _make_room_plan
    params = BuildingParams(room_layout="mixed", room_seed=71, floors=4)
    rng, layout, corner_side = _make_room_plan(params)
    plans = _make_floor_room_plans(params, rng, layout, corner_side)
    rng2, layout2, corner_side2 = _make_room_plan(params)
    assert plans == _make_floor_room_plans(params, rng2, layout2, corner_side2)
    assert {plan[0] for plan in plans} == {"center_fed", "corner_fed"}
    assert len(generate_building_specs(params)) > 20


def test_staircase_rejects_player_too_wide_or_insufficient_headroom():
    with pytest.raises(ValidationError, match="stair width.*4.2"):
        generate_building_specs(BuildingParams(floors=2, stair_width=4.0))
    with pytest.raises(ValidationError, match="clear storey height.*6.6"):
        generate_building_specs(BuildingParams(floors=2, floor_height=7.0, floor_thickness=0.8, door_height=5.0))


def test_building_generator_rejects_invalid_room_layout():
    with pytest.raises(ValidationError, match="room layout"):
        generate_building_specs(BuildingParams(room_layout="open-plan"))


def test_building_generator_rejects_invalid_dimensions_and_part_limits():
    with pytest.raises(ValidationError, match="wall thickness"):
        generate_building_specs(BuildingParams(width=10, depth=10, wall_thickness=5))
    with pytest.raises(ValidationError, match="more than"):
        generate_building_specs(BuildingParams(max_parts=5))


@pytest.mark.parametrize("architectural_style", [
    "institutional", "rundown", "industrial", "generic", "random"
])
def test_architectural_styles_generate_valid_specs(architectural_style):
    params = BuildingParams(architectural_style=architectural_style, width=40, depth=36,
                           floors=2, room_seed=82, window_mode="consistent")
    specs = generate_building_specs(params)
    assert specs
    assert all(s["kind"] == CUBOID and min(s["size"]) > 0 for s in specs)
    model = Model()
    assert len(model.add_many(None, specs)) == len(specs)


def test_building_origin_overrides_legacy_centre_and_shifts_geometry():
    base = generate_building_specs(BuildingParams(floors=1, origin=(0, 0, 0)))
    shifted = generate_building_specs(BuildingParams(floors=1, origin=(100, 20, -50)))
    assert shifted[0]["position"] == pytest.approx((base[0]["position"][0] + 100,
                                                     base[0]["position"][1] + 20,
                                                     base[0]["position"][2] - 50))


def test_building_generator_rejects_unknown_architectural_style():
    with pytest.raises(ValidationError, match="architectural style"):
        generate_building_specs(BuildingParams(architectural_style="skyscraper"))


@pytest.mark.parametrize("landform", tg.LANDFORMS)
def test_terrain_landforms_are_deterministic_and_fit_volume(landform):
    params = tg.TerrainParams(width=50, height=20, depth=40, polys=80, seed=23,
                              kind=tg.CUBOID_KIND, landform=landform, jitter=0)
    first = tg.generate_terrain(params)
    second = tg.generate_terrain(params)
    assert np.allclose(first.vertices, second.vertices)
    assert first.parts == second.parts
    assert np.min(first.vertices[..., 1]) >= params.centre[1]
    assert np.max(first.vertices[..., 1]) <= params.centre[1] + params.height


def test_terrain_biomes_change_height_colours_but_not_geometry():
    common = dict(width=40, height=18, depth=40, polys=50, seed=7, kind=tg.CUBOID_KIND)
    temperate = tg.generate_terrain(tg.TerrainParams(**common, biome="temperate"))
    desert = tg.generate_terrain(tg.TerrainParams(**common, biome="desert"))
    assert np.allclose(temperate.vertices, desert.vertices)
    assert temperate.cuboids[0]["color"] != desert.cuboids[0]["color"]


def test_terrain_rejects_unknown_landform_or_biome():
    with pytest.raises(ValidationError, match="landform"):
        tg.TerrainParams(landform="cliff").validate()
    with pytest.raises(ValidationError, match="biome"):
        tg.TerrainParams(biome="underwater").validate()


def test_multistorey_building_has_player_climbable_stairs_and_aligned_floor_openings():
    params = BuildingParams(floors=3, room_layout="center_fed", staircase_type="u_shaped")
    specs = generate_building_specs(params)
    # A stair flight uses the selected 1.6-stud tread depth and keeps the specified clear width.
    treads = [s for s in specs if s["color"] == params.roof_colour
              and s["size"][1] == pytest.approx(params.stair_tread_thickness)
              and params.stair_width - 1e-6 <= max(s["size"][0], s["size"][2]) <= params.stair_width + 1e-6]
    risers = math.ceil(params.floor_height / params.max_stair_riser)
    assert len(treads) == (params.floors - 1) * risers
    assert all(min(s["size"][0], s["size"][2]) / 1.01 == pytest.approx(params.stair_tread_depth)
               for s in treads)
    assert params.stair_width >= 4.2
    top_levels = sorted({round(s["position"][1] + s["size"][1] / 2, 5) for s in treads})
    assert max(b - a for a, b in zip(top_levels, top_levels[1:])) <= params.max_stair_riser + 1e-6
    rail_posts = [s for s in specs if s["size"] == pytest.approx((0.16, params.stair_rail_height, 0.16))]
    assert rail_posts
    assert len([s for s in specs if s.get("orientation") is not None]) >= 4
    model = Model()
    assert len(model.add_many(None, specs)) == len(specs)


def test_single_storey_building_does_not_generate_stairs():
    params = BuildingParams(floors=1, room_shape_mode="rectangular")
    specs = generate_building_specs(params)
    stair_treads = [s for s in specs if s["color"] == params.roof_colour
                    and s["size"][1] == pytest.approx(params.stair_tread_thickness)
                    and params.stair_width - 1e-6 <= max(s["size"][0], s["size"][2]) <= params.stair_width + 1e-6]
    assert not stair_treads

