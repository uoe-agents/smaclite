from types import SimpleNamespace

import numpy as np
import pytest

from smaclite.env.maps.map import MapPreset
from smaclite.env.rvo2.obstacle_finder import TAU, ObstacleFinder
from smaclite.env.rvo2.static_obstacle import StaticObstacle
from smaclite.env.terrain.terrain import TerrainType


@pytest.mark.parametrize(
    "preset",
    [MapPreset.MAP_CORRIDOR, MapPreset.MAP_BANE_VS_BANE, MapPreset.MAP_2C_VS_64ZG],
    ids=lambda preset: preset.map_info.name,
)
def test_query_matches_brute_force(preset):
    obstacles = StaticObstacle.from_terrain(preset.map_info.terrain)
    finder = ObstacleFinder(obstacles)
    rng = np.random.default_rng(0)
    for _ in range(1000):
        unit = SimpleNamespace(
            pos=rng.uniform(0, 32, size=2),
            radius=rng.uniform(0.3, 1.5),
            max_velocity=rng.uniform(1, 6),
        )
        radius = unit.radius + TAU * unit.max_velocity
        expected = {
            o.id for o in obstacles if o.is_within_range(unit, radius, radius**2)
        }
        assert {o.id for o in finder.query(unit)} == expected


def test_query_beyond_100():
    # open 128x32 map with a cliff column at x = 110
    terrain = [[TerrainType.NORMAL] * 128 for _ in range(32)]
    for row in terrain:
        row[110] = TerrainType.CLIFF
    obstacles = StaticObstacle.from_terrain(terrain)
    finder = ObstacleFinder(obstacles)
    unit = SimpleNamespace(pos=np.array([109.0, 16.0]), radius=0.5, max_velocity=3)
    assert [o.id for o in finder.query(unit)] == [o.id for o in obstacles]
