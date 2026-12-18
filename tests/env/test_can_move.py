import json
import os

import pytest

from smaclite.env import SMACliteEnv
from smaclite.env.maps.map import MAP_PRESET_DIR


def _open_map_env(tmp_path, width, height):
    with open(os.path.join(MAP_PRESET_DIR, "10m_vs_11m.json")) as f:
        map_dict = json.load(f)
    del map_dict["terrain_preset"]
    map_dict["width"], map_dict["height"] = width, height
    map_dict["terrain"] = [["_"] * width for _ in range(height)]
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps(map_dict))
    return SMACliteEnv(map_file=str(map_file), seed=0)


@pytest.mark.parametrize(
    "width, height, pos, moves",
    [
        (48, 32, (40, 16), [1, 1, 1, 1]),
        (32, 48, (16, 40), [1, 1, 1, 1]),
        (48, 32, (20, 31.5), [0, 1, 1, 1]),
        (32, 48, (31.5, 20), [1, 1, 0, 1]),
    ],
    ids=[
        "wide map, x > 32",
        "tall map, y > 32",
        "wide map, top edge",
        "tall map, right edge",
    ],
)
def test_moves_on_non_square_map(tmp_path, width, height, pos, moves):
    env = _open_map_env(tmp_path, width, height)
    env.reset(seed=0)
    env.agents[0].pos[:] = pos
    # north, south, east, west
    assert env.get_avail_actions()[0][2:6].tolist() == moves
