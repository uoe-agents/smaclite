import json
import os

import gymnasium as gym
import numpy as np
import pytest

import smaclite  # noqa: F401
from smaclite.env import SMACliteEnv
from smaclite.env.maps.map import MAP_PRESET_DIR, MapPreset


def _check_avail_actions_in_action_space(env, episodes=3, max_steps=300):
    rng = np.random.default_rng(0)
    for episode in range(episodes):
        env.reset(seed=episode)
        for _ in range(max_steps):
            avail = env.unwrapped.get_avail_actions()
            for space, agent_avail in zip(env.action_space, avail):
                assert np.flatnonzero(agent_avail).max() < space.n
            actions = [int(rng.choice(np.flatnonzero(a))) for a in avail]
            _, _, terminated, _, _ = env.step(actions)
            if terminated:
                break


@pytest.mark.parametrize("map_name", ["MMM", "MMM2"])
def test_avail_actions_in_action_space(map_name):
    _check_avail_actions_in_action_space(gym.make(f"smaclite/{map_name}-v0"))


@pytest.mark.parametrize("medivac_first", [True, False])
def test_custom_map_with_healer(tmp_path, medivac_first):
    with open(os.path.join(MAP_PRESET_DIR, "mmm.json")) as f:
        map_dict = json.load(f)
    allies = {"MEDIVAC": 1, "MARINE": 9}
    if not medivac_first:
        allies = {"MARINE": 9, "MEDIVAC": 1}
    map_dict["groups"][0]["units"] = allies
    map_dict["groups"][1]["units"] = {"ZERGLING": 5}
    map_dict["num_enemy_units"] = 5
    map_dict["unit_type_ids"] = {"MARINE": 0, "MEDIVAC": 1, "ZERGLING": 2}
    map_file = tmp_path / "map.json"
    map_file.write_text(json.dumps(map_dict))
    _check_avail_actions_in_action_space(SMACliteEnv(map_file=str(map_file), seed=0))


@pytest.mark.parametrize("preset", MapPreset, ids=lambda preset: preset.map_info.name)
def test_n_actions_matches_action_space(preset):
    env = SMACliteEnv(map_info=preset.map_info, seed=0)
    assert env.n_actions == max(space.n for space in env.action_space)


def test_preset_n_actions_unchanged():
    assert gym.make("smaclite/MMM-v0").unwrapped.n_actions == 16
    assert gym.make("smaclite/MMM2-v0").unwrapped.n_actions == 18
