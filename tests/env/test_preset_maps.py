import gymnasium as gym
import numpy as np
import pytest

import smaclite  # noqa: F401
from smaclite.env.maps.map import MapPreset


@pytest.mark.parametrize("map_name", [preset.map_info.name for preset in MapPreset])
def test_random_rollout(map_name):
    env = gym.make(f"smaclite/{map_name}-v0")
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert env.observation_space.contains(obs)
        assert env.unwrapped.get_state().shape == (env.unwrapped.state_size,)
        avail = env.unwrapped.get_avail_actions()
        actions = [int(rng.choice(np.flatnonzero(a))) for a in avail]
        obs, reward, terminated, truncated, _ = env.step(actions)
        assert np.isfinite(reward)
        if terminated:
            break
    env.close()
