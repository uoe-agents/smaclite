import gymnasium as gym
import numpy as np
import pytest

import smaclite  # noqa: F401


@pytest.mark.parametrize("map_name", ["3s5z", "MMM2"])
def test_reset_clears_last_actions(map_name):
    env = gym.make(f"smaclite/{map_name}-v0")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(5):
        avail = env.unwrapped.get_avail_actions()
        env.step([int(rng.choice(np.flatnonzero(a))) for a in avail])
    env.reset(seed=1)

    fresh_env = gym.make(f"smaclite/{map_name}-v0")
    fresh_env.reset(seed=1)
    np.testing.assert_array_equal(
        env.unwrapped.get_state(), fresh_env.unwrapped.get_state()
    )
