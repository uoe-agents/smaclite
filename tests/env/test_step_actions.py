import gymnasium as gym
import numpy as np
import pytest

import smaclite  # noqa: F401


def _rollout(convert, steps=20):
    env = gym.make("smaclite/3s5z-v0")
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    trajectory = []
    for _ in range(steps):
        avail = env.unwrapped.get_avail_actions()
        actions = [int(rng.choice(np.flatnonzero(a))) for a in avail]
        obs, reward, terminated, _, _ = env.step(convert(actions))
        trajectory.append((np.concatenate(obs), reward))
        if terminated:
            break
    return trajectory


@pytest.mark.parametrize(
    "convert",
    [
        lambda actions: [np.int64(a) for a in actions],
        lambda actions: tuple(np.int32(a) for a in actions),
        np.array,
    ],
    ids=["list of np.int64", "tuple of np.int32", "np.ndarray"],
)
def test_numpy_integer_actions(convert):
    expected = _rollout(list)
    result = _rollout(convert)
    assert len(result) == len(expected)
    for (obs, reward), (expected_obs, expected_reward) in zip(result, expected):
        np.testing.assert_array_equal(obs, expected_obs)
        assert reward == expected_reward


def test_masked_action_space_sample():
    env = gym.make("smaclite/3s5z-v0")
    env.reset(seed=0)
    env.action_space.seed(0)
    for _ in range(20):
        mask = tuple(a.astype(np.int8) for a in env.unwrapped.get_avail_actions())
        _, _, terminated, _, _ = env.step(env.action_space.sample(mask=mask))
        if terminated:
            break


def test_float_actions_rejected():
    env = gym.make("smaclite/3s5z-v0")
    env.reset(seed=0)
    with pytest.raises(TypeError):
        env.step([1.0] * env.unwrapped.n_agents)
