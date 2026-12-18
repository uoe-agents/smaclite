# SMAClite - Starcraft Multi-Agent Challenge lite
This is a repository for the SMAClite environment. It is a (nearly) pure Python reimplementation of the Starcraft Multi-Agent Challenge, using Numpy and Gymnasium.

> [!CAUTION]
> The SMAClite environment was updated to support the new [Gymnasium](https://gymnasium.farama.org/) interface in replacement of the deprecated `gym=0.25/0.26` dependency. For backwards compatibility, please see [Gymnasium compatibility documentation](https://gymnasium.farama.org/content/gym_compatibility/) or use version v1.0.0 of the repository.


## Features
The main features of this environment include:
* A fully functional Python implementation of the SMAC environment
* A JSON interface for defining units and scenarios
* Compatibility with the Gymnasium API
* (optional) a highly-performant [C++ implementation](https://github.com/uoe-agents/SMAClite-Python-RVO2) of the collision avoidance algorithm

## Available units
The following units are available in this environment:
* baneling
* colossus
* marauder
* marine
* medivac
* spine crawler
* stalker
* zealot
* zergling
## Available scenarios
The following scenarios are available in this environment:
* 10m_vs_11m
* 27m_vs_30m
* 2c_vs_64zg
* 2s3z
* 2s_vs_1sc
* 3s5z
* 3s5z_vs_3s6z
* 3s_vs_5z
* bane_vs_bane
* corridor
* MMM
* MMM2

Each scenario is registered as `smaclite/<scenario>-v0`, e.g. `smaclite/MMM2-v0`. Note that further scenarios can easily be added by modifying or creating a scenario JSON file.
## Installation
Run
```
pip install .
```
In the SMAClite directory. SMAClite works with Gymnasium 0.29 and 1.x.

To use the optional C++ collision avoidance, also install the [C++ bindings](https://github.com/uoe-agents/SMAClite-Python-RVO2). Building them requires CMake and Cython:
```
pip install cython setuptools
pip install --no-build-isolation git+https://github.com/uoe-agents/SMAClite-Python-RVO2.git
```
Then pass `use_cpp_rvo2=True` when creating the environment, e.g. `gym.make("smaclite/MMM2-v0", use_cpp_rvo2=True)`.

## Running
As far as we are aware, this project fully adheres to the [Gymnasium API](https://gymnasium.farama.org/), so it can be used with any framework capable of interfacing with Gymnasium environments. As in SMAC, each agent has to pick one of its available actions:
```python
import gymnasium as gym
import numpy as np
import smaclite  # registers the SMAClite environments

env = gym.make("smaclite/MMM2-v0")
obs, info = env.reset(seed=0)
terminated = False
while not terminated:
    avail_actions = env.unwrapped.get_avail_actions()
    actions = [int(np.random.choice(np.flatnonzero(avail))) for avail in avail_actions]
    obs, reward, terminated, truncated, info = env.step(actions)
    state = env.unwrapped.get_state()
```

We recommend the [ePyMARL](https://github.com/uoe-agents/epymarl) framework, made available in our repository. EPyMARL uses `yaml` files to specify run configurations. To train a model in the `MMM2` scenario using the `MAPPO` algorithm, you can use this example command:
```
python3 src/main.py --config=mappo --env-config=smaclite with seed=1 env_args.time_limit=120 env_args.map_name="MMM2"
```

To use the C++ version of the collision avoidance algorithm, add `env_args.use_cpp_rvo2=True` to the command.

## Observations, state and actions
The layout follows SMAC's default settings.

**Actions.** Each agent picks one discrete action:
* `0`: no-op (only for dead agents)
* `1`: stop
* `2` to `5`: move north, south, east or west
* `6 + i`: attack enemy `i` (healers instead heal ally `i`)

**Observations.** Each agent observes, in order:
1. Whether it can move north, south, east and west
2. For each enemy: whether it can be attacked, distance, relative x, relative y, health, shield\*, unit type\*
3. For each other ally: whether it is visible, distance, relative x, relative y, health, shield\*, unit type\*
4. Its own health, shield\* and unit type\*

Units that are dead or outside the sight range (9) have all-zero features, and dead agents get an all-zero observation. Distances and relative positions are divided by the sight range.

**State.** `env.unwrapped.get_state()` contains, in order:
1. For each ally: health, weapon cooldown (energy for healers), x and y relative to the map centre, shield\*, unit type\*
2. For each enemy: health, x and y relative to the map centre, shield\*, unit type\*
3. The last action of each agent, one-hot

Positions are divided by the map width and height, and dead units have all-zero features.

\* Shields are only included if the scenario has units with shields on that side, and the one-hot unit type only if it has more than one unit type. Health, shield, cooldown and energy are fractions of their maximum.

For example, in `2s3z` each agent has 6 + 5 = 11 actions and an observation of 4 + 5 × 8 + 4 × 8 + 4 = 80 values.
