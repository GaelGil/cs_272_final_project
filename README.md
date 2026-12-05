# cs_272_final_project

## Overview

An autonomous vehicle (AV) approaching an intersection (where only one road has a stop) can run into several problems. These include deciding the right time to cross, crossing too slowly and causing traffic, and crashing or colliding with other drivers. The task becomes increasingly complex with the unpredictability of the number of cars on the road, the speed of traffic, tailgating, and unsafe drivers.

If the AV could query the intent of the other cars at the intersection, it could find the correct sequence of actions to safely make a left turn. As each query comes with a high cost, the goal is to make a left cross as safely as possible with as few requests as possible.

## Environment Code

- `env/intersection.py` — `CustomEnv`, a subclass of `highway_env`'s `IntersectionEnv` that adds intent arrows so the ego vehicle can observe other cars' intended maneuvers.
- `env/__init__.py` — registers the environment as `cs272-intent-intersection-v0`.
- `env_config.py` — shared config (traffic speed/count, intent-arrow settings, `max_requestable_vehicles`, episode duration).
- `env/demo.py` — script to run and visualize the environment.

## Agent Code

- `mpc/` — the driving agent (random shooting MPC):
  - `world_model.py` / `kinematic_model.py` — learned image world model and kinematic transition model.
  - `observations.py` — observation preprocessing (frames, driving input).
  - `planner.py` — random-shooting MPC planner.
  - `train.py` — trains the world model from collected rollouts.
  - `evaluate.py` / `demo.py` — evaluation and interactive demo.
- `request_policy/` — the communication/request agent:
  - `DQN.py` / `QNetwork.py` — DQN that chooses how many of the closest visible cars to query, with a per request cost.
  - `train.py` — trains the request policy against the MPC driving agent.

## Trained Models

- `runs/world_model/world_model.pt` (plus variants in `runs/wm_*`, `runs/leaky_relu`, `runs/updated_model`, `runs/reconstruct_wm`) — trained world-model checkpoints.
- `runs/request_policy/dqn.pt` — trained DQN request policy weights.
- `runs/request_policy/history.json` — request policy training history/metrics.

## Communication Model

Request Action: at each decision step, the ego vehicle chooses how many of the closest visible cars to query, from none up to `max_requestable_vehicles` (default 10). The request is a single count, not a direction.
Reply: each asked vehicle declares its intent as turn left (`left`), turn right (`right`), proceed straight (`proceed`), or brake/yield (`yield`).
- The reply can be modeled as `[left, proceed, right, yield]` per car, where the request stores a list of reply values from the cars it asked.
Cost: fixed cost `c` per requested car
- default `request_cost = 0.05`, applied in the environment reward to discourage requests.

## Implementation

Ego vehicle: uses the base `IntersectionEnv` meta-actions `SLOWER / IDLE / FASTER` (no explicit stop; `SLOWER` targets a lower speed).
Driving agent: random shooting MPC over the learned world model's latent state.
Request policy: DQN with reward `r_t - c · q_t`, where `q_t` is the number of cars requested.
- The environment supplies the base `IntersectionEnv` reward and subtracts `request_cost` per requested car; the MPC adds a terminal crash penalty (`crash_reward = -5.0`) when evaluating rollouts.
Observation `Z_t`: either a kinematics vector `(11, 12)` (ego + 10 cars: presence, x, y, vx, vy, heading, requested intent one hot) or a stacked image `(2, 84, 84, 3)`.

## Planned Evaluation

Evaluation is based on safety (with minimal requests): the AV should avoid crashes.
We plan to test the AV under different request strategies to show that information affects performance:
- full information
- no information
- random information

We then compare our learned request policy against these strategies. The expectation is that the policy matches or nearly matches the full information run, and at minimum beats random requesting.

## Planned Experiments

To further evaluate the agent, we plan experiments where the environment changes, for example:
- Regular traffic and speeds, nothing unusual (baseline)
- High traffic intensity
- High speeds
- Crazy/aggressive driver
- Faulty signals

The agent should adapt well to these changes.
