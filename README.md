# cs_272_final_project



## Environment Code 

- `env/intersection.py` — `CustomEnv`, a subclass of `highway_env`'s `IntersectionEnv` that adds intent arrows so the ego vehicle can observe other cars' intended maneuvers.
- `env/__init__.py` — registers the environment as `cs272-intent-intersection-v0`.
- `env_config.py` — shared config (traffic speed/count, intent-arrow settings, `max_requestable_vehicles`, episode duration).
- `env/demo.py` — script to run and visualize the environment.

## Agent Code

- `mpc/` — the driving agent (random-shooting MPC):
  - `world_model.py` / `kinematic_model.py` — learned image world model and kinematic transition model.
  - `observations.py` — observation preprocessing (frames, driving input).
  - `planner.py` — random-shooting MPC planner.
  - `train.py` — trains the world model from collected rollouts.
  - `evaluate.py` / `demo.py` — evaluation and interactive demo.
- `request_policy/` — the communication/request agent:
  - `DQN.py` / `QNetwork.py` — DQN that chooses `none / ask-left / ask-right / ask-straight`, with a per-request cost.
  - `train.py` — trains the request policy against the MPC driving agent.

## Trained Models

- `runs/world_model/world_model.pt` (plus variants in `runs/wm_*`, `runs/leaky_relu`, `runs/updated_model`, `runs/reconstruct_wm`) — trained world-model checkpoints.
- `runs/request_policy/dqn.pt` — trained DQN request-policy weights.
- `runs/request_policy/history.json` — request-policy training history/metrics.

## Raw Data




## Research Statement

A autonomous vehicle (AV) approaching a intersection (where only one road has a stop) can run into several problems
Problems include deciding the right time to cross, crossing too slow, causing traffic, crash and collide with other drivers 
The task becomes increasingly complex with the unpredictability of number of cars on the road, speed of traffic, tailgating and unsafe drivers

If the AV could query the intent of the other cars at the intersection, it could find the correct sequence of actions to safely to make a left turn 
As each query comes with a high cost, the goal is to make a left cross as safely as possible with as few requests as possible.



## Communication Model

Request Action: at each decision step, the ego vehicle chooses none, ask left, ask right, or ask straight. 
- Ask can request for several cars not just one
Reply: the asked vehicle declares its intent as turn left, turn right, drive straight, or brake/yield
- The reply can be modeled as [[left] [straight] [right] … ]. Where requests is a list of reply values from cars it requested. 
Cost: fixed cost c per request
- assumed to be large to affect reward and minimize requests

## Implementation Plan
Ego vehicle fixed to left turn with possible actions of stop or maintain
Driving agent: random-shooting MPC for planner
Request policy: DQN with rt - c ⋅ 𝟙[qt ≠ none]
r_t = -100 if terminal, +1 crossing intersection, 0 all other
Zt is the observation storing the speeds and positions of all cars



## Evaluation 
Performance will be based on safety (with minimal requests), meaning the AV gets into no crashes
We will first test an AV with different request strategies showing that information has an effect on the performance. 
- full information 
- no information
- random information
To evaluate our approach we will see how our policy performs against the different request strategies
In the end we will see that our policy gets equal or near the performance of the full information run.
At the very least better than random.


## Experiment
To further evaluate our agents performance we will carry out experiments in which the environment changes. Here are some examples.
- Regular traffic and speeds, nothing unusual  (baseline)
- High traffic intensity
- High speeds
- Crazy/aggressive driver 
- Faulty Signals
Our agent should adapt well to these changes in environment.
