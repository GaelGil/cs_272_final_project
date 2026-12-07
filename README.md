# Intersection Intent Query

An MPC drives through HighwayEnv's `intersection-v2`. A DDQN decides when it is
worth paying to reveal another traffic car's fixed intent: left, straight, or
right.

```text
env.py   shared HighwayEnv and intent-observation code
mpc/     MPC agent, training, and evaluation
dqn/     intent-query environment, DDQN, training, and evaluation
runs/    checkpoints and logs
```


## Stack and 

- pytorchrl for the mpc (`MPC_CEM`), the dqn, and replay buffers
- highwayenv `intersection-v2` for the driving environment
- gymnasium and legacy gym for the spaces used by pytorchrl

the mpc plans the driving action. the dqn only decides whether to query another
car before the mpc acts. torchrl calls it ddqn but it is not double q learning. the documenatation confrims this but it was confusing at first.

Train an MPC with all intents, we used 50000 steps on the dgx spark with light traffic, ie 1 car per intersection. We choose all intents so the mpc could learn what the intents mean. This was our main difficulty. 

```bash
python -m mpc.train --traffic --intent-all --steps 30000 --device cuda
```

## Evaluation

Evaluate it, random just shows random intents (less than during training)

```bash
python -m mpc.evaluate --checkpoint runs/intent_mpc_label_all_dgx.pt \
  --traffic --intent-mode random --episodes 300 --query-cost 0.05
```
to change driving with different intent policies just use `--intent-mode (random, all, none)`


## Intent Query using DQN

Train and evaluate the intent query DDQN, we used 50000 steps, query cost of 0.05. We use  driving_reward - query_cost for target but it was really bad it was basically just random

```bash
python -m dqn.train_query_dqn --traffic --device cuda \
  --mpc-checkpoint runs/intent_mpc_label_all_dgx.pt
python -m dqn.evaluate_query --traffic --device cuda \
  --mpc-checkpoint runs/intent_mpc_label_all_dgx.pt \
  --checkpoint runs/intent_query_ddqn.pt --episodes 300
```

## scenarios for evaluation

`--scenario` takes comma-separated modifiers. non-default scenarios turn traffic
on.

- `default`: current environment. use with `--traffic` for the standard 5 cars
  and 0.6 spawn chance.
- `traffic`: high traffic. sets 12 initial cars and spawn chance 1.0.
- `fast`: faster driving. sets ego start speed and traffic target speed to
  13 m/s.
- `tailgate`: aggressive following. sets the traffic gap to 3 m and the time gap
  to 0.5 s.

combine them with commas, for example `traffic,fast` or
`traffic,fast,tailgate`.
