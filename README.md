# Intersection Intent Query

An MPC drives through HighwayEnv's `intersection-v2`. A DDQN decides when it is
worth paying to reveal another traffic car's fixed intent: left, straight, or
right.

```text
env.py   shared HighwayEnv and intent-observation code
mpc/     MPC agent, training, evaluation, and smoke check
dqn/     intent-query environment, DDQN, training, and evaluation
runs/    checkpoints and logs
```

Use Python 3.11 and install the locked environment with `uv sync`.

Train an MPC with all intents:

```bash
python -m mpc.train --traffic --intent-all --steps 50000 --device cuda
```

Evaluate it:

```bash
python -m mpc.evaluate --checkpoint runs/intent_mpc_label_all_dgx.pt \
  --traffic --intent-mode random --episodes 300 --query-cost 0.05
```
to change driving with different intent policies just use `--intent-mode (random, all, none)`

Train and evaluate the intent query DDQN:

```bash
python -m dqn.train_query_dqn --traffic --device cuda \
  --mpc-checkpoint runs/intent_mpc_label_all_dgx.pt
python -m dqn.evaluate_query --traffic --device cuda \
  --mpc-checkpoint runs/intent_mpc_label_all_dgx.pt \
  --checkpoint runs/intent_query_ddqn.pt --episodes 300
```


Evaluate random
