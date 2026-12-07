# intersection intent query

an mpc drives through highwayenv's `intersection-v2`. a ddqn decides when it is
worth paying to reveal another traffic car's fixed intent: left, straight, or
right.

```text
env.py   shared highwayenv and intent-observation code
mpc/     mpc agent, training, and evaluation
dqn/     intent-query environment, ddqn, training, and evaluation
runs/    checkpoints and logs
```

use python 3.11 and install the locked environment with `uv sync`.

train an mpc with all intents:

```bash
python -m mpc.train --traffic --intent-all --steps 50000 --device cuda
```

evaluate it:

```bash
python -m mpc.evaluate --checkpoint runs/intent_mpc_label_all.pt \
  --traffic --intent-mode random --episodes 300 --query-cost 0.05
```

use `--intent-mode none|random|all` to change how much intent the mpc sees.

train and evaluate the intent query ddqn:

```bash
python -m dqn.train --traffic --device cuda \
  --mpc-checkpoint runs/intent_mpc_label_all.pt
python -m dqn.evaluate --traffic --device cuda \
  --mpc-checkpoint runs/intent_mpc_label_all.pt \
  --checkpoint runs/intent_query_ddqn.pt --episodes 300
```
