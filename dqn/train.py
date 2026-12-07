from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from mpc.agent import save_checkpoint

from .agent import build_query_dqn, greedy_query_action
from .query_env import IntentQueryEnv


# cli args keep training configurable on the dgx server,
# where we can't edit files on the fly.
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mpc-checkpoint", default="runs/intent_mpc_label_random.pt")
    p.add_argument("--checkpoint", default="runs/intent_query_ddqn.pt")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--query-cost", type=float, default=0.05)
    p.add_argument("--traffic", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-every", type=int, default=5_000)
    p.add_argument("--lr", type=float, default=1e-4)
    return p.parse_args()


def as_tensor(observation, device):
    return torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)


def main():
    args = parse_args()
    if not args.traffic:
        print(
            "warning: training without traffic leaves no intent information to request"
        )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # the env wraps the frozen mpc and charges a cost for each new reveal.
    env = IntentQueryEnv(
        mpc_checkpoint=args.mpc_checkpoint,
        seed=args.seed,
        traffic=args.traffic,
        query_cost=args.query_cost,
        device=args.device,
    )
    # the ddqn sees the intent observation and picks a query action.
    actor, algorithm, buffer = build_query_dqn(
        env.observation_space, env.action_space, device, lr=args.lr
    )
    checkpoint_dir = os.path.dirname(args.checkpoint)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    obs = env.reset()
    episode_return = 0.0
    episode_count = 0
    last_loss = float("nan")
    for step in range(1, args.steps + 1):
        obs_t = as_tensor(obs, device)
        done_t = torch.zeros((1, 1), dtype=torch.float32, device=device)
        # explore with random queries before the ddqn is trained.
        if step <= algorithm.start_steps or np.random.random() < algorithm.epsilon:
            action = env.action_space.sample()
        else:
            action = greedy_query_action(actor, obs_t, done_t)

        next_obs, reward, done, info = env.step(action)
        next_done_t = torch.full(
            (1, 1), float(done), dtype=torch.float32, device=device
        )
        # store one query decision transition for ddqn training.
        sample = {
            "Observation": obs_t,
            "RecurrentHiddenStates": {},
            "Done": done_t,
            "Action": torch.tensor([[action]], dtype=torch.float32, device=device),
            "Reward": torch.tensor([[reward]], dtype=torch.float32, device=device),
            "NextObservation": as_tensor(next_obs, device),
            "NextRecurrentHiddenStates": {},
            "NextDone": next_done_t,
        }
        buffer.insert_transition(sample)
        episode_return += reward

        # update the ddqn from a replay batch.
        if (
            step > algorithm.start_steps
            and step % algorithm.update_every == 0
            and buffer.size >= algorithm.mini_batch_size
        ):
            actor.train()
            batch = next(
                buffer.generate_batches(
                    num_mini_batch=1, mini_batch_size=algorithm.mini_batch_size
                )
            )
            grads, update_info = algorithm.compute_gradients(batch)
            algorithm.apply_gradients(grads)
            last_loss = float(update_info["loss_q"])

        if done:
            episode_count += 1
            print(
                f"step={step:6d} episode={episode_count:3d} return={episode_return:8.2f} "
                f"requests={info['episode_requests']:2d} epsilon={algorithm.epsilon:.3f}"
            )
            obs = env.reset()
            episode_return = 0.0
        else:
            obs = next_obs

        if step % 1_000 == 0:
            print(f"step={step:6d} loss={last_loss:.4f} buffer={buffer.size:6d}")
        # save periodically so remote runs can be stopped and evaluated.
        if args.save_every and step % args.save_every == 0:
            save_checkpoint(actor, args.checkpoint)
            print(f"saved {args.checkpoint}")

    save_checkpoint(actor, args.checkpoint)
    env.close()
    print(f"done: saved {args.checkpoint}")


if __name__ == "__main__":
    main()
