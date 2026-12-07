"""train the model-based mpc agent on intersection-v2."""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from .agent import AgentConfig, build_buffer, build_runtime, save_checkpoint


# cli args keep training configurable on the dgx server,
# where we can't edit files on the fly.
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--traffic", action="store_true", help="Enable intersection traffic")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--log-dir", default="runs")
    p.add_argument("--save-every", type=int, default=5_000)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--n-planner", type=int, default=16)
    p.add_argument("--k-best", type=int, default=4)
    p.add_argument("--start-steps", type=int, default=500)
    p.add_argument("--update-every", type=int, default=250)
    p.add_argument("--mini-batch-size", type=int, default=64)
    p.add_argument("--mb-epochs", type=int, default=10)
    p.add_argument("--dynamics-lr", type=float, default=3e-4)
    p.add_argument("--action-noise", type=float, default=0.1)
    p.add_argument("--buffer-size", type=int, default=20_000)
    intent_group = p.add_mutually_exclusive_group()
    intent_group.add_argument(
        "--intent-random-query",
        action="store_true",
        help="Train an MPC with zero or one randomly revealed traffic intent per state",
    )
    intent_group.add_argument(
        "--intent-all",
        action="store_true",
        help="Train an MPC with every visible traffic intent revealed",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.k_best > args.n_planner:
        raise ValueError("k_best must be <= n_planner")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # pick the default checkpoint name from the intent mode.
    if args.checkpoint is None:
        args.checkpoint = (
            "runs/intent_mpc_label_all.pt"
            if args.intent_all
            else "runs/intent_mpc_label_random.pt"
            if args.intent_random_query
            else "runs/mpc_cem.pt"
        )

    cfg = AgentConfig(
        seed=args.seed,
        traffic=args.traffic,
        horizon=args.horizon,
        n_planner=args.n_planner,
        k_best=args.k_best,
        start_steps=args.start_steps,
        update_every=args.update_every,
        mb_epochs=args.mb_epochs,
        mini_batch_size=args.mini_batch_size,
        buffer_size=args.buffer_size,
        dynamics_lr=args.dynamics_lr,
        action_noise=args.action_noise,
        intent_mode=(
            "all"
            if args.intent_all
            else "random"
            if args.intent_random_query
            else "none"
        ),
    )

    envs, actor, algorithm, algorithm_name = build_runtime(
        cfg=cfg, device=device, log_dir=args.log_dir
    )
    buffer = build_buffer(cfg, device, actor, algorithm, envs)

    print(
        f"device={device} algorithm={algorithm_name} traffic={args.traffic} "
        f"intent_mode={cfg.intent_mode}"
    )
    print(f"obs_space={envs.observation_space} action_space={envs.action_space}")

    obs = envs.reset()
    # pytorchrl expects tensors for done and rhs even though mpc_cem is not recurrent.
    done = torch.zeros((1, 1), dtype=torch.float32, device=device)
    rhs = torch.zeros((1, 1), dtype=torch.float32, device=device)
    checkpoint_dir = os.path.dirname(args.checkpoint)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    start = time.time()
    last_loss = float("nan")
    episode_return = 0.0
    episode_count = 0

    for step in range(1, args.steps + 1):
        # explore with random actions until the dynamics model has enough data.
        if step <= cfg.start_steps:
            action = np.random.uniform(-1.0, 1.0, size=(1, 2)).astype(np.float32)
            next_rhs = rhs
        else:
            with torch.no_grad():
                _, action_t, next_rhs, _ = algorithm.acting_step(
                    obs, rhs, done, deterministic=False
                )
            action = action_t.detach().cpu().numpy().astype(np.float32)
            if next_rhs is None:
                next_rhs = torch.zeros_like(rhs)

        next_obs, reward, next_done, infos = envs.step(action)

        # store one transition for dynamics model training.
        sample = {
            "Observation": obs,
            "RecurrentHiddenStates": rhs,
            "Done": done,
            "Action": torch.as_tensor(action, dtype=torch.float32, device=device),
            "Reward": reward,
            "NextObservation": next_obs,
            "NextRecurrentHiddenStates": next_rhs,
            "NextDone": next_done,
            "EnvironmentInformation": {},
        }
        buffer.insert_transition(sample)

        episode_return += float(reward.item())
        obs = next_obs
        done = next_done
        rhs = next_rhs
        if bool(done.item()):
            episode_count += 1
            print(
                f"step={step:6d} episode={episode_count:3d} "
                f"return={episode_return:8.2f}"
            )
            episode_return = 0.0
            rhs = torch.zeros_like(rhs)

        # fit the learned dynamics model on replay batches.
        if (
            step > cfg.start_steps
            and step % cfg.update_every == 0
            and buffer.size >= cfg.mini_batch_size
        ):
            actor.train()
            for _ in range(cfg.mb_epochs):
                batches = buffer.generate_batches(
                    num_mini_batch=1,
                    mini_batch_size=cfg.mini_batch_size,
                    num_epochs=1,
                )
                for batch in batches:
                    if not torch.isfinite(batch["train_input"]).all():
                        continue
                    if not torch.isfinite(batch["train_label"]).all():
                        continue
                    grads, info = algorithm.compute_gradients(batch)
                    loss = float(info.get("train_loss", float("nan")))
                    if np.isfinite(loss):
                        algorithm.apply_gradients(grads)
                        last_loss = loss
            elapsed = time.time() - start
            print(
                f"step={step:6d} update_loss={last_loss:.4f} "
                f"buffer={buffer.size:6d} elapsed={elapsed:7.1f}s"
            )

        # save periodically so remote runs can be stopped and evaluated.
        if args.save_every and step % args.save_every == 0:
            save_checkpoint(actor, args.checkpoint)
            print(f"saved {args.checkpoint}")

    save_checkpoint(actor, args.checkpoint)
    print(f"done: saved {args.checkpoint}")


if __name__ == "__main__":
    main()
