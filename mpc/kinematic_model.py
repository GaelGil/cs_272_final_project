import torch
from torch import nn
from torch.nn import functional as F

from mpc.observations import KINEMATICS_SHAPE


class KinematicWorldModel(nn.Module):
    observation_mode = "kinematics"

    def __init__(self, num_actions):
        super().__init__()
        self.num_actions = int(num_actions)
        self.latent_dim = KINEMATICS_SHAPE[0] * KINEMATICS_SHAPE[1]
        width = self.latent_dim + self.num_actions
        self.dynamics = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, self.latent_dim))
        self.reward_head = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 1))
        self.done_head = nn.Linear(width, 1)
        self.crash_head = nn.Linear(width, 1)

    def encode(self, observation):
        return observation.float().flatten(1)

    def decode(self, latent):
        return latent.reshape(-1, *KINEMATICS_SHAPE)

    def predict(self, latent, action):
        inputs = torch.cat((latent, F.one_hot(action.long(), self.num_actions).float()), -1)
        return (self.dynamics(inputs), self.reward_head(inputs).squeeze(-1),
                self.done_head(inputs).squeeze(-1), self.crash_head(inputs).squeeze(-1))


def load_model(checkpoint):
    from mpc.world_model import WorldModel

    config = checkpoint["config"]
    mode = config.get("observation_mode", "image")
    if mode == "kinematics":
        model = KinematicWorldModel(config["num_actions"])
    elif mode == "image":
        model = WorldModel(config["num_actions"], config["latent_dim"])
    else:
        raise ValueError(f"unknown observation mode: {mode}")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model
