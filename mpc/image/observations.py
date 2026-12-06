"""Image preprocessing shared by the image MPC tools."""

import numpy as np
from PIL import Image


def frame(env):
    """Return the current environment render as an 84x84 RGB array."""
    return np.array(
        Image.fromarray(env.render()).resize((84, 84), Image.Resampling.BILINEAR)
    )
