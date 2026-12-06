"""encode requested car intents for the world model."""

import numpy as np


# one row per intent, with the first column reserved for the queried flag
INTENTS = {"left": 1, "right": 2, "proceed": 3, "yield": 4}


def intent_message(replies, max_cars):
    """encode replies from queried cars as [queried, left, right, proceed, yield]."""
    message = np.zeros((max_cars, 5), dtype=np.float32)
    for index, reply in enumerate(replies[:max_cars]):
        message[index, 0] = 1.0
        if reply in INTENTS:
            message[index, INTENTS[reply]] = 1.0
    return message
