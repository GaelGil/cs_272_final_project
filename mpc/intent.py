import numpy as np


INTENTS = {"left": 1, "right": 2, "proceed": 3, "yield": 4}


def intent_message(replies, max_cars):
    """Encode queried-car replies as [queried, left, right, proceed, yield]."""
    message = np.zeros((max_cars, 5), dtype=np.float32)
    for index, reply in enumerate(replies[:max_cars]):
        message[index, 0] = 1.0
        if reply in INTENTS:
            message[index, INTENTS[reply]] = 1.0
    return message
