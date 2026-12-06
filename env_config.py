"""shared environment config for training and evaluation."""

# traffic, rendering, and episode settings shared by the agents
train_config = {
    "offscreen_rendering": True,
    "traffic_speed_mean": 8.0,
    "traffic_speed_std": 1.0,
    "traffic_speed_min": 2.0,
    "traffic_speed_max": 10.0,
    "draw_intentions": True,
    "scaling": 5.5,
    "initial_vehicle_count": 10,
    "intent_arrow_length": 12.0,
    "intent_destination_tilt": 0.2,
    "max_requestable_vehicles": 10,
    "intent_lookahead_seconds": 2.0,
    "duration": 20,
}
