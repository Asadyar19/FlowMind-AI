import traci
import numpy as np


class DQNEnvironment:

    def __init__(self, seed=None, route_file=None):

        self.tls_id = "A0"
        self.seed = seed
        self.route_file = route_file or "simulation/routes.rou.xml"

        self.incoming_lanes = {
            "north": "top0A0_0",
            "south": "bottom0A0_0",
            "east": "right0A0_0",
            "west": "left0A0_0"
        }

        # Traffic signal timing
        self.min_green = 10
        self.max_green = 42
        self.yellow_duration = 3

        # Normalization and discounting
        self.max_queue = 50
        self.discount_factor = 0.99

        self.current_direction = 0
        self.green_start_time = 0

        # Evaluation metrics
        self.total_queue_length = 0
        self.total_steps = 0

        self.sumo_command = [
            "sumo",
            "-n", "simulation/intersection.net.xml",
            "-r", self.route_file
        ]

        # Apply random seed when provided
        if self.seed is not None:
            self.sumo_command.extend([
                "--seed", str(self.seed)
            ])

    # Reset environment
    def reset(self):

        if traci.isLoaded():
            traci.close()

        traci.start(self.sumo_command)

        self.current_direction = 0
        self.green_start_time = traci.simulation.getTime()

        self.total_queue_length = 0
        self.total_steps = 0

        # Start with North-South green
        traci.trafficlight.setPhase(self.tls_id, 0)

        return self.get_state()

    # Get raw queue lengths
    def get_raw_queues(self):

        return {
            direction: traci.lane.getLastStepHaltingNumber(lane)
            for direction, lane in self.incoming_lanes.items()
        }

    # Collect queue metrics every simulation second
    def collect_metrics(self):

        queues = self.get_raw_queues()

        self.total_queue_length += sum(queues.values())
        self.total_steps += 1

    # Calculate average queue length
    def get_average_queue_length(self):

        if self.total_steps == 0:
            return 0

        return (
            self.total_queue_length / self.total_steps
        )

    # Get normalized state
    def get_state(self):

        queues = self.get_raw_queues()

        current_time = traci.simulation.getTime()

        green_elapsed = (
            current_time - self.green_start_time
        )

        normalized_queues = [
            queues["north"] / (queues["north"] + self.max_queue),
            queues["south"] / (queues["south"] + self.max_queue),
            queues["east"] / (queues["east"] + self.max_queue),
            queues["west"] / (queues["west"] + self.max_queue)
        ]

        normalized_elapsed = min(
            green_elapsed / self.max_green,
            1.0
        )

        return np.array([
            *normalized_queues,
            self.current_direction,
            normalized_elapsed
        ], dtype=np.float32)

    # Calculate queue penalty
    def get_queue_penalty(self):

        queues = self.get_raw_queues()

        return float(sum(queues.values()))

    # Execute action
    def step(self, action):

        if action not in [0, 1]:
            raise ValueError("Action must be 0 or 1")

        current_time = traci.simulation.getTime()

        green_elapsed = (
            current_time - self.green_start_time
        )

        executed_action = action

        if green_elapsed < self.min_green:
            executed_action = 0

        elif green_elapsed >= self.max_green:
            executed_action = 1

        reward = 0.0
        duration = 0

        # Execute switch action
        if executed_action == 1:

            yellow_phase = (
                1 if self.current_direction == 0 else 3
            )

            next_direction = 1 - self.current_direction

            next_green_phase = (
                2 if next_direction == 1 else 0
            )

            # Activate yellow
            traci.trafficlight.setPhase(
                self.tls_id,
                yellow_phase
            )

            traci.trafficlight.setPhaseDuration(
                self.tls_id,
                self.yellow_duration
            )

            # Simulate yellow transition
            for _ in range(self.yellow_duration):

                traci.simulationStep()

                self.collect_metrics()

                reward += (
                    self.discount_factor ** duration
                ) * (-self.get_queue_penalty())

                duration += 1

                if traci.simulation.getMinExpectedNumber() == 0:
                    break

            # Activate next green if episode continues
            if traci.simulation.getMinExpectedNumber() > 0:

                traci.trafficlight.setPhase(
                    self.tls_id,
                    next_green_phase
                )

                self.current_direction = next_direction

                self.green_start_time = traci.simulation.getTime()

        # Advance one second if episode continues
        if traci.simulation.getMinExpectedNumber() > 0:

            traci.simulationStep()

            self.collect_metrics()

            reward += (
                self.discount_factor ** duration
            ) * (-self.get_queue_penalty())

            duration += 1

        next_state = self.get_state()

        done = (
            traci.simulation.getMinExpectedNumber() == 0
        )

        return (
            next_state,
            reward,
            done,
            duration,
            executed_action
        )

    # Close SUMO
    def close(self):

        if traci.isLoaded():
            traci.close()