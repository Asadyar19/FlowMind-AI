import traci

INCOMING_LANES = {
    "north": "top0A0_0",
    "south": "bottom0A0_0",
    "east": "right0A0_0",
    "west": "left0A0_0"
}

MIN_GREEN = 10
MAX_GREEN = 42
YELLOW_DURATION = 3


class RuleBasedController:

    def __init__(self):
        self.tls_id = "A0"
        self.current_state = "green"
        self.current_green_phase = 0
        self.end_time = 0

    def get_queues(self):

        north_south = (
            traci.lane.getLastStepHaltingNumber(INCOMING_LANES["north"])
            + traci.lane.getLastStepHaltingNumber(INCOMING_LANES["south"])
        )

        east_west = (
            traci.lane.getLastStepHaltingNumber(INCOMING_LANES["east"])
            + traci.lane.getLastStepHaltingNumber(INCOMING_LANES["west"])
        )

        return north_south, east_west

    def choose_green_phase(self):

        north_south, east_west = self.get_queues()

        print(
            f"North-South Queue: {north_south} | "
            f"East-West Queue: {east_west}"
        )

        if north_south > east_west:
            return 0, north_south - east_west

        elif east_west > north_south:
            return 2, east_west - north_south

        else:
            # Alternate direction when queues are equal
            return (2 if self.current_green_phase == 0 else 0), 0

    def start(self):

        phase, difference = self.choose_green_phase()

        green_duration = min(
            MAX_GREEN,
            MIN_GREEN + difference * 2
        )

        self.set_green(phase, green_duration)

    def set_green(self, phase, duration):

        traci.trafficlight.setPhase(self.tls_id, phase)
        traci.trafficlight.setPhaseDuration(self.tls_id, duration)

        self.current_state = "green"
        self.current_green_phase = phase
        self.end_time = traci.simulation.getTime() + duration

        direction = "North-South" if phase == 0 else "East-West"

        print(
            f"\nGREEN: {direction} | "
            f"Duration: {duration}s\n"
        )

    def set_yellow(self):

        yellow_phase = (
            1 if self.current_green_phase == 0 else 3
        )

        traci.trafficlight.setPhase(self.tls_id, yellow_phase)
        traci.trafficlight.setPhaseDuration(
            self.tls_id, YELLOW_DURATION
        )

        self.current_state = "yellow"
        self.end_time = (
            traci.simulation.getTime() + YELLOW_DURATION
        )

        print("YELLOW: Transitioning...\n")

    def update(self):

        current_time = traci.simulation.getTime()

        if current_time < self.end_time:
            return

        if self.current_state == "green":

            self.set_yellow()

        else:

            phase, difference = self.choose_green_phase()

            green_duration = min(
                MAX_GREEN,
                MIN_GREEN + difference * 2
            )

            self.set_green(phase, green_duration)