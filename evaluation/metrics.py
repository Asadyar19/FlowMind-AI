import traci
import xml.etree.ElementTree as ET

INCOMING_LANES = [
    "top0A0_0",
    "right0A0_0",
    "bottom0A0_0",
    "left0A0_0"
]


class TrafficMetrics:

    def __init__(self):
        self.total_queue_length = 0
        self.total_arrived = 0
        self.total_steps = 0

    def collect(self):

        for lane in INCOMING_LANES:
            queue = traci.lane.getLastStepHaltingNumber(lane)
            self.total_queue_length += queue

        # Add arrivals from this step to the cumulative total
        self.total_arrived += traci.simulation.getArrivedNumber()

        self.total_steps += 1

    def get_results(self, tripinfo_file):

        average_queue_length = (
            self.total_queue_length / self.total_steps
            if self.total_steps > 0 else 0
        )

        # Read individual vehicle waiting times from SUMO
        tree = ET.parse(tripinfo_file)
        root = tree.getroot()

        waiting_times = [
            float(vehicle.get("waitingTime"))
            for vehicle in root.findall("tripinfo")
        ]

        average_waiting_time = (
            sum(waiting_times) / len(waiting_times)
            if waiting_times else 0
        )

        return {
            "Average Waiting Time per Vehicle": round(average_waiting_time, 2),
            "Average Total Queue Length": round(average_queue_length, 2),
            "Vehicles Arrived": self.total_arrived
        }