import sys
import os
import traci

# Add the project root to Python's import path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from evaluation.metrics import TrafficMetrics
from controllers.rule_based import RuleBasedController


TRIPINFO_FILE = "results/rule_based_tripinfo.xml"

SUMO_COMMAND = [
    "sumo",
    "-n", "simulation/intersection.net.xml",
    "-r", "simulation/routes.rou.xml",
    "--seed", "5",
    "--tripinfo-output", TRIPINFO_FILE
]


def run_rule_based():

    traci.start(SUMO_COMMAND)

    metrics = TrafficMetrics()
    controller = RuleBasedController()

    print("\nStarting Rule-Based Controller...\n")

    # Make the first traffic-light decision
    controller.start()

    while traci.simulation.getMinExpectedNumber() > 0:

        traci.simulationStep()

        # Collect traffic performance data
        metrics.collect()

        # Make decisions when necessary
        controller.update()

    traci.close()

    results = metrics.get_results(TRIPINFO_FILE)

    print("\n===== RULE-BASED RESULTS =====")

    for metric, value in results.items():
        print(f"{metric}: {value}")

    print("\nRule-Based Simulation Completed!")


if __name__ == "__main__":
    run_rule_based()