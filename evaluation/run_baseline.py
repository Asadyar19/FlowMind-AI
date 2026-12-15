import traci
from metrics import TrafficMetrics

TRIPINFO_FILE = "results/fixed_time_tripinfo.xml"

SUMO_COMMAND = [
    "sumo",
    "-n", "simulation/intersection.net.xml",
    "-r", "simulation/routes.rou.xml",
    "--seed", "5",
    "--tripinfo-output", TRIPINFO_FILE
]


def run_baseline():

    traci.start(SUMO_COMMAND)

    metrics = TrafficMetrics()

    print("\nRunning Fixed-Time Baseline...\n")

    while traci.simulation.getMinExpectedNumber() > 0:

        traci.simulationStep()
        metrics.collect()

    traci.close()

    results = metrics.get_results(TRIPINFO_FILE)

    print("\n===== FIXED-TIME RESULTS =====")

    for metric, value in results.items():
        print(f"{metric}: {value}")

    print("\nSimulation completed!")


if __name__ == "__main__":
    run_baseline()