import traci

SUMO_COMMAND = [
    "sumo",
    "-n", "simulation/intersection.net.xml",
    "-r", "simulation/routes.rou.xml"
]

def run_fixed_time():

    traci.start(SUMO_COMMAND)

    tls_id = "A0"

    print("\nFixed-Time Controller Started!")

    while traci.simulation.getMinExpectedNumber() > 0:

        traci.simulationStep()

        current_phase = traci.trafficlight.getPhase(tls_id)
        remaining_time = traci.trafficlight.getNextSwitch(tls_id) - traci.simulation.getTime()

        print(
            f"Time: {traci.simulation.getTime():.0f}s | "
            f"Phase: {current_phase} | "
            f"Next switch in: {remaining_time:.1f}s"
        )

    traci.close()

    print("\nFixed-Time Simulation Completed!")


if __name__ == "__main__":
    run_fixed_time()
