import traci

SUMO_COMMAND = [
    "sumo",
    "-n", "simulation/intersection.net.xml",
    "-r", "simulation/routes.rou.xml"
]

traci.start(SUMO_COMMAND)

incoming_lanes = [
    "top0A0_0",
    "right0A0_0",
    "bottom0A0_0",
    "left0A0_0"
]

print("\nStarting traffic data collection...\n")

for step in range(100):
    traci.simulationStep()

    print(f"\nSimulation step: {step}")

    for lane in incoming_lanes:
        vehicle_count = traci.lane.getLastStepVehicleNumber(lane)
        waiting_time = traci.lane.getWaitingTime(lane)

        print(
            f"{lane}: "
            f"Vehicles = {vehicle_count}, "
            f"Waiting time = {waiting_time:.2f}s"
        )

traci.close()

print("\nTraffic data collection completed!")
