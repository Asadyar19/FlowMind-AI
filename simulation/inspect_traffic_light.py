import traci

SUMO_COMMAND = [
    "sumo",
    "-n", "simulation/intersection.net.xml",
    "-r", "simulation/routes.rou.xml"
]

traci.start(SUMO_COMMAND)

tls_id = "A0"

print("\n--- TRAFFIC LIGHT INFORMATION ---")

print("\nControlled lanes:")
print(traci.trafficlight.getControlledLanes(tls_id))

print("\nControlled links:")
print(traci.trafficlight.getControlledLinks(tls_id))

print("\nSignal programs:")
programs = traci.trafficlight.getCompleteRedYellowGreenDefinition(tls_id)

for program in programs:
    print("\nProgram ID:", program.programID)

    for phase_number, phase in enumerate(program.phases):
        print(
            "Phase:", phase_number,
            "| Duration:", phase.duration,
            "| State:", phase.state
        )

traci.close()