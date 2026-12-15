import traci

SUMO_COMMAND = [
    "sumo-gui",
    "-n", "simulation/intersection.net.xml",
    "-r", "simulation/routes.rou.xml"
]

traci.start(SUMO_COMMAND)

print("Connected to SUMO!")

traffic_lights = traci.trafficlight.getIDList()

print("Traffic lights:", traffic_lights)

for tls_id in traffic_lights:
    print("Traffic light ID:", tls_id)
    print("Current signal:", traci.trafficlight.getRedYellowGreenState(tls_id))

traci.close()

print("Connection closed successfully!")