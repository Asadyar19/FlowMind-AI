"""Generate exact, reproducible traffic demand from the project's base routes."""
import os
import xml.etree.ElementTree as ET



def generate_route_file(total_vehicles, output_path, base_route_path=None):
    total_vehicles = int(total_vehicles)

    if total_vehicles < 1:
        raise ValueError("Vehicle count must be at least 1.")

    if base_route_path is None:
        base_route_path = os.path.join(
            os.path.dirname(__file__), "routes.rou.xml"
        )

    source = ET.parse(base_route_path).getroot()
    root = ET.Element("routes")

    # Keep vehicle types and route definitions.
    for element in source:
        if element.tag in ("vType", "route"):
            root.append(element)

    approaches = [
        ("north", "northSouth"),
        ("south", "southNorth"),
        ("east", "eastWest"),
        ("west", "westEast"),
    ]

    counts = [total_vehicles // 4] * 4

    for index in range(total_vehicles % 4):
        counts[index] += 1

    vehicle_index = 0
    horizon_seconds = 600.0

    # Generate vehicles for all four directions.
    vehicles = []

    for (direction, route_id), count in zip(approaches, counts):
        for index in range(count):
            depart = (
                index * horizon_seconds / count
                if count else 0.0
            )

            vehicle = ET.Element("vehicle", {
                "id": f"{direction}_{vehicle_index}",
                "type": "car",
                "route": route_id,
                "depart": f"{depart:.3f}",
                "departLane": "best",
                "departSpeed": "0",
            })

            vehicles.append(vehicle)
            vehicle_index += 1

    # CRITICAL FIX: SUMO requires globally sorted departure times.
    vehicles.sort(key=lambda vehicle: float(vehicle.get("depart")))

    # Add sorted vehicles to the route file.
    for vehicle in vehicles:
        root.append(vehicle)

    os.makedirs(
        os.path.dirname(os.path.abspath(output_path)),
        exist_ok=True
    )

    ET.ElementTree(root).write(
        output_path,
        encoding="utf-8",
        xml_declaration=True
    )

    return os.path.abspath(output_path)
