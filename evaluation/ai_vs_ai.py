import os
import sys
import csv
import xml.etree.ElementTree as ET

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.chdir(PROJECT_ROOT)

import traci
import torch

from evaluation.metrics import TrafficMetrics
from controllers.rule_based import RuleBasedController
from simulation.dqn_environment import DQNEnvironment
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from simulation.traffic_demand import generate_route_file


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CONTROLLERS = {
    "1": "Fixed-time",
    "2": "Rule-based",
    "3": "DQN",
    "4": "PPO",
}

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RUNS_FILE = os.path.join(RESULTS_DIR, "ai_vs_ai_runs.csv")
SUMMARY_FILE = os.path.join(RESULTS_DIR, "ai_vs_ai_summary.csv")

SEEDS = [1, 2, 3, 4, 5]


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

def load_dqn():
    model_path = os.path.join(RESULTS_DIR, "dqn_model.pth")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"DQN model not found: {model_path}")

    agent = DQNAgent(state_size=6, action_size=2)

    checkpoint = torch.load(
        model_path,
        map_location=agent.device,
    )

    agent.policy_network.load_state_dict(checkpoint)
    agent.policy_network.eval()
    agent.epsilon = 0.0

    print("DQN model loaded successfully.")
    return agent


def load_ppo():
    model_path = os.path.join(RESULTS_DIR, "ppo_actor.pth")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"PPO model not found: {model_path}")

    agent = PPOAgent(state_size=6, action_size=2)

    checkpoint = torch.load(
        model_path,
        map_location=agent.device,
    )

    agent.actor.load_state_dict(checkpoint)
    agent.actor.eval()

    print("PPO model loaded successfully.")
    return agent


# --------------------------------------------------
# READ VEHICLE WAITING TIMES
# --------------------------------------------------

def read_tripinfo(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tripinfo file not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()
    vehicles = root.findall("tripinfo")

    waiting_times = [
        float(vehicle.get("waitingTime", 0))
        for vehicle in vehicles
    ]

    average_waiting = (
        sum(waiting_times) / len(waiting_times)
        if waiting_times
        else 0.0
    )

    return average_waiting, len(vehicles)


# --------------------------------------------------
# COMMON RESULTS FORMAT
# --------------------------------------------------

def create_result(
    controller,
    seed,
    vehicle_count,
    waiting,
    queue,
    arrived,
    simulation_seconds,
    decisions=0,
    reward=None,
):
    return {
        "Controller": controller,
        "Seed": seed,
        "Vehicles Requested": vehicle_count,
        "Average Waiting Time": round(waiting, 4),
        "Average Queue Length": round(queue, 4),
        "Vehicles Arrived": arrived,
        "Simulation Seconds": simulation_seconds,
        "Decisions": decisions,
        "Total Reward": (
            round(reward, 4)
            if reward is not None
            else ""
        ),
    }


# --------------------------------------------------
# FIXED-TIME AND RULE-BASED EVALUATION
# --------------------------------------------------

def evaluate_classical(controller_name, seed, route_file, vehicle_count):
    print("\n" + "=" * 55)
    print(f"{controller_name} | Seed {seed}")
    print("=" * 55)

    tripinfo_path = os.path.join(
        RESULTS_DIR,
        f"ai_vs_ai_{controller_name.lower().replace('-', '_')}_{seed}.xml",
    )

    command = [
        "sumo",
        "-n", "simulation/intersection.net.xml",
        "-r", route_file,
        "--seed", str(seed),
        "--tripinfo-output", tripinfo_path,
    ]

    metrics = TrafficMetrics()
    simulation_seconds = 0

    try:
        traci.start(command)

        rule_controller = None

        if controller_name == "Rule-based":
            rule_controller = RuleBasedController()
            rule_controller.start()

        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            metrics.collect()

            if rule_controller is not None:
                rule_controller.update()

            simulation_seconds += 1

    finally:
        if traci.isLoaded():
            traci.close()

    results = metrics.get_results(tripinfo_path)

    return create_result(
        controller=controller_name,
        seed=seed,
        vehicle_count=vehicle_count,
        waiting=results["Average Waiting Time per Vehicle"],
        queue=results["Average Total Queue Length"],
        arrived=results["Vehicles Arrived"],
        simulation_seconds=simulation_seconds,
    )


# --------------------------------------------------
# DQN EVALUATION
# --------------------------------------------------

def evaluate_dqn(agent, seed, route_file, vehicle_count):
    print("\n" + "=" * 55)
    print(f"DQN | Seed {seed}")
    print("=" * 55)

    env = DQNEnvironment(seed=seed, route_file=route_file)

    tripinfo_path = os.path.join(
        RESULTS_DIR,
        f"ai_vs_ai_dqn_{seed}.xml",
    )

    env.sumo_command.extend([
        "--tripinfo-output",
        tripinfo_path,
    ])

    total_reward = 0.0
    simulation_seconds = 0
    decisions = 0

    try:
        state = env.reset()
        done = False

        while not done:
            action = agent.choose_action(state)

            (
                next_state,
                reward,
                done,
                duration,
                executed_action,
            ) = env.step(action)

            state = next_state
            total_reward += reward
            simulation_seconds += duration
            decisions += 1

        average_queue = env.get_average_queue_length()

    finally:
        env.close()

    average_waiting, vehicles_arrived = read_tripinfo(tripinfo_path)

    return create_result(
        controller="DQN",
        seed=seed,
        vehicle_count=vehicle_count,
        waiting=average_waiting,
        queue=average_queue,
        arrived=vehicles_arrived,
        simulation_seconds=simulation_seconds,
        decisions=decisions,
        reward=total_reward,
    )


# --------------------------------------------------
# PPO ACTION SELECTION
# --------------------------------------------------

def select_ppo_action(agent, state):
    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=agent.device,
    )

    green_elapsed = float(state[5]) * 42

    # Respect the environment's minimum and maximum green times.
    if green_elapsed < 10:
        return 0

    if green_elapsed >= 42:
        return 1

    with torch.no_grad():
        logits = agent.actor(state_tensor)
        return torch.argmax(logits).item()


# --------------------------------------------------
# PPO EVALUATION
# --------------------------------------------------

def evaluate_ppo(agent, seed, route_file, vehicle_count):
    print("\n" + "=" * 55)
    print(f"PPO | Seed {seed}")
    print("=" * 55)

    env = DQNEnvironment(seed=seed, route_file=route_file)

    tripinfo_path = os.path.join(
        RESULTS_DIR,
        f"ai_vs_ai_ppo_{seed}.xml",
    )

    env.sumo_command.extend([
        "--tripinfo-output",
        tripinfo_path,
    ])

    total_reward = 0.0
    simulation_seconds = 0
    decisions = 0

    try:
        state = env.reset()
        done = False

        while not done:
            action = select_ppo_action(agent, state)

            (
                next_state,
                reward,
                done,
                duration,
                executed_action,
            ) = env.step(action)

            state = next_state
            total_reward += reward
            simulation_seconds += duration
            decisions += 1

        average_queue = env.get_average_queue_length()

    finally:
        env.close()

    average_waiting, vehicles_arrived = read_tripinfo(tripinfo_path)

    return create_result(
        controller="PPO",
        seed=seed,
        vehicle_count=vehicle_count,
        waiting=average_waiting,
        queue=average_queue,
        arrived=vehicles_arrived,
        simulation_seconds=simulation_seconds,
        decisions=decisions,
        reward=total_reward,
    )


# --------------------------------------------------
# CONTROLLER DISPATCHER
# --------------------------------------------------

def evaluate_controller(controller_name, seed, agents, route_file, vehicle_count):
    if controller_name in ["Fixed-time", "Rule-based"]:
        return evaluate_classical(controller_name, seed, route_file, vehicle_count)

    if controller_name == "DQN":
        return evaluate_dqn(agents["DQN"], seed, route_file, vehicle_count)

    if controller_name == "PPO":
        return evaluate_ppo(agents["PPO"], seed, route_file, vehicle_count)

    raise ValueError(f"Unknown controller: {controller_name}")


# --------------------------------------------------
# USER SELECTION
# --------------------------------------------------

def select_controllers():
    print("\n" + "=" * 55)
    print("          FLOWMIND AI - AI VS AI")
    print("=" * 55)

    print("\nChoose the first controller:\n")

    for key, name in CONTROLLERS.items():
        print(f"{key}. {name}")

    first_choice = input("\nEnter controller number: ").strip()

    if first_choice not in CONTROLLERS:
        raise ValueError("Invalid first controller.")

    first_controller = CONTROLLERS[first_choice]

    print("\nChoose the second controller:\n")

    for key, name in CONTROLLERS.items():
        if name != first_controller:
            print(f"{key}. {name}")

    second_choice = input("\nEnter controller number: ").strip()

    if (
        second_choice not in CONTROLLERS
        or CONTROLLERS[second_choice] == first_controller
    ):
        raise ValueError("Invalid second controller.")

    second_controller = CONTROLLERS[second_choice]

    return first_controller, second_controller


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(run_results, summary):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    if not run_results:
        raise ValueError("No run results were produced; nothing to save.")

    with open(RUNS_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(run_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(run_results)

    with open(SUMMARY_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary.keys()),
        )
        writer.writeheader()
        writer.writerow(summary)

    print("\nRun results saved:")
    print(RUNS_FILE)

    print("\nComparison summary saved:")
    print(SUMMARY_FILE)


# --------------------------------------------------
# FINAL COMPARISON
# --------------------------------------------------

def calculate_summary(first_controller, second_controller, run_results):
    summary = {}

    for controller in [first_controller, second_controller]:
        rows = [
            row
            for row in run_results
            if row["Controller"] == controller
        ]

        if not rows:
            raise ValueError(f"No evaluation results found for {controller}.")

        summary[controller] = {
            "Average Waiting Time": sum(
                row["Average Waiting Time"] for row in rows
            ) / len(rows),

            "Average Queue Length": sum(
                row["Average Queue Length"] for row in rows
            ) / len(rows),

            "Vehicles Arrived": sum(
                row["Vehicles Arrived"] for row in rows
            ) / len(rows),
        }

    first = summary[first_controller]
    second = summary[second_controller]

    first_wait = first["Average Waiting Time"]
    second_wait = second["Average Waiting Time"]

    if first_wait < second_wait:
        winner = first_controller
        losing_wait = second_wait
        winning_wait = first_wait

    elif second_wait < first_wait:
        winner = second_controller
        losing_wait = first_wait
        winning_wait = second_wait

    else:
        winner = "Tie"
        losing_wait = 0.0
        winning_wait = 0.0

    # Always report a positive improvement for the winner.
    # The losing controller's waiting time is the baseline.
    if winner == "Tie" or losing_wait <= 0:
        waiting_improvement = 0.0
    else:
        waiting_improvement = (
            (losing_wait - winning_wait) / losing_wait
        ) * 100

    return {
        "Controller 1": first_controller,
        "Controller 2": second_controller,

        "Controller 1 Waiting Time": round(first_wait, 4),
        "Controller 2 Waiting Time": round(second_wait, 4),

        "Controller 1 Queue Length": round(
            first["Average Queue Length"], 4
        ),
        "Controller 2 Queue Length": round(
            second["Average Queue Length"], 4
        ),

        "Controller 1 Vehicles Arrived": round(
            first["Vehicles Arrived"], 2
        ),
        "Controller 2 Vehicles Arrived": round(
            second["Vehicles Arrived"], 2
        ),

        "Winner": winner,
        "Improvement Achieved By": winner,
        "Waiting Time Improvement (%)": round(
            waiting_improvement, 2
        ),
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    first_controller, second_controller = select_controllers()

    print("\nChoose evaluation size:")
    print("1. Quick test (1 seed)")
    print("2. Full evaluation (5 seeds)")

    evaluation_choice = input("\nEnter choice [2]: ").strip()

    if evaluation_choice == "":
        evaluation_choice = "2"

    if evaluation_choice == "1":
        selected_seeds = [1]
    elif evaluation_choice == "2":
        selected_seeds = SEEDS
    else:
        raise ValueError("Invalid evaluation size.")

    print("\nSelected matchup:")
    print(f"{first_controller} vs {second_controller}")
    print("Seeds:", selected_seeds)

    raw_count = input("Total vehicles per controller [1200]: ").strip()
    vehicle_count = int(raw_count) if raw_count else 1200
    if not 1 <= vehicle_count <= 100000:
        raise ValueError("Vehicle count must be between 1 and 100000.")
    route_file = os.path.join(RESULTS_DIR, "generated_routes", f"ai_vs_ai_{vehicle_count}.rou.xml")
    generate_route_file(vehicle_count, route_file)
    print(f"Generated identical {vehicle_count}-vehicle demand: {route_file}")

    agents = {}

    # Load only the trained models required for this matchup.
    if "DQN" in [first_controller, second_controller]:
        agents["DQN"] = load_dqn()

    if "PPO" in [first_controller, second_controller]:
        agents["PPO"] = load_ppo()

    run_results = []

    for seed in selected_seeds:
        print("\n" + "#" * 55)
        print(f"             MATCHUP | SEED {seed}")
        print("#" * 55)

        first_result = evaluate_controller(
            first_controller,
            seed,
            agents,
            route_file,
            vehicle_count,
        )

        second_result = evaluate_controller(
            second_controller,
            seed,
            agents,
            route_file,
            vehicle_count,
        )

        run_results.append(first_result)
        run_results.append(second_result)

    summary = calculate_summary(
        first_controller,
        second_controller,
        run_results,
    )

    print("\n" + "=" * 55)
    print("             AI VS AI FINAL RESULTS")
    print("=" * 55)

    for key, value in summary.items():
        print(f"{key}: {value}")

    save_results(run_results, summary)

    print("\nAI VS AI evaluation completed successfully!")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nAI VS AI ERROR:")
        print(error)
        raise
