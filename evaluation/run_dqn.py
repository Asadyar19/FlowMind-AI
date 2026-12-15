import sys
import os
import csv
import torch
import xml.etree.ElementTree as ET

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from simulation.dqn_environment import DQNEnvironment
from agents.dqn_agent import DQNAgent


# Configuration
MODEL_PATH = os.path.join(
    PROJECT_ROOT, "results", "dqn_model.pth"
)

RESULT_PATH = os.path.join(
    PROJECT_ROOT, "results", "dqn_five_seed_evaluation.csv"
)

SEEDS = [1, 2, 3, 4, 5]


def evaluate_seed(agent, seed):

    print("\n" + "=" * 50)
    print(f"DQN EVALUATION - SEED {seed}")
    print("=" * 50)

    # Create environment with selected seed
    env = DQNEnvironment(seed=seed)

    tripinfo_path = os.path.join(
        PROJECT_ROOT,
        "results",
        f"dqn_tripinfo_seed_{seed}.xml"
    )

    env.sumo_command.extend([
        "--tripinfo-output",
        tripinfo_path
    ])

    total_reward = 0.0
    simulation_seconds = 0
    decisions = 0

    try:

        state = env.reset()

        done = False

        while not done:

            # Select action using trained policy
            action = agent.choose_action(state)

            (
                next_state,
                reward,
                done,
                duration,
                executed_action
            ) = env.step(action)

            state = next_state

            total_reward += reward
            simulation_seconds += duration
            decisions += 1

            if simulation_seconds // 1000 > (
                simulation_seconds - duration
            ) // 1000:

                print(
                    f"Simulation: {simulation_seconds}s | "
                    f"Decisions: {decisions}"
                )

    finally:

        env.close()

    # Calculate average queue length
    average_queue = env.get_average_queue_length()

    # Read trip information
    tree = ET.parse(tripinfo_path)
    root = tree.getroot()

    vehicles = root.findall("tripinfo")

    waiting_times = [
        float(vehicle.get("waitingTime"))
        for vehicle in vehicles
    ]

    average_waiting = (
        sum(waiting_times) / len(waiting_times)
        if waiting_times else 0
    )

    vehicles_arrived = len(vehicles)

    results = {
        "Seed": seed,
        "Average Waiting Time": round(average_waiting, 2),
        "Average Queue Length": round(average_queue, 2),
        "Vehicles Arrived": vehicles_arrived,
        "Simulation Seconds": simulation_seconds,
        "Decisions": decisions,
        "Total Reward": round(total_reward, 2)
    }

    print("\nSeed Results:")

    for metric, value in results.items():
        print(f"{metric}: {value}")

    return results


def evaluate():

    print("\n" + "=" * 50)
    print("FLOWMIND AI - FIVE SEED DQN EVALUATION")
    print("=" * 50)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    # Initialize agent and load trained model
    agent = DQNAgent()

    agent.policy_network.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=agent.device
        )
    )

    agent.policy_network.eval()

    # Disable exploration
    agent.epsilon = 0.0

    print("\nTrained model loaded successfully!")
    print("Exploration:", agent.epsilon)

    all_results = []

    # Evaluate all five seeds
    for seed in SEEDS:

        result = evaluate_seed(agent, seed)

        all_results.append(result)

    # Calculate averages
    average_waiting = sum(
        r["Average Waiting Time"] for r in all_results
    ) / len(all_results)

    average_queue = sum(
        r["Average Queue Length"] for r in all_results
    ) / len(all_results)

    average_arrived = sum(
        r["Vehicles Arrived"] for r in all_results
    ) / len(all_results)

    summary = {
        "Seed": "MEAN",
        "Average Waiting Time": round(average_waiting, 2),
        "Average Queue Length": round(average_queue, 2),
        "Vehicles Arrived": round(average_arrived, 2),
        "Simulation Seconds": "",
        "Decisions": "",
        "Total Reward": ""
    }

    # Save individual runs and summary
    fieldnames = list(all_results[0].keys())

    with open(
        RESULT_PATH,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)
        writer.writerow(summary)

    # Display final comparison
    print("\n" + "=" * 50)
    print("FIVE SEED DQN SUMMARY")
    print("=" * 50)

    print("Average Waiting Time:", average_waiting)
    print("Average Queue Length:", average_queue)
    print("Average Vehicles Arrived:", average_arrived)

    print("\nResults saved:", RESULT_PATH)

    print("\nFive Seed DQN Evaluation Completed!")


if __name__ == "__main__":
    evaluate()