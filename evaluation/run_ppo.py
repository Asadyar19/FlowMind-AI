
import os
import sys
import csv
import xml.etree.ElementTree as ET

# Add project root to Python's module search path.
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

from agents.ppo_agent import PPOAgent
from simulation.dqn_environment import DQNEnvironment


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEEDS = [1, 2, 3, 4, 5]

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "ppo_actor.pth"
)

RESULT_PATH = os.path.join(
    PROJECT_ROOT,
    "results",
    "ppo_five_seed_evaluation.csv"
)


# --------------------------------------------------
# LOAD PPO MODEL
# --------------------------------------------------

def load_ppo_agent():

    agent = PPOAgent(
        state_size=6,
        action_size=2
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=agent.device
    )

    agent.actor.load_state_dict(checkpoint)
    agent.actor.eval()

    print("\nPPO Actor Model Loaded Successfully!")

    return agent


# --------------------------------------------------
# SELECT DETERMINISTIC ACTION
# --------------------------------------------------

def select_action(agent, state):

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=agent.device
    )

    green_elapsed = float(state[5]) * 42

    if green_elapsed < 10:
        return 0

    if green_elapsed >= 42:
        return 1

    with torch.no_grad():

        logits = agent.actor(state_tensor)

        action = torch.argmax(logits).item()

    return action


# --------------------------------------------------
# READ TRIPINFO RESULTS
# --------------------------------------------------

def read_tripinfo(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tripinfo file not found: {path}"
        )

    tree = ET.parse(path)
    root = tree.getroot()

    waiting_times = []

    for vehicle in root.findall("tripinfo"):

        waiting_time = float(
            vehicle.get("waitingTime", 0)
        )

        waiting_times.append(waiting_time)

    vehicles_arrived = len(waiting_times)

    average_waiting_time = (
        sum(waiting_times) / vehicles_arrived
        if vehicles_arrived > 0
        else 0.0
    )

    return average_waiting_time, vehicles_arrived


# --------------------------------------------------
# EVALUATE ONE SEED
# --------------------------------------------------

def evaluate_seed(agent, seed):

    print("\n" + "=" * 50)
    print(f"Evaluating PPO | Seed {seed}")
    print("=" * 50)

    env = DQNEnvironment(seed=seed)

    tripinfo_path = os.path.join(
        PROJECT_ROOT,
        "results",
        f"ppo_tripinfo_seed_{seed}.xml"
    )

    env.sumo_command.extend([
        "--tripinfo-output",
        tripinfo_path
    ])

    try:

        state = env.reset()

        total_reward = 0.0
        simulation_seconds = 0
        decisions = 0

        done = False

        while not done:

            action = select_action(
                agent,
                state
            )

            (
                next_state,
                reward,
                done,
                duration,
                executed_action
            ) = env.step(action)

            total_reward += reward
            simulation_seconds += duration
            decisions += 1

            state = next_state

        average_queue = env.get_average_queue_length()

    finally:

        env.close()

    average_waiting_time, vehicles_arrived = (
        read_tripinfo(tripinfo_path)
    )

    result = {
        "Seed": seed,
        "Average Waiting Time": average_waiting_time,
        "Average Queue Length": average_queue,
        "Vehicles Arrived": vehicles_arrived,
        "Simulation Seconds": simulation_seconds,
        "Decisions": decisions,
        "Total Reward": total_reward
    }

    print("\nPPO Evaluation Results")

    for key, value in result.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    return result


# --------------------------------------------------
# RUN FIVE-SEED EVALUATION
# --------------------------------------------------

def main():

    os.makedirs(
        os.path.join(PROJECT_ROOT, "results"),
        exist_ok=True
    )

    agent = load_ppo_agent()

    results = []

    for seed in SEEDS:

        result = evaluate_seed(
            agent,
            seed
        )

        results.append(result)

    numeric_columns = [
        "Average Waiting Time",
        "Average Queue Length",
        "Vehicles Arrived",
        "Simulation Seconds",
        "Decisions",
        "Total Reward"
    ]

    mean_result = {
        "Seed": "MEAN"
    }

    for column in numeric_columns:

        mean_result[column] = (
            sum(row[column] for row in results)
            / len(results)
        )

    results.append(mean_result)

    fieldnames = [
        "Seed",
        "Average Waiting Time",
        "Average Queue Length",
        "Vehicles Arrived",
        "Simulation Seconds",
        "Decisions",
        "Total Reward"
    ]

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
        writer.writerows(results)

    print("\n" + "=" * 50)
    print("PPO FIVE-SEED EVALUATION COMPLETED")
    print("=" * 50)

    print("\nMean Results:")

    for column in numeric_columns:

        print(
            f"{column}: {mean_result[column]:.2f}"
        )

    print("\nResults saved to:")
    print(RESULT_PATH)


if __name__ == "__main__":
    main()
