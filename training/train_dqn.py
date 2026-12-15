
import sys
import os
import csv
import numpy as np
import torch

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.append(PROJECT_ROOT)

from simulation.dqn_environment import DQNEnvironment
from agents.dqn_agent import DQNAgent


# Training configuration
EPISODES = 100
TARGET_UPDATE_FREQUENCY = 5
SAVE_FREQUENCY = 10

MODEL_DIR = os.path.join(PROJECT_ROOT, "results")
MODEL_PATH = os.path.join(MODEL_DIR, "dqn_model.pth")
CSV_PATH = os.path.join(MODEL_DIR, "dqn_training.csv")

os.makedirs(MODEL_DIR, exist_ok=True)


def train():

    env = DQNEnvironment()
    agent = DQNAgent()

    episode_rewards = []

    with open(CSV_PATH, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "Total Reward",
            "Simulation Seconds",
            "Decisions",
            "Epsilon",
            "Average Reward Last 10"
        ])

        try:

            for episode in range(1, EPISODES + 1):

                state = env.reset()

                total_reward = 0.0
                simulation_seconds = 0
                decisions = 0
                done = False

                print("\n" + "=" * 50)
                print(f"EPISODE {episode}/{EPISODES}")
                print("=" * 50)

                while not done:

                    # Select an action
                    action = agent.choose_action(state)

                    # Execute action in SUMO
                    (
                        next_state,
                        reward,
                        done,
                        duration,
                        executed_action
                    ) = env.step(action)

                    # Store actual executed action
                    agent.remember(
                        state,
                        executed_action,
                        reward,
                        next_state,
                        done,
                        duration
                    )

                    # Train the network
                    loss = agent.learn()

                    state = next_state

                    total_reward += reward
                    simulation_seconds += duration
                    decisions += 1

                    if simulation_seconds // 100 > (
                        simulation_seconds - duration
                    ) // 100:

                        print(
                            f"Simulation: {simulation_seconds}s | "
                            f"Decisions: {decisions} | "
                            f"Reward: {total_reward:.2f}"
                        )

                # End of episode
                agent.decay_epsilon()

                episode_rewards.append(total_reward)

                average_reward = np.mean(
                    episode_rewards[-10:]
                )

                print("\nEpisode Results:")
                print("Total Reward:", round(total_reward, 2))
                print("Simulation Seconds:", simulation_seconds)
                print("Decisions:", decisions)
                print("Average Reward (Last 10):", round(average_reward, 2))
                print("Epsilon:", round(agent.epsilon, 4))

                # Update target network
                if episode % TARGET_UPDATE_FREQUENCY == 0:

                    agent.update_target_network()

                    print("Target Network Updated!")

                # Save checkpoint
                if episode % SAVE_FREQUENCY == 0:

                    checkpoint_path = MODEL_PATH.replace(
                        ".pth",
                        f"_episode_{episode}.pth"
                    )

                    torch.save(
                        agent.policy_network.state_dict(),
                        checkpoint_path
                    )

                    print("Checkpoint Saved:", checkpoint_path)

                # Record episode results
                writer.writerow([
                    episode,
                    round(total_reward, 2),
                    simulation_seconds,
                    decisions,
                    round(agent.epsilon, 4),
                    round(average_reward, 2)
                ])

                file.flush()

        finally:

            env.close()

    # Save final model
    torch.save(
        agent.policy_network.state_dict(),
        MODEL_PATH
    )

    print("\n" + "=" * 50)
    print("DQN TRAINING COMPLETED")
    print("=" * 50)

    print("Final Model:", MODEL_PATH)
    print("Training History:", CSV_PATH)


if __name__ == "__main__":
    train()
