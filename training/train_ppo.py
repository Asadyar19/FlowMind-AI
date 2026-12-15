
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
from agents.ppo_agent import PPOAgent


# Training configuration
EPISODES = 100
ROLLOUT_SIZE = 256
SAVE_FREQUENCY = 10

MODEL_DIR = os.path.join(
    PROJECT_ROOT, "results"
)

ACTOR_PATH = os.path.join(
    MODEL_DIR, "ppo_actor.pth"
)

CRITIC_PATH = os.path.join(
    MODEL_DIR, "ppo_critic.pth"
)

CSV_PATH = os.path.join(
    MODEL_DIR, "ppo_training.csv"
)

os.makedirs(MODEL_DIR, exist_ok=True)


def update_ppo(
    agent,
    states,
    actions,
    old_log_probs,
    rewards,
    values,
    dones,
    durations,
    next_state,
    episode_done
):

    if len(states) == 0:
        return None, None

    # Bootstrap next state value
    if episode_done:

        next_value = 0.0

    else:

        state_tensor = torch.as_tensor(
            next_state,
            dtype=torch.float32,
            device=agent.device
        )

        with torch.no_grad():

            next_value = agent.critic(
                state_tensor
            ).item()

    # Calculate advantages and returns
    advantages, returns = agent.calculate_advantages(
        rewards,
        values,
        dones,
        durations,
        next_value
    )

    # Update PPO networks
    actor_loss, critic_loss = agent.learn(
        states,
        actions,
        old_log_probs,
        advantages,
        returns
    )

    return actor_loss, critic_loss


def train():

    env = DQNEnvironment()
    agent = PPOAgent()

    episode_rewards = []

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "Total Reward",
            "Simulation Seconds",
            "Decisions",
            "Average Reward Last 10",
            "Actor Loss",
            "Critic Loss"
        ])

        try:

            for episode in range(1, EPISODES + 1):

                state = env.reset()

                total_reward = 0.0
                simulation_seconds = 0
                decisions = 0

                episode_actor_losses = []
                episode_critic_losses = []

                # Rollout storage
                states = []
                actions = []
                old_log_probs = []
                rewards = []
                values = []
                dones = []
                durations = []

                done = False

                print("\n" + "=" * 50)
                print(f"PPO EPISODE {episode}/{EPISODES}")
                print("=" * 50)

                while not done:

                    # Select action
                    (
                        action,
                        log_probability,
                        value
                    ) = agent.choose_action(state)

                    # Execute action in SUMO
                    (
                        next_state,
                        reward,
                        done,
                        duration,
                        executed_action
                    ) = env.step(action)

                    # Ensure PPO action matches executed action
                    if executed_action != action:

                        raise RuntimeError(
                            "PPO requested action differs "
                            "from the action executed by SUMO."
                        )

                    # Store experience
                    states.append(state.copy())
                    actions.append(action)
                    old_log_probs.append(log_probability)

                    rewards.append(reward)
                    values.append(value)
                    dones.append(done)
                    durations.append(duration)

                    # Update episode statistics
                    total_reward += reward
                    simulation_seconds += duration
                    decisions += 1

                    state = next_state

                    # Update PPO when rollout is full
                    if len(states) >= ROLLOUT_SIZE or done:

                        actor_loss, critic_loss = update_ppo(
                            agent,
                            states,
                            actions,
                            old_log_probs,
                            rewards,
                            values,
                            dones,
                            durations,
                            next_state,
                            done
                        )

                        if actor_loss is not None:

                            episode_actor_losses.append(
                                actor_loss
                            )

                            episode_critic_losses.append(
                                critic_loss
                            )

                        # Clear rollout storage
                        states = []
                        actions = []
                        old_log_probs = []
                        rewards = []
                        values = []
                        dones = []
                        durations = []

                    # Progress display
                    if simulation_seconds // 1000 > (
                        simulation_seconds - duration
                    ) // 1000:

                        print(
                            f"Simulation: {simulation_seconds}s | "
                            f"Decisions: {decisions} | "
                            f"Reward: {total_reward:.2f}"
                        )

                # Episode completed
                episode_rewards.append(total_reward)

                average_reward = np.mean(
                    episode_rewards[-10:]
                )

                average_actor_loss = (
                    np.mean(episode_actor_losses)
                    if episode_actor_losses else 0
                )

                average_critic_loss = (
                    np.mean(episode_critic_losses)
                    if episode_critic_losses else 0
                )

                print("\nEpisode Results:")
                print("Total Reward:", round(total_reward, 2))
                print("Simulation Seconds:", simulation_seconds)
                print("Decisions:", decisions)

                print(
                    "Average Reward (Last 10):",
                    round(average_reward, 2)
                )

                print(
                    "Average Actor Loss:",
                    round(average_actor_loss, 4)
                )

                print(
                    "Average Critic Loss:",
                    round(average_critic_loss, 4)
                )

                # Save checkpoint
                if episode % SAVE_FREQUENCY == 0:

                    actor_checkpoint = os.path.join(
                        MODEL_DIR,
                        f"ppo_actor_episode_{episode}.pth"
                    )

                    critic_checkpoint = os.path.join(
                        MODEL_DIR,
                        f"ppo_critic_episode_{episode}.pth"
                    )

                    torch.save(
                        agent.actor.state_dict(),
                        actor_checkpoint
                    )

                    torch.save(
                        agent.critic.state_dict(),
                        critic_checkpoint
                    )

                    print("\nPPO Checkpoint Saved!")

                # Record training history
                writer.writerow([
                    episode,
                    round(total_reward, 2),
                    simulation_seconds,
                    decisions,
                    round(average_reward, 2),
                    round(average_actor_loss, 4),
                    round(average_critic_loss, 4)
                ])

                file.flush()

        finally:

            env.close()

    # Save final models
    torch.save(
        agent.actor.state_dict(),
        ACTOR_PATH
    )

    torch.save(
        agent.critic.state_dict(),
        CRITIC_PATH
    )

    print("\n" + "=" * 50)
    print("PPO TRAINING COMPLETED")
    print("=" * 50)

    print("Actor Model:", ACTOR_PATH)
    print("Critic Model:", CRITIC_PATH)
    print("Training History:", CSV_PATH)


if __name__ == "__main__":
    train()
