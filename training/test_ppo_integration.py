import sys
import os

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)

from simulation.dqn_environment import DQNEnvironment
from agents.ppo_agent import PPOAgent


print("\nStarting PPO-SUMO Integration Test...\n")

env = DQNEnvironment()
agent = PPOAgent()

try:

    state = env.reset()

    print("\nInitial State:", state)

    for step in range(10):

        print(f"\n--- Step {step + 1} ---")

        # PPO selects an action
        action, log_prob, value = agent.choose_action(state)

        print("Selected Action:", action)
        print("Log Probability:", log_prob)
        print("State Value:", value)

        # Execute action in SUMO
        (
            next_state,
            reward,
            done,
            duration,
            executed_action
        ) = env.step(action)

        print("Executed Action:", executed_action)
        print("Reward:", reward)
        print("Duration:", duration)
        print("Next State:", next_state)

        state = next_state

        if done:
            print("\nEpisode finished!")
            break

finally:

    env.close()

print("\nPPO-SUMO Integration Test Completed!")