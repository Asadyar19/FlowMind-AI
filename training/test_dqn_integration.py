import sys
import os

# Add project root to Python path
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from simulation.dqn_environment import DQNEnvironment
from agents.dqn_agent import DQNAgent


print("\nStarting Updated DQN-SUMO Integration Test...\n")

env = DQNEnvironment()
agent = DQNAgent()

try:

    state = env.reset()

    print("\nInitial State:", state)

    for step in range(10):

        print(f"\n--- Step {step + 1} ---")

        # DQN chooses an action
        requested_action = agent.choose_action(state)

        print("Requested Action:", requested_action)

        # Environment executes the action
        (
            next_state,
            reward,
            done,
            duration,
            executed_action
        ) = env.step(requested_action)

        print("Executed Action:", executed_action)
        print("Reward:", reward)
        print("Duration:", duration)
        print("Next State:", next_state)

        # Store the action actually executed
        agent.remember(
            state,
            executed_action,
            reward,
            next_state,
            done,
            duration
        )

        # Attempt learning
        loss = agent.learn()

        if loss is not None:
            print("Training Loss:", round(loss, 4))

        state = next_state

        if done:
            print("\nEpisode finished!")
            break

    print("\nExperiences Stored:", len(agent.memory))

finally:

    env.close()

print("\nUpdated Integration Test Completed!")
