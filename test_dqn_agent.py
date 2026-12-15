
import numpy as np
from dqn_agent import DQNAgent

print("\nTesting Duration-Aware DQN Learning...\n")

agent = DQNAgent()

# Generate sample experiences
for i in range(100):

    state = np.random.rand(6).astype(np.float32)

    action = np.random.randint(0, 2)

    reward = -float(np.random.randint(0, 20))

    next_state = np.random.rand(6).astype(np.float32)

    done = False

    # Simulate different action durations:
    # 1 second for keeping green, 4 seconds for switching
    duration = random_duration = np.random.choice([1, 4])

    agent.remember(
        state,
        action,
        reward,
        next_state,
        done,
        duration
    )

print("Experiences Stored:", len(agent.memory))

loss = agent.learn()

print("Training Loss:", loss)

agent.decay_epsilon()

print("Updated Epsilon:", agent.epsilon)

agent.update_target_network()

print("Target Network Updated!")

print("\nDQN Learning Test Completed!")
