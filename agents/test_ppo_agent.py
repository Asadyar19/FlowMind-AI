import numpy as np
from ppo_agent import PPOAgent

print("\nTesting PPO Agent...\n")

agent = PPOAgent()

# Test 1: Initial state (green elapsed = 0)
state = np.array(
    [0.1, 0.2, 0.1, 0.2, 0, 0.0],
    dtype=np.float32
)

action, log_prob, value = agent.choose_action(state)

print("Test 1: Initial State")
print("Selected Action:", action)
print("Log Probability:", log_prob)
print("State Value:", value)

assert action == 0, "PPO must keep green before 10 seconds!"

# Test 2: Green elapsed = 20 seconds
state = np.array(
    [0.1, 0.2, 0.1, 0.2, 0, 20 / 42],
    dtype=np.float32
)

action, log_prob, value = agent.choose_action(state)

print("\nTest 2: Green elapsed = 20 seconds")
print("Selected Action:", action)

assert action in [0, 1]

# Test 3: Green elapsed = 42 seconds
state = np.array(
    [0.1, 0.2, 0.1, 0.2, 0, 1.0],
    dtype=np.float32
)

action, log_prob, value = agent.choose_action(state)

print("\nTest 3: Green elapsed = 42 seconds")
print("Selected Action:", action)

assert action == 1, "PPO must switch after 42 seconds!"

print("\nAll PPO Agent Tests Passed!")