
from dqn_environment import DQNEnvironment

print("\nTesting Updated DQN Environment...\n")

env = DQNEnvironment()

try:

    state = env.reset()

    print("Initial State:")
    print(state)

    print("\nTesting Action 0 (Keep Green)...")

    next_state, reward, done, duration = env.step(0)

    print("Next State:", next_state)
    print("Reward:", reward)
    print("Done:", done)
    print("Duration:", duration, "seconds")

    print("\nTesting Action 1 (Switch Direction)...")

    # First ensure minimum green time has passed
    for _ in range(9):
        next_state, reward, done, duration = env.step(0)

        if done:
            break

    if not done:

        next_state, reward, done, duration = env.step(1)

        print("Next State:", next_state)
        print("Reward:", reward)
        print("Done:", done)
        print("Duration:", duration, "seconds")

        print("Current Direction:", env.current_direction)

finally:

    env.close()

print("\nDQN Environment Test Completed!")
