import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque


# Neural Network
class DQNetwork(nn.Module):

    def __init__(self, state_size, action_size):

        super(DQNetwork, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.network(state)


# DQN Agent
class DQNAgent:

    def __init__(self, state_size=6, action_size=2):

        self.state_size = state_size
        self.action_size = action_size

        self.memory = deque(maxlen=50000)

        self.gamma = 0.99

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

        self.learning_rate = 0.001
        self.batch_size = 64

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.policy_network = DQNetwork(
            state_size, action_size
        ).to(self.device)

        self.target_network = DQNetwork(
            state_size, action_size
        ).to(self.device)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=self.learning_rate
        )

        self.loss_function = nn.MSELoss()

        print("DQN Agent Initialized!")
        print("Device:", self.device)

    # Choose an action with timing constraints
    def choose_action(self, state):

        green_elapsed = state[5] * 42

        if green_elapsed < 10:
            valid_actions = [0]

        elif green_elapsed >= 42:
            valid_actions = [1]

        else:
            valid_actions = [0, 1]

        if random.random() < self.epsilon:
            return random.choice(valid_actions)

        state_tensor = torch.FloatTensor(
            state
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.policy_network(state_tensor)[0]

        masked_q_values = torch.full_like(
            q_values, float("-inf")
        )

        for action in valid_actions:
            masked_q_values[action] = q_values[action]

        return torch.argmax(masked_q_values).item()

    # Store experience
    def remember(
        self, state, action, reward,
        next_state, done, duration=1
    ):

        self.memory.append((
            state,
            action,
            reward,
            next_state,
            done,
            duration
        ))

    # Train the neural network
    def learn(self):

        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            durations
        ) = zip(*batch)

        states = torch.FloatTensor(
            np.array(states)
        ).to(self.device)

        actions = torch.LongTensor(
            actions
        ).unsqueeze(1).to(self.device)

        rewards = torch.FloatTensor(
            rewards
        ).to(self.device)

        next_states = torch.FloatTensor(
            np.array(next_states)
        ).to(self.device)

        dones = torch.FloatTensor(
            dones
        ).to(self.device)

        durations = torch.FloatTensor(
            durations
        ).to(self.device)

        # Current Q-values
        current_q_values = self.policy_network(
            states
        ).gather(1, actions).squeeze(1)

        # Duration-aware discounting
        discount_factors = torch.pow(
            torch.full_like(durations, self.gamma),
            durations
        )

        # Future Q-values with valid-action masking
        with torch.no_grad():

            next_q_values = self.target_network(
                next_states
            )

            next_elapsed = next_states[:, 5] * 42

            invalid_keep = next_elapsed >= 42
            invalid_switch = next_elapsed < 10

            next_q_values[invalid_keep, 0] = float("-inf")
            next_q_values[invalid_switch, 1] = float("-inf")

            max_next_q_values = next_q_values.max(dim=1)[0]

            target_q_values = (
                rewards
                + discount_factors
                * max_next_q_values
                * (1 - dones)
            )

        # Calculate loss
        loss = self.loss_function(
            current_q_values,
            target_q_values
        )

        # Update network
        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        return loss.item()

    # Reduce exploration
    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # Update target network
    def update_target_network(self):

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )
