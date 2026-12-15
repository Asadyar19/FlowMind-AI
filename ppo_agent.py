
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


# Actor Network
class ActorNetwork(nn.Module):

    def __init__(self, state_size, action_size):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.network(state)


# Critic Network
class CriticNetwork(nn.Module):

    def __init__(self, state_size):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 1)
        )

    def forward(self, state):
        return self.network(state)


# PPO Agent
class PPOAgent:

    def __init__(self, state_size=6, action_size=2):

        self.state_size = state_size
        self.action_size = action_size

        # PPO hyperparameters
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_epsilon = 0.2

        self.learning_rate = 0.0003
        self.update_epochs = 10

        # Device
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Actor and Critic
        self.actor = ActorNetwork(
            state_size, action_size
        ).to(self.device)

        self.critic = CriticNetwork(
            state_size
        ).to(self.device)

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=self.learning_rate
        )

        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=self.learning_rate
        )

        print("PPO Agent Initialized!")
        print("Device:", self.device)

    # Determine valid actions
    def get_valid_actions(self, state):

        green_elapsed = float(state[5]) * 42

        if green_elapsed < 10:
            return [0]

        elif green_elapsed >= 42:
            return [1]

        return [0, 1]

    # Generate action distribution
    def get_distribution(self, state):

        logits = self.actor(state)

        valid_actions = self.get_valid_actions(
            state.detach().cpu().numpy()
        )

        mask = torch.full_like(
            logits, float("-inf")
        )

        for action in valid_actions:
            mask[action] = logits[action]

        return Categorical(logits=mask)

    # Select action
    def choose_action(self, state):

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():

            distribution = self.get_distribution(
                state_tensor
            )

            action = distribution.sample()

            log_probability = distribution.log_prob(
                action
            )

            value = self.critic(
                state_tensor
            ).squeeze(-1)

        return (
            action.item(),
            log_probability.item(),
            value.item()
        )

    # Duration-aware Generalized Advantage Estimation
    def calculate_advantages(
        self,
        rewards,
        values,
        dones,
        durations,
        next_value
    ):

        advantages = []

        gae = 0.0

        values = list(values) + [next_value]

        for step in reversed(range(len(rewards))):

            mask = 1.0 - float(dones[step])

            duration = durations[step]

            discount = self.gamma ** duration

            gae_discount = (
                self.gamma * self.gae_lambda
            ) ** duration

            delta = (
                rewards[step]
                + discount * values[step + 1] * mask
                - values[step]
            )

            gae = (
                delta
                + gae_discount * mask * gae
            )

            advantages.insert(0, gae)

        advantages = torch.tensor(
            advantages,
            dtype=torch.float32,
            device=self.device
        )

        returns = advantages + torch.tensor(
            values[:-1],
            dtype=torch.float32,
            device=self.device
        )

        return advantages, returns

    # PPO Learning with Batch Processing
    def learn(
        self,
        states,
        actions,
        old_log_probs,
        advantages,
        returns
    ):

        states = torch.as_tensor(
            np.asarray(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        )

        old_log_probs = torch.as_tensor(
            old_log_probs,
            dtype=torch.float32,
            device=self.device
        )

        advantages = advantages.detach()
        returns = returns.detach()

        # Normalize advantages
        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

        # Calculate valid-action masks
        elapsed = states[:, 5] * 42

        invalid_keep = elapsed >= 42
        invalid_switch = elapsed < 10

        # PPO optimization
        for _ in range(self.update_epochs):

            logits = self.actor(states)

            logits = logits.clone()

            logits[invalid_keep, 0] = float("-inf")
            logits[invalid_switch, 1] = float("-inf")

            distributions = Categorical(
                logits=logits
            )

            new_log_probs = distributions.log_prob(
                actions
            )

            entropy = distributions.entropy().mean()

            # Critic predictions
            values = self.critic(
                states
            ).squeeze(-1)

            # Probability ratios
            ratios = torch.exp(
                new_log_probs - old_log_probs
            )

            unclipped = ratios * advantages

            clipped = torch.clamp(
                ratios,
                1 - self.clip_epsilon,
                1 + self.clip_epsilon
            ) * advantages

            # Actor loss
            actor_loss = -torch.min(
                unclipped, clipped
            ).mean()

            total_actor_loss = (
                actor_loss - 0.01 * entropy
            )

            # Critic loss
            critic_loss = nn.functional.mse_loss(
                values, returns
            )

            # Update actor
            self.actor_optimizer.zero_grad()

            total_actor_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                max_norm=0.5
            )

            self.actor_optimizer.step()

            # Update critic
            self.critic_optimizer.zero_grad()

            critic_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(),
                max_norm=0.5
            )

            self.critic_optimizer.step()

        return (
            actor_loss.item(),
            critic_loss.item()
        )
