import random
import torch
import torch.nn as nn
import numpy as np
from Network import Network
from ReplayBuffer import ReplayBuffer


class Agent:
    def __init__(
        self,
        state_dim=1024,
        action_dim=12,
        lr=5e-5,
        gamma=0.99,
        buffer_capacity=150_000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9995,
        tau=1,
        lr_decay=0.9999, #78,
        lr_min=5e-5,          # floor so lr never decays to ~0 over long runs
        device=None,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.online = Network(hidden=state_dim, out=action_dim).to(self.device)
        self.target = Network(hidden=state_dim, out=action_dim).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.base_lr = lr
        self.lr_decay = lr_decay
        self.lr_min = lr_min
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: max(self.lr_decay ** step, self.lr_min / self.base_lr),
        )

        self.buffer = ReplayBuffer(buffer_capacity)

        self.tau = tau

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        def to_tensor(key, dtype=torch.long):
            return torch.as_tensor([state[key]], dtype=dtype, device=self.device)

        with torch.no_grad():
            q_values = self.online(
                to_tensor("corner_ids"), to_tensor("corner_orients"),
                to_tensor("edge_ids"), to_tensor("edge_orients"),
                to_tensor("last_action")
            )
        return int(torch.argmax(q_values, dim=1).item())

    def store_transition(self, state, action, reward, next_state, done, n_steps=1):
        self.buffer.push(state, action, reward, next_state, done, n_steps)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def update_target(self):
        for target_param, online_param in zip(self.target.parameters(), self.online.parameters()):
            target_param.data.copy_(self.tau * online_param.data + (1.0 - self.tau) * target_param.data)

    def train_step(self, batch_size):
        if len(self.buffer) < batch_size:
            return None

        states, actions, rewards, next_states, dones, n_useds = self.buffer.sample(batch_size, device=self.device)

        predicted = self.online(
            states["corner_ids"], states["corner_orients"],
            states["edge_ids"], states["edge_orients"], states["last_action"]
        ).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_online_q = self.online(
                next_states["corner_ids"], next_states["corner_orients"],
                next_states["edge_ids"], next_states["edge_orients"], next_states["last_action"]
            )
            next_actions = next_online_q.argmax(1, keepdim=True)

            next_target_q = self.target(
                next_states["corner_ids"], next_states["corner_orients"],
                next_states["edge_ids"], next_states["edge_orients"], next_states["last_action"]
            ).gather(1, next_actions).squeeze(1)

            target = rewards + (self.gamma ** n_useds) * next_target_q * (1 - dones)

        loss = self.loss_fn(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.scheduler.step()
        return loss.item()

    def train_step_lookahead(self, state_batch, target_tensor):
        predicted = self.online(
            state_batch["corner_ids"], state_batch["corner_orients"],
            state_batch["edge_ids"], state_batch["edge_orients"], state_batch["last_action"],
            state_batch.get("mask"),
        )  # shape (B, action_dim)

        loss = self.loss_fn(predicted, target_tensor)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.scheduler.step()
        return loss.item()
    def current_lr(self):
        return self.optimizer.param_groups[0]["lr"]