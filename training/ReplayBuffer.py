import random
from collections import deque, namedtuple
import numpy as np
import torch

Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done", "n_used"])


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, n_used):
        self.buffer.append(Transition(state, action, reward, next_state, done, n_used))

    def sample(self, batch_size, device="cpu"):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, n_useds = zip(*batch)

        def stack_state(state_list, key):
            return torch.as_tensor(
                np.array([s[key] for s in state_list]), dtype=torch.long, device=device
            )

        state_batch = {
            "corner_ids": stack_state(states, "corner_ids"),
            "corner_orients": stack_state(states, "corner_orients"),
            "edge_ids": stack_state(states, "edge_ids"),
            "edge_orients": stack_state(states, "edge_orients"),
            "last_action": torch.as_tensor([s["last_action"] for s in states], dtype=torch.long, device=device),
        }
        next_state_batch = {
            "corner_ids": stack_state(next_states, "corner_ids"),
            "corner_orients": stack_state(next_states, "corner_orients"),
            "edge_ids": stack_state(next_states, "edge_ids"),
            "edge_orients": stack_state(next_states, "edge_orients"),
            "last_action": torch.as_tensor([s["last_action"] for s in next_states], dtype=torch.long, device=device),
        }

        actions = torch.as_tensor(actions, dtype=torch.int64, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=device)
        n_useds = torch.as_tensor(n_useds, dtype=torch.float32, device=device)

        return state_batch, actions, rewards, next_state_batch, dones, n_useds

    def __len__(self):
        return len(self.buffer)