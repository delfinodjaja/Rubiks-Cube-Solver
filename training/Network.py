import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x):
        return torch.relu(x + self.net(x))


class Network(nn.Module):
    def __init__(self, corner_dim=16, edge_dim=16, action_dim=16, hidden=512, out=12):
        super().__init__()
        self.corner_emb = nn.Embedding(24, corner_dim * 2)

        self.edge_emb = nn.Embedding(24, edge_dim * 2)

        self.last_action_emb = nn.Embedding(13, action_dim)

        in_dim = 8 * (corner_dim * 2) + 12 * (edge_dim * 2)

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.res1 = ResBlock(hidden)
        self.res2 = ResBlock(hidden)
        self.head = nn.Linear(hidden, out)

    def forward(self, corner_ids, corner_orients, edge_ids, edge_orients, last_action, mask=None):
        if corner_ids.dim() == 3:  # [B, 1, N] -> [B, N]
            corner_ids, corner_orients = corner_ids[:, -1], corner_orients[:, -1]
            edge_ids, edge_orients = edge_ids[:, -1], edge_orients[:, -1]

        c_state = corner_ids * 3 + corner_orients
        e_state = edge_ids * 2 + edge_orients

        c_emb = self.corner_emb(c_state).flatten(1)
        e_emb = self.edge_emb(e_state).flatten(1)
        #la_emb = self.last_action_emb(last_action)

        x = torch.cat([c_emb, e_emb], dim=1)

        x = self.in_proj(x)
        x = self.res1(x)
        x = self.res2(x)
        return self.head(x)