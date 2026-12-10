"""Network definitions.

`FactoredQNet` treats the multi-item action space as a product of per-item
categorical heads sharing one trunk:

    Q(s, a) = sum_i Q_i(s_i, a_i)

This is exact for the *greedy* action (`argmax_a Q = (argmax_{a_i} Q_i)_i`) and
keeps the output layer at `n_items * n_levels` instead of `n_levels ** n_items`,
which is what makes a 15- or 50-item version learnable at all.

With a single item it reduces to a plain DQN.
"""

import torch
from torch import nn


class FactoredQNet(nn.Module):
    def __init__(self, n_items: int, max_lead: int, n_actions: int, hidden: int = 128, n_feats: int = 0):
        super().__init__()
        self.n_items = n_items
        self.max_lead = max_lead
        self.n_actions = n_actions
        self.n_feats = n_feats

        per_item_in = 1 + max_lead + 2 + n_feats  # stock + pipeline + weekday + static features
        self.trunk = nn.Sequential(
            nn.Linear(per_item_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, n_actions)

    def forward(self, obs: torch.Tensor, feats: torch.Tensor = None) -> torch.Tensor:
        """obs (B, obs_dim), feats (n_items, n_feats) -> (B, n_items, n_actions)"""
        b = obs.shape[0]
        n, ml = self.n_items, self.max_lead
        stock = obs[:, :n].unsqueeze(-1)                    # (B, n, 1)
        pipeline = obs[:, n : n + n * ml].reshape(b, n, ml)  # (B, n, ml)
        weekday = obs[:, -2:].unsqueeze(1).expand(b, n, 2)   # (B, n, 2)
        x = torch.cat([stock, pipeline, weekday], dim=-1)    # (B, n, 1+ml+2)
        if self.n_feats:
            if feats is None:
                raise ValueError("this network was built with item features; pass them to forward()")
            x = torch.cat([x, feats.unsqueeze(0).expand(b, n, -1)], dim=-1)
        return self.head(self.trunk(x))


class ActorCritic(nn.Module):
    """Independent categorical policy per item plus a shared value head.

    The joint action is a product of per-item categoricals, which is the same
    factorisation `FactoredQNet` uses, so DQN and PPO see the same action
    space and their results are directly comparable.
    """

    def __init__(self, n_items: int, max_lead: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.n_items = n_items
        self.max_lead = max_lead
        self.n_actions = n_actions

        per_item_in = 1 + max_lead + 2
        self.trunk = nn.Sequential(
            nn.Linear(per_item_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        b = obs.shape[0]
        n, ml = self.n_items, self.max_lead
        stock = obs[:, :n].unsqueeze(-1)
        pipeline = obs[:, n : n + n * ml].reshape(b, n, ml)
        weekday = obs[:, -2:].unsqueeze(1).expand(b, n, 2)
        x = torch.cat([stock, pipeline, weekday], dim=-1)

        h = self.trunk(x)                                  # (B, n, hidden)
        logits = self.policy_head(h)                       # (B, n, A)
        value = self.value_head(h.mean(dim=1)).squeeze(-1)  # (B,)
        return logits, value
