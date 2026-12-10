"""Static per-item features.

The environment's observation contains stock, the delivery pipeline and the
weekday — nothing about the *economics* of an item. Two items with the same
normalised state but different margins, holding costs or stockout penalties are
indistinguishable to a policy that only sees `obs`, so a shared policy has to
compromise between them. The classical `(s,Q)` policy, by contrast, is built from
`mean_demand` and `lead_time` directly.

These features are static product metadata: the shop knows the price it pays, the
price it charges, its shelf cost and how bad a stockout is. They are not future
demand, so passing them in is not leaking information. They are optional
(`DQNConfig.item_features`) so runs with and without them stay comparable.
"""

import numpy as np


def item_features(env) -> np.ndarray:
    """(n_items, 6) array of static, roughly [-1, 1] scaled item descriptors."""
    e = env.unwrapped
    mean = e.mean_demand
    lead = e.lead_time.astype(float)
    max_lead = max(1.0, float(e.max_lead))

    margin_ratio = (e.price - e.unit_cost) / np.maximum(e.price, 1e-9)  # ~0.23..0.50
    hold_ratio = e.holding_cost / np.maximum(e.unit_cost, 1e-9)  # ~0.005..0.02
    stockout_ratio = e.stockout_penalty / np.maximum(e.price, 1e-9)  # ~0.10..0.40
    cover_days = e.capacity / np.maximum(mean, 1e-9)  # ~ capacity in days of demand

    return np.stack(
        [
            np.log1p(mean) / np.log1p(40.0) * 2.0 - 1.0,  # demand level
            lead / max_lead * 2.0 - 1.0,  # lead time
            (margin_ratio - 0.4) / 0.15,  # profitability
            (hold_ratio - 0.0125) / 0.0075,  # shelf cost
            (stockout_ratio - 0.25) / 0.15,  # cost of running out
            (cover_days - 12.0) / 8.0,  # storage size
        ],
        axis=1,
    ).astype(np.float32)
