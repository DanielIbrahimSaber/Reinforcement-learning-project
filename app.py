"""Bread reorder dashboard.   Run from the repo root:  streamlit run app.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from envs.extra_baselines import WeekdayOrderUpToPolicy
from scripts.sensitivity import BREAD, ScenarioEnv

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]  # env index 0..6
CKPT = "runs/dqn_v3_bread_seed0/dqn_best.pt"


@st.cache_resource
def load_dqn(path):
    from scripts.compare import load_agent  # needs torch
    return load_agent(path)[1]


st.set_page_config(page_title="Bread reorder advisor", page_icon="🍞")
st.title("🍞 Bread reorder advisor")

env = ScenarioEnv()
rule = WeekdayOrderUpToPolicy(env, safety_days=1.0, order_days=6.0)

agent = None
path = st.sidebar.text_input("DQN checkpoint", CKPT)
if Path(path).exists():
    try:
        agent = load_dqn(path)
    except Exception as exc:
        st.sidebar.error(f"Could not load the model: {exc}")
engine = "DQN agent" if agent else "Weekday (s,S) rule"
if not agent:
    st.warning("No trained model loaded: recommendations come from the Weekday (s,S) rule, not from RL.")


def recommend(stock, pending, weekday):
    """Units to order this morning; `pending` is yesterday's order, arriving tonight."""
    if agent:
        angle = 2 * np.pi * weekday / 7
        obs = np.array([stock / BREAD.capacity, pending / BREAD.capacity, 0.0,
                        np.sin(angle), np.cos(angle)], dtype=np.float32)
        level = agent.greedy(obs)[0]
    else:
        info = {"weekday": weekday, "inventory_position": np.array([stock + pending])}
        level = rule.act(None, info)[0]
    room = max(BREAD.capacity - stock - pending, 0)
    return int(min(level * env.order_step[0], room))


c1, c2, c3 = st.columns(3)
stock = c1.number_input("Stock on shelf now", 0, BREAD.capacity, 40)
pending = c2.number_input("Arriving tonight", 0, BREAD.capacity - stock, 0)
weekday = DAYS.index(c3.selectbox("Today", DAYS))

st.metric(f"Recommended order ({engine})", f"{recommend(stock, pending, weekday)} units")
st.caption("Lead time 2 days: an order placed today arrives at the end of tomorrow.")

st.subheader("Next 14 days (one simulated demand scenario)")
seed = st.number_input("Scenario number", 0, 9999, 0)
rng = np.random.default_rng(seed)
s, p, rows = stock, pending, []
for day in range(14):
    wd = (weekday + day) % 7
    order = recommend(s, p, wd)
    demand = int(rng.poisson(BREAD.mean_demand * env._weekly[wd]))
    sold = min(s, demand)
    rows.append({"day": day + 1, "weekday": DAYS[wd], "stock": s, "order": order,
                 "demand": demand, "lost": demand - sold})
    s, p = s - sold + p, order
df = pd.DataFrame(rows)
st.line_chart(df.set_index("day")[["stock", "demand", "order"]])
st.dataframe(df, hide_index=True)
