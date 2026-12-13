"""Vendor reorder advisor.   Run from the repo root:  streamlit run app.py"""
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

import advisor
from advisor import Product

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]  # env index 0..6
CKPT = "runs/dqn_v3_bread_seed0/dqn_best.pt"

st.set_page_config(page_title="Reorder advisor", page_icon="📦")
st.title("📦 Reorder advisor")


@st.cache_resource
def load_dqn(path):
    from scripts.compare import load_agent  # needs torch
    return load_agent(path)[1]


agent = None
path = st.sidebar.text_input("DQN checkpoint (optional)", CKPT)
if Path(path).exists():
    try:
        agent = load_dqn(path)
    except Exception as exc:
        st.sidebar.error(f"Could not load the model: {exc}")
st.sidebar.caption("Prices and costs are in your own currency units.")

products = advisor.load()


def product_form(key, p):
    """Form fields prefilled from `p`. Returns (submitted, Product)."""
    c1, c2 = st.columns(2)
    name = c1.text_input("Product name", p.name, key=f"{key}name")
    demand = c2.number_input("Average units sold per day", 0.1, 100000.0, float(p.mean_demand), key=f"{key}dem")
    cap = c1.number_input("Capacity (max units you can store)", 1, 1000000, int(p.capacity), key=f"{key}cap")
    lead = c2.number_input("Lead time (days until delivery)", 1, 14, int(p.lead_time), key=f"{key}lead")
    cost = c1.number_input("Unit cost (what you pay)", 0.0, 1e6, float(p.unit_cost), 0.1, key=f"{key}cost")
    price = c2.number_input("Selling price", 0.0, 1e6, float(p.price), 0.1, key=f"{key}price")
    hold = c1.number_input("Holding cost per unit per day (0 = automatic)", 0.0, 1e6, float(p.holding_cost), 0.01, key=f"{key}hold")
    pen = c2.number_input("Cost of each lost sale (0 = automatic)", 0.0, 1e6, float(p.stockout_penalty), 0.1, key=f"{key}pen")
    ok = st.form_submit_button("Save product", type="primary")
    return ok, replace(p, name=name.strip(), mean_demand=demand, capacity=cap, lead_time=lead,
                       unit_cost=cost, price=price, holding_cost=hold, stockout_penalty=pen)


tab_adv, tab_prod = st.tabs(["Advisor", "My products"])

with tab_prod:
    if products:
        st.dataframe(pd.DataFrame([vars(p) for p in products])[
            ["name", "mean_demand", "capacity", "lead_time", "unit_cost", "price"]], hide_index=True)
    else:
        st.info("No products yet. Add your first one below.")

    with st.expander("Add a product", expanded=not products):
        with st.form("add"):
            ok, new = product_form("add_", Product("", 10.0, 100, 2, 0.0, 0.0))
        if ok:
            errs = advisor.validate(new, products)
            if errs:
                st.error("\n".join(errs))
            else:
                advisor.save(products + [new])
                st.rerun()

    if products:
        st.subheader("Edit or delete")
        sel = st.selectbox("Product", [p.name for p in products])
        cur = next(p for p in products if p.name == sel)
        with st.form(f"edit_{sel}"):
            ok, upd = product_form(f"e_{sel}_", cur)
        if ok:
            errs = advisor.validate(upd, [p for p in products if p.name != sel])
            if errs:
                st.error("\n".join(errs))
            else:
                advisor.save([upd if p.name == sel else p for p in products])
                st.rerun()
        sure = st.checkbox(f"Yes, delete {sel}", key=f"sure_{sel}")
        if st.button("Delete product", disabled=not sure):
            advisor.save([p for p in products if p.name != sel])
            st.rerun()

with tab_adv:
    if not products:
        st.info("Add a product in the 'My products' tab first.")
        st.stop()
    p = next(x for x in products if x.name == st.selectbox("Product", [x.name for x in products], key="adv_sel"))
    use_dqn = agent is not None and advisor.is_trained_item(p)
    if not use_dqn:
        st.warning("Recommendations come from the Weekday (s,S) rule, not from RL. "
                   "The DQN is trained only for the bread setup in the proposal.")
    c1, c2, c3 = st.columns(3)
    stock = c1.number_input("Stock on shelf now", 0, p.capacity, min(p.stock, p.capacity), key=f"st_{p.name}")
    pending = c2.number_input("Arriving tonight", 0, p.capacity - stock, min(p.on_order, p.capacity - stock), key=f"po_{p.name}")
    weekday = DAYS.index(c3.selectbox("Today", DAYS))
    ag = agent if use_dqn else None
    st.metric(f"Recommended order ({'DQN agent' if use_dqn else 'Weekday (s,S) rule'})",
              f"{advisor.recommend(p, weekday, stock, pending, ag)} units")
    st.caption(f"Lead time {p.lead_time} day(s): an order placed today arrives at the end of day {p.lead_time}.")
    if st.button("Save today's count"):
        advisor.save([replace(x, stock=stock, on_order=pending) if x.name == p.name else x for x in products])
        st.success("Saved.")

    st.subheader("Next 14 days (one simulated demand scenario)")
    seed = st.number_input("Scenario number", 0, 9999, 0)
    df = pd.DataFrame(advisor.outlook(p, weekday, stock, pending, seed, ag))
    st.line_chart(df.set_index("day")[["stock", "demand", "order"]])
    st.dataframe(df, hide_index=True)
