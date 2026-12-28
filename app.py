"""Live app for recording stock and reviewing suggestions.  Start with: streamlit run app.py"""
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ims import config as C, db
from ims.inventory import reorder_point

st.set_page_config(page_title="Inventory and demand forecasting", layout="wide")
st.title("Multi-warehouse inventory and demand forecasting")
if not C.DB_PATH.exists():
    st.error("Run `python run.py` first to create the database.")
    st.stop()
con = db.connect()
products = pd.read_sql("SELECT * FROM products", con)
warehouses = pd.read_sql("SELECT * FROM warehouses", con)
pid = dict(zip(products.code, products.id)); wid = dict(zip(warehouses.name, warehouses.id))
z = st.sidebar.slider("Service factor z", 1.0, 2.5, C.Z, 0.05)
lead = st.sidebar.slider("Lead time (days)", 3, 45, C.LEAD_DAYS)

if "message" in st.session_state:
    st.success(st.session_state.pop("message"))


def attempt(action, message):
    try:
        action()
    except db.StockError as e:
        st.error(str(e))
    else:
        st.session_state["message"] = message
        st.rerun()


stock_tab, record_tab, transfer_tab, forecast_tab = st.tabs(["Stock and reorders", "Record stock", "Transfer", "Forecast"])
with stock_tab:
    t = pd.read_sql("""SELECT p.code Product, w.name Warehouse, p.abc ABC, s.qty "On hand",
        COALESCE((SELECT SUM(qty) FROM open_orders o WHERE o.product_id=p.id AND o.warehouse_id=w.id),0) "On order",
        f.qty demand, f.sigma FROM stock s JOIN products p ON p.id=s.product_id JOIN warehouses w ON w.id=s.warehouse_id
        JOIN forecasts f ON f.product_id=p.id AND f.warehouse_id=w.id
        WHERE f.month=(SELECT MIN(month) FROM forecasts)""", con)
    t["Reorder point"] = [math.ceil(reorder_point(d, s, lead, z)) for d, s in zip(t.demand, t.sigma)]
    t["Status"] = ["Order now" if a + b <= r else "OK" for a, b, r in zip(t["On hand"], t["On order"], t["Reorder point"])]
    st.metric("Items to order now", int((t.Status == "Order now").sum()))
    st.dataframe(t.drop(columns=["demand", "sigma"]).sort_values("Status", ascending=False), hide_index=True, width="stretch")
with record_tab:
    with st.form("record"):
        kind = st.selectbox("Type", ["sale", "receipt"])
        p = st.selectbox("Product", list(pid)); w = st.selectbox("Warehouse", list(wid))
        q = st.number_input("Quantity", 1, step=1)
        if st.form_submit_button("Save"):
            attempt(lambda: db.record(con, int(pid[p]), int(wid[w]), int(q), kind), f"Saved: {kind} of {q} units")
with transfer_tab:
    with st.form("transfer"):
        p = st.selectbox("Product", list(pid), key="tp")
        a = st.selectbox("From", list(wid)); b = st.selectbox("To", list(wid), index=min(1, len(wid) - 1))
        q = st.number_input("Quantity", 1, step=1, key="tq")
        if st.form_submit_button("Transfer"):
            attempt(lambda: db.transfer(con, int(pid[p]), int(wid[a]), int(wid[b]), int(q)), f"Moved {q} units from {a} to {b}")
with forecast_tab:
    p = st.selectbox("Product", list(pid), key="fp")
    f = pd.read_sql("""SELECT w.name, f.month, f.qty FROM forecasts f JOIN warehouses w ON w.id=f.warehouse_id
                       WHERE f.product_id=?""", con, params=(int(pid[p]),))
    fig = go.Figure([go.Bar(name=n, x=g.month, y=g.qty.round()) for n, g in f.groupby("name")])
    fig.update_layout(barmode="group", yaxis_title="Units", xaxis_type="category")
    st.plotly_chart(fig)
