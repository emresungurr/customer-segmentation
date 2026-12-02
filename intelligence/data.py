"""Order-scoped activity and fixed historical customer attributes."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_processing import prepare_data
from src.rfm_analysis import calculate_rfm
from src.segmentation import assign_segments
from src.clustering import fit_clusters

ROOT = Path(__file__).resolve().parents[1]
ID = "customer_unique_id"
DATE = "order_purchase_timestamp"
PAY = "total_payment"
STATE = "customer_state"
RFM = ["recency", "frequency", "monetary"]


def fingerprint():
    files = ["orders", "customers", "order_payments"]
    return tuple(
        (ROOT / "data" / f"olist_{name}_dataset.csv").stat().st_mtime_ns
        for name in files
    )


@st.cache_resource(show_spinner="Preparing historical customer profiles…")
def history(version):
    orders = prepare_data(ROOT / "data")[
        [ID, DATE, PAY, STATE, "customer_city", "order_id"]
    ]
    customers = assign_segments(calculate_rfm(orders)).set_index(ID)
    customers["type"] = customers.frequency.gt(1).map(
        {True: "Repeat", False: "One-time"}
    )
    return orders.join(customers[["type", "segment"]], on=ID), customers


@st.cache_resource(show_spinner="Evaluating historical cluster models…")
def models(version):
    customers = history(version)[1]
    fitted, scores = fit_clusters(customers)
    return fitted.cluster, scores


def aggregate(orders, group):
    data = orders.groupby(group, observed=True).agg(
        Customers=(ID, "nunique"), Orders=("order_id", "nunique"), Spending=(PAY, "sum")
    )
    data["AOV"] = data.Spending / data.Orders
    return data.sort_values("Spending", ascending=False)
