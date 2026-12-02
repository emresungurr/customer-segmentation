"""Customer Intelligence application entry point."""

import streamlit as st
import pandas as pd

from intelligence.data import history, fingerprint, DATE, STATE, ID
from intelligence import views
from intelligence.interface import STYLE

st.set_page_config(
    page_title="Customer Intelligence", page_icon=":material/insights:", layout="wide"
)
st.html(STYLE)
pages = {
    "Executive Overview": "How much did customers spend, and which segments contributed most?",
    "Customer Behavior": "How do purchase frequency and order value vary between buyers?",
    "RFM Analysis": "Which combinations of recency, frequency and spending define the customer base?",
    "Customer Segments": "Which audiences warrant a distinct marketing test?",
    "Geographic Analysis": "Where is customer spending concentrated?",
    "Statistical Insights": "How large are the observed differences between customer groups?",
    "Machine Learning": "Which patterns does unsupervised clustering recover?",
}
try:
    version = fingerprint()
    orders, profiles = history(version)
except (OSError, ValueError, KeyError) as exc:
    st.error(
        f"Unable to load the Olist history. Check the project data directory. {exc}"
    )
    st.stop()
with st.sidebar:
    st.html(
        '<div class="ci-brand"><span class="ci-mark" aria-hidden="true">CI</span><div><strong>Customer Intelligence</strong><small>Segmentation &amp; Behavioral Analytics</small></div></div>'
    )
    icons = dict(
        zip(
            pages,
            [
                "dashboard",
                "shopping_bag",
                "grid_view",
                "groups",
                "map",
                "analytics",
                "hub",
            ],
        )
    )
    page = st.radio(
        "Workspace",
        pages.keys(),
        format_func=lambda name: f":material/{icons[name]}: {name}",
    )
    st.divider()
    st.subheader("Global filters")
    bounds = (orders[DATE].min().date(), orders[DATE].max().date())

    def reset():
        for key in ["dates", "states", "segs", "types"]:
            st.session_state.pop(key, None)

    dates = st.date_input(
        "Purchase dates", bounds, min_value=bounds[0], max_value=bounds[1], key="dates"
    )
    states = st.multiselect(
        "State", sorted(orders[STATE].unique()), key="states", placeholder="All states"
    )
    segs = st.multiselect(
        "Historical segment",
        sorted(profiles.segment.unique()),
        key="segs",
        placeholder="All segments",
    )
    types = st.multiselect(
        "Historical buyer type",
        ["One-time", "Repeat"],
        key="types",
        placeholder="Both types",
    )
    st.button("Reset global filters", on_click=reset, icon=":material/restart_alt:")
st.title(page)
st.write(pages[page])
if len(dates) != 2:
    st.info("Choose an end date to apply the purchase window.")
    st.stop()
mask = orders[DATE].between(
    pd.Timestamp(dates[0]),
    pd.Timestamp(dates[1]) + pd.Timedelta(days=1),
    inclusive="left",
)
for column, values in [(STATE, states), ("segment", segs), ("type", types)]:
    if values:
        mask &= orders[column].isin(values)
o = orders[mask]
c = profiles.loc[profiles.index.isin(o[ID])]
st.caption(
    "  ·  ".join(
        [
            f"{dates[0]:%d %b %Y} — {dates[1]:%d %b %Y}",
            ", ".join(states) or "All states",
            ", ".join(segs) or "All segments",
            ", ".join(types) or "Both buyer types",
        ]
    )
)
reference = orders[DATE].max() + pd.Timedelta(days=1)
with st.sidebar.expander("Filter scope and metric definitions"):
    st.write(
        f"Dates and states select delivered orders with payments. Order totals use matching transactions. Customer profiles, buyer type and RFM scores use complete history through the reference date {reference:%d %B %Y}. Controls in the main panel apply only to this page. Spending is customer payments in BRL. Historical segment names describe past activity."
    )
if o.empty:
    st.info(
        "No orders match these global filters. Widen the dates or reset the filters in the sidebar."
    )
else:
    handlers = [
        views.overview,
        views.behavior,
        lambda o, c: views.rfm(o, c, orders),
        lambda o, c: views.segments(o, c, orders),
        views.geography,
        views.stats,
        lambda o, c: views.learning(o, c, version),
    ]
    handlers[list(pages).index(page)](o, c)
