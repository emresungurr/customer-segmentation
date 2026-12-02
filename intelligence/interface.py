"""Display conventions shared by the customer intelligence workspace."""

from html import escape

import streamlit as st

STYLE = """
<style>
.stMainBlockContainer{max-width:1820px;padding:3.65rem clamp(1rem,2.6vw,3rem) 4rem;container-type:inline-size}
[data-testid="stSidebarUserContent"]{padding-top:1rem}
.ci-brand{display:flex;align-items:center;gap:.7rem;padding:.95rem .8rem;background:#142e49;color:white;border-radius:.7rem}
.ci-mark{display:grid;place-items:center;background:#21526a;color:#a4e7df;width:2.4rem;height:2.4rem;border-radius:.5rem;font:bold 1rem system-ui}
.ci-brand strong{display:block;font-size:1.03rem;letter-spacing:-.03em}
.ci-brand small{color:#cadce6;font-size:.69rem}
h1{font-size:clamp(1.9rem,2.7vw,2.8rem)!important;letter-spacing:-.05em;line-height:1.15!important}
h3{font-size:1.11rem!important;letter-spacing:-.025em}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.14rem}
[data-testid="stSidebar"] [role="radiogroup"] label{margin:0;width:100%;padding:.45rem .58rem;border-radius:.42rem;cursor:pointer}
[data-testid="stSidebar"] [role="radiogroup"] label>div>div:first-child:not([data-testid]){display:none}
[data-testid="stSidebar"] [role="radiogroup"] label p{display:flex;align-items:center;gap:.6rem;font-weight:510}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:rgba(60,139,175,.16);box-shadow:inset 3px 0 #378fab}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible){outline:2px solid #368da6;outline-offset:1px}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(60,139,175,.1)}
.ci-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,155px),1fr));gap:.7rem}
.ci-kpi{border:1px solid var(--st-border-color,#8294a64d)}
.ci-kpi{padding:1rem 1.05rem;border-radius:.7rem;background:var(--st-secondary-background-color);display:flex;flex-direction:column;gap:.3rem}
.ci-kpi:first-child{background:#163551;color:#fff;border-color:#163551}
.ci-kpi:first-child small{color:#cee0ea}
.ci-kpi span{font-size:.82rem;font-weight:650}
.ci-kpi strong{font-size:clamp(1.35rem,2vw,2.25rem);line-height:1.25;letter-spacing:-.055em;font-variant-numeric:tabular-nums}
.ci-kpi small{font-size:.76rem;line-height:1.4}
.ci-finding{padding:.7rem 1rem;border-left:3px solid #399489;background:rgba(57,148,137,.09);border-radius:0 .4rem .4rem 0;font-size:.92rem}
[data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] [data-testid="stPlotlyChart"]){min-width:0}
@container(max-width:780px){[data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]){flex-wrap:wrap}
[data-testid="stHorizontalBlock"]:has([data-testid="stPlotlyChart"]) > [data-testid="stColumn"]{flex:1 1 100%;min-width:0}}
</style>
"""


def metrics(items):
    cards = "".join(
        f'<div class="ci-kpi"><span>{escape(name)}</span><strong>{escape(value)}</strong><small>{escape(context)}</small></div>'
        for name, value, context in items
    )
    st.html(f'<div class="ci-kpis" role="group" aria-label="Key metrics">{cards}</div>')


def table(frame, **kwargs):
    labels = {
        "customer_unique_id": "Customer ID",
        "customer_state": "State",
        "customer_city": "City",
        "order_id": "Order ID",
        "order_purchase_timestamp": "Purchased at",
        "total_payment": "Payment",
        "type": "Buyer type",
        "segment": "Segment",
        "cluster": "Cluster",
        "rfm_code": "RFM code",
        "frequency": "Lifetime orders",
        "recency": "Days since purchase",
        "monetary": "Lifetime spend",
        "Spending": "Customer spending",
        "AOV": "Average order value",
        "Repeat_share": "Repeat buyers",
        "Mean_days": "Average days since purchase",
        "Mean_orders": "Orders per customer",
        "Mean_BRL": "Spend per customer",
    }
    if frame.index.name:
        frame = frame.reset_index()
    frame = frame.rename(columns=labels)
    formats = {
        **dict.fromkeys(
            [
                "Payment",
                "Average spend (BRL)",
                "Customer spending",
                "Average order value",
                "Lifetime spend",
                "Spend per customer",
            ],
            "R$ {:,.2f}",
        ),
        **dict.fromkeys(
            ["Orders", "Customers", "Lifetime orders", "Days since purchase"], "{:,.0f}"
        ),
        **dict.fromkeys(["Spending share (%)", "Customer share (%)"], "{:.2f}%"),
        "Repeat buyers": "{:.2%}",
        "Average days since purchase": "{:.1f}",
        "Orders per customer": "{:.2f}",
        "Value index": "{:.2f}",
    }
    kwargs.setdefault("width", "stretch")
    return st.dataframe(frame.style.format(formats), hide_index=True, **kwargs)
