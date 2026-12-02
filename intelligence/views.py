import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import mannwhitneyu, kruskal
import streamlit as st

from intelligence.interface import metrics, table
from intelligence.data import ID, DATE, PAY, STATE, RFM, ROOT, aggregate, models

ACTIONS = {
    "Champions": "Test early access to new collections with recent, high-spending repeat buyers.",
    "Loyal Customers": "Test replenishment reminders timed to past purchases.",
    "At Risk": "Test a reactivation message with previously returning buyers.",
    "Potential Loyalists": "Test a complementary product offer after the first purchase.",
    "New Customers": "Test a post-delivery welcome series.",
    "Big Spenders": "Test curated premium recommendations.",
    "Lost Customers": "Use a small holdout-controlled win-back pilot before funding a broad campaign.",
    "Hibernating": "Test low-cost re-engagement before offering a discount.",
    "Need Attention": "Test a category-specific reminder and measure incremental orders.",
}
COLORS = dict(
    zip(
        ACTIONS,
        [
            "#217eb6",
            "#16887d",
            "#cf7546",
            "#577acc",
            "#36a4c1",
            "#9763ac",
            "#98606d",
            "#768599",
            "#a98737",
        ],
    )
)
LABELS = {
    ID: "Customer ID",
    "segment": "Segment",
    "recency": "Days since purchase",
    "frequency": "Historical orders",
    "monetary": "Historical spending (BRL)",
    "type": "Customer type",
    STATE: "State",
    "Spending": "Spending (BRL)",
    "AOV": "Order value (BRL)",
}


def chart(fig, title, key=None, height=330):
    with st.container(border=True):
        st.subheader(title)
        fig.update_layout(
            height=height,
            font=dict(family="Inter, system-ui, sans-serif", size=12),
            hoverlabel=dict(font_size=13),
            margin=dict(l=8, r=14, t=12, b=10),
            legend_title_text="",
            legend=dict(orientation="h", y=-0.24),
            colorway=list(COLORS.values()),
        )
        fig.update_xaxes(
            automargin=True, ticks="", title_standoff=9, separatethousands=True
        )
        fig.update_yaxes(
            automargin=True, ticks="", title_standoff=9, separatethousands=True
        )
        fig.update_coloraxes(colorbar_thickness=12)
        if key:
            fig.update_layout(clickmode="event+select")
            event = st.plotly_chart(
                fig, key=key, on_select="rerun", selection_mode="points"
            )
            return event.selection.points
        st.plotly_chart(fig)


def money(value):
    return f"R$ {value:,.2f}"


def distribution(c, field, title):
    counts, edges = np.histogram(c[field], bins=45)
    fig = go.Figure(
        go.Bar(
            x=(edges[1:] + edges[:-1]) / 2,
            y=counts,
            width=np.diff(edges),
            customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate="%{customdata[0]:.1f}–%{customdata[1]:.1f}<br>%{y:,} customers<extra></extra>",
        )
    )
    fig.update_xaxes(title=LABELS[field])
    fig.update_yaxes(title="Customers • log scale", type="log")
    chart(fig, title)


def overview(o, c):
    total = o[PAY].sum()
    metrics(
        [
            ("Customer spending", f"R$ {total/1e6:,.2f}M", money(total)),
            ("Orders", f"{len(o):,}", "Delivered and paid"),
            ("Customers", f"{len(c):,}", f"{len(o)/len(c):.2f} orders per customer"),
            ("Order value", money(total / len(o)), "Per delivered order"),
            (
                "Repeat share",
                f"{c.frequency.gt(1).mean():.2%}",
                f"{c.frequency.gt(1).sum():,} returning buyers",
            ),
        ]
    )
    monthly = (
        o.groupby(pd.Grouper(key=DATE, freq="MS"))
        .agg(Spending=(PAY, "sum"), Orders=("order_id", "size"))
        .reset_index()
    )
    summary = aggregate(o, "segment").reset_index()
    top = summary.iloc[0]
    st.html(
        f'<div class="ci-finding"><strong>{top.segment}</strong> accounted for {top.Spending/total:.1%} of spending across {top.Orders:,} orders.</div>'
    )
    field = st.segmented_control(
        "Monthly trend",
        ["Spending", "Orders"],
        default="Spending",
        label_visibility="collapsed",
    )
    field = field or "Spending"
    left, right = st.columns([1.18, 1], gap="medium")
    with left:
        chart(
            px.area(
                monthly,
                x=DATE,
                y=field,
                labels={**LABELS, DATE: "Purchase month"},
                markers=True,
            ).update_traces(
                hovertemplate="%{x|%B %Y}<br>"
                + ("R$ %{y:,.2f}" if field == "Spending" else "%{y:,} orders")
                + "<extra></extra>"
            ),
            "Monthly purchase activity",
        )
    with right:
        chart(
            px.bar(
                summary,
                x="Spending",
                y="segment",
                color="segment",
                color_discrete_map=COLORS,
                labels=LABELS,
            )
            .update_traces(hovertemplate="%{y}<br>R$ %{x:,.2f}<extra></extra>")
            .update_layout(showlegend=False, yaxis=dict(autorange="reversed")),
            "Spending by historical segment",
        )


def behavior(o, c):
    groups = aggregate(o, "type").reset_index()
    metrics(
        [
            (
                row.type,
                f"{row.Customers:,}",
                f"{row.Customers/len(c):.1%} of matching customers",
            )
            for row in groups.itertuples()
        ]
    )
    left, right = st.columns(2)
    with left:
        pts = chart(
            px.bar(
                groups, x="type", y="Customers", custom_data=["type"], labels=LABELS
            ),
            "Select a buyer group to explore",
            "buyer",
        )
    if pts:
        c = c[c.type.isin([p["x"] for p in pts])]
        o = o[o[ID].isin(c.index)]
    counts = c.frequency.value_counts().sort_index()
    with right:
        chart(
            px.bar(
                x=counts.index,
                y=counts.values,
                log_y=True,
                labels={"x": "Historical orders", "y": "Customers (log scale)"},
            ),
            "How often did these buyers return?",
        )
    distribution(c, "monetary", "Lifetime spending distribution")
    table(aggregate(o, "type"), width="stretch")
    st.write(
        f"{(c.frequency==1).sum():,} selected customers purchased once. Test a second-purchase campaign against a holdout group."
    )


def explorer(c, history):
    st.subheader("Customer explorer")
    search, rank = st.columns([1.5, 1])
    query = search.text_input("Search customer ID").strip().lower()
    if query:
        c = c[c.index.str.contains(query, regex=False)]
    st.caption(
        f"{len(c):,} matching profiles · Select a row for complete purchase history."
    )
    cols = ["segment", "type", *RFM, "rfm_code"]
    sort = rank.selectbox(
        "Rank customers by",
        ["monetary", "recency", "frequency"],
        format_func=LABELS.get,
    )
    rows = (
        c[cols]
        .sort_values(sort, ascending=sort == "recency", kind="stable")
        .reset_index()
    )
    pages = max(1, (len(rows) + 99) // 100)
    page = st.number_input("Results page", 1, pages, 1)
    visible = rows.iloc[(page - 1) * 100 : page * 100]
    event = table(
        visible,
        on_select="rerun",
        selection_mode="single-row",
        width="stretch",
        key="customers",
    )
    st.download_button(
        "Download matching profiles",
        rows.to_csv(index=False).encode(),
        "customer-profiles.csv",
        "text/csv",
        on_click="ignore",
    )
    if event.selection.rows and event.selection.rows[0] < len(visible):
        row = visible.iloc[event.selection.rows[0]]
        st.subheader("Customer purchase history")
        st.write(
            f"{row[ID]} · {row.segment} · RFM {row.rfm_code} · {money(row.monetary)}"
        )
        table(
            history.loc[
                history[ID].eq(row[ID]), [DATE, "order_id", "customer_city", STATE, PAY]
            ].sort_values(DATE),
        )


def rfm(o, c, history):
    st.caption(
        "Historical scores use full-population quintiles for recency and spending. Recent purchases score higher. Frequency is the order count capped at five."
    )
    matrix = (
        c.groupby(["r_score", "m_score"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
    )
    fig = px.imshow(
        matrix,
        text_auto=",.0f",
        labels={"x": "Monetary score", "y": "Recency score", "color": "Customers"},
        color_continuous_scale="Blues",
        aspect="auto",
    )
    # Plotly heatmaps lack native point selection; use selectable cell centers.
    cells = matrix.stack().reset_index(name="Customers")
    fig.add_scatter(
        x=cells.m_score,
        y=cells.r_score,
        mode="markers",
        marker=dict(size=34, color="rgba(0,0,0,0.001)"),
        showlegend=False,
        customdata=cells.Customers,
        hovertemplate="R %{y} · M %{x}<br>%{customdata:,} customers<extra></extra>",
    )
    left, right = st.columns([1.12, 1])
    with left:
        pts = chart(fig, "Customer density by recency and spending", "rfm_cells")
    choices = ["All cells"] + [
        f"R {r} · M {m}" for r in range(1, 6) for m in range(1, 6)
    ]
    cell = left.selectbox("Explorer cell override", choices)
    if cell != choices[0]:
        c = c[(c.r_score == int(cell[2])) & (c.m_score == int(cell[-1]))]
    elif pts:
        c = c[
            pd.MultiIndex.from_frame(c[["r_score", "m_score"]]).isin(
                [(p["y"], p["x"]) for p in pts]
            )
        ]
    if c.empty:
        st.info("No customers in this cell.")
        return
    with right:
        field = st.selectbox("Distribution", RFM, format_func=LABELS.get)
        distribution(c, field, "Historical customer distribution")
    scores = (
        c[["r_score", "f_score", "m_score"]].apply(pd.Series.value_counts).fillna(0)
    )
    chart(
        px.bar(
            scores.rename(
                columns={
                    "r_score": "Recency",
                    "f_score": "Frequency",
                    "m_score": "Spending",
                }
            ),
            barmode="group",
            labels={"value": "Customers", "index": "Score", "variable": "Dimension"},
        ),
        "Score distribution",
    )
    sample = c.sample(min(1800, len(c)), random_state=42)
    chart(
        px.scatter_3d(
            sample,
            x="recency",
            y="frequency",
            z="monetary",
            color="segment",
            color_discrete_map=COLORS,
            labels=LABELS,
            opacity=0.75,
        ).update_traces(marker_size=3),
        f"RFM space · {len(sample):,} displayed",
        height=480,
    )
    explorer(c, history)


def segments(o, c, history):
    summary = aggregate(o, "segment")
    summary["Customer share (%)"] = 100 * summary.Customers / len(c)
    summary["Spending share (%)"] = 100 * summary.Spending / o[PAY].sum()
    summary["Average spend (BRL)"] = summary.Spending / summary.Customers
    summary["Value index"] = (
        summary["Spending share (%)"] / summary["Customer share (%)"]
    )
    filters, measure = st.columns([1.5, 1])
    selected = filters.multiselect(
        "Compare segments", summary.index, placeholder="All matching segments"
    )
    if selected:
        summary = summary.loc[selected]
    field = measure.selectbox(
        "Comparison metric",
        [
            "Value index",
            "Spending share (%)",
            "Customer share (%)",
            "Average spend (BRL)",
            "Customers",
        ],
    )
    fig = px.bar(
        summary.reset_index(),
        x=field,
        y="segment",
        color="segment",
        labels=LABELS,
        color_discrete_map=COLORS,
    )
    if field == "Value index":
        fig.add_vline(x=1, line_dash="dot")
    pts = chart(fig.update_layout(showlegend=False), "Segment comparison", "segments")
    st.caption(
        "A value index of 1 represents the average spend per customer across the global filter selection."
    )
    table(summary, width="stretch")
    focus = [p["y"] for p in pts] or list(summary.index)
    with st.expander("Marketing opportunities", expanded=True):
        for name in focus:
            st.markdown(f"**{name}** · {ACTIONS[name]}")
    explorer(c[c.segment.isin(focus)], history)


@st.cache_resource
def boundaries():
    return json.loads((ROOT / "assets/brazil-states.geojson").read_text())


def geography(o, c):
    states = aggregate(o, STATE)
    shares = states.Spending / o[PAY].sum()
    metrics(
        [
            ("Largest market", states.index[0], "State with highest filtered spending"),
            ("Top state share", f"{shares.iloc[0]:.1%}", "Share of filtered payments"),
            (
                "Spending HHI",
                f"{10000*shares.pow(2).sum():,.0f}",
                "Sum of squared state spending shares, scaled to 10,000",
            ),
        ]
    )
    field = (
        st.segmented_control(
            "Map measure",
            ["Spending", "Customers", "Orders", "AOV"],
            default="Spending",
        )
        or "Spending"
    )
    fig = px.choropleth_map(
        states.reset_index(),
        geojson=boundaries(),
        featureidkey="properties.sigla",
        locations=STATE,
        color=field,
        labels=LABELS,
        map_style="white-bg",
        center=dict(lat=-14, lon=-52),
        zoom=2.5,
        color_continuous_scale="Blues",
    )
    left, right = st.columns([1.2, 1])
    with left:
        chart(fig, "Brazilian state markets", height=420)
    with right:
        st.subheader("State performance")
        table(states, height=454)
    regions = {
        "North": "AC AM AP PA RO RR TO",
        "Northeast": "AL BA CE MA PB PE PI RN SE",
        "Central-West": "DF GO MS MT",
        "Southeast": "ES MG RJ SP",
        "South": "PR RS SC",
    }
    region_for = {
        state: region for region, codes in regions.items() for state in codes.split()
    }
    with st.expander("Compare Brazil’s five regions"):
        table(
            aggregate(o.assign(Region=o[STATE].map(region_for)), "Region"),
            width="stretch",
        )
    state = st.selectbox("Drill into a state", states.index)
    cities = aggregate(o[o[STATE] == state], "customer_city")
    chart(
        px.bar(
            cities.head(12).sort_values(field),
            x=field,
            y=cities.head(12).sort_values(field).index,
            labels={**LABELS, "customer_city": "City"},
        ),
        f"{state} · largest city markets by spending",
    )
    st.download_button(
        "Download city comparison", cities.to_csv(), f"{state}-cities.csv", "text/csv"
    )


def stats(o, c):
    st.caption(
        "Tests use lifetime profiles for matching customers. State assignment uses each customer’s latest matching order."
    )
    aov = c.monetary / c.frequency
    a, b = aov[c.frequency > 1], aov[c.frequency == 1]
    st.subheader("Do returning buyers place larger orders?")
    if len(a) and len(b):
        u, p = mannwhitneyu(a, b)
        effect = 2 * u / (len(a) * len(b)) - 1
        metrics(
            [
                (
                    "Rank-biserial r",
                    f"{effect:+.3f}",
                    "Positive values favor repeat buyers",
                ),
                ("Two-sided p", f"{p:.2g}", f"Mann–Whitney U = {u:,.1f}"),
                (
                    "Median gap",
                    money(a.median() - b.median()),
                    "Repeat minus one-time median customer AOV",
                ),
            ]
        )
        st.write(
            f"The rank test {'detects' if p<.05 else 'does not detect'} a difference at 5%. Use the median gap to judge whether the difference covers campaign costs."
        )
    else:
        st.info("Both buyer types are required for the Mann–Whitney test.")
    latest = (
        o.sort_values([DATE, "order_id"])
        .drop_duplicates(ID, keep="last")
        .set_index(ID)[STATE]
    )
    states = latest.value_counts().head(5).index
    groups = [c.loc[latest[latest == s].index, "monetary"] for s in states]
    left, right = st.columns(2)
    left.subheader("Does customer spending differ across major markets?")
    n, k = sum(map(len, groups)), len(groups)
    with left:
        if k > 1 and n > k and pd.concat(groups).nunique() > 1:
            h, p = kruskal(*groups)
            st.write(
                f"Kruskal–Wallis H = {h:,.2f} · p = {p:.2g} · ε² = {max(0,(h-k+1)/(n-k)):.4f}. An effect near zero indicates little separation in spending ranks between states."
            )
            chart(
                px.bar(
                    x=states,
                    y=[g.median() for g in groups],
                    labels={"x": "Latest state", "y": "Median lifetime spend (BRL)"},
                ),
                "Median spend in the five largest markets",
            )
        else:
            st.info("This selection has insufficient state or spending variation.")
    with right:
        chart(
            px.imshow(
                c[RFM].corr(method="spearman"),
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu",
                text_auto=".2f",
                aspect="auto",
            ),
            "Spearman rank correlation",
        )
    st.caption(
        "Correlations describe association. Blank cells indicate insufficient variation. Exploratory filtering can change p-values."
    )


def learning(o, c, version):
    labels, scores = models(version)
    best = scores.loc[scores.silhouette_score.idxmax()]
    metrics(
        [
            ("Historical clusters", str(int(best.k)), "Highest sampled silhouette"),
            (
                "Silhouette",
                f"{best.silhouette_score:.4f}",
                "5,000 historical customers, fixed seed",
            ),
            (
                "Matching customers",
                f"{len(c):,}",
                "Profiles below reflect global filters",
            ),
        ]
    )
    st.write(
        "The historical model transforms RFM features with log(1+x), standardizes them, and fits k = 2–8 with ten initializations and seed 42."
    )
    field = (
        st.segmented_control(
            "Historical model diagnostic",
            ["silhouette_score", "inertia"],
            format_func=lambda x: {
                "silhouette_score": "Silhouette",
                "inertia": "Elbow",
            }[x],
            default="silhouette_score",
        )
        or "silhouette_score"
    )
    left, right = st.columns(2)
    with left:
        chart(
            px.line(
                scores.rename(
                    columns={
                        "r_score": "Recency",
                        "f_score": "Frequency",
                        "m_score": "Spending",
                    }
                ),
                x="k",
                y=field,
                markers=True,
                labels={
                    "k": "Cluster count",
                    "silhouette_score": "Silhouette",
                    "inertia": "Within-cluster sum of squares",
                },
            ),
            "Model selection across the full population",
        )
    profiles = c.join(labels)
    table(
        profiles.groupby("cluster").agg(
            Customers=("type", "size"),
            Repeat_share=("frequency", lambda s: s.gt(1).mean()),
            Mean_days=("recency", "mean"),
            Mean_orders=("frequency", "mean"),
            Mean_BRL=("monetary", "mean"),
        ),
        width="stretch",
    )
    with right:
        chart(
            px.imshow(
                pd.crosstab(profiles.segment, profiles.cluster),
                text_auto=",.0f",
                color_continuous_scale="Blues",
                aspect="auto",
            ),
            "Historical RFM membership within clusters",
        )
    st.write(
        "Repeat orders are rare, so standardization gives the jump from one to two orders substantial weight. Inspect repeat share above to see how strongly it separates the clusters. RFM rules retain recency and spending distinctions within one-time buyers, supporting different outreach tests. Silhouette measures geometric separation and cannot validate campaign lift or future churn."
    )
