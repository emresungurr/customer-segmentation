import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def assign_segments(rfm):
    """Assign RFM segments and summarize their performance."""
    rfm = rfm.copy()
    # 7 - Customer Segmentation

    # 7.1 - Segmentation Rules

    r = rfm["r_score"]
    f = rfm["f_score"]
    m = rfm["m_score"]

    conditions = [
        (r >= 4) & (f >= 2) & (m >= 4),
        (r >= 3) & (f >= 2),
        (r <= 2) & (f >= 2),
        (r >= 4) & (f == 1) & (m >= 3),
        (r == 5) & (f == 1),
        (m == 5),
        (r == 1) & (f == 1) & (m <= 2),
        (r <= 2) & (f == 1)
    ]

    segments = [
        "Champions",
        "Loyal Customers",
        "At Risk",
        "Potential Loyalists",
        "New Customers",
        "Big Spenders",
        "Lost Customers",
        "Hibernating"
    ]

    # 7.2 - Segment Assignment

    rfm["segment"] = np.select(
        conditions,
        segments,
        default="Need Attention"
    )

    return rfm


def segment_customers(rfm):
    """Profile and visualize the historical rule-based segments."""
    rfm = assign_segments(rfm)
    print("\n===== SEGMENT DISTRIBUTION =====")
    print(rfm["segment"].value_counts())


    # 7.3 - Segment Performance Analysis

    segment_summary = rfm.groupby(
        "segment",
        as_index=False
    ).agg(
        customer_count=("customer_unique_id", "nunique"),
        average_recency=("recency", "mean"),
        average_frequency=("frequency", "mean"),
        average_monetary=("monetary", "mean"),
        median_monetary=("monetary", "median"),
        total_orders=("frequency", "sum"),
        total_spending=("monetary", "sum")
    )

    segment_summary["customer_share_pct"] = (
        segment_summary["customer_count"] /
        len(rfm) * 100
    )

    segment_summary["spending_share_pct"] = (
        segment_summary["total_spending"] /
        rfm["monetary"].sum() * 100
    )

    segment_summary["average_order_value"] = (
        segment_summary["total_spending"] /
        segment_summary["total_orders"]
    )

    segment_summary = segment_summary.sort_values(
        "total_spending",
        ascending=False
    )

    print("\n===== SEGMENT PERFORMANCE =====")
    print(segment_summary.round(2).to_string(index=False))


    # 7.4 - Segment Value Index

    segment_summary["value_index"] = (
        segment_summary["spending_share_pct"] /
        segment_summary["customer_share_pct"]
    )

    print("\n===== SEGMENT VALUE INDEX =====")

    print(
        segment_summary[
            [
                "segment",
                "customer_share_pct",
                "spending_share_pct",
                "value_index"
            ]
        ]
        .sort_values("value_index", ascending=False)
        .round(2)
        .to_string(index=False)
    )


    # 7.5 - Segmentation Validation

    print("\n===== SEGMENT VALIDATION =====")

    print(
        "Unassigned Customers:",
        rfm["segment"].isna().sum()
    )

    print(
        "Customer Count Difference:",
        segment_summary["customer_count"].sum() - len(rfm)
    )

    print(
        "Order Count Difference:",
        segment_summary["total_orders"].sum() -
        rfm["frequency"].sum()
    )

    print(
        "Spending Difference:",
        round(
            segment_summary["total_spending"].sum() -
            rfm["monetary"].sum(),
            2
        )
    )

    print(
        "Total Customer Share (%):",
        round(segment_summary["customer_share_pct"].sum(), 2)
    )

    print(
        "Total Spending Share (%):",
        round(segment_summary["spending_share_pct"].sum(), 2)
    )

    print(
        "Unique Segments:",
        rfm["segment"].nunique()
    )


    # 7.6 - Segment Visualization

    segment_charts = [
        (
            "customer_count",
            "Customer Count by Segment",
            "Customers",
            "royalblue"
        ),
        (
            "total_spending",
            "Total Spending by Segment",
            "Spending (BRL)",
            "seagreen"
        ),
        (
            "average_monetary",
            "Average Customer Spending by Segment",
            "Average Spending (BRL)",
            "darkorange"
        ),
        (
            "value_index",
            "Customer Value Index by Segment",
            "Value Index",
            "purple"
        )
    ]

    for metric, title, xlabel, color in segment_charts:

        chart_data = segment_summary.sort_values(
            metric,
            ascending=False
        )

        plt.figure(figsize=(12, 6))

        sns.barplot(
            data=chart_data,
            x=metric,
            y="segment",
            color=color
        )

        if metric == "value_index":
            plt.axvline(
                x=1,
                color="red",
                linestyle="--",
                label="Overall Average"
            )
            plt.legend()

        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Customer Segment")
        plt.ticklabel_format(style="plain", axis="x")
        plt.tight_layout()
    return rfm, segment_summary
