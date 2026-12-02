import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, kruskal, spearmanr


def run_statistical_analysis(rfm_data, rfm, customer_metrics):
    """Run hypothesis tests and correlation analysis."""
    rfm = rfm.copy()
    # 8 - Statistical Analysis

    alpha = 0.05

    # 8.1 - Mann-Whitney U Test

    rfm["customer_aov"] = (
        rfm["monetary"] / rfm["frequency"]
    )

    one_time = rfm.loc[
        rfm["frequency"] == 1, "customer_aov"
    ]

    repeat = rfm.loc[
        rfm["frequency"] > 1, "customer_aov"
    ]

    u_stat, p_value = mannwhitneyu(
        repeat,
        one_time,
        alternative="two-sided"
    )

    # Rank-biserial correlation effect size
    effect_size = (
        2 * u_stat / (len(repeat) * len(one_time)) - 1
    )

    print("\n===== MANN-WHITNEY U TEST =====")

    print("One-Time Customers:", len(one_time))
    print("Repeat Customers:", len(repeat))

    print("One-Time Median AOV:", round(one_time.median(), 2))
    print("Repeat Median AOV:", round(repeat.median(), 2))

    print("U Statistic:", round(u_stat, 2))
    print("P-Value:", f"{p_value:.6e}")
    print("Effect Size:", round(effect_size, 4))

    print(
        "Decision:",
        "Reject H0" if p_value < alpha
        else "Fail to Reject H0"
    )


    # 8.2 - Kruskal-Wallis Test

    # Assign each customer to their latest observed state

    latest_state = (
        rfm_data
        .sort_values(["order_purchase_timestamp", "order_id"])
        .drop_duplicates("customer_unique_id", keep="last")
        [["customer_unique_id", "customer_state"]]
    )

    rfm_geo = rfm.merge(
        latest_state,
        on="customer_unique_id",
        how="inner",
        validate="one_to_one"
    )

    top_states = (
        rfm_geo["customer_state"]
        .value_counts()
        .head(5)
        .index
    )

    state_groups = [
        rfm_geo.loc[
            rfm_geo["customer_state"] == state,
            "monetary"
        ]
        for state in top_states
    ]

    h_stat, p_value = kruskal(*state_groups)

    n = sum(len(group) for group in state_groups)
    k = len(state_groups)

    epsilon_squared = max(
        0, (h_stat - k + 1) / (n - k)
    )

    print("\n===== KRUSKAL-WALLIS TEST =====")

    print("Selected States:", list(top_states))

    print(
        rfm_geo[
            rfm_geo["customer_state"].isin(top_states)
        ]
        .groupby("customer_state")["monetary"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    print("H Statistic:", round(h_stat, 4))
    print("P-Value:", f"{p_value:.6e}")
    print("Effect Size:", round(epsilon_squared, 4))

    print(
        "Decision:",
        "Reject H0" if p_value < alpha
        else "Fail to Reject H0"
    )


    # 8.3 - Spearman Correlation

    correlation_pairs = [
        ("recency", "monetary"),
        ("frequency", "monetary"),
        ("recency", "frequency")
    ]

    print("\n===== SPEARMAN CORRELATION =====")

    for x, y in correlation_pairs:

        rho, p_value = spearmanr(
            rfm[x],
            rfm[y]
        )

        print(f"\n{x} vs {y}")
        print("Correlation:", round(rho, 4))
        print("P-Value:", f"{p_value:.6e}")


    # 8.4 - Statistical Visualization

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=customer_metrics.assign(
            customer_aov=(
                customer_metrics["total_spending"] /
                customer_metrics["order_count"]
            )
        ),
        x="customer_type",
        y="customer_aov",
        showfliers=False
    )

    plt.title("Customer AOV: One-Time vs Repeat Customers")
    plt.xlabel("Customer Type")
    plt.ylabel("Average Order Value (BRL)")
    plt.tight_layout()


    plt.figure(figsize=(8, 6))

    sns.heatmap(
        rfm[["recency", "frequency", "monetary"]]
        .corr(method="spearman"),
        annot=True,
        fmt=".4f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0
    )

    plt.title("RFM Spearman Correlation Matrix")
    plt.tight_layout()
    return rfm
