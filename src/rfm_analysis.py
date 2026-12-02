import pandas as pd


def calculate_rfm(rfm_data):
    """Calculate customer-level RFM metrics and scores."""
    # 6 - RFM Analysis

    # 6.2 - Reference Date

    last_purchase_date = (
        rfm_data["order_purchase_timestamp"].max()
    )

    reference_date = (
        last_purchase_date.normalize() +
        pd.Timedelta(days=1)
    )

    print("\n===== RFM REFERENCE DATE =====")

    print("Last Purchase Date:", last_purchase_date)
    print("Reference Date:", reference_date)

    # 6.3.1 - Customer-Level RFM Aggregation

    rfm = rfm_data.groupby(
        "customer_unique_id",
        as_index=False
    ).agg(
        last_purchase=("order_purchase_timestamp", "max"),
        frequency=("order_id", "nunique"),
        monetary=("total_payment", "sum")
    )

    rfm["recency"] = (
        reference_date -
        rfm["last_purchase"].dt.normalize()
    ).dt.days

    rfm = rfm[
        [
            "customer_unique_id",
            "recency",
            "frequency",
            "monetary"
        ]
    ]

    print("\n===== RFM CUSTOMER TABLE =====")
    print(rfm.head(10).round(2).to_string(index=False))

    print("\nRFM Shape:", rfm.shape)


    # 6.3.2 - RFM Data Validation

    print("\n===== RFM VALIDATION =====")

    print("Total Customers:", len(rfm))
    print("Total Frequency:", rfm["frequency"].sum())
    print("Total Monetary:", round(rfm["monetary"].sum(), 2))

    print("\nMissing Values:")
    print(rfm.isna().sum())

    print("\nDuplicate Customers:",
          rfm["customer_unique_id"].duplicated().sum())

    print("Invalid Recency:", (rfm["recency"] <= 0).sum())
    print("Invalid Frequency:", (rfm["frequency"] <= 0).sum())
    print("Invalid Monetary:", (rfm["monetary"] <= 0).sum())


    # 6.4.1 - RFM Descriptive Statistics

    rfm_columns = ["recency", "frequency", "monetary"]

    print("\n===== RFM DESCRIPTIVE STATISTICS =====")

    print(rfm[rfm_columns].describe().round(2))

    print("\n===== RFM SKEWNESS =====")

    print(rfm[rfm_columns].skew().round(4))

    print("\n===== RFM QUANTILES =====")

    print(
        rfm[rfm_columns]
        .quantile([0.20, 0.40, 0.60, 0.80])
        .round(2)
    )


    # 6.5.1 - Recency and Monetary Scoring

    rfm["r_score"] = pd.qcut(
        rfm["recency"],
        q=5,
        labels=[5, 4, 3, 2, 1]
    ).astype(int)

    rfm["m_score"] = pd.qcut(
        rfm["monetary"],
        q=5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    print("\n===== RECENCY SCORE DISTRIBUTION =====")
    print(rfm["r_score"].value_counts().sort_index())

    print("\n===== MONETARY SCORE DISTRIBUTION =====")
    print(rfm["m_score"].value_counts().sort_index())

    print("\n===== RFM SCORING PREVIEW =====")
    print(rfm.head(10).round(2).to_string(index=False))


    # 6.5.2 - Frequency Scoring

    rfm["f_score"] = rfm["frequency"].clip(upper=5)

    print("\n===== FREQUENCY SCORE DISTRIBUTION =====")
    print(rfm["f_score"].value_counts().sort_index())

    # 6.5.3 - Combined RFM Score

    rfm["rfm_code"] = (
        rfm["r_score"].astype(str) +
        rfm["f_score"].astype(str) +
        rfm["m_score"].astype(str)
    )

    rfm["rfm_total_score"] = (
        rfm["r_score"] +
        rfm["f_score"] +
        rfm["m_score"]
    )

    print("\n===== COMBINED RFM SCORES =====")
    print(rfm.head(10).round(2).to_string(index=False))

    print("\n===== TOP 10 RFM CODES =====")
    print(rfm["rfm_code"].value_counts().head(10))


    # 6.5.4 - RFM Score Validation

    score_columns = ["r_score", "f_score", "m_score"]

    print("\n===== RFM SCORE VALIDATION =====")

    for column in score_columns:
        invalid_scores = (~rfm[column].between(1, 5)).sum()

        print(f"Invalid {column}: {invalid_scores}")

    print("Unique RFM Codes:", rfm["rfm_code"].nunique())

    print("Minimum Total Score:", rfm["rfm_total_score"].min())
    print("Maximum Total Score:", rfm["rfm_total_score"].max())

    print("Missing Scores:", rfm[score_columns].isna().sum().sum())



    return rfm
