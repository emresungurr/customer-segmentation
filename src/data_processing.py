from pathlib import Path

import pandas as pd


def prepare_data(data_dir="data"):
    """Load, inspect, clean and merge the Olist order data."""
    data_dir = Path(data_dir)

    # 2.1 - Loading the Data

    customers = pd.read_csv(data_dir / "olist_customers_dataset.csv")
    orders = pd.read_csv(data_dir / "olist_orders_dataset.csv")
    payments = pd.read_csv(data_dir / "olist_order_payments_dataset.csv")

    print("Customers:", customers.shape)
    print("Orders:", orders.shape)
    print("Payments:", payments.shape)

    # 2.2 - Data Exploration

    print("\n===== CUSTOMERS =====")
    print(customers.head().to_string())

    print("\n===== ORDERS =====")
    print(orders.head().to_string())

    print("\n===== PAYMENTS =====")
    print(payments.head().to_string())

    # 2.3 - Data Types

    print("\n===== CUSTOMERS DATA TYPES =====")
    print(customers.dtypes)

    print("\n===== ORDERS DATA TYPES =====")
    print(orders.dtypes)

    print("\n===== PAYMENTS DATA TYPES =====")
    print(payments.dtypes)

    # 2.4 - Date Conversion

    date_columns = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date"
    ]

    for column in date_columns:
        orders[column] = pd.to_datetime(orders[column])

    print("\n===== UPDATED ORDERS DATA TYPES =====")
    print(orders.dtypes)

    # 2.5 - Missing Values

    print("\n===== CUSTOMERS MISSING VALUES =====")
    print(customers.isnull().sum())

    print("\n===== ORDERS MISSING VALUES =====")
    print(orders.isnull().sum())

    print("\n===== PAYMENTS MISSING VALUES =====")
    print(payments.isnull().sum())

    # 2.6 - Duplicate Records

    print("\n===== DUPLICATE RECORDS =====")

    print("Customers:", customers.duplicated().sum())
    print("Orders:", orders.duplicated().sum())
    print("Payments:", payments.duplicated().sum())

    # 2.7 - Unique Values & Primary Keys

    print("\n===== UNIQUE VALUES =====")

    print("Customer IDs:", customers["customer_id"].nunique())
    print("Unique Customers:", customers["customer_unique_id"].nunique())

    print("Order IDs:", orders["order_id"].nunique())

    print("Payment Order IDs:", payments["order_id"].nunique())

    # 2.8 - Descriptive Statistics

    print("\n===== PAYMENT STATISTICS =====")
    print(payments["payment_value"].describe().round(2))

    # 2.8.2 - Skewness

    payment_skewness = payments["payment_value"].skew()

    print("\n===== PAYMENT SKEWNESS =====")
    print("Skewness:", round(payment_skewness, 2))

    # 2.8.3 - Invalid Payment Values

    zero_payments = payments[payments["payment_value"] == 0]
    negative_payments = payments[payments["payment_value"] < 0]

    print("\n===== PAYMENT VALUE CHECK =====")
    print("Zero Payments:", len(zero_payments))
    print("Negative Payments:", len(negative_payments))

    print("\n===== ZERO PAYMENT RECORDS =====")
    print(zero_payments.to_string())

    # 3.1 - Order Status Analysis

    print("\n===== ORDER STATUS DISTRIBUTION =====")
    print(orders["order_status"].value_counts())

    # 3.2 - Filtering Completed Orders

    completed_orders = orders[
        orders["order_status"] == "delivered"
    ].copy()

    excluded_orders = len(orders) - len(completed_orders)

    completion_rate = (
        len(completed_orders) / len(orders)
    ) * 100

    print("\n===== COMPLETED ORDERS =====")
    print("Original Orders:", len(orders))
    print("Completed Orders:", len(completed_orders))
    print("Excluded Orders:", excluded_orders)
    print("Completion Rate:", round(completion_rate, 2), "%")

    # 3.4.1 - Missing Payment Records

    missing_payments = orders[
        ~orders["order_id"].isin(payments["order_id"])
    ]

    print("\n===== ORDERS WITHOUT PAYMENT =====")
    print("Missing Payments:", len(missing_payments))
    print(missing_payments.to_string())

    # 3.4.2 - Zero Payment Investigation

    zero_payment_order_ids = zero_payments["order_id"].unique()

    related_payments = payments[
        payments["order_id"].isin(zero_payment_order_ids)
    ]

    zero_order_totals = related_payments.groupby(
        "order_id"
    )["payment_value"].sum()

    print("\n===== ZERO PAYMENT ORDER TOTALS =====")
    print(zero_order_totals)

    # 3.4.3 - Validating Zero-Value Orders

    zero_total_order_ids = zero_order_totals[
        zero_order_totals == 0
    ].index

    zero_total_orders = orders[
        orders["order_id"].isin(zero_total_order_ids)
    ]

    print("\n===== ZERO TOTAL ORDER STATUS =====")
    print(zero_total_orders[
        ["order_id", "order_status"]
    ].to_string(index=False))

    # 3.5.1 - Primary Key Validation

    print("\n===== PRIMARY KEY VALIDATION =====")

    print("Duplicate Customer IDs:",
          customers["customer_id"].duplicated().sum())

    print("Null Customer IDs:",
          customers["customer_id"].isnull().sum())

    print("Duplicate Order IDs:",
          orders["order_id"].duplicated().sum())

    print("Null Order IDs:",
          orders["order_id"].isnull().sum())

    print("Duplicate Payment Keys:",
          payments.duplicated(
              subset=["order_id", "payment_sequential"]
          ).sum())

    print("Null Payment Key Rows:",
          payments[["order_id", "payment_sequential"]]
          .isnull().any(axis=1).sum())

    # 3.5.2 - Foreign Key Validation

    orphan_orders = orders[
        ~orders["customer_id"].isin(customers["customer_id"])
    ]

    orphan_payments = payments[
        ~payments["order_id"].isin(orders["order_id"])
    ]

    print("\n===== FOREIGN KEY VALIDATION =====")

    print("Orders Without Customer:", len(orphan_orders))
    print("Payments Without Order:", len(orphan_payments))

    # 3.5.3 - RFM Critical Fields Validation

    print("\n===== RFM CRITICAL MISSING VALUES =====")

    print("Missing Unique Customer IDs:",
          customers["customer_unique_id"].isnull().sum())

    print("Missing Order Customer IDs:",
          completed_orders["customer_id"].isnull().sum())

    print("Missing Purchase Dates:",
          completed_orders["order_purchase_timestamp"].isnull().sum())

    print("Missing Payment Values:",
          payments["payment_value"].isnull().sum())

    # 4.1 - Payment Aggregation

    order_payments = payments.groupby(
        "order_id", as_index=False
    ).agg(
        total_payment=("payment_value", "sum")
    )

    print("\n===== AGGREGATED PAYMENTS =====")
    print(order_payments.head())
    print("Shape:", order_payments.shape)

    # 4.1.1 - Aggregation Validation

    original_total = payments["payment_value"].sum()
    aggregated_total = order_payments["total_payment"].sum()

    print("\n===== AGGREGATION VALIDATION =====")

    print("Original Payment Records:", len(payments))
    print("Aggregated Payment Records:", len(order_payments))

    print("Original Total Payment:", round(original_total, 2))
    print("Aggregated Total Payment:", round(aggregated_total, 2))

    print("Payment Difference:",
          round(original_total - aggregated_total, 2))

    print("Duplicate Order IDs:",
          order_payments["order_id"].duplicated().sum())

    # 4.3 - Merging Orders and Customers

    orders_customers = pd.merge(
        completed_orders,
        customers,
        on="customer_id",
        how="left",
        validate="one_to_one"
    )

    print("\n===== ORDERS AND CUSTOMERS MERGE =====")
    print(orders_customers.head().to_string())
    print("Shape:", orders_customers.shape)


    # 4.3.3 - Merge Validation

    print("\n===== CUSTOMER MERGE VALIDATION =====")

    print("Row Difference:",
          len(completed_orders) - len(orders_customers))

    print("Missing Unique Customer IDs:",
          orders_customers["customer_unique_id"].isnull().sum())

    print("Duplicate Order IDs:",
          orders_customers["order_id"].duplicated().sum())


    # 4.4 - Merging Orders and Payments

    merged_data = pd.merge(
        orders_customers,
        order_payments,
        on="order_id",
        how="left",
        validate="one_to_one"
    )

    print("\n===== FINAL MERGED DATASET =====")
    print(merged_data[
        ["order_id", "customer_unique_id",
         "order_purchase_timestamp", "total_payment"]
    ].head().to_string(index=False))

    print("Shape:", merged_data.shape)

    print("Missing Total Payments:",
          merged_data["total_payment"].isnull().sum())

    # 4.5.1 - Removing Missing Payments

    rfm_data = merged_data.dropna(
        subset=["total_payment"]
    ).copy()

    print("\n===== FINAL DATA CLEANING =====")

    print("Before Cleaning:", len(merged_data))
    print("After Cleaning:", len(rfm_data))
    print("Removed Orders:", len(merged_data) - len(rfm_data))

    print("Missing Total Payments:",
          rfm_data["total_payment"].isnull().sum())

    # 4.5.2 - Final Dataset Validation

    print("\n===== FINAL DATASET VALIDATION =====")

    print("Dataset Shape:", rfm_data.shape)

    print("Unique Orders:",
          rfm_data["order_id"].nunique())

    print("Unique Customers:",
          rfm_data["customer_unique_id"].nunique())

    print("Total Payment:",
          round(rfm_data["total_payment"].sum(), 2))

    print("Non-Positive Order Payments:",
          (rfm_data["total_payment"] <= 0).sum())

    return rfm_data
