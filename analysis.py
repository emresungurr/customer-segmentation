import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
from scipy.stats import mannwhitneyu, kruskal, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sqlalchemy import create_engine, URL, text
from getpass import getpass

# 2.1 - Loading the Data

customers = pd.read_csv("data/olist_customers_dataset.csv")
orders = pd.read_csv("data/olist_orders_dataset.csv")
payments = pd.read_csv("data/olist_order_payments_dataset.csv")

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

# 5 - Exploratory Data Analysis

# 5.1.1 - Orders per Customer

customer_orders = rfm_data.groupby(
    "customer_unique_id", as_index=False
).agg(
    order_count=("order_id", "nunique")
)

print("\n===== ORDERS PER CUSTOMER =====")
print(customer_orders.head())
print("Shape:", customer_orders.shape)

# 5.1.2 - Purchase Frequency Distribution

frequency_distribution = customer_orders[
    "order_count"
].value_counts().sort_index()

print("\n===== PURCHASE FREQUENCY DISTRIBUTION =====")
print(frequency_distribution)

# 5.2.2 - Calculating Customer Metrics

total_customers = len(customer_orders)

one_time_customers = (
    customer_orders["order_count"] == 1
).sum()

repeat_customers = (
    customer_orders["order_count"] > 1
).sum()

repeat_customer_rate = (
    repeat_customers / total_customers
) * 100

one_time_customer_rate = (
    one_time_customers / total_customers
) * 100

average_orders_per_customer = (
    customer_orders["order_count"].mean()
)

print("\n===== CUSTOMER METRICS =====")

print("Total Customers:", total_customers)
print("One-Time Customers:", one_time_customers)
print("Repeat Customers:", repeat_customers)

print("Repeat Customer Rate:",
      round(repeat_customer_rate, 2), "%")

print("One-Time Customer Rate:",
      round(one_time_customer_rate, 2), "%")

print("Average Orders per Customer:",
      round(average_orders_per_customer, 4))

# 5.3.1 - Total Spending per Customer

customer_spending = rfm_data.groupby(
    "customer_unique_id", as_index=False
).agg(
    total_spending=("total_payment", "sum")
)

print("\n===== CUSTOMER SPENDING =====")
print(customer_spending.head())
print("Shape:", customer_spending.shape)

# 5.3.2 - Customer Spending Statistics

print("\n===== CUSTOMER SPENDING STATISTICS =====")

print(
    customer_spending["total_spending"]
    .describe()
    .round(2)
)

print("Spending Skewness:",
      round(customer_spending["total_spending"].skew(), 2))

# 5.3.3 - Spending Aggregation Validation

original_total = rfm_data["total_payment"].sum()

customer_total = customer_spending["total_spending"].sum()

print("\n===== SPENDING VALIDATION =====")

print("Original Total:", round(original_total, 2))
print("Customer Total:", round(customer_total, 2))

print("Difference:",
      round(original_total - customer_total, 2))

# 5.3.4 - Combining Customer Metrics

customer_metrics = pd.merge(
    customer_orders,
    customer_spending,
    on="customer_unique_id",
    how="inner",
    validate="one_to_one"
)

print("\n===== COMBINED CUSTOMER METRICS =====")

print(customer_metrics.head().to_string(index=False))

print("Shape:", customer_metrics.shape)

print("Customer Difference:",
      len(customer_orders) - len(customer_metrics))

# 5.3.5.1 - Creating Customer Groups

customer_metrics["customer_type"] = np.where(
    customer_metrics["order_count"] > 1,
    "Repeat",
    "One-Time"
)

print("\n===== CUSTOMER GROUPS =====")
print(customer_metrics.head().to_string(index=False))

print("\nCustomer Type Distribution:")
print(customer_metrics["customer_type"].value_counts())

# 5.3.5.2 - Customer Group Comparison

group_summary = customer_metrics.groupby(
    "customer_type"
).agg(
    customer_count=("customer_unique_id", "nunique"),
    total_orders=("order_count", "sum"),
    total_spending=("total_spending", "sum"),
    average_spending=("total_spending", "mean"),
    median_spending=("total_spending", "median")
)

print("\n===== CUSTOMER GROUP COMPARISON =====")
print(group_summary.round(2).to_string())

# 5.3.5.3 - Spending Contribution

group_summary["customer_share_pct"] = (
    group_summary["customer_count"] /
    group_summary["customer_count"].sum()
) * 100

group_summary["spending_share_pct"] = (
    group_summary["total_spending"] /
    group_summary["total_spending"].sum()
) * 100

print("\n===== CUSTOMER GROUP CONTRIBUTION =====")
print(group_summary.round(2).to_string())

# 5.3.5.4 - Average Order Value by Customer Type

group_summary["average_order_value"] = (
    group_summary["total_spending"] /
    group_summary["total_orders"]
)

print("\n===== AVERAGE ORDER VALUE BY CUSTOMER TYPE =====")

print(group_summary[
    ["total_orders", "total_spending",
     "average_spending", "average_order_value"]
].round(2).to_string())

# 5.4.1 - Order Value Statistics

print("\n===== ORDER VALUE STATISTICS =====")

print(
    rfm_data["total_payment"]
    .describe()
    .round(2)
)

print("Order Value Skewness:",
      round(rfm_data["total_payment"].skew(), 2))


# 5.4.2 - Order Value Histogram

plt.figure(figsize=(10, 6))

sns.histplot(
    data=rfm_data,
    x="total_payment",
    bins=50
)

plt.title("Order Value Distribution")
plt.xlabel("Order Value (BRL)")
plt.ylabel("Number of Orders")

plt.tight_layout()

# 5.4.3 - Zoomed Order Value Distribution

p99 = rfm_data["total_payment"].quantile(0.99)

print("\n===== ORDER VALUE PERCENTILE =====")
print("99th Percentile:", round(p99, 2))

plt.figure(figsize=(10, 6))

sns.histplot(
    data=rfm_data[rfm_data["total_payment"] <= p99],
    x="total_payment",
    bins=50,
    kde=True
)

plt.title("Order Value Distribution (Up to 99th Percentile)")
plt.xlabel("Order Value (BRL)")
plt.ylabel("Number of Orders")

plt.tight_layout()

# 5.4.4 - Log Transformation

log_order_values = np.log1p(
    rfm_data["total_payment"]
)

print("\n===== LOG TRANSFORMATION =====")

print("Original Skewness:",
      round(rfm_data["total_payment"].skew(), 2))

print("Transformed Skewness:",
      round(log_order_values.skew(), 2))

plt.figure(figsize=(10, 6))

sns.histplot(
    x=log_order_values,
    bins=50,
    kde=True
)

plt.title("Log-Transformed Order Value Distribution")
plt.xlabel("Log Order Value (ln(1 + BRL))")
plt.ylabel("Number of Orders")

plt.tight_layout()

# 5.5.1 - Date Range Analysis

first_order_date = rfm_data["order_purchase_timestamp"].min()

last_order_date = rfm_data["order_purchase_timestamp"].max()

analysis_period = (
    last_order_date - first_order_date
).days

print("\n===== DATE RANGE ANALYSIS =====")

print("First Order Date:", first_order_date)
print("Last Order Date:", last_order_date)
print("Analysis Period:", analysis_period, "days")

# 5.5.2 - Creating Year-Month Column

rfm_data["year_month"] = (
    rfm_data["order_purchase_timestamp"]
    .dt.to_period("M")
)

print("\n===== YEAR-MONTH COLUMN =====")

print(rfm_data[
    ["order_purchase_timestamp", "year_month"]
].head(10).to_string(index=False))

# 5.5.3 - Monthly Performance Metrics

monthly_metrics = rfm_data.groupby(
    "year_month", as_index=False
).agg(
    total_spending=("total_payment", "sum"),
    total_orders=("order_id", "nunique"),
    unique_customers=("customer_unique_id", "nunique")
)

monthly_metrics["average_order_value"] = (
    monthly_metrics["total_spending"] /
    monthly_metrics["total_orders"]
)

print("\n===== MONTHLY PERFORMANCE METRICS =====")

print(
    monthly_metrics.round({
        "total_spending": 2,
        "average_order_value": 2
    }).to_string(index=False)
)

# 5.5.4 - Missing Month Detection

expected_months = pd.period_range(
    start=monthly_metrics["year_month"].min(),
    end=monthly_metrics["year_month"].max(),
    freq="M"
)

missing_months = expected_months.difference(
    monthly_metrics["year_month"]
)

print("\n===== MISSING MONTHS =====")
print("Expected Months:", len(expected_months))
print("Available Months:", len(monthly_metrics))
print("Missing Months:", len(missing_months))
print(missing_months)


# 5.5.5.1 - Calculating Monthly Growth

monthly_growth = monthly_metrics.set_index(
    "year_month"
).reindex(expected_months)

monthly_growth["spending_growth_pct"] = (
    monthly_growth["total_spending"]
    .pct_change(fill_method=None) * 100
)

monthly_growth["order_growth_pct"] = (
    monthly_growth["total_orders"]
    .pct_change(fill_method=None) * 100
)

monthly_growth["customer_growth_pct"] = (
    monthly_growth["unique_customers"]
    .pct_change(fill_method=None) * 100
)

print("\n===== MONTHLY GROWTH METRICS =====")

print(monthly_growth[
    ["total_spending",
     "spending_growth_pct",
     "order_growth_pct",
     "customer_growth_pct"]
].round(2).to_string())


# 5.5.6.1 - Preparing Visualization Data

trend_data = monthly_growth.loc["2017-01":].copy()

trend_data["month"] = trend_data.index.to_timestamp()

print("\n===== TREND DATA =====")
print(trend_data.head().to_string())

# 5.5.6.2 - Monthly Spending Trend

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=trend_data,
    x="month",
    y="total_spending",
    marker="o",
    color="royalblue"
)

plt.title("Monthly Spending Trend")
plt.xlabel("Month")
plt.ylabel("Total Spending (BRL)")

plt.ticklabel_format(style="plain", axis="y")
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()


# 5.5.6.3 - Monthly Order Trend

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=trend_data,
    x="month",
    y="total_orders",
    marker="o",
    color="seagreen"
)

plt.title("Monthly Order Trend")
plt.xlabel("Month")
plt.ylabel("Number of Orders")

plt.xticks(rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()


# 5.5.6.4 - Monthly Customer Trend

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=trend_data,
    x="month",
    y="unique_customers",
    marker="o",
    color="darkorange"
)

plt.title("Monthly Customer Trend")
plt.xlabel("Month")
plt.ylabel("Number of Unique Customers")

plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()


# 5.5.6.5 - Monthly AOV Trend

plt.figure(figsize=(12, 6))

sns.lineplot(
    data=trend_data,
    x="month",
    y="average_order_value",
    marker="o",
    color="purple"
)

plt.title("Monthly Average Order Value")
plt.xlabel("Month")
plt.ylabel("Average Order Value (BRL)")

plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()


# 5.5.7.3 - Pearson Correlation Matrix

correlation_data = trend_data[
    [
        "total_spending",
        "total_orders",
        "unique_customers",
        "average_order_value"
    ]
]

pearson_corr = correlation_data.corr(
    method="pearson"
)

print("\n===== PEARSON CORRELATION MATRIX =====")
print(pearson_corr.round(4).to_string())


# 5.5.7.4 - Spearman Correlation Matrix

spearman_corr = correlation_data.corr(
    method="spearman"
)

print("\n===== SPEARMAN CORRELATION MATRIX =====")
print(spearman_corr.round(4).to_string())


# 5.5.7.5.1 - Pearson Correlation Heatmap

plt.figure(figsize=(10, 7))

sns.heatmap(
    pearson_corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5,
    square=True
)

plt.title("Pearson Correlation Heatmap")
plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()


# 5.5.7.5.2 - Spearman Correlation Heatmap

plt.figure(figsize=(10, 7))

sns.heatmap(
    spearman_corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5,
    square=True
)

plt.title("Spearman Correlation Heatmap")
plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()

# 5.6.2 - Geographic Data Validation

print("\n===== GEOGRAPHIC DATA VALIDATION =====")

print("Unique States:",
      rfm_data["customer_state"].nunique())

print("Unique Cities:",
      rfm_data["customer_city"].nunique())

print("Missing States:",
      rfm_data["customer_state"].isna().sum())

print("Missing Cities:",
      rfm_data["customer_city"].isna().sum())

print("\nAvailable States:")

print(sorted(rfm_data["customer_state"].dropna().unique()))


# 5.6.2 - Geographic Data Validation

print("\n===== GEOGRAPHIC DATA VALIDATION =====")

print("Unique States:",
      rfm_data["customer_state"].nunique())

print("Unique Cities:",
      rfm_data["customer_city"].nunique())

print("Missing States:",
      rfm_data["customer_state"].isna().sum())

print("Missing Cities:",
      rfm_data["customer_city"].isna().sum())

print("\nAvailable States:")

print(sorted(rfm_data["customer_state"].dropna().unique()))


# 5.6.3 - Unique State-City Combinations

unique_locations = rfm_data[
    ["customer_state", "customer_city"]
].drop_duplicates()

print("\n===== UNIQUE LOCATIONS =====")
print("Unique City Names:",
      rfm_data["customer_city"].nunique())

print("Unique State-City Combinations:",
      len(unique_locations))


# 5.6.4.1 - State-Level Aggregation

state_metrics = rfm_data.groupby(
    "customer_state",
    as_index=False
).agg(
    unique_customers=("customer_unique_id", "nunique"),
    total_orders=("order_id", "nunique"),
    total_spending=("total_payment", "sum")
)

state_metrics["average_order_value"] = (
    state_metrics["total_spending"] /
    state_metrics["total_orders"]
)

state_metrics["average_customer_spending"] = (
    state_metrics["total_spending"] /
    state_metrics["unique_customers"]
)

state_metrics = state_metrics.sort_values(
    "total_spending",
    ascending=False
)

print("\n===== STATE-LEVEL PERFORMANCE =====")
print(state_metrics.round(2).to_string(index=False))


# 5.6.5.1 - Checking Aggregated Totals

state_customer_total = state_metrics["unique_customers"].sum()
state_order_total = state_metrics["total_orders"].sum()
state_spending_total = state_metrics["total_spending"].sum()

global_customer_total = rfm_data["customer_unique_id"].nunique()
global_order_total = rfm_data["order_id"].nunique()
global_spending_total = rfm_data["total_payment"].sum()

print("\n===== GEOGRAPHIC RECONCILIATION =====")

print("State Customer Total:", state_customer_total)
print("Global Customer Total:", global_customer_total)
print("Customer Difference:",
      state_customer_total - global_customer_total)

print("\nState Order Total:", state_order_total)
print("Global Order Total:", global_order_total)
print("Order Difference:",
      state_order_total - global_order_total)

print("\nState Spending Total:", round(state_spending_total, 2))
print("Global Spending Total:", round(global_spending_total, 2))
print("Spending Difference:",
      round(state_spending_total - global_spending_total, 2))


# 5.6.5.2 - Multi-State Customers

customer_state_counts = rfm_data.groupby(
    "customer_unique_id"
)["customer_state"].nunique()

multi_state_customers = customer_state_counts[
    customer_state_counts > 1
]

print("\n===== MULTI-STATE CUSTOMERS =====")

print("Multi-State Customers:",
      len(multi_state_customers))

print("Multi-State Customer Rate (%):",
      round(
          len(multi_state_customers) /
          global_customer_total * 100,
          4
      ))

print("\nState Count Distribution:")
print(customer_state_counts.value_counts().sort_index())

# 5.6.6.1 - Spending Share and Order Share

state_metrics["spending_share_pct"] = (
    state_metrics["total_spending"] /
    global_spending_total * 100
)

state_metrics["order_share_pct"] = (
    state_metrics["total_orders"] /
    global_order_total * 100
)

print("\n===== GEOGRAPHIC MARKET SHARE =====")

print(state_metrics[
    [
        "customer_state",
        "total_spending",
        "spending_share_pct",
        "order_share_pct"
    ]
].round(2).to_string(index=False))

print("\nTotal Spending Share:",
      round(state_metrics["spending_share_pct"].sum(), 2))

print("Total Order Share:",
      round(state_metrics["order_share_pct"].sum(), 2))


# 5.6.6.2 - Geographic Concentration Ratio

top3_concentration = (
    state_metrics["spending_share_pct"]
    .nlargest(3)
    .sum()
)

top5_concentration = (
    state_metrics["spending_share_pct"]
    .nlargest(5)
    .sum()
)

print("\n===== GEOGRAPHIC CONCENTRATION =====")

print("Top 3 Concentration (%):",
      round(top3_concentration, 2))

print("Top 5 Concentration (%):",
      round(top5_concentration, 2))


# 5.6.6.3 - Herfindahl-Hirschman Index

spending_hhi = (
    state_metrics["spending_share_pct"] ** 2
).sum()

order_hhi = (
    state_metrics["order_share_pct"] ** 2
).sum()

minimum_hhi = 10000 / len(state_metrics)

print("\n===== GEOGRAPHIC HHI =====")

print("Spending HHI:", round(spending_hhi, 2))
print("Order HHI:", round(order_hhi, 2))
print("Minimum Possible HHI:", round(minimum_hhi, 2))
print("Maximum Possible HHI:", 10000)


# 5.6.7 - Geographic Visualization

geographic_charts = [
    ("total_spending", "Total Spending by State",
     "Total Spending (BRL)", "royalblue"),

    ("unique_customers", "Unique Customers by State",
     "Number of Customers", "seagreen"),

    ("average_order_value", "Average Order Value by State",
     "Average Order Value (BRL)", "darkorange")
]

for metric, title, xlabel, color in geographic_charts:

    top_states = state_metrics.nlargest(10, metric)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=top_states,
        x=metric,
        y="customer_state",
        color=color
    )

    plt.title(title + " - Top 10")
    plt.xlabel(xlabel)
    plt.ylabel("State")

    plt.ticklabel_format(style="plain", axis="x")
    plt.tight_layout()


# 5.7.1.1 - IQR Outlier Detection

Q1 = rfm_data["total_payment"].quantile(0.25)
Q3 = rfm_data["total_payment"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

iqr_outliers = rfm_data[
    (rfm_data["total_payment"] < lower_bound) |
    (rfm_data["total_payment"] > upper_bound)
]

print("\n===== IQR OUTLIER ANALYSIS =====")

print("Q1:", round(Q1, 2))
print("Q3:", round(Q3, 2))
print("IQR:", round(IQR, 2))
print("Lower Bound:", round(lower_bound, 2))
print("Upper Bound:", round(upper_bound, 2))

print("Outlier Count:", len(iqr_outliers))

print("Outlier Rate (%):",
      round(len(iqr_outliers) / len(rfm_data) * 100, 2))

print("Outlier Spending Share (%):",
      round(
          iqr_outliers["total_payment"].sum() /
          rfm_data["total_payment"].sum() * 100,
          2
      ))


# 5.7.2.1 - Z-Score Outlier Detection

rfm_data["payment_zscore"] = zscore(
    rfm_data["total_payment"]
)

zscore_outliers = rfm_data[
    rfm_data["payment_zscore"].abs() > 3
]

print("\n===== Z-SCORE OUTLIER ANALYSIS =====")

print("Outlier Count:", len(zscore_outliers))

print("Outlier Rate (%):",
      round(len(zscore_outliers) / len(rfm_data) * 100, 2))

print("Outlier Spending Share (%):",
      round(
          zscore_outliers["total_payment"].sum() /
          rfm_data["total_payment"].sum() * 100,
          2
      ))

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



# 9 - K-Means Clustering

# 9.1 - Feature Preparation

features = rfm[
    ["recency", "frequency", "monetary"]
].copy()

log_features = np.log1p(features)

scaler = StandardScaler()

scaled_features = scaler.fit_transform(log_features)


# 9.2 - Evaluate Cluster Counts

clustering_results = []
models = {}

for k in range(2, 9):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled_features)

    score = silhouette_score(
        scaled_features,
        labels,
        sample_size=5000,
        random_state=42
    )

    clustering_results.append({
        "k": k,
        "inertia": model.inertia_,
        "silhouette_score": score
    })

    models[k] = model

clustering_results = pd.DataFrame(clustering_results)

print("\n===== CLUSTER EVALUATION =====")
print(clustering_results.round(4).to_string(index=False))


# 9.3 - Elbow Method

plt.figure(figsize=(9, 5))

plt.plot(
    clustering_results["k"],
    clustering_results["inertia"],
    marker="o"
)

plt.title("K-Means Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.grid(alpha=0.3)
plt.tight_layout()


# 9.4 - Silhouette Score

plt.figure(figsize=(9, 5))

plt.plot(
    clustering_results["k"],
    clustering_results["silhouette_score"],
    marker="o",
    color="seagreen"
)

plt.title("Silhouette Score by Cluster Count")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.grid(alpha=0.3)
plt.tight_layout()


# 9.5 - Select Candidate Model

best_k = int(
    clustering_results.loc[
        clustering_results["silhouette_score"].idxmax(),
        "k"
    ]
)

best_model = models[best_k]

rfm["cluster"] = best_model.labels_

print("\n===== CANDIDATE CLUSTER MODEL =====")
print("Selected K:", best_k)


# 9.6 - Cluster Profiling

cluster_summary = rfm.groupby(
    "cluster",
    as_index=False
).agg(
    customer_count=("customer_unique_id", "nunique"),
    average_recency=("recency", "mean"),
    average_frequency=("frequency", "mean"),
    average_monetary=("monetary", "mean"),
    total_spending=("monetary", "sum")
)

cluster_summary["customer_share_pct"] = (
    cluster_summary["customer_count"] / len(rfm) * 100
)

cluster_summary["spending_share_pct"] = (
    cluster_summary["total_spending"] /
    rfm["monetary"].sum() * 100
)

print("\n===== CLUSTER PROFILE =====")
print(cluster_summary.round(2).to_string(index=False))


# 9.7 - Compare RFM Segments and Clusters

print("\n===== RFM SEGMENTS VS K-MEANS =====")

print(
    pd.crosstab(
        rfm["segment"],
        rfm["cluster"]
    )
)


# 9.8 - Cluster Validation

print("\n===== CLUSTER VALIDATION =====")

print("Missing Clusters:", rfm["cluster"].isna().sum())

print(
    "Customer Count Difference:",
    cluster_summary["customer_count"].sum() - len(rfm)
)


# 10 - PostgreSQL Data Transfer

password = getpass("PostgreSQL password: ")

url = URL.create(
    "postgresql+psycopg2",
    username="postgres",
    password=password,
    host="localhost",
    port=5432,
    database="customer_segmentation"
)

engine = create_engine(url)

orders_export = rfm_data[
    [
        "order_id",
        "customer_unique_id",
        "order_purchase_timestamp",
        "customer_city",
        "customer_state",
        "total_payment"
    ]
].copy()

with engine.begin() as connection:
    row_count = connection.execute(
        text("SELECT COUNT(*) FROM public.orders_clean")
    ).scalar_one()

    if row_count == 0:
        orders_export.to_sql(
            "orders_clean",
            connection,
            schema="public",
            if_exists="append",
            index=False,
            chunksize=5000
        )

        print("Data transfer completed successfully.")
    else:
        print("Table already contains data. Transfer skipped.")

engine.dispose()

# Display all figures
plt.show()
