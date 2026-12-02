
-- ============================================================
-- CUSTOMER SEGMENTATION & RFM ANALYSIS
-- PostgreSQL Analysis
-- ============================================================


-- ============================================================
-- 01. DATABASE SETUP
-- ============================================================

-- Run only once when setting up the database:
-- CREATE DATABASE customer_segmentation;

-- Connect to customer_segmentation before continuing.

SELECT current_database();

CREATE TABLE IF NOT EXISTS public.orders_clean (
    order_id VARCHAR(32) PRIMARY KEY,
    customer_unique_id VARCHAR(32) NOT NULL,
    order_purchase_timestamp TIMESTAMP NOT NULL,
    customer_city VARCHAR(100),
    customer_state CHAR(2),
    total_payment NUMERIC(12, 2) NOT NULL
        CHECK (total_payment > 0)
);


-- ============================================================
-- 02. DATA VALIDATION
-- ============================================================

-- Preview cleaned order data

SELECT *
FROM public.orders_clean
LIMIT 10;


-- Total number of records

SELECT COUNT(*)
FROM public.orders_clean;


-- Validate transferred data

SELECT
    COUNT(*) AS total_orders,
    COUNT(DISTINCT customer_unique_id) AS total_customers,
    SUM(total_payment) AS total_spending
FROM public.orders_clean;


-- ============================================================
-- 03. RFM ANALYSIS
-- ============================================================

-- Calculate Recency, Frequency and Monetary values

SELECT
    customer_unique_id,
    DATE '2018-08-30'
        - MAX(order_purchase_timestamp)::DATE AS recency,
    COUNT(DISTINCT order_id) AS frequency,
    SUM(total_payment) AS monetary
FROM public.orders_clean
GROUP BY customer_unique_id
ORDER BY monetary DESC;


-- RFM validation using CTE

WITH rfm AS (
    SELECT
        customer_unique_id,
        DATE '2018-08-30'
            - MAX(order_purchase_timestamp)::DATE AS recency,
        COUNT(DISTINCT order_id) AS frequency,
        SUM(total_payment) AS monetary
    FROM public.orders_clean
    GROUP BY customer_unique_id
)
SELECT
    COUNT(*) AS total_customers,
    SUM(frequency) AS total_orders,
    SUM(monetary) AS total_spending,
    ROUND(AVG(monetary), 2) AS average_customer_spending
FROM rfm;


-- ============================================================
-- 04. WINDOW FUNCTIONS
-- ============================================================

-- 04.1 Customer spending rankings
-- ROW_NUMBER, RANK and DENSE_RANK

WITH rfm AS (
    SELECT
        customer_unique_id,
        SUM(total_payment) AS monetary
    FROM public.orders_clean
    GROUP BY customer_unique_id
)
SELECT
    customer_unique_id,
    monetary,
    ROW_NUMBER() OVER (
        ORDER BY monetary DESC, customer_unique_id
    ) AS row_num,
    RANK() OVER (
        ORDER BY monetary DESC
    ) AS spending_rank,
    DENSE_RANK() OVER (
        ORDER BY monetary DESC
    ) AS dense_rank
FROM rfm
ORDER BY monetary DESC, customer_unique_id
LIMIT 20;


-- 04.2 Top 3 orders by state
-- PARTITION BY

WITH ranked_orders AS (
    SELECT
        order_id,
        customer_state,
        total_payment,
        ROW_NUMBER() OVER (
            PARTITION BY customer_state
            ORDER BY total_payment DESC, order_id
        ) AS state_rank
    FROM public.orders_clean
)
SELECT *
FROM ranked_orders
WHERE state_rank <= 3
ORDER BY customer_state, state_rank;


-- 04.3 Customer spending groups
-- NTILE

WITH customer_spending AS (
    SELECT
        customer_unique_id,
        SUM(total_payment) AS monetary
    FROM public.orders_clean
    GROUP BY customer_unique_id
)
SELECT
    customer_unique_id,
    monetary,
    NTILE(5) OVER (
        ORDER BY monetary ASC, customer_unique_id
    ) AS monetary_group
FROM customer_spending
ORDER BY monetary DESC, customer_unique_id;


-- 04.4 Monthly spending growth analysis
-- LAG and LEAD

WITH monthly_sales AS (
    SELECT
        DATE_TRUNC(
            'month', order_purchase_timestamp
        )::DATE AS month,
        SUM(total_payment) AS total_spending
    FROM public.orders_clean
    WHERE order_purchase_timestamp >= '2017-01-01'
    GROUP BY 1
),
monthly_comparison AS (
    SELECT
        month,
        total_spending,
        LAG(total_spending) OVER (
            ORDER BY month
        ) AS previous_month,
        LEAD(total_spending) OVER (
            ORDER BY month
        ) AS next_month
    FROM monthly_sales
)
SELECT
    *,
    ROUND(
        (total_spending - previous_month)
        / NULLIF(previous_month, 0) * 100, 2
    ) AS growth_pct
FROM monthly_comparison
ORDER BY month;


-- ============================================================
-- 05. DATABASE VIEWS
-- ============================================================

-- Create a reusable customer RFM view

CREATE OR REPLACE VIEW public.customer_rfm AS
SELECT
    customer_unique_id,
    DATE '2018-08-30'
        - MAX(order_purchase_timestamp)::DATE AS recency,
    COUNT(DISTINCT order_id) AS frequency,
    SUM(total_payment) AS monetary
FROM public.orders_clean
GROUP BY customer_unique_id;


-- Top 10 customers by monetary value

SELECT *
FROM public.customer_rfm
ORDER BY monetary DESC
LIMIT 10;


-- ============================================================
-- 06. QUERY PERFORMANCE OPTIMIZATION
-- ============================================================

-- 06.1 Baseline query performance
-- Run before creating the index on a fresh database.

EXPLAIN ANALYZE
SELECT *
FROM public.orders_clean
WHERE customer_unique_id =
    '0a0a92112bd4c708ca5fde585afaa872';


-- 06.2 Create customer index

CREATE INDEX IF NOT EXISTS idx_customer_unique_id
ON public.orders_clean(customer_unique_id);


-- 06.3 Measure query performance after indexing

EXPLAIN ANALYZE
SELECT *
FROM public.orders_clean
WHERE customer_unique_id =
    '0a0a92112bd4c708ca5fde585afaa872';


-- ============================================================
-- PERFORMANCE BENCHMARK RESULTS
-- ============================================================

-- Metric              Before Index       After Index
-- Scan Type           Sequential Scan    Index Scan
-- Planning Time       0.190 ms           0.111 ms
-- Execution Time      14.501 ms          0.069 ms
-- Shared Buffer Hits  1588               4
-- Returned Rows       1                  1

-- Observed speedup: 210.16x
-- Execution time reduction: 99.52%

-- Results are based on a single before-and-after measurement.
-- Performance may vary depending on workload and system state.


-- ============================================================
-- END OF SQL ANALYSIS
-- ============================================================
