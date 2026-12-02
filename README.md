# Customer Intelligence
### Segmentation & Behavioral Analytics

An end-to-end customer analytics project using real-world Brazilian e-commerce data, combining Python, PostgreSQL, statistical analysis, machine learning and interactive business intelligence.

![Executive Overview](screenshots/01-executive-overview.png)

## Key Metrics

| Metric | Result |
|---|---:|
| Delivered orders | 96,477 |
| Unique customers | 93,357 |
| Customer spending | R$15,422,461.77 |
| Average order value | R$159.86 |
| One-time customers | 90,556 |
| Repeat customers | 2,801 |
| Repeat customer rate | 3.00% |
| RFM segments | 9 |
| Distinct RFM codes | 78 |
| K-Means silhouette score | 0.7044 |

## Technology Stack

| Technology | Application |
|---|---|
| Python, Pandas, NumPy | Data processing and analysis |
| Matplotlib, Seaborn | Statistical visualization |
| SciPy | Hypothesis testing and correlation |
| Scikit-learn | Scaling and K-Means clustering |
| PostgreSQL | Advanced SQL and query optimization |
| SQLAlchemy, Psycopg2 | Database integration |
| Streamlit, Plotly | Interactive dashboard |
| Git | Version control and feature branches |

## Dataset & Methodology

The [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) contains approximately 100,000 orders from 2016–2018. This project uses the customers, orders and order payments tables. Payments are aggregated at order level before joining to avoid double counting. Only delivered orders with valid payments are included. Customer identity is based on `customer_unique_id`.

All monetary values are in Brazilian Real (BRL). Spending represents recorded customer payments, not marketplace profit or net revenue.

The workflow covers data quality assessment, cleaning, relational merging, exploratory analysis, RFM scoring, segmentation, statistical testing, clustering, database integration and dashboard development.

## Key Business Findings

- **Retention:** Only 3% of customers purchased more than once during the observation period. Repeat customers spent approximately 92% more per customer than one-time buyers. Second-purchase incentives could be evaluated through controlled experiments.
- **Customer value:** Potential Loyalists account for 23.52% of customers and 33.64% of spending. Big Spenders account for 10.89% of customers and 28.72% of spending.
- **Geographic concentration:** The three highest-spending states account for approximately 62.54% of spending.
- **Statistical analysis:** Kruskal–Wallis and Mann–Whitney U tests identified statistically significant differences in the tested spending metrics, but small effect sizes limit practical significance. Spearman correlations also revealed weak relationships between RFM variables.
- **Machine learning:** K-Means was evaluated for two to eight clusters. The selected two-cluster model achieved a sampled silhouette score of 0.7044 but primarily separated one-time and repeat buyers. Rule-based RFM offered more granular business insights.

## Interactive Dashboard

Seven analytical pages support global filters, interactive charts, customer exploration and CSV exports.

### Customer Behavior
![Customer Behavior](screenshots/02-customer-behavior.png)

### RFM Analysis
![RFM Analysis](screenshots/03-rfm-analysis.png)

### Customer Segments
![Customer Segments](screenshots/04-customer-segments.png)

### Geographic Analysis
![Geographic Analysis](screenshots/05-geographic-analysis.png)

### Statistical Insights
![Statistical Insights](screenshots/06-statistical-insights.png)

### Machine Learning
![Machine Learning](screenshots/07-machine-learning.png)

## PostgreSQL & Advanced SQL

The cleaned dataset contains 96,477 validated order records. SQL analysis includes CTEs, ROW_NUMBER, RANK, DENSE_RANK, NTILE, LAG, LEAD, partitioned rankings, RFM views, indexes and EXPLAIN ANALYZE.

A customer lookup took 14.501 ms before indexing and 0.069 ms afterward in a single local benchmark. Performance varies by environment and workload.

## Project Structure

```text
customer-segmentation/
├── .streamlit/
├── assets/
├── charts/
├── data/                  # Local dataset, excluded from Git
├── intelligence/
│   ├── data.py
│   ├── interface.py
│   └── views.py
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── clustering.py
│   ├── data_processing.py
│   ├── database.py
│   ├── exploratory_analysis.py
│   ├── rfm_analysis.py
│   ├── segmentation.py
│   ├── statistical_analysis.py
│   └── visualization.py
├── analysis.sql
├── dashboard.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository and enter the project directory. The tested Python version is 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the Olist dataset and place these files in the local `data/` directory:

- `olist_customers_dataset.csv`
- `olist_orders_dataset.csv`
- `olist_order_payments_dataset.csv`

### Run the Analytical Pipeline

```bash
python main.py
```

The pipeline generates 20 analytical charts.

### Launch the Dashboard

```bash
streamlit run dashboard.py
```

### Optional PostgreSQL Integration

Create the `customer_segmentation` database, configure the local connection and prepare the table using the setup section of `analysis.sql` before exporting.

```bash
python main.py --export-db
```

PostgreSQL is not required to run the dashboard.

## Methodology & Limitations

- RFM uses a historical reference date of August 30, 2018.
- Date and state filters affect transactions while preserving historical customer profiles. Individual purchase histories cover the full observation period.
- Geographic customer counts may overlap across regions.
- Segments describe observed behavior, not predicted churn or lifetime value.
- K-Means is fitted on the full customer population; the 3D scatter uses a deterministic sample of up to 1,800 customers.
- Customer explorer tables are paginated; CSV exports include all matching records.
- Geographic drill-down uses a state selector. The RFM heatmap supports cell-center selection and a keyboard-accessible selector.
- Campaign recommendations require controlled experimentation.
- Raw data and local environments are excluded from version control.

## Data Attribution

- E-commerce data: [Olist, via Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
- Brazilian geographic boundaries: Click That 'Hood.

## Conclusion

This project demonstrates a complete customer analytics workflow, from raw relational data to statistical evaluation, machine learning, database optimization and interactive business intelligence. The emphasis is on reproducibility, analytical accuracy and business-oriented interpretation.
