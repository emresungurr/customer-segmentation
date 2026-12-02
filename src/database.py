from getpass import getpass

from sqlalchemy import URL, create_engine, text


def export_to_postgresql(rfm_data):
    """Export cleaned orders to the existing PostgreSQL table."""
    url = URL.create(
        "postgresql+psycopg2",
        username="postgres",
        password=getpass("PostgreSQL password: "),
        host="localhost",
        port=5432,
        database="customer_segmentation",
    )
    orders_export = rfm_data[[
        "order_id", "customer_unique_id", "order_purchase_timestamp",
        "customer_city", "customer_state", "total_payment",
    ]].copy()

    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            row_count = connection.execute(
                text("SELECT COUNT(*) FROM public.orders_clean")
            ).scalar_one()
            if row_count == 0:
                orders_export.to_sql(
                    "orders_clean", connection, schema="public",
                    if_exists="append", index=False, chunksize=5000,
                )
                print("Data transfer completed successfully.")
            else:
                print("Table already contains data. Transfer skipped.")
            result = connection.execute(text(
                "SELECT COUNT(*), COUNT(DISTINCT customer_unique_id), "
                "SUM(total_payment) FROM public.orders_clean"
            )).one()
            print("Database Orders:", result[0])
            print("Database Customers:", result[1])
            print("Database Total Payment:", result[2])
    finally:
        engine.dispose()
