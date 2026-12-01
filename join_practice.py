import pandas as pd

# Sample Orders
orders = pd.DataFrame({
    "order_id": ["O001", "O002", "O003"],
    "customer": ["Ali", "Mehmet", "Ahmet"]
})

# Sample Payments
payments = pd.DataFrame({
    "order_id": ["O001", "O002", "O004"],
    "payment_value": [150, 250, 400]
})

# INNER JOIN
print("\n===== INNER JOIN =====")
print(pd.merge(orders, payments, on="order_id", how="inner"))

# LEFT JOIN
print("\n===== LEFT JOIN =====")
print(pd.merge(orders, payments, on="order_id", how="left"))

# RIGHT JOIN
print("\n===== RIGHT JOIN =====")
print(pd.merge(orders, payments, on="order_id", how="right"))

# FULL OUTER JOIN
print("\n===== FULL OUTER JOIN =====")
print(pd.merge(orders, payments, on="order_id", how="outer"))