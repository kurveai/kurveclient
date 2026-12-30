# %% [markdown]
# # How much will each customer spend?
#
# Define a revenue target in YAML and let Kurve plan the graph. Train a
# regression model locally on synthetic data and compare it with a baseline.

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
import kurveclient

# A running notebook kernel may have imported the client with a different endpoint.
kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
kurveclient.login()

# %% [markdown]
# ## Simulate a year of purchases
#
# Each purchase has a timestamp and a dollar amount. Frequent shoppers have
# more purchase opportunities. The directory will contain one CSV table and
# one Parquet table.

# %%
rng = np.random.default_rng(42)
customers = pd.DataFrame({"id": range(1, 201), "created_at": "2025-01-01"})
orders = pd.DataFrame(
    {
        "customer_id": np.repeat(customers.id.to_numpy(), rng.integers(1, 40, len(customers))),
    }
)
orders["placed_at"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(
    rng.integers(0, 365 * 24, len(orders)), unit="h"
)
orders["amount"] = rng.integers(5, 151, len(orders))
print(orders.head().to_string(index=False))

# %% [markdown]
# ## Define a 30-day sum
#
# The value field selects the purchase amount to sum. A customer with no
# purchases in a complete label window contributes zero dollars.

# %%
target_yaml = """
entity: customers.id
event: orders.placed_at
operation: sum
value: orders.amount
horizon: 30d
as_of: "2026-01-01"
"""

# %% [markdown]
# ## Prepare and predict
#
# Only the historical tables have an outcome. Use feature_columns to keep
# customer IDs, cutoffs and outcomes out of the training matrix.

# %%
with TemporaryDirectory() as folder:
    path = Path(folder)
    customers.to_csv(path / "customers.csv", index=False)
    orders.to_parquet(path / "orders.parquet", index=False)
    target = path / "revenue.yaml"
    target.write_text(target_yaml)
    result = kurveclient.predict(target, path)

kurveclient.show_graph(result)
data = result.data
X_train = data.training[data.feature_columns]
y_train = data.training["outcome"]
assert "outcome" not in data.scoring
print(data)
print("Training matrix", X_train.shape)

# %% [markdown]
# ## Compare the error in dollars
#
# A constant prediction of the training median gives a simple reference for
# the mean absolute error on the same held-out customers.

# %%
baseline = (data.validation["outcome"] - y_train.median()).abs().mean()
print(f"Median baseline MAE   ${baseline:.2f}")
print(f"Model validation MAE  ${result.metrics['mae']:.2f}")
print(result.predictions.head().round(2).to_string(index=False))
