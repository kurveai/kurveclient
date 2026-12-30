# %% [markdown]
# # Who will order in the next 30 days?
#
# Use three small CSV files to predict a future order for each customer. This
# example generates its own data, syncs the graph with Kurve and trains locally.

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def generate(folder):
    rng = np.random.default_rng(25)
    n = 180
    ids = np.arange(1, n + 1)
    created = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 80, n), unit="d")
    pd.DataFrame({"id": ids, "created_at": created}).to_csv(folder / "customers.csv", index=False)
    propensity = rng.beta(1.1, 4, n)
    for table, clock, multiplier in [
        ("orders", "placed_at", 0.15),
        ("sessions", "started_at", 0.65),
    ]:
        rows = []
        for idx, rate in enumerate(propensity):
            n_events = rng.poisson(240 * rate * multiplier)
            for tick in rng.integers(0, 240 * 86400, size=n_events):
                rows.append(
                    (
                        ids[idx],
                        pd.Timestamp("2026-04-05") + pd.Timedelta(seconds=int(tick)),
                    )
                )
        df = pd.DataFrame(rows, columns=["customer_id", clock]).sort_values(clock)
        df["id"] = np.arange(1, len(df) + 1)
        if table == "orders":
            df["amount"] = rng.integers(10, 160, len(df))
        df.to_csv(folder / f"{table}.csv", index=False)


# %% [markdown]
# ## Define the outcome
#
# A customer is positive if an order occurs during the next 30 days.
# December 1 is the boundary through which the simulated data is complete.
# Orders before each cutoff can contribute features. Later orders supply labels.

# %%
target = {
    "entity": "customers.id",
    "event": "orders.placed_at",
    "operation": "exists",
    "horizon": "30d",
    "as_of": "2026-12-01",
}

# %% [markdown]
# ## Train on the past and score the customers
#
# The validation AUC measures ranking on the last observed window. A score of
# 0.5 corresponds to random ranking. The final model includes that window when
# scoring customers at the December cutoff. The status lines show the
# training, holdout, refit, production and prediction steps in order.

# %%
if __name__ == "__main__":
    os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
    import kurveclient

    # A running notebook kernel may have imported the client with a different endpoint.
    kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
    kurveclient.login()
    with TemporaryDirectory() as folder:
        generate(Path(folder))
        result = kurveclient.predict(target, folder)
    kurveclient.show_graph(result)

# %% [markdown]
# ## Inspect the production dataset and scores
#
# The production table keeps raw features and has one row per eligible
# customer. The model inputs are encoded and indexed by customer ID.
# The prediction column gives the model's decision, and probability lets
# us rank customers by their likelihood of ordering.

# %%
if __name__ == "__main__":
    assert len(result.predictions) == 180
    assert "outcome" not in result.prod
    print(
        "Training, holdout and production rows",
        len(result.training),
        len(result.holdout),
        len(result.prod),
    )
    print(result.predictions.nlargest(5, "probability").to_string(index=False))
    print("Model inputs", result.features.shape[1])
