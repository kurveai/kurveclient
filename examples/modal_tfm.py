# %% [markdown]
# # Use a Modal-hosted tabular foundation model
#
# Which of 180 customers will order in the next 30 days? Compare local
# **CatBoost** with **TabICL** and **KumoTabular** running on Modal. The
# notebook generates synthetic customers, orders and sessions. You only
# need a CPU runtime and a Kurve account with hosted inference enabled.
#
# **Before you run** · Each hosted model makes two billable inference requests,
# one for the holdout and one for production. Running both makes four requests.
# Repeating the comparison incurs additional usage. The first request can take
# longer while Modal starts the model.

# %% [markdown]
# ## Sign in to the demo server
#
# Kurve manages the Modal connection. Keep Modal credentials out of the notebook.

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

if __name__ == "__main__":
    os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
    import kurveclient

    kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
    kurveclient.login()

# %% [markdown]
# ## Create a small order history
#
# A customer's unobserved purchase propensity drives both session and order
# counts. The CSVs contain only observable events. The labels come from orders
# in the 30 days after each historical cutoff.

# %%
target = {
    "entity": "customers.id",
    "event": "orders.placed_at",
    "operation": "exists",
    "horizon": "30d",
    "as_of": "2026-12-01",
}


def generate(folder):
    rng = np.random.default_rng(25)
    ids = np.arange(1, 181)
    customers = pd.DataFrame(
        {
            "id": ids,
            "created_at": pd.Timestamp("2026-01-01")
            + pd.to_timedelta(rng.integers(0, 80, 180), unit="D"),
        }
    )
    customers.to_csv(folder / "customers.csv", index=False)
    propensity = rng.beta(1.1, 4, len(ids))
    for table, clock, rate in [("orders", "placed_at", 0.15), ("sessions", "started_at", 0.65)]:
        owners = np.repeat(ids, rng.poisson(240 * rate * propensity))
        seconds = rng.integers(1, 240 * 86400, len(owners))
        times = pd.Timestamp(target["as_of"]) - pd.to_timedelta(seconds, unit="s")
        events = pd.DataFrame({"customer_id": owners, clock: times}).sort_values(clock)
        events["id"] = np.arange(1, len(events) + 1)
        if table == "orders":
            events["amount"] = rng.integers(10, 160, len(events))
        events.to_csv(folder / f"{table}.csv", index=False)


# %% [markdown]
# ## Build the graph and run CatBoost locally
#
# Kurve plans the graph on demo.kurve.ai. DuckDB uses it in this runtime to
# create historical training rows, a chronological holdout and production rows
# at December 1. Open the graph links below to inspect the joins and features.

# %%
if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        generate(Path(folder))
        baseline = kurveclient.predict(
            target,
            folder,
            estimator=CatBoostClassifier(
                iterations=100, depth=5, random_seed=25, verbose=False, allow_writing_files=False
            ),
        )
    graph_id = baseline.graph["workspace"]["compute_graph_id"]
    kurveclient.show_graph(baseline)

# %% [markdown]
# ## Score the same customers with TabICL and KumoTabular
#
# The client fetches the saved graph for each run. For the holdout, the model
# sees labeled training examples as context. For production, the client adds
# the observed holdout labels to that context. The models use in-context
# prediction without updating their weights.
#
# To try just one model, keep only its entry in `models`. If hosted access
# is unavailable, you can still inspect the CatBoost results below.

# %%
models = {"TabICL": "tabicl", "KumoTabular": "kumo"}

if __name__ == "__main__":
    results = {"CatBoost": baseline}
    with TemporaryDirectory() as folder:
        generate(Path(folder))  # The fixed seed reproduces the baseline CSVs.
        for name, model in models.items():
            print(f"Requesting {name} through demo.kurve.ai")
            try:
                result = kurveclient.predict(
                    target, folder, compute_graph_id=graph_id, hosted_tfm=model
                )
            except PermissionError:
                print(
                    "Check your Kurve sign-in and hosted inference access. Stopping hosted runs."
                )
                break
            except RuntimeError as error:
                if "Hosted TFM request failed (HTTP 503)" not in str(error):
                    raise
                print("Hosted inference is unavailable on demo.kurve.ai. Try again once enabled.")
                break
            # Stop if edits to the saved graph changed any rows between runs.
            for split in ("training", "holdout", "prod"):
                keys = ["id", "as_of"]
                pd.testing.assert_frame_equal(
                    getattr(result, split).set_index(keys).sort_index(),
                    getattr(baseline, split).set_index(keys).sort_index(),
                )
            results[name] = result

# %% [markdown]
# ## Compare the holdout and inspect production probabilities
#
# Higher **ROC AUC** means better ranking. Lower **log loss** rewards accurate
# probabilities and penalizes confident mistakes. These scores describe one
# synthetic holdout. The production table shows probabilities for a later
# window whose outcomes are unknown.

# %%
if __name__ == "__main__":
    metrics = pd.DataFrame.from_dict(
        {name: result.metrics for name, result in results.items()}, orient="index"
    )
    print("Holdout ending on", target["as_of"])
    print(metrics[["roc_auc", "log_loss"]].round(4).to_string())

    predictions = pd.concat(
        {
            name: result.predictions.set_index(["id", "as_of"])["probability"]
            for name, result in results.items()
        },
        axis=1,
    )
    assert len(predictions) == 180 and predictions.index.is_unique
    assert predictions.ge(0).all().all() and predictions.le(1).all().all()
    print("\nFive customers with the highest CatBoost probabilities")
    print(predictions.nlargest(5, "CatBoost").round(4).to_string())
