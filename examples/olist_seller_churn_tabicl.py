# %% [markdown]
# # Score Olist seller churn with TabICL on Modal
#
# Which sellers active in the previous 30 days will receive **no orders**
# in the next 30 days? Use the same nine CSVs, graph inputs, eligibility
# rules and dates as the [CatBoost example](olist_seller_churn.ipynb).
# The task follows [RelArena seller churn](https://github.com/PriorLabs/relarena/blob/main/examples/olist_seller_churn.yaml).
#
# **Before running** · Use a Kurve account with hosted inference enabled on
# demo.kurve.ai. Each batch is a billable Modal request. The published data
# uses about 31 requests across validation and test with the settings below.
# You can run this on a CPU in Colab. Kurve manages the Modal credentials.

# %%
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
import kurveclient
from kurveclient._tfm import hosted_estimator

# A running notebook kernel may have imported the client with a different endpoint.
kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
kurveclient.login()
tabicl = hosted_estimator("tabicl", binary=True)

# %% [markdown]
# ## Read all nine original CSVs
#
# Use a local copy of [Olist's Brazilian E-Commerce dataset on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
# Set `OLIST_DATA_DIR` to an extracted folder or place the CSVs in
# `data/olist`. With no local copy, KaggleHub downloads the public data
# into its cache. You can also download and extract the ZIP manually.

# %%
files = {
    "sellers": "olist_sellers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "categories": "product_category_name_translation.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
}


def find_olist():
    if os.getenv("OLIST_DATA_DIR"):
        return Path(os.environ["OLIST_DATA_DIR"]).expanduser()
    for path in (Path("data/olist"), Path("/usr/local/lake/olist")):
        if all((path / name).is_file() for name in files.values()):
            return path
    import kagglehub

    return Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))


data_dir = find_olist()
missing = [name for name in files.values() if not (data_dir / name).is_file()]
if missing:
    raise FileNotFoundError(
        f"Missing {missing} in {data_dir}. Set OLIST_DATA_DIR to the CSV folder."
    )
print("Olist files found", len(files))

# %% [markdown]
# ## Separate seller orders from line items
#
# A shared order counts once for each participating seller. Keep the
# individual lines for item prices and freight charges. In the graph,
# `purchases.amount` is merchandise revenue and `order_items.amount` is
# freight per line. Only the label check needs the full purchase log.

# %%
window = pd.Timedelta(days=30)
validation_date = pd.Timestamp("2018-05-15")
test_date = pd.Timestamp("2018-06-15")
assert validation_date + window <= test_date


def read(name, columns, **options):
    return pd.read_csv(data_dir / files[name], usecols=columns.split(), **options)


sellers = read("sellers", "seller_id seller_zip_code_prefix")
orders = read(
    "orders",
    "order_id customer_id order_purchase_timestamp order_approved_at",
    parse_dates=["order_purchase_timestamp", "order_approved_at"],
).rename(columns={"order_purchase_timestamp": "purchased_at"})
lines = read("items", "order_id seller_id product_id price freight_value")
purchases = (
    lines.groupby(["seller_id", "order_id"], as_index=False)
    .agg(quantity=("price", "size"), amount=("price", "sum"))
    .merge(orders, on="order_id", how="left", validate="many_to_one")
)
assert purchases.purchased_at.notna().all() and purchases.seller_id.isin(sellers.seller_id).all()
assert purchases.purchased_at.max() >= test_date + window
past = purchases.loc[purchases.purchased_at < test_date]
items = lines.merge(
    past[["order_id", "seller_id", "purchased_at"]],
    on=["order_id", "seller_id"],
    validate="many_to_one",
)
print(f"{len(sellers):,} sellers and {len(past):,} seller orders before the cutoff")

# %% [markdown]
# ## Track customer acquisition and catalog growth
#
# Olist assigns a new customer ID per order. Use the persistent buyer ID
# to count a customer only once per seller. Use the same first-sale rule
# for each product and each translated category. Missing categories have
# no category event. Their items still count toward sales.

# %%
customers = read("customers", "customer_id customer_unique_id")
buyers = past.merge(customers, on="customer_id", validate="many_to_one")
products = read("products", "product_id product_category_name")
categories = read("categories", "product_category_name product_category_name_english")
catalog = products.merge(
    categories, on="product_category_name", how="left", validate="many_to_one"
)
sales = items.merge(catalog, on="product_id", how="left", validate="many_to_one")


def first_sales(frame, key):
    first = frame.groupby(["seller_id", key], as_index=False).purchased_at.min()
    return first[["seller_id", "purchased_at"]]


# %% [markdown]
# ## Date payments and reviews when they become observable
#
# A payment or review covers the whole order. For these events, use
# only orders tied to one seller. Use approval time as a proxy for
# payment availability and the answer time for feedback. Track reviews
# of one or two stars separately. No final order status enters the graph.

# %%
single = past.loc[~past.order_id.duplicated(keep=False)]
payments = (
    read("payments", "order_id payment_value")
    .merge(
        single[["order_id", "seller_id", "purchased_at", "order_approved_at"]],
        on="order_id",
        validate="many_to_one",
    )
    .rename(columns={"payment_value": "amount", "order_approved_at": "approved_at"})
)
payments = payments.loc[
    payments.approved_at.between(payments.purchased_at, test_date, inclusive="left")
]
reviews = (
    read(
        "reviews",
        "order_id review_score review_answer_timestamp",
        parse_dates=["review_answer_timestamp"],
    )
    .merge(
        single[["order_id", "seller_id", "purchased_at"]], on="order_id", validate="many_to_one"
    )
    .rename(columns={"review_answer_timestamp": "answered_at"})
)
reviews = reviews.loc[
    reviews.answered_at.between(reviews.purchased_at, test_date, inclusive="left")
].copy()
reviews["duration_seconds"] = (reviews.answered_at - reviews.purchased_at).dt.total_seconds()

# %% [markdown]
# ## Add seller locations and assemble the graph inputs
#
# Treat seller location as static. Use the median coordinates for each
# postal prefix so that a location lookup can never multiply sellers.
# Each dated table has its own clock. Kurve restricts its history to
# events before the cutoff for each snapshot.

# %%
locations = read("geolocation", "geolocation_zip_code_prefix geolocation_lat geolocation_lng")
locations = (
    locations.groupby("geolocation_zip_code_prefix", as_index=False)
    .median()
    .rename(columns={"geolocation_zip_code_prefix": "location_id"})
)
sellers["location_id"] = sellers.seller_zip_code_prefix.where(
    sellers.seller_zip_code_prefix.isin(locations.location_id)
).astype("Int64")

tables = {
    "sellers": sellers[["seller_id", "location_id"]],
    "locations": locations,
    "purchases": past[["seller_id", "purchased_at", "quantity", "amount"]],
    "order_items": items[["seller_id", "purchased_at", "price", "freight_value"]].rename(
        columns={"freight_value": "amount"}
    ),
    "new_customers": first_sales(buyers, "customer_unique_id"),
    "new_products": first_sales(sales, "product_id"),
    "new_categories": first_sales(sales, "product_category_name_english"),
    "payments": payments[["seller_id", "approved_at", "amount"]],
    "reviews": reviews[["seller_id", "answered_at", "duration_seconds"]],
    "low_reviews": reviews.loc[reviews.review_score <= 2, ["seller_id", "answered_at"]],
}

# %% [markdown]
# ## Generate historical snapshots with one editable graph
#
# Kurve's `exists` outcome is a repeat order. Churn is its complement.
# Each `prepare()` call builds four labeled snapshots and a scoring
# table. Reuse the same graph and advance four windows at a time.
# Check how many features come from each source before selecting the
# active sellers for training. The test period stays out of the graph.

# %%
target = {
    "entity": "sellers.seller_id",
    "eligible_from": "first_event",
    "event": "purchases.purchased_at",
    "operation": "exists",
    "horizon": "30d",
}
train_dates = pd.date_range(
    start=validation_date - window, end=past.purchased_at.min(), freq=-window
)[::-1]
batches = []
graph_id = None
with TemporaryDirectory() as folder:
    for name, frame in tables.items():
        frame.to_parquet(Path(folder) / f"{name}.parquet", index=False)
    for first in train_dates[::4]:
        end = min(first + 4 * window, validation_date)
        batch = kurveclient.prepare(target, folder, as_of=end, compute_graph_id=graph_id)
        if graph_id is None:
            graph_id = batch.graph["workspace"]["compute_graph_id"]
            revision = batch.graph["revision"]
            kurveclient.show_graph(batch)
        assert batch.graph["revision"] == revision
        labeled = pd.concat([batch.training, batch.validation], ignore_index=True)
        batches.append(labeled.loc[labeled.as_of >= first])
        print("Prepared history through", end.date())
    validation = batch.scoring
    test = kurveclient.prepare(target, folder, as_of=test_date, compute_graph_id=graph_id)
    assert test.graph["revision"] == revision

history = pd.concat(batches, ignore_index=True)
assert set(history.as_of) == set(train_dates)
assert not history.duplicated(["seller_id", "as_of"]).any()
assert validation.as_of.eq(validation_date).all() and test.scoring.as_of.eq(test_date).all()
assert "outcome" not in test.scoring
prefixes = {"entity": "sellers"}
prefixes.update({prefix: src["table"] for prefix, src in test.graph["sources"].items()})
assert set(prefixes.values()) == set(tables), test.graph["skipped"]
print(f"{'Table':14} {'Rows':>9} {'Features':>9}")
for prefix, name in prefixes.items():
    count = sum(column.startswith(f"{prefix}_") for column in test.feature_columns)
    print(f"{name:14} {len(tables[name]):>9,} {count:>9}")
print("Graph features", len(test.feature_columns))

# %% [markdown]
# ## Select sellers who had an order in the preceding 30 days
#
# Use the purchase log to check eligibility at each cutoff. The RelArena
# windows include their upper endpoint. There are no purchases exactly
# on these cutoffs in the published data. Check the generated labels
# against the raw events before inference.


# %%
def last_orders(cut):
    recent = past.purchased_at.between(cut - window, cut, inclusive="right")
    return past.loc[recent].groupby("seller_id").purchased_at.max()


def active(frame):
    cut = frame.as_of.iloc[0]
    last = last_orders(cut)
    subset = frame.loc[frame.seller_id.isin(last.index)].copy()
    assert subset.seller_id.is_unique and len(subset) == len(last)
    return subset


def churn_at(frame, cut):
    future = purchases.purchased_at.between(cut, cut + window, inclusive="right")
    return (~frame.seller_id.isin(purchases.loc[future, "seller_id"])).astype(int)


training = pd.concat([active(frame) for _, frame in history.groupby("as_of")], ignore_index=True)
training["churn"] = 1 - training.outcome
for cut, frame in training.groupby("as_of"):
    assert frame.churn.eq(churn_at(frame, cut)).all()
holdout = active(validation)
holdout["churn"] = churn_at(holdout, validation_date)
production = active(test.scoring)
print(f"Train {len(training):,} rows, validation {len(holdout):,}, test {len(production):,}")

# %% [markdown]
# ## Build numeric inputs for TabICL
#
# Keep all graph features in the same order. Express timestamps as ages
# at each cutoff and fill missing values with zero, as the client does for
# hosted prediction. Seller IDs stay here to group rows and align scores.
# The endpoint receives numeric features and historical churn labels.


# %%
def features(frame):
    values = frame[test.feature_columns].copy()
    for column in values.select_dtypes(include="datetime"):
        values[column] = (frame.as_of - values[column]).dt.total_seconds()
    return values.astype(float).replace([np.inf, -np.inf], np.nan).fillna(0)


# %% [markdown]
# ## Keep each seller's history in one request
#
# The full training set exceeds the endpoint's context limit. Sort sellers
# by the number of rows they contribute and distribute them across batches.
# Each batch uses a different subset of the labeled history as context.
# This keeps every snapshot of a seller together with that seller's query.
# Every active seller receives one probability. No seller is sampled out.
#
# The cell budget also leaves room for JSON encoding at the demo proxy.
# Calling `fit` sets the labeled context. Only `predict_proba` submits the
# batch to Modal. TabICL uses those examples without changing its weights.


# %%
def score_split(context, query, model, split):
    assert query.seller_id.is_unique
    assert context.as_of.max() + window <= query.as_of.min()
    x_context, x_query = features(context), features(query)
    labels = context.churn.astype(int)
    limits = model.limits
    max_rows = min(
        limits["context_rows"],
        limits["query_rows"],
        min(110_000, limits["cells"]) // x_context.shape[1],
    )

    # Break ties by seller ID so the batches are independent of input order.
    counts = pd.concat([context.seller_id, query.seller_id]).value_counts()
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    if counts.max() >= max_rows:
        raise ValueError("A seller's history is too large for one request.")
    n_batches = math.ceil(counts.sum() / (max_rows - counts.max()))
    group = pd.Series(np.arange(len(counts)) % n_batches, index=counts.index)
    history_group = context.seller_id.map(group)
    query_group = query.seller_id.map(group)
    risk = np.full(len(query), np.nan)
    print(f"{split}: {len(context):,} context rows, {len(query):,} sellers, {n_batches} batches")
    for i in range(n_batches):
        history_rows = history_group.eq(i)
        query_rows = query_group.eq(i)
        if labels[history_rows].nunique() != 2 or not query_rows.any():
            raise ValueError("Each TabICL batch needs both churn classes and query rows.")
        model.fit(x_context.loc[history_rows], labels[history_rows])
        risk[query_rows.to_numpy()] = model.predict_proba(x_query.loc[query_rows])[:, 1]
        print(f"  {split} batch {i + 1}/{n_batches} scored", flush=True)

    assert np.isfinite(risk).all() and ((risk >= 0) & (risk <= 1)).all()
    return risk


# %% [markdown]
# ## Validate on May 15
#
# Only historical labels known by May 15 enter the context. Score the
# validation sellers before adding their observed churn to the June context.

# %%
validation_risk = score_split(training, holdout, tabicl, "Validation")
validation_auc = roc_auc_score(holdout.churn, validation_risk)
validation_ap = average_precision_score(holdout.churn, validation_risk)
print(f"Validation ROC AUC {validation_auc:.4f} · average precision {validation_ap:.4f}")

# %% [markdown]
# ## Predict churn on June 15
#
# May's label window has closed. Include its labels alongside the older
# snapshots. Keep the next 30 days of orders out of this prediction.

# %%
context = pd.concat([training, holdout], ignore_index=True)
predictions = production[["seller_id", "as_of"]].copy()
predictions["churn_probability"] = score_split(context, production, tabicl, "Test")
print(predictions.nlargest(5, "churn_probability").to_string(index=False))

# %% [markdown]
# ## Evaluate the June forecast
#
# Only now inspect the next 30 days for the test sellers. ROC AUC measures
# how often the model ranks a seller who churned above a seller who stayed.
# Average precision summarizes how concentrated churn is at the top of
# the ranking. Compare it with the observed churn rate.

# %%
actual = churn_at(predictions, test_date)
recency = (test_date - predictions.seller_id.map(last_orders(test_date))).dt.total_seconds()
risk = predictions.churn_probability
assert predictions.seller_id.is_unique and risk.between(0, 1).all()
test_metrics = {
    "sellers": len(predictions),
    "churned": int(actual.sum()),
    "churn_rate": actual.mean(),
    "recency_roc_auc": roc_auc_score(actual, recency),
    "recency_average_precision": average_precision_score(actual, recency),
    "roc_auc": roc_auc_score(actual, risk),
    "average_precision": average_precision_score(actual, risk),
}
print("TabICL · June 15 test")
print(pd.Series(test_metrics).round(4).to_string())
