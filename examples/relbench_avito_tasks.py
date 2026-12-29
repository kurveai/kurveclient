# %% [markdown]
# # Which Avito users will visit or click more than one ad?
#
# Use a single Kurve feature graph for two [RelBench](https://arxiv.org/abs/2407.20060)
# tasks. Each has its own four-day labels and set of users. `user-visits`
# requires at least two **distinct** ads. `user-clicks` requires at least
# two clicked ad records. A single return visit does not establish either outcome.
#
# [Robinson et al., Table 6](https://arxiv.org/pdf/2407.20060#page=17)
# reports these mean test ROC AUC scores over five runs. Higher is better.
#
# | Task | LightGBM | Relational deep learning (RDL) |
# | --- | ---: | ---: |
# | user-visits | 0.5305 | 0.6620 |
# | user-clicks | 0.5360 | 0.6590 |

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import relbench
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score

os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
import kurveclient

# A running notebook kernel may have imported the client with a different endpoint.
kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
kurveclient.login()

# %% [markdown]
# ## Use the official splits
#
# RelBench supplies the user IDs, query times and historical outcomes. The
# validation period ends two days before testing starts. We will compute
# historical features on the training and validation dates, then replay
# the same graph at the actual test date. Test outcomes stay masked.

# %%
dataset = relbench.load_dataset("rel-avito")
tasks = {name: dataset.load_task(name) for name in ("user-visits", "user-clicks")}
cutoff = dataset.test_timestamp
validation_end = dataset.val_timestamp + tasks["user-visits"].timedelta
assert validation_end <= cutoff
for name, task in tasks.items():
    assert task.timedelta == pd.Timedelta(days=4)
    print(name, {s: len(task.get_table(s).df) for s in ("train", "val", "test")})
print("Validation window ends", validation_end.date())
print("Scoring date", cutoff.date())

# %% [markdown]
# ## Keep all user IDs, including people without a previous visit
#
# UserInfo has no signup date. Treat its keys as a fixed roster available
# from the start of the log. No future activity or user attributes are
# needed. The only feature inputs are events strictly before each cutoff.


# %%
def events(table, columns, filters=()):
    clock = dataset.manifest.tables[table].time_col
    return pd.read_parquet(
        dataset.db_dir / f"{table}.parquet",
        columns=[*columns, clock],
        filters=[(clock, "<", cutoff), *filters],
    ).rename(columns={clock: "occurred_at"})


users = pd.read_parquet(dataset.db_dir / "UserInfo.parquet", columns=["UserID"])
visits = events("VisitStream", ["UserID"]).dropna(subset=["UserID"])
phones = events("PhoneRequestsStream", ["UserID"]).dropna(subset=["UserID"])
searches = events("SearchInfo", ["SearchID", "UserID"]).dropna(subset=["UserID"])
clicks = events("SearchStream", ["SearchID"], [("IsClick", "=", 1.0)])
clicks = clicks.merge(searches[["SearchID", "UserID"]], on="SearchID", validate="many_to_one")
users["available_from"] = visits.occurred_at.min()
tables = {
    "users": users,
    "visits": visits,
    "searches": searches.drop(columns="SearchID"),
    "clicks": clicks.drop(columns="SearchID"),
    "phones": phones,
}
print({name: len(frame) for name, frame in tables.items()})

# %% [markdown]
# ## Build historical features with Kurve
#
# Use `prepare()` here because the benchmark supplies two different labels.
# The visit count defines the four-day graph schedule. We discard Kurve's
# generated outcomes and use only its feature columns. RelBench supplies
# the exact labels and cohorts, including the distinct-ad rule.
#
# Reuse the saved graph ID for scoring. Check that no edits changed the
# graph between calls. The prepared tables and CatBoost fits stay local.

# %%
target = {
    "entity": "users.UserID",
    "eligible_from": "users.available_from",
    "event": "visits.occurred_at",
    "via": "visits.UserID",
    "operation": "count",
    "horizon": "4d",
}
with TemporaryDirectory() as folder:
    for name, frame in tables.items():
        frame.to_parquet(Path(folder) / f"{name}.parquet", index=False)
    print("Preparing training and validation snapshots")
    history = kurveclient.prepare(target, folder, as_of=validation_end, lookback_days=7)
    workspace = history.graph["workspace"]
    print("Compute graph", workspace["compute_graph_url"])
    print("Replaying the graph for the test cutoff")
    production = kurveclient.prepare(
        target, folder, as_of=cutoff, compute_graph_id=workspace["compute_graph_id"]
    )

assert history.graph["revision"] == production.graph["revision"]
assert history.feature_columns == production.feature_columns
assert "outcome" not in history.feature_columns and "outcome" not in production.scoring
print("Features", len(history.feature_columns))

# %% [markdown]
# ## Match every query by user and timestamp
#
# Keep the original row order for RelBench evaluation. Convert feature
# timestamps to ages at the query time. Missing event history stays
# missing for CatBoost. Stop if a requested row has no matching snapshot.


# %%
def features(frame, queries):
    key = ["UserID", "as_of"]
    indexed = frame.set_index(key, verify_integrity=True)[history.feature_columns]
    wanted = pd.MultiIndex.from_arrays([queries.UserID, queries.timestamp], names=key)
    if not wanted.is_unique or not wanted.isin(indexed.index).all():
        raise ValueError("Check the user roster and snapshot dates against the task queries.")
    values = indexed.reindex(wanted).reset_index(drop=True)
    times = queries.timestamp.reset_index(drop=True)
    for column in values.select_dtypes(include="datetime"):
        values[column] = (times - values[column]).dt.total_seconds()
    return values.astype(float)


def classifier():
    return CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.08,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


# %% [markdown]
# ## Fit and evaluate each task
#
# Measure ROC AUC on the validation split first. Refit on train and
# validation together before predicting the test queries. RelBench
# evaluates the probabilities in the exact order of its test rows.

# %%
rows = []
task_predictions = {}
for name, task in tasks.items():
    train = task.get_table("train").df
    val = task.get_table("val").df
    test = task.get_table("test", mask_input_cols=True).df
    assert task.target_col not in test and test.timestamp.eq(cutoff).all()
    X_train = features(history.training, train)
    X_val = features(history.validation, val)
    X_test = features(production.scoring, test)
    y_train = train[task.target_col].astype(int)
    y_val = val[task.target_col].astype(int)

    print("Training", name)
    model = classifier().fit(X_train, y_train)
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"Validation ROC AUC {val_auc:.4f}")
    final = classifier().fit(
        pd.concat([X_train, X_val], ignore_index=True),
        pd.concat([y_train, y_val], ignore_index=True),
    )
    probability = final.predict_proba(X_test)[:, 1]
    task_predictions[name] = test.assign(probability=probability)
    test_auc = task.evaluate(probability)["roc_auc"]
    rows.append(
        {"task": name, "test_users": len(test), "validation_auc": val_auc, "test_auc": test_auc}
    )

# %% [markdown]
# ## Compare test ROC AUC
#
# Compare each test score with its own row of paper baselines. Validation
# scores provide a separate check. Each local result is one seeded run.

# %%
paper = pd.DataFrame(
    {"paper_LightGBM": [0.5305, 0.5360], "paper_RDL": [0.6620, 0.6590]},
    index=["user-visits", "user-clicks"],
)
comparison = pd.DataFrame(rows).join(paper, on="task", validate="one_to_one")
print(comparison.round(4).to_string(index=False))
