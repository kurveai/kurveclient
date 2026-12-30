# %% [markdown]
# # Will an Avito visitor return?
#
# Predict which previous visitors will return within three days, then
# compare the probabilities with later visits. This custom example uses
# the tables and scoring date supplied by RelBench.
#
# **This is a custom return prediction.** RelBench's `user-visits` asks if
# a user visits at least two distinct ads in four days. Its test users differ
# from our prior visitors. The [RelBench paper, Table 6](https://arxiv.org/pdf/2407.20060#page=17)
# gives **0.5305** for LightGBM and **0.6620** for relational deep learning
# on that task (mean test ROC AUC over five runs). Those scores apply only to
# the official task. Use `relbench_avito_tasks.ipynb` for a direct comparison.

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import relbench
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
import kurveclient

# A running notebook kernel may have imported the client with a different endpoint.
kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
kurveclient.login()

# %% [markdown]
# ## Load the full user population and event histories
#
# RelBench downloads and caches the dataset on first use. Keep every user
# and read all events before the cutoff. Anonymous events have no UserID,
# so they cannot contribute to a user's history.
# Leave sample_size at None for a full run. For a quick trial, set it to 5_000.

# %%
dataset = relbench.load_dataset("rel-avito")
sample_size = None
cutoff = dataset.test_timestamp
users = pd.read_parquet(dataset.db_dir / "UserInfo.parquet", columns=["UserID"])
print("Scoring date", cutoff.date())
print("Total users", len(users))


def activity(table):
    clock = dataset.manifest.tables[table].time_col
    rows = pd.read_parquet(
        dataset.db_dir / f"{table}.parquet",
        columns=["UserID", clock],
        filters=[(clock, "<", cutoff)],
    )
    return rows.dropna(subset=["UserID"]).rename(columns={clock: "occurred_at"})


tables = {
    "UserInfo": users,
    "VisitStream": activity("VisitStream"),
    "SearchInfo": activity("SearchInfo"),
    "PhoneRequestsStream": activity("PhoneRequestsStream"),
}
print({name: len(frame) for name, frame in tables.items()})

# %% [markdown]
# ## Use the first visit as the eligibility boundary
#
# UserInfo has no registration time. First-event eligibility prevents a
# visitor's future arrival from putting them into an earlier snapshot.
# A search or phone request alone does not count as a visit.

# %%
target = {
    "entity": "UserInfo.UserID",
    "eligible_from": "first_event",
    "event": "VisitStream.occurred_at",
    "operation": "exists",
    "horizon": "3d",
    "as_of": cutoff.isoformat(),
}

# %% [markdown]
# ## Train and score with seven days of history per cutoff
#
# The short horizon leaves room for three training windows and a validation
# window within this extract. Kurve evaluates the holdout, refits using
# all labeled rows and scores the previous visitors. Open the compute
# graph link to review or edit the planned features.

# Use CatBoost for this run. Set estimator to None to try the default random forest.

# %%
estimator = CatBoostClassifier(
    iterations=400,
    depth=6,
    learning_rate=0.08,
    random_seed=42,
    thread_count=4,
    verbose=False,
    allow_writing_files=False,
)
with TemporaryDirectory() as folder:
    for name, frame in tables.items():
        frame.to_parquet(Path(folder) / f"{name}.parquet", index=False)
    result = kurveclient.predict(
        target, folder, lookback_days=7, sample_size=sample_size, estimator=estimator
    )

data = result.data
print(data)
print("Features used by the model", result.features.shape[1])
kurveclient.show_graph(result)

# %% [markdown]
# ## Check eligibility and inspect missing values
#
# Verify who was visible before the validation cutoff, then check every
# return label against raw visits. A missing feature can mean the visitor
# had no recent activity in that particular stream.

# %%
visits = tables["VisitStream"]
horizon = pd.Timedelta(target["horizon"])
start = cutoff - horizon
seen = visits.loc[visits.occurred_at < start, "UserID"]
returned = visits.loc[visits.occurred_at.between(start, cutoff, inclusive="neither"), "UserID"]
cohort = set(result.prod.UserID)
assert set(result.holdout.UserID) == cohort.intersection(seen)
assert result.holdout.UserID.isin(returned).eq(result.holdout.outcome).all()
assert result.validation.UserID.isin(returned).eq(result.validation.actual).all()
print(f"Validation return rate {result.holdout.outcome.mean():.1%}")
print("Holdout metrics", result.metrics)
missing = data.training[data.feature_columns].isna().mean()
print("Largest missing fractions")
print(missing.nlargest(5).to_string())

# %% [markdown]
# ## Inspect production predictions
#
# Some users have never visited. Check that the production scores
# cover the eligible cohort, then rank the visitors.

# %%
scores = result.predictions
assert "outcome" not in result.prod
visitors = visits.UserID.unique()
assert scores.UserID.is_unique and scores.UserID.isin(visitors).all()
assert len(scores) == min(sample_size or len(visitors), len(visitors))
assert scores.UserID.equals(result.prod.UserID) and scores.as_of.eq(cutoff).all()
assert scores.probability.between(0, 1).all()
print(scores.nlargest(5, "probability").to_string(index=False))

# %% [markdown]
# ## Test the final model on the next three days
#
# Only now read visits after the scoring cutoff. A return to any ad counts.
# Exclude both endpoints to match the label rule. ROC AUC measures ranking.
# Lower log loss means the probabilities assigned more weight to what happened.

# %%
future = pd.read_parquet(
    dataset.db_dir / "VisitStream.parquet",
    columns=["UserID"],
    filters=[("ViewDate", ">", cutoff), ("ViewDate", "<", cutoff + horizon)],
)
actual = scores.UserID.isin(future.UserID).astype(int)
test_metrics = {
    "users": len(scores),
    "positives": int(actual.sum()),
    "positive_rate": actual.mean(),
    "roc_auc": roc_auc_score(actual, scores.probability),
    "average_precision": average_precision_score(actual, scores.probability),
    "log_loss": log_loss(actual, scores.probability),
}
print("Future visit outcomes")
print(pd.Series(test_metrics).round(4).to_string())

# %% [markdown]
# ## Check which users the official task covers
#
# Count the overlap by user and cutoff. Scoring only the intersection
# would leave out users from the official test set.

# %%
task = dataset.load_task("user-visits")
test = task.get_table("test").df
assert test[task.time_col].eq(cutoff).all()
covered = test[task.entity_col].isin(scores.UserID).sum()
print(f"Official user-visits coverage {covered:,} of {len(test):,}")
print(f"Official test users without a return prediction {len(test) - covered:,}")
