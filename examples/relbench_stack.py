# %% [markdown]
# # Who will earn a Stack Exchange badge?
#
# Predict who will earn a badge over the next 90 days, then compare the
# probabilities to what happened. This walkthrough uses all users registered
# before the cutoff in rel-stack.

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
# ## Load the full Stack Exchange schema
#
# RelBench downloads and caches the public dataset on first use. Its task
# database includes all seven tables through the scoring date. We keep
# every column so Kurve can infer relationships from the original keys.
# The SDK reads the tables into memory, including the text of posts and edits.
# Allow several GB of free memory and disk space.
#
# Leave `sample_size = None` to score everyone. For a quicker model run,
# try `10_000`. Kurve still checks joins against the full history.

# %%
dataset = relbench.load_dataset("rel-stack")
task = dataset.load_task("user-badge")
cutoff = dataset.test_timestamp
sample_size = None
print("Scoring date", cutoff.date())


def write_stack(folder):
    db = task.get_db(upto_test_timestamp=True)
    for name, table in db.table_dict.items():
        print(f"{name:12} {len(table.df):>10,} rows   {len(table.df.columns):>2} columns")
        table.df.to_parquet(Path(folder) / f"{name}.parquet", index=False)

    return db.table_dict["users"].df[["Id", "CreationDate"]].copy()


# %% [markdown]
# ## Define the outcome
#
# Users enter a snapshot after registration. Only a badge earned in the
# following 90 days makes the outcome positive. A post or comment supplies
# historical context but cannot trigger the label.

# %%
target = {
    "entity": "users.Id",
    "eligible_from": "users.CreationDate",
    "event": "badges.Date",
    "operation": "exists",
    "horizon": "90d",
    "as_of": cutoff.isoformat(),
}

print(target)

# %% [markdown]
# ## Train and score with up to 3,650 days of history
#
# Older posts can still earn badges, even for users with no recent activity.
# Kurve trains on three historical snapshots, evaluates the next 90 days,
# then refits on all labeled rows and scores eligible users at the cutoff.
# Open the compute graph link to review or edit the planned features.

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
    users = write_stack(folder)
    result = kurveclient.predict(
        target, folder, lookback_days=3650, sample_size=sample_size, estimator=estimator
    )

# %% [markdown]
# ## Inspect the compute graph
#
# Follow the schema graph link above to see all inferred relationships.
# The compute graph shows which paths Kurve selected for this target.
# For example, `postLinks` points to posts through both `PostId` and
# `RelatedPostId`. Kurve can leave that table out of the computation
# when there is no single clear path.

# %%
for prefix, source in result.graph["sources"].items():
    print(
        f"{prefix}  {source['parent']}.{source['parent_key']} ← {source['table']}.{source['join']}"
    )
print("Features used by the model", result.features.shape[1])

# %% [markdown]
# ## Check the chronological holdout
#
# Compare the share of users earning a badge at each training cutoff.
# Independently count eligible badge recipients in the validation window
# and check that the label agrees for every user.

# %%
print(result.training.groupby("as_of").outcome.agg(["size", "sum", "mean"]))
horizon = pd.Timedelta(target["horizon"])
start = cutoff - horizon
earned = pd.read_parquet(
    dataset.db_dir / "badges.parquet",
    columns=["UserId"],
    filters=[("Date", ">", start), ("Date", "<", cutoff)],
).UserId
cohort = set(result.prod.Id)
assert set(result.holdout.Id) == cohort.intersection(users.loc[users.CreationDate < start, "Id"])
assert result.holdout.Id.isin(earned).eq(result.holdout.outcome).all()
assert result.validation.Id.isin(earned).eq(result.validation.actual).all()
print("Validation badge recipients", int(result.holdout.outcome.sum()))
print("Holdout metrics", result.metrics)

# %% [markdown]
# ## Inspect production predictions
#
# The production table holds one row per eligible user and has no outcome.
# Rank the users by probability. The prediction column is the model's
# binary decision.

# %%
scores = result.predictions
assert "outcome" not in result.prod
registered = users.loc[users.CreationDate < cutoff, "Id"]
assert scores.Id.is_unique and scores.Id.isin(registered).all()
assert len(scores) == min(sample_size or len(registered), len(registered))
assert scores.Id.equals(result.prod.Id) and scores.as_of.eq(cutoff).all()
assert scores.probability.between(0, 1).all()
print(scores.nlargest(5, "probability").to_string(index=False))

# %% [markdown]
# ## Test the final model on the next 90 days
#
# Read future badges from the original Parquet file only for evaluation.
# Kurve excludes both endpoints of the label window. Badges are rare, so
# compare average precision with the fraction of users who earned one.

# %%
future = pd.read_parquet(
    dataset.db_dir / "badges.parquet",
    columns=["UserId"],
    filters=[("Date", ">", cutoff), ("Date", "<", cutoff + horizon)],
)
actual = scores.Id.isin(future.UserId).astype(int)
test_metrics = {
    "users": len(scores),
    "positives": int(actual.sum()),
    "positive_rate": actual.mean(),
    "roc_auc": roc_auc_score(actual, scores.probability),
    "average_precision": average_precision_score(actual, scores.probability),
    "log_loss": log_loss(actual, scores.probability),
}
print("Future badge outcomes")
print(pd.Series(test_metrics).round(4).to_string())

# %% [markdown]
# ## Compare with RelBench on the official user-badge test rows
#
# [Robinson et al., RelBench, Table 6](https://arxiv.org/pdf/2407.20060#page=17)
# reports test ROC AUC of **0.6343** for LightGBM and **0.8886** for relational
# deep learning (RDL), averaged over five runs. Higher is better.
#
# We trained on 90-day windows. RelBench uses 91 days and includes the final
# instant. Score our probabilities again in the official test order using
# RelBench's own labels. This compares one model with the paper's averages.

# %%
test = task.get_table("test").df
assert test[task.time_col].eq(cutoff).all()
aligned = scores.set_index("Id", verify_integrity=True).probability.reindex(test[task.entity_col])
if sample_size is None:
    assert len(scores) == len(test) and aligned.notna().all()
if aligned.isna().any():
    print("Run with sample_size = None to score the complete RelBench test set.")
else:
    official_auc = task.evaluate(aligned.to_numpy())["roc_auc"]
    print(f"RelBench user-badge test ROC AUC on {len(test):,} users")
    print(f"Kurve + CatBoost {official_auc:.4f}    LightGBM 0.6343    RDL 0.8886")
