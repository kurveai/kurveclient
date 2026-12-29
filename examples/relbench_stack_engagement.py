# %% [markdown]
# # Who will contribute to Stack Exchange again?
#
# Predict whether someone who has already participated will post, comment
# or vote in the next 91 days. The RelBench task is `rel-stack / user-engagement`.
#
# [Robinson et al., RelBench, Table 6](https://arxiv.org/pdf/2407.20060#page=17)
# reports mean test ROC AUC over five runs. Higher is better.
#
# | LightGBM | Relational deep learning (RDL) |
# | ---: | ---: |
# | 0.6339 | 0.9059 |

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import relbench
from catboost import CatBoostClassifier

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
task = dataset.load_task("user-engagement")
cutoff = dataset.test_timestamp
sample_size = None
print("Scoring date", cutoff.date())


def write_stack(folder):
    db = task.get_db(upto_test_timestamp=True)
    for name, table in db.table_dict.items():
        print(f"{name:12} {len(table.df):>10,} rows   {len(table.df.columns):>2} columns")
        table.df.to_parquet(Path(folder) / f"{name}.parquet", index=False)

    activity = contributions(db)
    activity.to_parquet(Path(folder) / "activity.parquet", index=False)
    return activity


# %% [markdown]
# ## Define a contribution
#
# The target uses one timestamp column. Combine posts, comments and votes in
# an extra `activity` table, keeping all three originals for separate features.
# A post counts for its author. A comment or vote counts for the user who
# made it. Exclude anonymous events and the community account (−1).
# Badges and edits provide history but never count as contributions.


# %%
def contributions(db):
    events = []
    for name, owner in [("posts", "OwnerUserId"), ("comments", "UserId"), ("votes", "UserId")]:
        frame = db.table_dict[name].df
        known = frame[owner].notna() & frame[owner].ne(-1)
        events.append(frame.loc[known, [owner, "CreationDate"]].rename(columns={owner: "UserId"}))
    return pd.concat(events, ignore_index=True)


# %% [markdown]
# ## Predict contributions
#
# A user becomes eligible after their first contribution. Kurve builds
# three training snapshots and one holdout, then refits CatBoost for the
# full scoring population. Each snapshot can use up to 3,650 days of history.

# %%
target = {
    "entity": "users.Id",
    "eligible_from": "first_event",
    "event": "activity.CreationDate",
    "operation": "exists",
    "horizon": f"{task.timedelta.days}d",
    "as_of": cutoff.isoformat(),
}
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
    activity = write_stack(folder)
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
# ## Check eligibility and holdout labels
#
# Compare the holdout labels with the contributions in the last complete
# window. Confirm that each scored user contributed before the scoring date.

# %%
scores = result.predictions
start = cutoff - task.timedelta
first = activity.groupby("UserId").CreationDate.min()
eligible = first.index[first < cutoff]
assert scores.Id.is_unique and scores.Id.isin(eligible).all()
assert len(scores) == min(sample_size or len(eligible), len(eligible))
assert set(result.holdout.Id) == set(scores.Id).intersection(first.index[first < start])
window = activity.CreationDate.between(start, cutoff, inclusive="neither")
contributors = activity.loc[window, "UserId"]
assert result.holdout.Id.isin(contributors).eq(result.holdout.outcome).all()
assert "outcome" not in result.prod
assert scores.as_of.eq(cutoff).all() and scores.probability.between(0, 1).all()
print("Holdout metrics", result.metrics)
print(scores.nlargest(5, "probability").to_string(index=False))

# %% [markdown]
# ## Evaluate the official test rows
#
# Match users by ID and score in the test table's order. RelBench includes
# the horizon endpoint. Kurve's own training windows exclude it. The paper's
# scores are reference values for the test set, separate from the holdout above.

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
    print(f"RelBench user-engagement test ROC AUC on {len(test):,} users")
    print(f"Kurve + CatBoost {official_auc:.4f}    LightGBM 0.6339    RDL 0.9059")
