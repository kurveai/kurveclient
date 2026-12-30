# %% [markdown]
# # How many upvotes will each question receive?
#
# Estimate the number of new upvotes over 91 days for each existing
# Stack Exchange question. The RelBench task is `rel-stack / post-votes`.
#
# [Robinson et al., RelBench, Table 7](https://arxiv.org/pdf/2407.20060#page=17)
# reports mean absolute error (MAE) in votes per question, averaged over
# five runs. Lower is better.
#
# | Always predict zero | LightGBM | Relational deep learning (RDL) |
# | ---: | ---: | ---: |
# | 0.068 | 0.068 | 0.065 |

# %%
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import relbench
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

os.environ["KURVE_API_ENDPOINT"] = "https://demo.kurve.ai"
import kurveclient

# A running notebook kernel may have imported the client with a different endpoint.
kurveclient.auth.API_BASE = os.environ["KURVE_API_ENDPOINT"]
kurveclient.login()

# %% [markdown]
# ## Load questions and their history
#
# Restrict posts to questions with a known owner other than the community
# account. Each vote has its own ID. Vote type 2 denotes an upvote.
# Keep comments as a second source of signal. Leave sample_size at None
# for full test coverage.

# %%
dataset = relbench.load_dataset("rel-stack")
task = dataset.load_task("post-votes")
cutoff = dataset.test_timestamp
sample_size = None
questions = pd.read_parquet(
    dataset.db_dir / "posts.parquet",
    columns=["Id", "CreationDate", "OwnerUserId"],
    filters=[("PostTypeId", "=", 1), ("CreationDate", "<", cutoff)],
)
questions = questions.loc[
    questions.OwnerUserId.notna() & questions.OwnerUserId.ne(-1), ["Id", "CreationDate"]
].rename(columns={"Id": "id", "CreationDate": "created_at"})


def history(table, filters):
    frame = pd.read_parquet(
        dataset.db_dir / f"{table}.parquet",
        columns=["Id", "PostId", "CreationDate"],
        filters=[("CreationDate", "<", cutoff), *filters],
    )
    assert frame.Id.is_unique
    return frame.loc[frame.PostId.isin(questions.id), ["PostId", "CreationDate"]].rename(
        columns={"PostId": "question_id", "CreationDate": "created_at"}
    )


tables = {
    "questions": questions,
    "upvotes": history("votes", [("VoteTypeId", "=", 2)]),
    "comments": history("comments", []),
}
print("Scoring date", cutoff.date())
print({name: len(frame) for name, frame in tables.items()})

# %% [markdown]
# ## Predict an event count
#
# Kurve uses the question creation date to determine eligibility. Three
# training snapshots and a holdout precede the final fit. The model learns
# to minimize absolute error because the paper evaluates MAE.

# %%
target = {
    "entity": "questions.id",
    "event": "upvotes.created_at",
    "operation": "count",
    "horizon": f"{task.timedelta.days}d",
    "as_of": cutoff.isoformat(),
}
estimator = CatBoostRegressor(
    loss_function="MAE",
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
        target, folder, lookback_days=3650, sample_size=sample_size, estimator=estimator
    )

kurveclient.show_graph(result)
scores = result.predictions
assert "outcome" not in result.prod and scores.as_of.eq(cutoff).all()
print("Holdout metrics", result.metrics)
print(scores.nlargest(5, "prediction").to_string(index=False))

# %% [markdown]
# ## Measure absolute error on the official questions
#
# After fitting, align predictions by question ID. RelBench includes votes
# at the horizon endpoint while Kurve's training windows exclude them.
# RelBench 3 reports normalized MAE by default. Compute raw MAE explicitly
# to use the same units as the paper. Compare with an all-zero forecast
# because many questions receive no new votes.

# %%
test = task.get_table("test", mask_input_cols=False).df
assert test[task.time_col].eq(cutoff).all()
aligned = scores.set_index("id", verify_integrity=True).prediction.reindex(test[task.entity_col])
if sample_size is None:
    assert aligned.notna().all()
if aligned.isna().any():
    print("Run with sample_size = None to score the complete RelBench test set.")
else:
    actual = test[task.target_col]
    official_mae = mean_absolute_error(actual, aligned)
    print(f"RelBench post-votes test MAE on {len(test):,} questions")
    print(f"Kurve + CatBoost {official_mae:.5f}    Always zero {actual.abs().mean():.5f}")
    print("Paper mean MAE    LightGBM 0.068    RDL 0.065")
