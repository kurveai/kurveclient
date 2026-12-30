# %% [markdown]
# # Stack badges · CatBoost, TabPFN and TabICL
#
# Which learner best ranks the people who will earn a Stack Exchange badge?
# Build features once with Kurve. Give each learner the same user histories,
# then compare its probabilities on RelBench's **rel-stack / user-badge** test set.
#
# **A full run** reads all seven tables and scores all test users. Allow several GB of memory,
# temporary disk space and time for hundreds of local fits. For a trial, set
# `sample_size = 1_200` below. Kurve still infers relationships from the full tables.
#
# **First run** · The setup cell installs missing learner packages in this kernel.
# [TabPFN-3](https://huggingface.co/Prior-Labs/tabpfn_3) may prompt for separate
# access and acceptance of its model terms. [TabICL](https://huggingface.co/jingang/TabICL)
# downloads its checkpoint from Hugging Face. Both use local inference.

# %%
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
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
# ## Choose the size of the comparison
#
# `sample_size` controls the total number of eligible users. Leave it at `None`
# for a score on the complete test set.
#
# `users_per_fit` controls how much history a single fit can see. Split users
# into fixed random groups so that four snapshots per user give at most
# 4,800 training rows per fit. This stays within [TabPFN's CPU limit](https://pypi.org/project/tabpfn/).
# Every learner fits once per group and scores that group's users. Each historical
# row is used once by each learner, and each user gets one probability per learner.
#
# For one fit per learner, set `users_per_fit = None`. Try this with a small
# `sample_size` first. A single fit on the full history needs substantial GPU memory.

# %%
sample_size = None
users_per_fit = 1_200
seed = 42

# %% [markdown]
# ## Prepare one shared dataset
#
# Keep the same 90-day target and 3,650-day lookback as the
# [Stack badge example](relbench_stack.ipynb). RelBench supplies all original
# columns through the scoring date. Kurve infers the schema and plans the
# compute graph on demo. Python materializes the three frames locally.
# Review the keys in your browser if Kurve prompts you.

# %%
dataset = relbench.load_dataset("rel-stack")
task = dataset.load_task("user-badge")
cutoff = dataset.test_timestamp
target = {
    "entity": "users.Id",
    "eligible_from": "users.CreationDate",
    "event": "badges.Date",
    "operation": "exists",
    "horizon": "90d",
    "as_of": cutoff.isoformat(),
}


def write_stack(folder):
    db = task.get_db(upto_test_timestamp=True)
    for name, table in db.table_dict.items():
        print(f"{name:12} {len(table.df):>10,} rows")
        table.df.to_parquet(Path(folder) / f"{name}.parquet", index=False)


with TemporaryDirectory() as folder:
    write_stack(folder)
    data = kurveclient.prepare(target, folder, lookback_days=3650, sample_size=sample_size)

print(data)
print("Compute graph", data.graph["workspace"]["compute_graph_url"])

# %% [markdown]
# ## Fix the training base
#
# The learner settings below are fixed in advance. Include the validation window
# in the final training base, as Kurve does when refitting for production.
# Every historical label window ends by the test cutoff. The scoring frame
# contains only information available at that cutoff.

# %%
# All four historical snapshots have fully observed labels at the scoring date.
history = pd.concat([data.training, data.validation], ignore_index=True)
scoring = data.scoring.reset_index(drop=True)
assert not history.duplicated(["Id", "as_of"]).any()
assert (history.as_of + pd.Timedelta(target["horizon"]) <= cutoff).all()
assert scoring.as_of.eq(cutoff).all() and scoring.Id.is_unique
assert "outcome" not in scoring
print(history.groupby("as_of").outcome.agg(["size", "sum", "mean"]))
print("Scoring users", len(scoring))

# %% [markdown]
# ## Encode the features once
#
# Use only the feature list returned by Kurve. Convert dates to ages at each
# row's cutoff. If a graph edit adds a text column, map its values to their
# frequency in the training base. Replace missing and infinite values with
# zero for all learners. Keep IDs, cutoffs and the label out of the matrix.


# %%
def encode(frame):
    values = {}
    for column in data.feature_columns:
        series = frame[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            series = (frame.as_of - series).dt.total_seconds()
        elif not pd.api.types.is_numeric_dtype(series):
            # Learn frequencies from labeled history only.
            series = series.map(history[column].value_counts(normalize=True))
        values[column] = series
    matrix = pd.DataFrame(values).astype("float32")
    return matrix.replace([np.inf, -np.inf], np.nan).fillna(0)


X_train = encode(history)
X_test = encode(scoring)
y_train = history.outcome.to_numpy(dtype=np.int64)
assert X_train.columns.equals(X_test.columns)
assert not {"Id", "as_of", "outcome"}.intersection(X_train.columns)
print("Training matrix", X_train.shape, "Test matrix", X_test.shape)

# %% [markdown]
# ## Assign the same users to every learner
#
# Shuffle IDs once with a fixed seed. Keep each user's snapshots together.
# These are independent training groups. A user can contribute historical
# labels and have a later score because the prediction date moves forward.


# %%
def shared_groups():
    # Keep every snapshot of a given user in that user's scoring group.
    if users_per_fit is not None and users_per_fit < 1:
        raise ValueError("Use a positive users_per_fit or None.")
    count = math.ceil(len(scoring) / (users_per_fit or len(scoring)))
    ids = np.random.default_rng(seed).permutation(np.sort(scoring.Id))
    group = pd.Series(np.arange(len(ids)) % count, index=ids)
    train_group = history.Id.map(group)
    test_group = scoring.Id.map(group)
    assert train_group.notna().all() and test_group.notna().all()
    for number in range(count):
        train_rows = np.flatnonzero(train_group == number)
        test_rows = np.flatnonzero(test_group == number)
        if np.unique(y_train[train_rows]).size != 2:
            raise ValueError(
                "Increase sample_size or users_per_fit so every group has both outcomes."
            )
        yield train_rows, test_rows


groups = list(shared_groups())
assert sum(len(train) for train, _ in groups) == len(history)
assert sum(len(test) for _, test in groups) == len(scoring)
print("Fits per learner", len(groups))
print("Largest training group", max(len(train) for train, _ in groups))

# %% [markdown]
# ## Measure fitting and prediction separately
#
# Each learner receives fresh copies of the same rows and labels. Collect positive
# class probabilities in the original scoring order. Times include model creation
# and any first-use weight download. They exclude graph and feature preparation.


# %%
def benchmark(name, make_model):
    probabilities = np.full(len(scoring), np.nan)
    fit_seconds = score_seconds = 0.0
    for i, (train_rows, test_rows) in enumerate(groups, 1):
        train = X_train.iloc[train_rows].to_numpy(copy=True)
        test = X_test.iloc[test_rows].to_numpy(copy=True)
        start = perf_counter()
        model = make_model()
        model.fit(train, y_train[train_rows])
        fitted = perf_counter()
        positive = list(model.classes_).index(1)
        probabilities[test_rows] = model.predict_proba(test)[:, positive]
        fit_seconds += fitted - start
        score_seconds += perf_counter() - fitted
        del model
        if i == 1 or i % 20 == 0 or i == len(groups):
            print(f"{name} · {i}/{len(groups)} groups · {fit_seconds + score_seconds:.1f}s")
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    predictions[name] = probabilities
    timings[name] = {"fit_s": fit_seconds, "predict_s": score_seconds}


predictions = scoring[["Id", "as_of"]].copy()
timings = {}

# %% [markdown]
# ### CatBoost
#
# Fit a new gradient-boosted tree model for each group, with the same tree
# settings as the Stack badge walkthrough.


# %%
def make_catboost():
    return CatBoostClassifier(
        iterations=400,
        depth=6,
        learning_rate=0.08,
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


benchmark("CatBoost", make_catboost)

# %% [markdown]
# ### TabPFN-3
#
# Use the local TabPFN-3 checkpoint and one ensemble member. The model
# conditions on these labeled examples when predicting. Its pretrained
# weights stay fixed.


# %%
def make_tabpfn():
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V3, n_estimators=1, random_state=seed
    )


benchmark("TabPFN", make_tabpfn)

# %% [markdown]
# ### TabICL v2
#
# Use one ensemble member here as well. Full precision avoids an observed
# probability shift under automatic mixed precision on Apple Silicon.


# %%
def make_tabicl():
    from tabicl import TabICLClassifier

    return TabICLClassifier(n_estimators=1, random_state=seed, use_amp=False)


benchmark("TabICL", make_tabicl)

# %% [markdown]
# ## Evaluate on the official test rows
#
# Only now load the test labels. RelBench measures the next 91 days including
# the last instant. Our 90-day training windows exclude their endpoints.
# Align by user ID and verify the cutoff before scoring. On a full run,
# check every ROC AUC against RelBench's own evaluator.

# %%
test = task.get_table("test", mask_input_cols=False).df
assert test[task.time_col].eq(cutoff).all() and test[task.entity_col].is_unique
if sample_size is not None:
    test = test.loc[test[task.entity_col].isin(predictions.Id)]
assert len(predictions) == len(test)
aligned = predictions.set_index("Id", verify_integrity=True).loc[test[task.entity_col]]
actual = test[task.target_col].to_numpy()
if np.unique(actual).size != 2:
    raise ValueError("Increase sample_size to include both outcomes in the test set.")
print(f"Test users {len(actual):,} · badge rate {actual.mean():.2%}")


def evaluate(name):
    probability = aligned[name].to_numpy()
    auc = roc_auc_score(actual, probability)
    if sample_size is None:
        assert np.isclose(auc, task.evaluate(probability)["roc_auc"])
    return {
        "ROC AUC": auc,
        "Avg precision": average_precision_score(actual, probability),
        "Log loss": log_loss(actual, probability),
        **timings[name],
    }


results = pd.DataFrame.from_dict(
    {name: evaluate(name) for name in ("CatBoost", "TabPFN", "TabICL")}, orient="index"
).sort_values("ROC AUC", ascending=False)
results["total_s"] = results.fit_s + results.predict_s
print(results.round(4).to_string())

# %% [markdown]
# ## Read the comparison
#
# Higher ROC AUC means better ranking across all thresholds. Average precision
# focuses on the rare positive class. Compare it to the badge rate, the expected
# precision of a random ranking. Lower log loss rewards well-calibrated probabilities.
# In-context learners do much of their work during prediction, so compare total time.
#
# [Robinson et al., RelBench, Table 6](https://arxiv.org/pdf/2407.20060#page=17)
# reports **0.6343** LightGBM and **0.8886** relational deep learning test ROC AUC
# for user-badge, averaged over five runs. These are context for a full run.
# Training windows, features and the use of separate groups differ here.
# A trial on fewer users does not give an official benchmark score.

# %%
if sample_size is None:
    print("Paper test ROC AUC · LightGBM 0.6343 · relational deep learning 0.8886")
else:
    print("Trial on a subset of users. Set sample_size = None for the official test set.")

print("Best ROC AUC", results["ROC AUC"].idxmax())
print("Best average precision", results["Avg precision"].idxmax())
print("Lowest log loss", results["Log loss"].idxmin())

# %% [markdown]
# ## How much precision do we retain as recall increases?
#
# Higher curves give fewer false positives at the same recall. Each learner's
# column in `predictions` holds probabilities in the original scoring order.
# Keep them with `predictions.to_parquet("badge_probabilities.parquet", index=False)`.


# %%
def plot_precision_recall():
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    styles = {
        "CatBoost": ("#00796b", "-"),
        "TabPFN": ("#5247ba", "--"),
        "TabICL": ("#bf5108", "-."),
    }
    for name, (color, style) in styles.items():
        precision, recall, _ = precision_recall_curve(actual, aligned[name])
        label = f"{name} · AP {results.loc[name, 'Avg precision']:.3f}"
        ax.plot(recall, precision, color=color, label=label, linestyle=style, linewidth=1.6)
    ax.axhline(
        actual.mean(), linestyle=":", color="#687681", label=f"Badge rate {actual.mean():.1%}"
    )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
    ax.set_title(f"Stack Exchange badges · {len(actual):,} users", loc="left")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    plt.show()


if "get_ipython" in globals():
    plot_precision_recall()

# %% [markdown]
# ## Reference run on the full dataset
#
# A local run with Kurve's test server produced 76 features, 938,940 labeled
# rows and 255,360 test users. Of those users, 6,735 earned a badge. The
# comparison used seed 42, 213 groups, CatBoost 1.2.10, tabpfn 10.5.0 and
# tabicl 2.2.1. Each in-context learner used one ensemble member. Scores can
# change with graph edits or package versions.
#
# | Learner | ROC AUC ↑ | Average precision ↑ | Log loss ↓ |
# | --- | ---: | ---: | ---: |
# | TabICL | 0.8454 | 0.2526 | 0.0961 |
# | TabPFN | 0.8418 | 0.2411 | 0.0968 |
# | CatBoost | 0.7936 | 0.1885 | 0.1093 |
#
# **How much does grouping matter?** With all 938,940 rows in a single
# CatBoost fit, ROC AUC rose from 0.7936 to 0.8572. Treat the ranking above
# as a comparison at the chosen group size. To repeat that separate check
# without running the other learners on a larger group, use the existing frames.
#
# ```python
# pooled = make_catboost().fit(X_train.to_numpy(), y_train)
# proba = pooled.predict_proba(X_test.to_numpy())[:, 1]
# ordered = pd.Series(proba, index=scoring.Id).loc[test[task.entity_col]]
# print(roc_auc_score(actual, ordered.to_numpy()))
# ```
