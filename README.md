# kurveclient

Define the prediction target in Python or YAML and point Kurve at a local directory of CSV and Parquet files. Install the client with Python 3.10 or newer.

```bash
python -m pip install --upgrade kurveclient
```

```text
                 Raw relational data

                     customers
                    /    |    \
               orders    |    sessions
                /        |
          order_items    +--- support_tickets
              |          |
           products   subscriptions
                         |
                      payments

                         |
                         v
              +----------------------+
              |        Kurve         |
              |                      |
              |  Schema inference    |
              |  Graph traversal     |
              |  Temporal windows    |
              |  Feature generation  |
              |  Validation & search |
              +----------------------+
                         |
                         v

             Point-in-time feature matrix

             +-------------------------+
             | id | f1 | f2 | ... | fN |
             |----+----+----+-----+----|
             | 01 |  3 | .7 | ... | 12 |
             | 02 | 12 | .2 | ... |  0 |
             | 03 |  0 | .9 | ... |  4 |
             +-------------------------+

                         |
                         v
              Any downstream learner
              CatBoost / TabPFN / TabICL
                         |
                         v
                     Predictions
```

[**Open Orders in Google Colab**](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/demo.ipynb) · [All example notebooks](https://github.com/kurveai/kurveclient/blob/main/examples/README.md)

**[Try the examples](https://github.com/kurveai/kurveclient/blob/main/examples/README.md)** in Jupyter, Google Colab or a terminal. Start with generated orders and revenue or predict Olist seller churn with [local CatBoost](https://github.com/kurveai/kurveclient/blob/main/examples/olist_seller_churn.ipynb) or [TabICL on Modal](https://github.com/kurveai/kurveclient/blob/main/examples/olist_seller_churn_tabicl.ipynb). Compare [CatBoost, TabPFN and TabICL](https://github.com/kurveai/kurveclient/blob/main/examples/relbench_stack_learners.ipynb) on one set of Kurve features. The RelBench notebooks also cover [Stack badges](https://github.com/kurveai/kurveclient/blob/main/examples/relbench_stack.ipynb), [engagement](https://github.com/kurveai/kurveclient/blob/main/examples/relbench_stack_engagement.ipynb), [upvotes](https://github.com/kurveai/kurveclient/blob/main/examples/relbench_stack_votes.ipynb) and [Avito visits and clicks](https://github.com/kurveai/kurveclient/blob/main/examples/relbench_avito_tasks.ipynb), with paper baselines alongside local test scores. The [Modal example](https://github.com/kurveai/kurveclient/blob/main/examples/modal_tfm.ipynb) compares local CatBoost with hosted TabICL and KumoTabular.

```python
import kurveclient

kurveclient.login()
target = {
    "entity": "customers.id",
    "event": "orders.placed_at",
    "operation": "exists",
    "horizon": "30d",
}
result = kurveclient.predict(target, "./data")
print(result.predictions.head())
print(result.metrics)
kurveclient.show_graph(result)
```

## How the Python client works

The diagram shows the default local workflow. [Hosted tabular models](#opt-into-hosted-tabular-models) are optional and share derived data.

![Python sends schema metadata, the target definition and aggregate join counts to Kurve. Kurve returns candidate joins and the saved compute plan. Local Python builds datasets with DuckDB, trains and scores.](https://raw.githubusercontent.com/kurveai/kurveclient/main/assets/kurveclient-workflow.png)

`predict(target, directory)` runs the full workflow after sign-in. Kurve looks for a compatible private schema, prioritizes reviewed keys, and infers relationships if no single match is available. The client checks joins against the files and syncs the compute graph for the target. It builds historical snapshots, trains locally, evaluates the next window, refits using all labeled rows, builds the unlabeled `_prod` table and calls the final model's `predict()`. Progress and holdout metrics appear in the terminal or notebook. Use `verbose=False` to silence progress.

For a live extract complete through now, omit `as_of` or use `"now"` with `predict()`. The client captures one UTC cutoff before reading the files. **For historical or delayed extracts, set `as_of` to the last complete data boundary.** The client uses that boundary for all historical windows and production scoring. Using today's date with stale data can create false negative labels.

| Result | Contents |
| --- | --- |
| `result.training` and `result.holdout` | Raw labeled tables for the initial fit and evaluation |
| `result.prod` | Raw production table with entity keys, cutoff and graph features |
| `result.data.feature_columns` | Ordered graph feature names shared by those tables |
| `result.validation` and `result.metrics` | Held-out outcomes, scores and evaluation metrics before the refit |
| `result.features` | Encoded production inputs used by the final model |
| `result.predictions` | Entity, cutoff, predicted class or number, and probability for binary targets |
| `result.model` and `result.graph` | Local estimator or hosted model client and the graph revision used for the run |

Both `predict()` and `prepare()` use all eligible entities by default. For a quick trial, use `kurveclient.predict(target, "./data", sample_size=10_000)`. A positive integer caps the number of entities. The client selects a reproducible set of IDs eligible at the scoring cutoff, keeps their related rows, and uses that set across training, holdout and scoring. Historical eligibility and graph filters still apply at each cutoff. The client reads and validates all input tables before sampling. Omit `sample_size` or set it to `None` for the full run.

The datasets stay in memory. For example, save the production table locally with `result.prod.to_parquet("customers_prod.parquet", index=False)`. Keep exports outside the input directory.

The default server is `https://demo.kurve.ai`. To use another Kurve deployment, set `KURVE_API_ENDPOINT` before importing the package. Hosted prediction requires a server with the Python client planning routes. Desktop sign-in uses a temporary listener at `127.0.0.1:9843` and saves credentials per server under `~/.kurve`.

In **Google Colab**, choose **Runtime → Run all**. `kurveclient.login()` displays a link and a short code. Open the link, sign in and enter your code within ten minutes. Approve only a session you started and trust. The remote Python session keeps its access token in memory for up to eight hours. Data preparation and model fitting run in the Colab runtime. In another remote notebook or headless terminal, call `kurveclient.login(device=True)` to request the same flow. Use `device=False` for desktop sign-in.

If you reset a local database, `kurveclient.login()` asks you to sign in again when the saved user is missing. Use `kurveclient.login(force=True)` to open browser sign-in explicitly. This only affects the selected server.

## Opt into hosted tabular models

[**Open the hosted comparison in Colab**](https://colab.research.google.com/github/kurveai/kurveclient/blob/main/examples/modal_tfm.ipynb) to compare CatBoost, TabICL and KumoTabular on 180 synthetic customers. Running both hosted models makes four billable requests through demo.kurve.ai and requires a Kurve account with hosted inference enabled.

By default, `predict()` fits a local random forest. If your Kurve administrator has
enabled hosted inference, choose TabICL or Kumo Tabular explicitly. Both support
binary classification (`exists`) and regression (`count` or `sum`).

**Data sharing changes with this option.** Python sends numeric feature matrices
and historical labels to your Kurve server, which forwards them to Modal.
These values can be sensitive. The model request omits entity IDs, the index,
feature names, cutoff columns and local file paths. The usual graph planning
request still includes schema metadata. Use only data you can share with both
services. You need a Kurve login and no Modal credentials.

```python
# After login, using the target and directory from the example above.
result = kurveclient.predict(target, "./data", hosted_tfm="tabicl")
print(result.metrics)
print(result.predictions.head())
```

Use `hosted_tfm="kumo"` for Kumo Tabular. Omit the option for local execution.
Hosted inference cannot be combined with `offline=True` or a custom `estimator`.
Each run normally makes two model calls. The first uses the training context
to score the chronological holdout. The second adds the holdout labels to the
context and scores the production rows. Metrics and ID mapping stay local.

`result.model` retains the labeled context in memory. Calling its `predict()`
or classification `predict_proba()` again sends the context and new query rows
through Kurve again and can incur additional charges. Pass the same encoded
feature columns in training order. No pretrained weights are downloaded.
The client checks server limits and fails explicitly on oversized requests.
Use a smaller `sample_size` or reduce the feature set to fit.

## Inspect the joins

`kurveclient.show_graph(result)` shows the paths Kurve selected for this prediction, including intermediate joins, event times, lookups and the label source. It works with the output of `predict()`, `prepare()` or the saved `.graph` dictionary. For all inferred relationships, pass the result of `infer_schema()` instead.

```text
customers.id  [entity]
|-- orders [r0, history on placed_at, label source]
|   customers.id = orders.customer_id
`-- sessions [r1, history on started_at]
    customers.id = sessions.customer_id
```

Jupyter displays links to the saved compute graph and schema. The terminal prints their URLs. These links require access to the original workspace. Running an example with your own account gives you your own links. The preview reads local graph metadata and makes no additional requests.

```python
with open("joins.txt", "w", encoding="utf-8") as output:
    kurveclient.show_graph(result, file=output)
```

## Explore a directory before choosing a target

After signing in, run schema inference on a directory of CSV or Parquet files. Python prints a review link and opens **Confirm primary keys** in Kurve. Sign in to the same account in your browser if prompted. Keep Python running, review each suggestion and click **Confirm & continue**. Choose **None** for a table without a unique single-column key. Use `open_browser=False` to print the link without opening a tab.

```python
import webbrowser

schema = kurveclient.infer_schema("./data")
print(len(schema.tables), len(schema.relationships))
kurveclient.show_graph(schema)
webbrowser.open(schema.schema_graph_url)
```

Kurve receives table and column names, types, names of unique non-null columns and aggregate key checks. After review, Kurve proposes joins on the server, including role names such as `Posts.OwnerUserId` referencing `Users.Id`. DuckDB checks them locally and Kurve selects the relationships. Nullable foreign keys qualify when at least one value is present and every populated value matches. Your directory path, sample values and files stay on your machine. Kurve saves a private schema graph with all tables and verified relationships, including multiple parents. No prediction target, compute graph or model training is involved.

The client waits up to 15 minutes for review. Rerun the same call to resume an unfinished review. You can also cancel the build from Home. Each new build has a `schema.build_id`. Unchanged keys and relationships reuse the previous graph.

## Define a target

The [order example](https://github.com/kurveai/kurveclient/blob/main/examples/order.yaml) predicts whether each customer will place an order in the next 30 days. The same target works as a dictionary.

```python
target = {
    "entity": "customers.id",
    "event": "orders.placed_at",
    "operation": "exists",
    "horizon": "30d",
    "as_of": "2026-12-01",
}
result = kurveclient.predict(target, "./data")
```

- Use one file per table. For example, `customers.csv` contains a unique `id` and `created_at`, and `orders.parquet` contains `customer_id` and `placed_at`. Mixed formats work. Use unique table names made of letters, digits and underscores, starting with a letter or underscore.
- Choose `exists` for a probability, `count` for event volume or `sum` with a numeric field such as `value: orders.amount` for a future total. See [spend.yaml](https://github.com/kurveai/kurveclient/blob/main/examples/spend.yaml).
- Use whole days or hours for the horizon. The `as_of` timestamp is both the scoring time and the point through which you have complete data. All timestamps use UTC.
- The entity creation column defaults to one of `created_at`, `signup_at`, `signed_up_at` or `registered_at`. Specify `eligible_from` if needed. Use `via` (for example, `orders.buyer_id`) to resolve an ambiguous direct foreign key. Optional `where` equality filters apply to label rows only.

## Prepare a dataset before fitting a model

Use `prepare` with the same target and directory as `predict`. If you already ran `infer_schema`, pass the resulting graph ID to use its confirmed keys and existing relationships. Kurve checks the local tables and types against that private graph and revalidates the joins. Omit `schema_graph_id` for automatic planning.

```python
data = kurveclient.prepare(target, "./data", schema_graph_id=schema.graph_id)
X = data.training[data.feature_columns]
y = data.training["outcome"]
X_validation = data.validation[data.feature_columns]
y_validation = data.validation["outcome"]
X_scoring = data.scoring[data.feature_columns]
kurveclient.show_graph(data)
```

The training table stacks three historical cutoffs. Validation uses the next cutoff. Scoring contains one row per eligible entity at `as_of` and has no `outcome` column. Each table includes the entity key and cutoff for reference. No estimator runs during preparation.

`prepare()` keeps every generated feature under its SQL name, including text, timestamps, constant columns and entirely missing columns. Missing feature values stay missing. Unmatched event labels become zero. The same ordered `feature_columns` list applies to all three tables and excludes the entity key, cutoff and outcome.

Pass `drop_constant=True` to omit features with only one distinct value across the training rows. Missing counts as a distinct value. Validation and scoring never influence this choice.

For an entity table without a creation date, set `"eligible_from": "first_event"` in the target. This includes each entity only after the first timestamp in the linked event table, before applying any label filter. For example, an inventory item becomes eligible after any status update, even when the outcome counts only returns. The entity filter can use the derived column `__kurve_first_event` in the operation editor.

To use the same compute graph after editing it, pass `compute_graph_id=data.graph["workspace"]["compute_graph_id"]` instead of `schema_graph_id` to either `prepare` or `predict`. Continue passing the original target and local directory.

## View and rerun a saved graph

By default, hosted prediction saves a private metadata source, schema graph and compute graph under **Home** when planning finishes. Open the compute graph and select a table, then **Edit operations**. The **Managed by Kurve** rows contain the generated feature expressions, label calculation and time filters. Edit individual rows and choose **Save Changes**. **Reset to generated** restores the original expressions when saved. The schema and join structure stay fixed. A saved definition can exist even if training on your machine fails.

```python
workspace = result.graph["workspace"]
print(workspace["home_url"])
print(workspace["schema_graph_url"])
print(workspace["compute_graph_url"])

replay = kurveclient.predict("examples/order.yaml", "./data",
                             compute_graph_id=workspace["compute_graph_id"])
```

Every saved run fetches the current SQL operations with your login before executing. This includes a regular call that matches an existing graph. The client stops if synchronization fails. Check `result.graph["revision"]` and `result.graph["operations"]` to see which version ran. Use matching server and client builds.

For example, double a count by changing `count(id) AS r0_id_count` to `2 * count(id) AS r0_id_count` in the orders reduction. Keep the alias when another operation uses the column. Use one DuckDB expression per row and keep the label alias `outcome`. Use `$cut` for the current cutoff. The client accepts a restricted set of numeric, date, aggregation and filter expressions. It enforces the history and label windows before applying saved SQL. Keep sensitive values in your local target. Text entered in the web editor is stored on the server.

You can rerun `prepare()` or `predict()` without copying an ID. Kurve matches the table names, columns and inferred types in your account, even when the files move or the scoring date changes. It prefers reviewed schema graphs. Python rechecks the joins against the current data. The same entity, eligibility rule, event, operation, value column, horizon, filter, lookback and compatible joins reuse the saved compute graph. Home groups matching Python sources and keeps links to earlier versions under **Other saved graphs**.

To replay a specific version, pass `compute_graph_id` with the original target and data directory. Omit `lookback_days` to use its saved window. For a target with `where`, the client uses a private key in `~/.kurve` to generate a filter ID for this server. Kurve can distinguish filters without receiving their values. A new machine or a missing key can create a separate filtered task. For a graph saved before filter IDs, use its explicit ID and the original filter to replay it.

For one-off hosted inference without saved graphs, use `kurveclient.predict(target, "./data", save_graphs=False)`. Use `offline=True` to skip network access entirely.

## What runs where

New hosted runs use authenticated planning and a separate fetch for saved operations. No tunnel or sharing tab is needed.

1. Python infers types locally using up to 100 rows per column. It sends Kurve table and column names, coarse types, the target structure and the lookback. Saved plans record whether a label filter is present and its opaque ID when supplied. Use a directory containing only the tables you want profiled.
2. Kurve proposes at most 128 key comparisons. DuckDB checks them across the local tables. The client returns counts of rows, non-null values, distinct keys and matches with a five-minute session token. Kurve uses the same table paths as the compute editor. Its GraphReduce engine compiles the selected graph on empty, typed DuckDB tables using the base feature family. Operations are independent of the scoring date and use `$cut` at execution.
3. Python fetches saved operations and executes the validated expressions and joins in local DuckDB from the leaves back to the entity. With `save_graphs=False`, the server returns the compiled operations directly.

Names and aggregate counts can be sensitive. With the default learner, raw rows, directory paths, filter values, the scoring date, fitted models and predictions stay local. Opting into a hosted model sends encoded rows and historical labels for inference. The client accepts only structured comparisons and a fixed set of plan operations. If inference fails, the client stops without falling back to uploads.

The hosted planner supports paths through timed tables, for example `customers.id ← orders.customer_id` followed by `orders.id ← returns.order_id` for a `returns.returned_at` target. Each parent key must be unique and non-null. Every event on the path to the prediction target must have a matching parent. For other timed features, Kurve skips rows with missing parent keys, such as posts without an owner. Every populated key must match a parent, and at least one key must be populated. Events must occur at or after their intermediate parent. Static lookups can also travel from a foreign key to a unique primary key. These are left joins, so a missing foreign key keeps the original row. A populated key must match. A static table is assumed to contain attributes valid at all historical cutoffs. Exclude mutable attributes whose history is unavailable. Undated collections and versioned lookups are omitted when a safe route is unavailable. Check the selected joins in `result.graph`, especially when different IDs share a range. Ambiguous direct joins can be specified with `via`. Use historical measures whose values were available at the event timestamp.

The client executes the plan directly in DuckDB. It holds the input tables in memory, validates the joins on all rows, and builds features and labels locally. For a cutoff t, eligible entities were created before t. Feature events fall strictly inside (t − lookback, t) and labels inside (t, t + horizon). The default lookback is 90 days. Supply four complete horizons plus earlier activity. The first three snapshots train the model, the fourth validates it, and all four train the final model. A random forest is the default. Supply a cloneable scikit-learn estimator through `estimator=` to change it.

`result.graph` describes the plan, skipped tables and cutoffs. For `r0_amount_sum`, `r0` names a source in `result.graph["sources"]`. For model fitting, `predict()` converts timestamps to ages in seconds and text to its frequency in the eligible population at each cutoff. It replaces missing and infinite inputs with zero, then drops inputs that are constant across the training rows. It uses those same model columns for validation and scoring.

Version 3 plans support this workflow for both `prepare` and `predict`. Existing compute graph IDs keep their original operations. To build a new plan on a reviewed schema, pass `schema_graph_id` instead of an older `compute_graph_id`.

`result.features` holds scoring features indexed by entity. `result.validation` contains held-out outcomes and scores. `result.model` is the fitted local estimator or a client for the selected hosted model.

To test the hosted workflow with synthetic data, install the client and run this from the [repository root](https://github.com/kurveai/kurveclient).

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from examples.demo import generate
import kurveclient

kurveclient.login()
with TemporaryDirectory() as folder:
    generate(Path(folder))
    result = kurveclient.predict("examples/order.yaml", folder)
    print(result.graph["sources"], result.metrics)
```

Run `python examples/demo.py` to try the same workflow. For isolated tests, pass `offline=True` explicitly to use local naming conventions and skip server requests.

## Existing source registration

The separate `map_local_source` workflow sends the directory path and raw samples to the server for storage. Use it to register a source explicitly.

```python
from kurveclient.interaction import map_local_source

map_local_source("/path/to/csvs", "csv")
```

The older `autofe_local_source` helper requires `python -m pip install "kurveclient[graphreduce]"`. For Spark helpers, install the `spark` extra with `python -m pip install "kurveclient[spark]"`.
