"""Local, point-in-time prediction for small relational extracts."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ._operations import CONFIG, operation_snapshot
from ._plan import hosted_plan, read_tables, saved_plan
from ._target import offline_plan, target


@dataclass
class PreparedData:
    """Local graph outputs. Only historical splits contain an outcome column."""

    training: pd.DataFrame
    validation: pd.DataFrame
    scoring: pd.DataFrame
    feature_columns: list[str]
    entity_column: str
    graph: dict
    target: dict

    def __repr__(self):
        return (
            f"PreparedData(entity={self.target['entity']!r}, training={len(self.training)}, "
            f"validation={len(self.validation)}, scoring={len(self.scoring)}, "
            f"features={len(self.feature_columns)})"
        )


@dataclass
class _History:
    """Keep one plan and one set of local inputs until the production step."""

    training: pd.DataFrame
    validation: pd.DataFrame
    feature_columns: list[str]
    entity_column: str
    graph: dict
    target: dict
    build_prod: Callable[[], pd.DataFrame]

    def materialize(self):
        return PreparedData(
            training=self.training,
            validation=self.validation,
            scoring=self.build_prod(),
            feature_columns=self.feature_columns,
            entity_column=self.entity_column,
            graph=self.graph,
            target=self.target,
        )


@dataclass
class Prediction:
    predictions: pd.DataFrame
    metrics: dict
    graph: dict
    target: dict
    features: pd.DataFrame
    model: Any
    validation: pd.DataFrame
    data: PreparedData

    @property
    def prod(self):
        """The raw, unlabeled production table, before model encoding."""
        return self.data.scoring

    @property
    def training(self):
        return self.data.training

    @property
    def holdout(self):
        return self.data.validation

    def __repr__(self):
        return (
            f"Prediction(entity={self.target['entity']!r}, "
            f"operation={self.target['operation']!r}, "
            f"rows={len(self.predictions)}, features={self.features.shape[1]})"
        )


def _time(s):
    if s.isna().any() or pd.api.types.is_numeric_dtype(s):
        raise ValueError("Event and enrollment times must be complete ISO timestamps.")
    out = pd.to_datetime(s, utc=True, format="ISO8601", errors="raise").dt.tz_localize(None)
    if out.isna().any():
        raise ValueError("Missing timestamp.")
    return out.astype("datetime64[ns]")


def _prepare(t, tables, plan):
    import numpy as np

    root, pk = plan.entity.split(".")
    start = plan.eligible_from
    ids = tables[root][pk]
    event = plan.label.event.split(".")[0]
    sources = {}
    for source in plan.sources:
        if not source.reduce:
            continue
        name, fk, clock = source.table, source.join, source.clock
        df = tables[name]
        ancestor = source.parent or root
        key = source.parent_key or pk
        keys = tables[ancestor][key]
        if keys.isna().any() or not keys.is_unique:
            raise ValueError(f"{ancestor}.{key} must be unique and non-null.")
        missing = df[fk].isna()
        if (missing.any() and (plan.version != 3 or name == event)) or not (
            missing | df[fk].isin(keys)
        ).all():
            raise ValueError(f"{name}.{fk} contains missing or unknown parent keys.")
        rel = pd.DataFrame({"fk": df[fk], "ts": _time(df[clock])})
        if ancestor != root and ancestor in sources:
            # Resolve each event to exactly one root without multiplying rows.
            # A path through a later parent would leak future membership.
            upstream = sources[ancestor].set_index(keys)
            if (rel.ts < df[fk].map(upstream.ts)).any():
                raise ValueError(f"{name} has events earlier than its parent in {ancestor}.")
            rel["fk"] = df[fk].map(upstream.fk)
        for index, column in enumerate(source.measures):
            rel[f"v{index}"] = df[column].astype(float)
        if name == event and t.get("where"):
            match = pd.Series(True, index=rel.index)
            for key, val in t["where"].items():
                col = key.split(".")[1]
                if col not in df:
                    raise ValueError(f"Missing condition column: {key}.")
                match &= df[col].eq(val).fillna(False)
            rel["_match"] = match
        if name == event and t["operation"] == "sum":
            vals = pd.to_numeric(df[t["value"].split(".")[1]], errors="raise")
            if not np.isfinite(vals).all() or vals.isna().any():
                raise ValueError("Sum labels require finite event values.")
            rel["amount"] = vals.astype(float)
        sources[name] = rel
    if t.get("eligible_from") == "first_event":
        # First observation uses all event types, never the label predicate.
        # Entities with no events remain NaT and cannot enter a snapshot.
        enrollment = ids.map(sources[event].groupby("fk").ts.min())
    else:
        enrollment = _time(tables[root][start])
    return pd.DataFrame({"id": ids, "start": enrollment}), sources


def _sample_entities(plan, tables, parent, sources, cutoff, sample_size, report):
    """Select one cohort for all cutoffs, after validating the full graph."""
    eligible = parent.loc[parent.start < cutoff, "id"]
    if report:
        report(
            f"Sampling {min(sample_size, len(eligible)):,} of {len(eligible):,} eligible "
            "entities with their full histories."
        )
    if len(eligible) <= sample_size:
        return parent
    # Stable across input row order. Never use outcomes to choose the cohort.
    selected = eligible.sort_values().sample(n=sample_size, random_state=42)
    root, pk = plan.entity.split(".")
    parent = parent.loc[parent.id.isin(selected)]
    tables[root] = tables[root].loc[parent.index]
    # Plans list parents first. Follow each edge, including shared static lookups.
    for link in plan.sources:
        keys = tables[link.parent or root][link.parent_key or pk]
        rows = tables[link.table]
        keep = rows[link.join].isin(keys)
        tables[link.table] = rows.loc[keep]
        if link.reduce:
            sources[link.table] = sources[link.table].loc[keep]
    return parent


def _labels(con, t, df, cut, ids):
    """Aggregate the complete future window separately from the feature inputs."""
    end = cut + pd.Timedelta(t["horizon"])
    if end > t["as_of"]:
        raise ValueError("Label window is not fully observed.")
    selected = (df.ts > cut) & (df.ts < end)
    if "_match" in df:
        selected &= df["_match"]
    con.register("labels", df.loc[selected])
    aggregate = "sum(amount)" if t["operation"] == "sum" else "count(*)"
    totals = con.sql(f"SELECT fk, {aggregate} AS outcome FROM labels GROUP BY fk").df()
    outcome = ids.map(totals.set_index("fk")["outcome"]).fillna(0)
    if t["operation"] == "exists":
        return (outcome > 0).astype(int)
    return outcome.astype(float)


def _reduce_events(con, visible, cut, periods, n_measures):
    """Execute the plan's base aggregates using local, fixed DuckDB columns."""
    con.register("events", visible)
    expressions = ["count(*) AS id_count"]
    values = [f"v{i}" for i in range(n_measures)]
    if "amount" in visible:
        values.append("amount")
    for value in values:
        expressions.extend(f"{op}({value}) AS {value}_{op}" for op in ("avg", "sum", "min", "max"))
    expressions.extend(
        [
            "date_diff('second', min(ts), $cut) AS observed_history_seconds",
            "id_count / (observed_history_seconds / 86400.0 + 1) AS events_per_observed_day",
            "date_diff('second', max(ts), $cut) AS seconds_since_last",
        ]
    )
    # Periods are bounded integers in the validated plan. Table and column
    # names from files or the server never become SQL.
    for days in periods:
        expressions.append(
            f"count(*) FILTER (WHERE ts >= $cut - INTERVAL '{days} days') AS num_events_{days}d"
        )
    for short, long in zip(periods, periods[1:]):
        expressions.append(
            f"num_events_{short}d / nullif(num_events_{long}d, 0) AS d{short}v{long}_change"
        )
    query = f"SELECT fk, {', '.join(expressions)} FROM events GROUP BY fk"
    return con.execute(query, {"cut": cut}).df().set_index("fk")


def _snapshot(t, parent, sources, cut, plan, training, tables=None):
    import duckdb

    if cut > t["as_of"]:
        raise ValueError("Cutoff is beyond the verified data boundary.")
    if training and cut + pd.Timedelta(plan.label.horizon) > t["as_of"]:
        raise ValueError("Label window is not fully observed.")
    with duckdb.connect(config=CONFIG) as con:
        if plan._queries is not None:
            ids, features, y = operation_snapshot(
                con, plan, tables, parent, sources, cut, training
            )
        else:
            ids = parent.loc[parent.start < cut, "id"].sort_values().reset_index(drop=True)
            if ids.empty:
                raise ValueError(f"No eligible entities at {cut}. Supply more history.")
            start = cut - pd.Timedelta(days=plan.lookback_days)
            features = []
            for i, source in enumerate(plan.sources):
                df = sources[source.table]
                visible = df.loc[(df.ts < cut) & (df.ts > start)]
                # An empty history still defines columns for this source.
                block = _reduce_events(con, visible, cut, plan.ts_periods, len(source.measures))
                features.append(block.reindex(ids).add_prefix(f"r{i}_"))
            y = None
            if training:
                event = plan.label.event.split(".")[0]
                y = _labels(con, t, sources[event], cut, ids)
        if not features:
            raise ValueError(f"No historical events at {cut}. Check coverage or lookback.")
        # Preserve GraphReduce's reverse traversal order for fitted estimators.
        X = pd.concat(features[::-1], axis=1).reset_index(drop=True)
        return ids, X, y


def prepare(
    Y,
    path_to_data,
    *,
    as_of=None,
    offline=False,
    save_graphs=True,
    compute_graph_id=None,
    schema_graph_id=None,
    lookback_days=None,
    sample_size=None,
    drop_constant=False,
):
    """Build features, historical outcomes and an unlabeled scoring set without fitting.

    Pass schema_graph_id from infer_schema to reuse its confirmed joins. Set
    eligible_from to "first_event" for entities observed through an event log.
    feature_columns lists all graph outputs except the entity key, cutoff and
    outcome. Values retain their SQL types and nulls. Set drop_constant=True
    to omit features with only one value across training, counting null as a value.
    By default use all eligible entities. Pass sample_size to limit every split
    to one reproducible cohort while retaining all of its related events.
    """
    t = target(Y, as_of)
    history = _history(
        t,
        path_to_data,
        offline=offline,
        save_graphs=save_graphs,
        compute_graph_id=compute_graph_id,
        schema_graph_id=schema_graph_id,
        lookback_days=lookback_days,
        sample_size=sample_size,
        drop_constant=drop_constant,
    )
    return history.materialize()


def _history(
    t,
    path_to_data,
    *,
    offline,
    save_graphs,
    compute_graph_id,
    schema_graph_id,
    lookback_days,
    sample_size,
    drop_constant=False,
    report=None,
):
    if sample_size is not None and (type(sample_size) is not int or sample_size < 1):
        raise ValueError("sample_size must be a positive integer or None.")
    if schema_graph_id is not None and (
        type(schema_graph_id) is not int
        or schema_graph_id <= 0
        or offline
        or compute_graph_id is not None
    ):
        raise ValueError("Use a positive schema_graph_id with hosted planning only.")
    if compute_graph_id is not None:
        if type(compute_graph_id) is not int or compute_graph_id <= 0 or offline:
            raise ValueError("Use a positive compute_graph_id with an authenticated server.")
    elif lookback_days is None:
        lookback_days = 90
    if lookback_days is not None and (
        type(lookback_days) is not int or not 1 <= lookback_days <= 3650
    ):
        raise ValueError("Use 1 to 3650 days for lookback_days.")
    if type(save_graphs) is not bool:
        raise ValueError("save_graphs must be True or False.")
    if type(offline) is not bool:
        raise ValueError("offline must be True or False.")
    if type(drop_constant) is not bool:
        raise ValueError("drop_constant must be True or False.")
    if report:
        report("Reading local CSV and Parquet tables.")
    tables = read_tables(path_to_data)
    if report:
        report(f"Loaded {len(tables)} tables. Prediction cutoff {t['as_of']} UTC.")
    for field in ("entity", "event", "eligible_from", "value", "via"):
        if field == "eligible_from" and t.get(field) == "first_event":
            continue
        if field in t:
            table, col = t[field].split(".")
            if table not in tables or col not in tables[table]:
                raise ValueError(f"Missing column {t[field]}.")
    for path in t.get("where", {}):
        name, col = path.split(".")
        if col not in tables[name]:
            raise ValueError(f"Missing condition column: {path}.")
    root, pk = t["entity"].split(".")
    if t.get("eligible_from") == "first_event" and any(
        c.lower() == "__kurve_first_event" for c in tables[root]
    ):
        raise ValueError("The column __kurve_first_event is reserved for derived eligibility.")
    ids = tables[root][pk]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError(f"{root}.{pk} must be unique and non-null.")
    workspace = None
    if compute_graph_id is not None:
        if report:
            report(f"Syncing saved compute graph #{compute_graph_id} and checking joins.")
        plan, workspace = saved_plan(t, tables, lookback_days, compute_graph_id)
    elif offline:
        if report:
            report("Inferring direct joins and building the compute plan offline.")
        plan = offline_plan(t, tables, lookback_days)
    else:
        if report:
            report("Checking the schema with Kurve.")
        plan, workspace = hosted_plan(
            t,
            tables,
            lookback_days,
            save_graphs=save_graphs,
            schema_graph_id=schema_graph_id,
            report=report,
        )
    if report and workspace:
        report(f"Schema graph #{workspace['graph_id']}  {workspace['schema_graph_url']}")
        report(
            f"Compute graph #{workspace['compute_graph_id']} · revision {plan._revision}  "
            f"{workspace['compute_graph_url']}"
        )
    if report:
        report(f"Preparing local inputs from {len(plan.sources) + 1} tables.")
    parent, sources = _prepare(t, tables, plan)
    if sample_size is not None:
        parent = _sample_entities(plan, tables, parent, sources, t["as_of"], sample_size, report)
    skipped = sorted(set(tables) - {s.table for s in plan.sources} - {root})
    if skipped:
        warnings.warn(
            "Tables outside this compute graph: " + ", ".join(skipped),
            stacklevel=2,
        )
    delta = pd.Timedelta(plan.label.horizon)
    offsets = [*plan.train_offsets, plan.validation_offset, 0]
    times = [t["as_of"] - i * delta for i in offsets]
    n_train = len(plan.train_offsets)
    event = plan.label.event.split(".")[0]
    if not (sources[event].ts < times[0]).any():
        raise ValueError("Need event history before the first historical cutoff.")
    snapshots = []
    for i, cut in enumerate(times[:-1]):
        if report:
            stage = f"training snapshot {i + 1}/{n_train}" if i < n_train else "holdout"
            report(f"Generating {stage} at {cut} UTC.")
        snapshots.append(_snapshot(t, parent, sources, cut, plan, training=True, tables=tables))
    # The same graph defines the output schema even when a join has no matches.
    cols = list(snapshots[0][1].columns)
    if {"as_of", "outcome"}.intersection(cols):
        raise ValueError(
            "Feature aliases as_of and outcome are reserved for the cutoff and label."
        )
    if drop_constant:
        training = pd.concat([x for _, x, _ in snapshots[:n_train]], ignore_index=True)
        cols = list(training.columns[training.nunique(dropna=False) > 1])
    key = t["entity"].split(".")[1]
    if key in ("as_of", "outcome", "actual", "probability", "prediction") or key in cols:
        key = t["entity"]

    def frame(cut, snapshot):
        ids, features, outcome = snapshot
        result = features.reindex(columns=cols)
        result.insert(0, "as_of", cut)
        result.insert(0, key, ids)
        if outcome is not None:
            result["outcome"] = outcome
        return result

    frames = [frame(cut, snapshot) for cut, snapshot in zip(times[:-1], snapshots)]

    def build_prod():
        cut = t["as_of"]
        if report:
            report(f"Generating _prod at {cut} UTC, without labels.")
        return frame(cut, _snapshot(t, parent, sources, cut, plan, training=False, tables=tables))

    graph_info = {
        **plan.model_dump(),
        "sources": {
            f"r{i}": source.model_dump(exclude_unset=True) for i, source in enumerate(plan.sources)
        },
        "skipped": skipped,
        "cutoffs": [c.isoformat() for c in times],
    }
    if workspace:
        graph_info["workspace"] = workspace
    if plan._operations:
        graph_info["revision"] = plan._revision
        graph_info["operations"] = [record.model_dump() for record in plan._operations]
    return _History(
        training=pd.concat(frames[:n_train], ignore_index=True),
        validation=frames[-1],
        build_prod=build_prod,
        feature_columns=cols,
        entity_column=key,
        graph=graph_info,
        target=t,
    )


def _model_features(frame, dtypes):
    """Encode local model inputs using the training schema and each row's cutoff."""
    numeric = {}
    for name, dtype in dtypes.items():
        series = frame[name]
        if pd.api.types.is_datetime64_any_dtype(dtype):
            name += "_age_seconds"
            series = (frame["as_of"] - series).dt.total_seconds()
        elif not pd.api.types.is_numeric_dtype(dtype):
            name += "_frequency"
            # Match the eligible population at each cutoff, without using future rows.
            series = series.groupby(frame["as_of"]).transform(
                lambda group: group.map(group.value_counts(normalize=True))
            )
        if name in numeric:
            raise ValueError("Duplicate feature alias after encoding.")
        numeric[name] = series
    values = pd.DataFrame(numeric, index=frame.index).astype(float)
    return values.replace([float("inf"), float("-inf")], float("nan")).fillna(0)


def predict(
    Y,
    path_to_data,
    *,
    as_of=None,
    offline=False,
    save_graphs=True,
    compute_graph_id=None,
    schema_graph_id=None,
    lookback_days=None,
    sample_size=None,
    estimator=None,
    hosted_tfm=None,
    verbose=True,
):
    """Predict from a target dict or YAML path and a directory of CSV or Parquet.

    Omit as_of to use the current UTC time. An explicit cutoff asserts complete data
    through that time for historical evaluation and production scoring.
    Set verbose=False to suppress progress in the terminal or notebook.
    Planning sends schema metadata and aggregate join statistics. By default
    features and training stay local. Opting into hosted_tfm="tabicl" or "kumo"
    sends encoded feature rows and historical labels through Kurve to Modal for
    holdout and production inference. Hosted planning saves private
    graph definitions by default. Set save_graphs=False for ephemeral planning
    or offline=True for local naming-based joins without a server.
    Every saved run fetches the latest SQL operations before execution.
    Supply compute_graph_id to reuse a saved graph and its lookback. New
    predictions default to 90 days of history.
    Use all eligible entities by default. For a smaller run, sample_size limits
    training, holdout and scoring to the same reproducible set of entity IDs.
    Input files are still read and checked in full.
    """
    from sklearn.base import clone
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score

    from ._tfm import HostedTFM, hosted_estimator

    if type(verbose) is not bool:
        raise ValueError("verbose must be True or False.")

    def report(message):
        if verbose:
            print(f"[kurveclient] {message}", flush=True)

    if isinstance(estimator, HostedTFM):
        raise ValueError("Use hosted_tfm to explicitly request a remote model on each run.")
    if hosted_tfm is not None and (offline or estimator is not None):
        raise ValueError("hosted_tfm cannot be combined with offline=True or estimator.")
    t = target(Y, as_of, default_now=True)
    binary = t["operation"] == "exists"
    if hosted_tfm is not None:
        estimator = hosted_estimator(hosted_tfm, binary)
        report(
            f"Hosted {hosted_tfm} inference sends encoded rows and historical labels "
            "through Kurve to Modal."
        )
    data = _history(
        t,
        path_to_data,
        offline=offline,
        save_graphs=save_graphs,
        compute_graph_id=compute_graph_id,
        schema_graph_id=schema_graph_id,
        lookback_days=lookback_days,
        sample_size=sample_size,
        report=report,
    )
    report(
        f"Prepared {len(data.training):,} training rows, {len(data.validation):,} holdout rows "
        f"and {len(data.feature_columns):,} generated features."
    )
    dtypes = data.training[data.feature_columns].dtypes
    X = _model_features(data.training, dtypes)
    cols = X.columns[X.nunique() > 1]
    if not len(cols):
        raise ValueError("No varying numeric training features.")
    X = X[cols]
    y = data.training["outcome"]
    validation_X = _model_features(data.validation, dtypes)[cols]
    validation_y = data.validation["outcome"]
    validation_ids = data.validation[data.entity_column]
    if binary and y.nunique() != 2:
        raise ValueError("Both label classes are required before the validation cutoff.")
    if estimator is None:
        cls = RandomForestClassifier if binary else RandomForestRegressor
        estimator = cls(n_estimators=80, min_samples_leaf=3, random_state=42, n_jobs=1)

    def score(model, frame):
        if binary:
            return model.predict_proba(frame)[:, list(model.classes_).index(1)]
        return model.predict(frame)

    if hosted_tfm is not None:
        # Check the larger refit context before starting a billed validation call.
        estimator.check_size(len(y) + len(validation_y), len(cols))
        report(f"Preparing {hosted_tfm} context with {len(cols):,} model inputs.")
    else:
        report(f"Training {type(estimator).__name__} with {len(cols):,} model inputs.")
    before = clone(estimator).fit(X, y)
    report("Evaluating on the chronological holdout.")
    pred = score(before, validation_X)
    metrics = {
        "train_snapshots": len(data.graph["train_offsets"]),
        "train_rows": len(y),
        "validation_as_of": data.graph["cutoffs"][-2],
        "validation_rows": len(validation_y),
    }
    if binary:
        metrics.update(
            roc_auc=float(roc_auc_score(validation_y, pred))
            if validation_y.nunique() > 1
            else None,
            log_loss=float(log_loss(validation_y, pred, labels=[0, 1])),
        )
    else:
        metrics["mae"] = float(mean_absolute_error(validation_y, pred))
    if binary:
        auc = "unavailable" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}"
        report(f"Holdout ROC AUC {auc} · log loss {metrics['log_loss']:.4f}")
    else:
        report(f"Holdout MAE {metrics['mae']:.4f}")
    full_X = pd.concat([X, validation_X], ignore_index=True)
    if hosted_tfm is not None:
        report(f"Using all {len(full_X):,} labeled rows as production context.")
    else:
        report(f"Refitting on all {len(full_X):,} labeled rows.")
    final = clone(estimator).fit(full_X, pd.concat([y, validation_y], ignore_index=True))
    del before, full_X, X, validation_X
    data = data.materialize()
    scoring_X = _model_features(data.scoring, dtypes)[cols]
    scoring_ids = data.scoring[data.entity_column]
    key = data.entity_column
    value = "probability" if binary else "prediction"
    val = pd.DataFrame(
        {
            key: validation_ids,
            "as_of": data.validation["as_of"],
            "actual": validation_y,
            value: pred,
        }
    )
    report(f"Predicting on {len(scoring_X):,} _prod rows.")
    if hosted_tfm is not None:
        # One remote call returns both outputs. Never submit the production set twice.
        predictions, probabilities = final._infer(scoring_X)
    else:
        predictions = final.predict(scoring_X)
        probabilities = score(final, scoring_X) if binary else None
    preds = pd.DataFrame(
        {key: scoring_ids, "as_of": data.scoring["as_of"], "prediction": predictions}
    )
    if binary:
        preds["probability"] = probabilities
    features = scoring_X.set_index(preds[key])
    report(f"Done. Generated {len(preds):,} predictions.")
    return Prediction(preds, metrics, data.graph, t, features, final, val, data)
