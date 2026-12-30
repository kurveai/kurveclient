import json
import logging
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import duckdb
import pandas as pd
import structlog

import kurveclient as k
from examples.demo import generate
from kurveclient import auth
from kurveclient._plan import Check, _run_checks
from kurveclient._target import offline_plan, target
from kurveclient.prediction import _labels, _prepare, _snapshot

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
Y = dict(
    entity="customers.id",
    event="orders.placed_at",
    operation="exists",
    horizon="30d",
    as_of="2026-12-01",
)
WORKSPACE = {"source_id": 5, "graph_id": 7, "compute_graph_id": 9}
EX = Path(__file__).resolve().parents[1] / "examples"


def _saved_response(plan, filtered=False):
    def record(prefix, method, *expressions):
        return dict(
            node_prefix=prefix,
            method_name=method,
            date_filter_ops=[],
            method_ops=[dict(optype="aggfunc", opval=sql) for sql in expressions],
        )

    operations = [record("entity", "do_filters")]
    for index, source in enumerate(plan["sources"]):
        fields = [
            "count(*) AS id_count",
            f"count(*) FILTER (WHERE {source['clock']} >= $cut - INTERVAL '30 days')"
            " AS num_events_30d",
        ]
        if "amount" in source.get("measures", []):
            fields.append("sum(amount) AS v0_sum")
        operations.append(record(f"r{index}", "do_reduce", *fields))
        if source["table"] == plan["label"]["event"].split(".")[0]:
            label = "sum(amount)" if plan["label"]["operation"] == "sum" else "count(*) > 0"
            operations.append(record(f"r{index}", "do_labels", label + " AS outcome"))
    response = Mock(status_code=200)
    response.json.return_value = dict(
        data=plan, workspace=WORKSPACE, filtered=filtered, operations=operations, revision=1
    )
    return response


class TestPredict(TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)
        generate(self.path)

    def test_predict_runs_production_only_after_fitting_and_reports_progress(self):
        from sklearn.tree import DecisionTreeClassifier

        events = []

        class TrackedClassifier(DecisionTreeClassifier):
            def fit(self, X, y):
                events.append(("fit", len(X)))
                return super().fit(X, y)

            def predict(self, X):
                events.append(("predict", len(X)))
                return super().predict(X)

        def snapshot(*args, **kwargs):
            events.append(("snapshot", kwargs["training"]))
            return _snapshot(*args, **kwargs)

        output = StringIO()
        with (
            redirect_stdout(output),
            patch("kurveclient.prediction._snapshot", side_effect=snapshot),
            patch("kurveclient.prediction.read_tables", wraps=k.prediction.read_tables) as read,
        ):
            result = k.predict(Y, self.path, offline=True, estimator=TrackedClassifier())
        read.assert_called_once()
        self.assertEqual(
            events,
            [("snapshot", True)] * 4
            + [("fit", 540), ("fit", 720), ("snapshot", False), ("predict", 180)],
        )
        self.assertIs(result.training, result.data.training)
        self.assertIs(result.holdout, result.data.validation)
        self.assertIs(result.prod, result.data.scoring)
        self.assertNotIn("outcome", result.prod)
        self.assertEqual(result.prod.id.tolist(), result.predictions.id.tolist())
        self.assertEqual(result.holdout.outcome.tolist(), result.validation.actual.tolist())
        self.assertTrue(result.predictions.prediction.isin([0, 1]).all())
        log = output.getvalue()
        stages = [
            "Reading local",
            "Inferring direct joins",
            "training snapshot 1/3",
            "Generating holdout",
            "Training TrackedClassifier",
            "Holdout ROC AUC",
            "Refitting",
            "Generating _prod",
            "Predicting on 180",
            "Done.",
        ]
        positions = [log.index(stage) for stage in stages]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn(str(self.path), log)

    def test_predict_defaults_to_one_utc_cutoff_and_can_run_quietly(self):
        spec = {name: value for name, value in Y.items() if name != "as_of"}
        anchor = pd.Timestamp.now(tz="UTC").tz_localize(None)
        shift = anchor - pd.Timestamp(Y["as_of"])
        for file, column in (
            ("customers", "created_at"),
            ("orders", "placed_at"),
            ("sessions", "started_at"),
        ):
            path = self.path / f"{file}.csv"
            rows = pd.read_csv(path)
            rows[column] = pd.to_datetime(rows[column]) + shift
            rows.to_csv(path, index=False)
        output = StringIO()
        with redirect_stdout(output):
            result = k.predict(spec, self.path, offline=True, verbose=False)
        cutoff = result.target["as_of"]
        self.assertGreaterEqual(cutoff, anchor)
        self.assertLessEqual(cutoff, pd.Timestamp.now(tz="UTC").tz_localize(None))
        self.assertTrue(result.prod.as_of.eq(cutoff).all())
        self.assertTrue(result.holdout.as_of.eq(cutoff - pd.Timedelta("30d")).all())
        self.assertNotIn("as_of", spec)
        self.assertEqual(output.getvalue(), "")
        with self.assertRaisesRegex(ValueError, "verbose"):
            k.predict(spec, self.path, verbose="off")

    def test_infer_schema_uses_local_keys_without_samples_or_target(self):
        pd.DataFrame({"private_note": ["private text"]}).to_parquet(self.path / "notes.parquet")
        edge = dict(table="orders", join="customer_id", parent="customers", parent_key="id")
        challenge, answer = Mock(status_code=200), Mock(status_code=200)
        challenge.json.return_value = dict(data=dict(version=2, session="opaque", checks=[edge]))
        answer.json.return_value = dict(data=dict(source_id=5, graph_id=7, relationships=[edge]))
        build = Mock(status_code=200)
        build.json.return_value = dict(data=dict(source_id=5, build_id=9, awaiting_review=True))
        pending = Mock(status_code=200)
        pending.json.return_value = dict(data=None)
        with (
            patch.object(
                auth, "_signed_request", side_effect=[build, pending, challenge, answer]
            ) as send,
            patch("webbrowser.open") as browser,
            patch("time.sleep") as wait,
        ):
            schema = k.infer_schema(self.path)
        browser.assert_called_once_with(f"{auth.API_BASE}/?source_id=5&review_primary_keys=9")
        wait.assert_called_once()
        self.assertEqual(schema.build_id, 9)
        self.assertEqual(schema.schema_graph_url, f"{auth.API_BASE}/graphviz/7")
        self.assertEqual(set(schema.tables), {"customers", "orders", "sessions", "notes"})
        self.assertEqual(schema.relationships[0].model_dump(), edge)
        first, poll, ready, second = [call.args for call in send.call_args_list]
        self.assertEqual(poll, ready)
        self.assertEqual(first[:2], (f"{auth.API_BASE}/v1/client/inference/schema/builds", "post"))
        self.assertEqual(set(first[2]), {"tables", "eligible_primary_keys"})
        self.assertIn("id", first[2]["eligible_primary_keys"]["customers"])
        self.assertNotIn("customer_id", first[2]["eligible_primary_keys"]["orders"])
        self.assertEqual(set(second[2]), {"session", "results"})
        self.assertEqual(second[2]["results"][0]["parent_distinct"], 180)
        self.assertNotIn("private text", str(send.call_args_list))
        self.assertNotIn(str(self.path), str(send.call_args_list))
        answer.json.return_value["data"]["relationships"] = [dict(edge, table="sessions")]
        with patch.object(auth, "_signed_request", side_effect=[build, challenge, answer]):
            with self.assertRaisesRegex(ValueError, "unverified"):
                k.infer_schema(self.path, open_browser=False)

    def test_infer_schema_unconnected_tables(self):
        start, done = Mock(status_code=200), Mock(status_code=200)
        start.json.return_value = dict(data=dict(version=2, session="opaque", checks=[]))
        done.json.return_value = dict(data=dict(source_id=5, graph_id=7, relationships=[]))
        build = Mock(status_code=200)
        build.json.return_value = dict(data=dict(source_id=5, build_id=9, awaiting_review=False))
        with patch.object(auth, "_signed_request", side_effect=[build, start, done]):
            self.assertEqual(k.infer_schema(self.path).relationships, [])

    def test_prepare_without_training_preserves_missing_values_until_predict(self):
        with patch("sklearn.ensemble.RandomForestClassifier.fit", side_effect=AssertionError):
            data = k.prepare(Y, self.path, offline=True)
        self.assertEqual(data.training.as_of.nunique(), 3)
        self.assertLess(data.training.as_of.max(), data.validation.as_of.min())
        self.assertLess(data.validation.as_of.max(), data.scoring.as_of.min())
        self.assertNotIn("outcome", data.scoring)
        self.assertEqual(data.scoring.columns.tolist(), ["id", "as_of", *data.feature_columns])
        self.assertTrue(data.training[data.feature_columns].isna().any().any())
        inputs = data.training[data.feature_columns].astype(float).fillna(0)
        selected = inputs.columns[inputs.nunique() > 1]
        result = k.predict(Y, self.path, offline=True)
        pd.testing.assert_frame_equal(
            data.scoring.set_index("id")[selected].astype(float).fillna(0), result.features
        )
        self.assertEqual(data.validation.outcome.tolist(), result.validation.actual.tolist())
        for bad in [0, -1, True, "4"]:
            with self.assertRaisesRegex(ValueError, "schema_graph_id"):
                k.prepare(Y, self.path, schema_graph_id=bad)
        with self.assertRaisesRegex(ValueError, "drop_constant"):
            k.prepare(Y, self.path, offline=True, drop_constant="False")

    def test_empty_history_keeps_the_schema_and_selection_uses_only_training(self):
        path = self.path / "sessions.csv"
        sessions = pd.read_csv(path)
        sessions[sessions.started_at > "2026-10-10"].to_csv(path, index=False)
        data = k.prepare(Y, self.path, offline=True)
        sessions = [c for c in data.feature_columns if c.startswith("r1_")]
        self.assertIn("r1_id_count", sessions)
        self.assertTrue(data.training[sessions].isna().all().all())
        self.assertTrue(data.validation.r1_id_count.notna().any())
        self.assertTrue(data.scoring.r1_id_count.notna().any())
        filtered = k.prepare(Y, self.path, offline=True, drop_constant=True)
        self.assertTrue(filtered.feature_columns)
        self.assertTrue(set(sessions).isdisjoint(filtered.feature_columns))
        for split in ("training", "validation", "scoring"):
            frame = getattr(filtered, split)
            pd.testing.assert_frame_equal(frame, getattr(data, split)[frame.columns])
        result = k.predict(Y, self.path, offline=True)
        self.assertTrue(set(sessions).isdisjoint(result.features))

    def test_prepare_first_event_uses_unfiltered_history_and_excludes_future_items(self):
        path = self.path / "inventory"
        path.mkdir()
        pd.DataFrame({"id": [1, 2, 3, 4]}).to_csv(path / "items.csv", index=False)
        pd.DataFrame(
            {
                "item_id": [1, 1, 2, 3, 3],
                "at": [
                    "2026-11-19",
                    "2026-11-30T09:00",
                    "2026-11-29",
                    "2026-11-30",
                    "2026-12-01T09:00",
                ],
                "status": [1, 3, 2, 1, 3],
            }
        ).to_csv(path / "events.csv", index=False)
        spec = dict(
            Y,
            entity="items.id",
            event="events.at",
            eligible_from="first_event",
            horizon="24h",
            where={"events.status": 3},
        )
        data = k.prepare(spec, path, offline=True)
        self.assertEqual(data.training.id.tolist(), [1, 1, 1])
        self.assertEqual(data.validation.id.tolist(), [1, 2])
        self.assertEqual(data.validation.outcome.tolist(), [1, 0])
        self.assertEqual(data.scoring.id.tolist(), [1, 2, 3])
        self.assertNotIn("outcome", data.scoring)
        sampled = k.prepare(spec, path, offline=True, sample_size=2)
        self.assertEqual(sampled.scoring.id.tolist(), [1, 2])
        self.assertEqual(sampled.training.id.tolist(), [1, 1, 1])

    def test_sample_size_keeps_one_cohort_and_all_its_history(self):
        full = k.prepare(Y, self.path, offline=True)
        self.assertEqual(len(full.scoring), 180)
        sample = k.prepare(Y, self.path, offline=True, sample_size=60)
        cohort = sample.scoring.id
        self.assertEqual(len(cohort), 60)
        for split in ("training", "validation", "scoring"):
            frame = getattr(full, split)
            expected = frame.loc[frame.id.isin(cohort)].reset_index(drop=True)
            pd.testing.assert_frame_equal(getattr(sample, split), expected)
        customers = self.path / "customers.csv"
        pd.read_csv(customers).iloc[::-1].to_csv(customers, index=False)
        with redirect_stdout(StringIO()) as output:
            result = k.predict(Y, self.path, offline=True, sample_size=60)
        self.assertIn("Sampling 60 of 180", output.getvalue())
        pd.testing.assert_series_equal(result.predictions.id, cohort)
        pd.testing.assert_frame_equal(result.training, sample.training)
        uncapped = k.prepare(Y, self.path, offline=True, sample_size=500)
        pd.testing.assert_frame_equal(uncapped.scoring, full.scoring)

    def test_invalid_sample_size_fails_before_server_access(self):
        with patch.object(auth, "_signed_request") as request:
            for size in (0, -1, True, 0.5, "10"):
                for run in (k.prepare, k.predict):
                    with (
                        self.subTest(size=size, run=run),
                        self.assertRaisesRegex(ValueError, "sample_size"),
                    ):
                        run(Y, self.path, sample_size=size)
            request.assert_not_called()

    def test_offline_and_y(self):
        with (
            patch("requests.request", side_effect=AssertionError("Unexpected network")),
            patch.dict(sys.modules, {"dask": None, "graphreduce": None}),
        ):
            r = k.predict(EX / "order.yaml", self.path, offline=True)
        self.assertEqual(len(r.predictions), 180)
        self.assertTrue(r.predictions.probability.between(0, 1).all())
        self.assertTrue(r.predictions.id.is_unique)
        self.assertEqual(len(r.graph["sources"]), 2)
        self.assertNotIn("workspace", r.graph)
        self.assertEqual(r.metrics["train_rows"], 540)
        self.assertEqual(r.target, target(Y, None))
        self.assertTrue(any(c.startswith("r1_") for c in r.features))
        self.assertFalse(any(c.endswith(("_label", "_fk")) for c in r.features))
        self.assertIn("roc_auc", r.metrics)
        orders = pd.read_csv(self.path / "orders.csv", parse_dates=["placed_at"])
        cutoff = pd.Timestamp(Y["as_of"])
        recent = orders[
            orders.placed_at.between(cutoff - pd.Timedelta(days=30), cutoff, inclusive="left")
        ]
        expected = recent.groupby("customer_id").size().reindex(r.features.index, fill_value=0)
        self.assertTrue((r.features.r0_num_events_30d == expected).all())
        active = orders[orders.placed_at.between("2026-11-01", "2026-12-01", inclusive="neither")]
        self.assertTrue((r.validation.actual == r.validation.id.isin(active.customer_id)).all())

    def test_sum_and_count(self):
        for file in self.path.glob("*.csv"):
            pd.read_csv(file).to_parquet(file.with_suffix(".parquet"), index=False)
            file.unlink()
        for op in ("sum", "count"):
            spec = EX / "spend.yaml" if op == "sum" else dict(Y, operation="count")
            r = k.predict(spec, self.path, offline=True)
            self.assertIn("mae", r.metrics)
            df = pd.read_parquet(self.path / "orders.parquet")
            df = df[(df.placed_at > "2026-11-01") & (df.placed_at < "2026-12-01")]
            desired = df.groupby("customer_id").amount.agg(op)
            self.assertTrue((r.validation.actual == r.validation.id.map(desired).fillna(0)).all())

    def test_boundaries_and_unobserved(self):
        t = target(Y, None)
        dates = pd.to_datetime(["2026-11-01", "2026-11-02", "2026-12-01"])
        df = pd.DataFrame(dict(id=[1, 1, 1], ts=dates, fk=[1, 2, 3]))
        with duckdb.connect() as con:
            y = _labels(con, t, df, pd.Timestamp("2026-11-01"), pd.Series([1, 2, 3, 4]))
            self.assertEqual(y.tolist(), [0, 1, 0, 0])
            with self.assertRaises(ValueError):
                _labels(con, t, df, pd.Timestamp("2026-11-02"), pd.Series([1]))

    def test_hourly_cutoff(self):
        spec = target(dict(Y, horizon="24h"), "2026-12-01T13:45:00Z")
        cut = spec["as_of"] - pd.Timedelta("24h")
        df = pd.DataFrame(
            dict(
                id=[1, 1, 1, 1],
                ts=[
                    cut,
                    cut + pd.Timedelta(seconds=1),
                    cut + pd.Timedelta(hours=23),
                    spec["as_of"],
                ],
                fk=[1, 2, 3, 4],
            )
        )
        with duckdb.connect() as con:
            ys = _labels(con, spec, df, cut, pd.Series([1, 2, 3, 4]))
            self.assertEqual(ys.tolist(), [0, 1, 1, 0])

    def test_future_cannot_change_features(self):
        spec = target(Y, None)
        tables = {p.stem: pd.read_csv(p) for p in self.path.glob("*.csv")}
        plan = offline_plan(spec, tables, 90)
        parent, rels = _prepare(spec, tables, plan)
        cut = pd.Timestamp("2026-11-01")
        _, X, y = _snapshot(spec, parent, rels, cut, plan, True)
        rels["orders"] = rels["orders"][rels["orders"].ts < cut]
        _, changed, y2 = _snapshot(spec, parent, rels, cut, plan, True)
        self.assertGreater(y.sum(), y2.sum())
        pd.testing.assert_frame_equal(X, changed)

    def test_mistakes(self):
        for spec in [
            dict(Y, operation="churn"),
            dict(Y, horizon="0d"),
            dict(Y, operation="sum"),
            dict(Y, as_of=None),
            dict(Y, typo=True),
        ]:
            with self.assertRaises(ValueError):
                target(spec, None)
        events = pd.read_csv(self.path / "orders.csv")
        events["customers_id"] = events.customer_id
        events.to_csv(self.path / "orders.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            k.predict(Y, self.path, offline=True)

    def test_filter_label_only(self):
        data = {p.stem: pd.read_csv(p) for p in self.path.glob("*.csv")}
        data["orders"]["status"] = "cancelled"
        base = target(Y, None)
        spec = target(dict(Y, where={"orders.status": "paid"}), None)
        cut = pd.Timestamp("2026-11-01")
        frames = []
        for t in [base, spec]:
            plan = offline_plan(t, data, 90)
            parent, rels = _prepare(t, data, plan)
            frames.append(_snapshot(t, parent, rels, cut, plan, True))
        self.assertGreater(frames[0][2].sum(), 0)
        self.assertEqual(frames[1][2].sum(), 0)
        pd.testing.assert_frame_equal(frames[0][1], frames[1][1])

    def test_no_source_registration_fallback(self):
        with patch.object(auth, "_signed_request", return_value=Mock(status_code=404)) as call:
            with self.assertRaisesRegex(RuntimeError, "does not support prediction plans"):
                k.predict(Y, self.path)
            call.assert_called_once()

    def test_bad_entity_keys_fail_before_planning(self):
        path = self.path / "customers.csv"
        df = pd.read_csv(path)
        df.loc[1, "id"] = df.loc[0, "id"]
        df.to_csv(path, index=False)
        with patch.object(auth, "_signed_request") as send:
            with self.assertRaisesRegex(ValueError, "unique"):
                k.predict(Y, self.path)
            send.assert_not_called()

    def test_mixed_files_send_only_metadata_and_use_server_plan(self):
        path = self.path / "orders.csv"
        orders = pd.read_csv(path).rename(columns={"customer_id": "buyer_ref"})
        orders["status"] = "private-filter-value"
        orders.to_parquet(path.with_suffix(".parquet"), index=False)
        path.unlink()
        plan = {
            "version": 2,
            "engine": "graphreduce.duckdb",
            "entity": "customers.id",
            "eligible_from": "created_at",
            "lookback_days": 90,
            "ts_periods": [7, 90],
            "train_offsets": [3, 2],
            "validation_offset": 1,
            "feature_families": ["base"],
            "base_distribution_features": False,
            "base_rate_features": False,
            "label": {
                "event": "orders.placed_at",
                "operation": "exists",
                "value": None,
                "horizon": "30d",
            },
            "sources": [
                {"table": "orders", "join": "buyer_ref", "clock": "placed_at"},
                {"table": "sessions", "join": "customer_id", "clock": "started_at"},
            ],
        }
        checks = []
        for source in plan["sources"]:
            source.update(parent="customers", parent_key="id")
            checks.append({k: v for k, v in source.items() if k != "clock"})
        plan["sources"][0]["measures"] = ["amount"]
        challenge = Mock(status_code=200)
        challenge.json.return_value = {
            "data": {"version": 2, "session": "opaque", "checks": checks}
        }
        response = Mock(status_code=200)
        response.json.return_value = {"data": plan, "workspace": WORKSPACE}
        config = patch.object(auth, "_config", return_value=self.path / "config.json")
        config.start()
        self.addCleanup(config.stop)
        spec = dict(Y, where={"orders.status": "private-filter-value"})
        saved = _saved_response(plan, filtered=True)
        challenge.headers = {"X-Kurve-Schema-Graph-Id": "7"}
        output = StringIO()
        with (
            patch.object(
                auth, "_signed_request", side_effect=[challenge, response, saved]
            ) as send,
            redirect_stdout(output),
        ):
            result = k.predict(spec, self.path)
        self.assertIn("Reusing schema graph #7", output.getvalue())
        self.assertIn("Syncing compute graph #9", output.getvalue())
        self.assertNotIn("private-filter-value", output.getvalue())
        challenge.headers = {}
        self.assertEqual(send.call_count, 3)
        self.assertEqual(
            send.call_args_list[1].kwargs["headers"]["X-Kurve-Nullable-Features"], "1"
        )
        self.assertEqual(
            send.call_args.args, (f"{auth.API_BASE}/v1/client/compute-graphs/9", "get")
        )
        url, method, payload = send.call_args_list[0].args
        self.assertEqual((url, method), (f"{auth.API_BASE}/v1/client/inference", "post"))
        self.assertEqual(
            set(payload),
            {"tables", "target", "lookback_days", "save_graphs", "filtered", "plan_version"},
        )
        self.assertTrue(payload["save_graphs"] and payload["filtered"])
        tag = send.call_args_list[0].kwargs["headers"]["X-Kurve-Filter-Id"]
        self.assertRegex(tag, r"^[0-9a-f]{64}$")
        self.assertNotIn("private-filter-value", str(send.call_args_list))
        saved.headers = {"X-Kurve-Filter-Id": tag}
        with patch.object(auth, "_signed_request", return_value=saved):
            other = dict(Y, where={"orders.status": "different"})
            with self.assertRaisesRegex(ValueError, "original local filter"):
                k.prepare(other, self.path, compute_graph_id=9)
        with patch.object(
            auth, "_signed_request", side_effect=[challenge, response, saved]
        ) as send:
            prepared = k.prepare(spec, self.path, schema_graph_id=7)
            self.assertEqual(send.call_args_list[0].args[2]["schema_graph_id"], 7)
            self.assertEqual(send.call_args_list[0].kwargs["headers"]["X-Kurve-Filter-Id"], tag)
            self.assertEqual(prepared.graph["workspace"]["graph_id"], 7)
        with patch.object(auth, "_signed_request", side_effect=[challenge, response]):
            with self.assertRaisesRegex(ValueError, "different schema"):
                k.prepare(spec, self.path, schema_graph_id=19)
        workspace = result.graph["workspace"]
        self.assertEqual(workspace["schema_graph_url"], f"{auth.API_BASE}/graphviz/7")
        self.assertEqual(
            workspace["compute_graph_url"], f"{auth.API_BASE}/v1/graph/7/computegraph/9/visualize"
        )
        self.assertEqual(workspace["home_url"], f"{auth.API_BASE}/?source_id=5")
        with patch.object(auth, "_signed_request", return_value=saved) as fetch:
            replay = k.predict(spec, self.path, compute_graph_id=9)
            fetch.assert_called_once_with(f"{auth.API_BASE}/v1/client/compute-graphs/9", "get")
            pd.testing.assert_frame_equal(replay.predictions, result.predictions)
        with patch.object(auth, "_signed_request", return_value=saved):
            with self.assertRaisesRegex(ValueError, "filter"):
                k.predict(Y, self.path, compute_graph_id=9)
            with self.assertRaisesRegex(ValueError, "different compute graph"):
                k.predict(spec, self.path, compute_graph_id=8)
            with self.assertRaisesRegex(ValueError, "window"):
                k.predict(spec, self.path, compute_graph_id=9, lookback_days=2)
            with self.assertRaisesRegex(ValueError, "authenticated"):
                k.predict(spec, self.path, offline=True, compute_graph_id=9)

        body = saved.json.return_value
        body["revision"] = 2
        op = body["operations"][1]["method_ops"][0]
        op["opval"] = "2 * count(*) AS id_count"
        for options, replies in [
            ({}, [challenge, response, saved]),
            ({"compute_graph_id": 9}, [saved]),
        ]:
            with patch.object(auth, "_signed_request", side_effect=replies):
                updated = k.predict(spec, self.path, **options)
            self.assertEqual(updated.graph["revision"], 2)
            self.assertTrue(
                (updated.features.r0_id_count == result.features.r0_id_count * 2).all()
            )
        with patch.object(auth, "_signed_request", side_effect=ConnectionError("offline")):
            with self.assertRaises(ConnectionError):
                k.predict(spec, self.path, compute_graph_id=9)
        for invalid in [
            "1 AS v FROM snapshot",
            "count(*) AS v; SELECT 1",
            "(SELECT 1) AS v",
            "current_setting('threads') AS v",
            "read_csv('data.csv') AS v",
        ]:
            op["opval"] = invalid
            with patch.object(auth, "_signed_request", return_value=saved):
                with self.assertRaises(ValueError):
                    k.predict(spec, self.path, compute_graph_id=9)
        response.json.return_value = {"data": plan}
        with patch.object(auth, "_signed_request", side_effect=[challenge, response]) as ephemeral:
            unsaved = k.predict(spec, self.path, save_graphs=False)
            self.assertNotIn("workspace", unsaved.graph)
            self.assertNotIn("save_graphs", ephemeral.call_args_list[0].args[2])
        with patch.object(auth, "_signed_request", side_effect=[challenge, response]):
            with self.assertRaisesRegex(ValueError, "graph storage"):
                k.predict(spec, self.path)
        response.json.return_value = {"data": plan, "workspace": WORKSPACE}
        complete, method, evidence = send.call_args_list[1].args
        self.assertEqual((complete, method), (url + "/complete", "post"))
        self.assertEqual(set(evidence), {"session", "results"})
        self.assertEqual(evidence["session"], "opaque")
        for private in [str(self.path), "private-filter-value", ".parquet", "2026-12-01"]:
            self.assertNotIn(private, json.dumps([payload, evidence]))
        for columns in payload["tables"].values():
            self.assertLessEqual(set(columns.values()), {"number", "timestamp", "text", "other"})
        self.assertEqual(
            evidence["results"][0],
            dict(
                rows=len(orders),
                non_null=len(orders),
                distinct=orders.buyer_ref.nunique(),
                matched=len(orders),
                parent_rows=180,
                parent_non_null=180,
                parent_distinct=180,
            ),
        )
        self.assertEqual(result.metrics["train_rows"], 360)
        self.assertEqual(result.graph["sources"]["r0"]["join"], "buyer_ref")
        self.assertEqual(len(result.predictions), 180)
        recent = orders[orders.placed_at.between("2026-09-02", "2026-12-01", inclusive="neither")]
        by_id = (
            recent.groupby("buyer_ref").amount.sum().reindex(result.features.index, fill_value=0)
        )
        self.assertTrue((result.features.r0_v0_sum == by_id).all())
        plan["sources"][0]["measures"] = ["unknown"]
        with patch.object(auth, "_signed_request", side_effect=[challenge, response]):
            with self.assertRaisesRegex(ValueError, "measure"):
                k.predict(spec, self.path)
        plan["sources"][0]["measures"] = []
        plan["sources"][0]["clock"] = "amount"
        with patch.object(auth, "_signed_request", side_effect=[challenge, response]):
            with self.assertRaisesRegex(ValueError, "planned event"):
                k.predict(spec, self.path)

        plan["sources"][0].update(clock="placed_at", join="id")
        with patch.object(auth, "_signed_request", side_effect=[challenge, response]):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                k.predict(spec, self.path)

    def test_reject_unknown_operations_and_columns_before_completion(self):
        check = dict(table="orders", join="customer_id", parent="customers", parent_key="id")
        for bad in (
            dict(check, sql="SELECT 1"),
            dict(check, table="unknown"),
            dict(check, join="absent"),
        ):
            response = Mock(status_code=200)
            response.json.return_value = {
                "data": {"version": 2, "session": "abc", "checks": [bad]}
            }
            with patch.object(auth, "_signed_request", return_value=response) as send:
                with self.assertRaisesRegex(ValueError, "check"):
                    k.predict(Y, self.path)
                send.assert_called_once()

    def test_duckdb_counts_expose_missing_keys_and_duplicate_parents(self):
        tables = {
            "a": pd.DataFrame({"id": [1, 1, 2, None]}),
            "b": pd.DataFrame({"fk": [1, 1, 3, None]}),
        }
        check = Check(table="b", join="fk", parent="a", parent_key="id")
        results, verified = _run_checks(
            [check], tables, {"a": {"id": "number"}, "b": {"fk": "number"}}
        )
        self.assertFalse(verified)
        self.assertEqual(
            results,
            [
                dict(
                    rows=4,
                    non_null=3,
                    distinct=2,
                    matched=2,
                    parent_rows=4,
                    parent_non_null=3,
                    parent_distinct=2,
                )
            ],
        )

    def test_multihop_rollup_and_future_parent(self):
        tables = {p.stem: pd.read_csv(p) for p in self.path.glob("*.csv")}
        orders = tables["orders"]
        returns = orders[["id", "placed_at", "amount"]].copy()
        returns.columns = ["order_id", "returned_at", "amount"]
        returns.returned_at = pd.to_datetime(returns.returned_at) + pd.Timedelta(days=2)
        returns = pd.concat([returns, returns.iloc[::5]], ignore_index=True)
        tables["returns"] = returns
        spec = target(
            dict(Y, event="returns.returned_at", operation="sum", value="returns.amount"), None
        )
        plan = offline_plan(target(Y, None), tables, 90).model_dump()
        plan["version"] = 2
        plan["label"].update(event=spec["event"], value=spec["value"], operation="sum")
        for source in plan["sources"]:
            source.update(parent="customers", parent_key="id")
        plan["sources"].append(
            dict(
                table="returns",
                join="order_id",
                clock="returned_at",
                parent="orders",
                parent_key="id",
            )
        )
        checks = [
            {k: source[k] for k in ("table", "join", "parent", "parent_key")}
            for source in plan["sources"]
        ]
        challenge = Mock(status_code=200)
        challenge.json.return_value = {
            "data": {"version": 2, "session": "opaque", "checks": checks}
        }
        response = Mock(status_code=200)
        response.json.return_value = {"data": plan, "workspace": WORKSPACE}
        returns.to_parquet(self.path / "returns.parquet", index=False)
        with patch.object(
            auth, "_signed_request", side_effect=[challenge, response, _saved_response(plan)]
        ):
            result = k.predict(spec, self.path)
        linked = returns.merge(orders[["id", "customer_id"]], left_on="order_id", right_on="id")
        recent = linked[
            linked.returned_at.between("2026-11-01", "2026-12-01", inclusive="neither")
        ]
        actual = recent.groupby("customer_id").amount.sum()
        self.assertTrue(
            (result.validation.actual == result.validation.id.map(actual).fillna(0)).all()
        )
        expected = (
            recent.groupby("customer_id").size().reindex(result.features.index, fill_value=0)
        )
        self.assertTrue((result.features.r2_num_events_30d == expected).all())
        with patch.object(auth, "_signed_request", return_value=_saved_response(plan)):
            sample = k.prepare(spec, self.path, compute_graph_id=9, sample_size=30)
        self.assertEqual(len(sample.scoring), 30)
        for split in ("training", "validation", "scoring"):
            frame = getattr(result.data, split)
            selected = frame.loc[frame.id.isin(sample.scoring.id)].reset_index(drop=True)
            pd.testing.assert_frame_equal(getattr(sample, split), selected)
        edited = _saved_response(plan)
        records = edited.json.return_value["operations"]
        records[-1]["method_ops"][0]["opval"] = "2 * sum(amount) AS outcome"
        records[-2]["date_filter_ops"] = [
            dict(optype="where", opval="returned_at > $cut - INTERVAL '7 days'")
        ]
        with patch.object(auth, "_signed_request", return_value=edited):
            updated = k.predict(spec, self.path, compute_graph_id=9)
        self.assertTrue((updated.validation.actual == 2 * result.validation.actual).all())
        week = recent[recent.returned_at > "2026-11-24"]
        counts = week.groupby("customer_id").size().reindex(result.features.index, fill_value=0)
        self.assertTrue((updated.features.r2_id_count == counts).all())
        returns.loc[0, "returned_at"] = pd.Timestamp("2020-01-01")
        returns.to_parquet(self.path / "returns.parquet", index=False)
        with patch.object(
            auth, "_signed_request", side_effect=[challenge, response, _saved_response(plan)]
        ):
            with self.assertRaisesRegex(ValueError, "earlier than its parent"):
                k.predict(spec, self.path)

    def test_nullable_feature_branch_requires_verified_owners_and_complete_labels(self):
        folder = self.path / "nullable"
        folder.mkdir()
        pd.DataFrame({"id": [1, 2], "created_at": ["2026-01-01"] * 2}).to_csv(
            folder / "customers.csv", index=False
        )
        orders = pd.DataFrame({"customer_id": [1, 2], "placed_at": ["2026-05-01", "2026-11-24"]})
        orders.to_csv(folder / "orders.csv", index=False)
        posts = pd.DataFrame({"owner_customer_id": [1, None, 1], "created_at": ["2026-11-10"] * 3})
        posts.to_csv(folder / "posts.csv", index=False)
        plan = dict(
            version=3,
            engine="graphreduce.duckdb",
            entity="customers.id",
            eligible_from="created_at",
            lookback_days=90,
            train_offsets=[4, 3, 2],
            validation_offset=1,
            ts_periods=[1, 7, 30, 90],
            feature_families=["base"],
            base_distribution_features=False,
            base_rate_features=False,
            label=dict(operation="exists", event="orders.placed_at", horizon="30d", value=None),
            sources=[
                dict(
                    table=name,
                    parent="customers",
                    parent_key="id",
                    join=fk,
                    clock=clock,
                    columns=[fk, clock],
                )
                for name, fk, clock in [
                    ("orders", "customer_id", "placed_at"),
                    ("posts", "owner_customer_id", "created_at"),
                ]
            ],
        )
        saved = _saved_response(plan)
        for record in saved.json.return_value["operations"]:
            if record["method_name"] == "do_reduce":
                prefix = record["node_prefix"]
                record["method_ops"] = [dict(optype="aggfunc", opval=f"count(*) AS {prefix}_n")]
        with patch.object(auth, "_signed_request", return_value=saved):
            result = k.prepare(Y, folder, compute_graph_id=9)
            self.assertEqual(result.scoring.r1_n.fillna(0).tolist(), [2, 0])
            self.assertEqual(result.validation.outcome.tolist(), [0, 1])
            orders.loc[1, "customer_id"] = None
            orders.to_csv(folder / "orders.csv", index=False)
            with self.assertRaisesRegex(ValueError, "label path"):
                k.prepare(Y, folder, compute_graph_id=9)
            orders.loc[1, "customer_id"] = 2
            orders.to_csv(folder / "orders.csv", index=False)
            posts.loc[1, "owner_customer_id"] = 999
            posts.to_csv(folder / "posts.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Unverified"):
                k.prepare(Y, folder, compute_graph_id=9)

    def test_server_tree_replays_nested_lookup_and_cutoffs(self):
        folder = self.path / "graph"
        folder.mkdir()
        pd.DataFrame({"id": [1, 2, 3], "created_at": ["2026-01-01"] * 3}).to_csv(
            folder / "customers.csv", index=False
        )
        pd.DataFrame({"id": [8, 9], "price": [5, 12]}).to_csv(folder / "products.csv", index=False)
        pd.DataFrame(
            {
                "customer_id": [1, 2, 2, 3, 1],
                "product_id": [8, 9, 9, None, 9],
                "placed_at": [
                    "2026-07-31",
                    "2026-09-01",
                    "2026-10-18",
                    "2026-11-07",
                    "2026-11-24",
                ],
            }
        ).to_csv(folder / "orders.csv", index=False)
        root = dict(
            table="orders",
            parent="customers",
            parent_key="id",
            join="customer_id",
            clock="placed_at",
            reduce=True,
            columns=["customer_id", "product_id", "placed_at"],
        )
        lookup = dict(
            table="products",
            parent="orders",
            parent_key="product_id",
            join="id",
            clock=None,
            reduce=False,
            columns=["id", "price"],
        )
        plan = dict(
            version=3,
            engine="graphreduce.duckdb",
            entity=Y["entity"],
            eligible_from="created_at",
            lookback_days=90,
            train_offsets=[4, 3, 2],
            validation_offset=1,
            ts_periods=[1, 7, 30, 90],
            sources=[root, lookup],
            feature_families=["base"],
            base_rate_features=False,
            base_distribution_features=False,
            label=dict(operation="exists", event=Y["event"], horizon="30d", value=None),
        )

        def operation(prefix, method, sql=None):
            kind = "select" if method == "do_annotate" else "aggfunc"
            return {
                "node_prefix": prefix,
                "method_name": method,
                "date_filter_ops": [],
                "method_ops": [dict(optype=kind, opval=sql)] if sql else [],
            }

        records = [
            operation("entity", "do_filters"),
            operation("r1", "do_annotate", "price AS r1_price"),
            operation("r0", "do_reduce", "sum(r1_price) AS r1_price_sum"),
            operation("r0", "do_labels", "CAST(COUNT(*) > 0 AS INTEGER) AS outcome"),
            operation("entity", "do_annotate", "CASE WHEN id=1 THEN 'A' ELSE 'B' END AS segment"),
        ]
        records[2]["method_ops"].extend(
            [
                dict(optype="aggfunc", opval="max(placed_at) AS last_order"),
                dict(optype="aggfunc", opval="sum(r1_price) AS same_sum"),
            ]
        )
        records[-1]["method_ops"].extend(
            [
                dict(optype="select", opval="1 AS fixed"),
                dict(optype="select", opval="CAST(NULL AS INTEGER) AS empty_value"),
            ]
        )
        saved = Mock(status_code=200)
        saved.json.return_value = dict(
            data=plan, operations=records, revision=1, filtered=False, workspace=WORKSPACE
        )
        with patch.object(auth, "_signed_request", return_value=saved):
            result = k.prepare(Y, folder, compute_graph_id=9)
            self.assertEqual(result.validation.outcome.tolist(), [1, 0, 1])
            self.assertEqual(result.validation.r1_price_sum.dropna().to_dict(), {1: 24})
            self.assertEqual(result.scoring.r1_price_sum.dropna().to_dict(), {0: 12, 1: 12})
            self.assertEqual(result.scoring.segment.tolist(), ["A", "B", "B"])
            sample = k.prepare(Y, folder, compute_graph_id=9, sample_size=2)
            self.assertEqual(len(sample.scoring), 2)
            selected = result.scoring.loc[result.scoring.id.isin(sample.scoring.id)]
            pd.testing.assert_frame_equal(sample.scoring, selected.reset_index(drop=True))
            self.assertEqual(result.scoring.last_order.iloc[0], pd.Timestamp("2026-11-24"))
            for frame in (result.training, result.validation, result.scoring):
                self.assertTrue(frame.fixed.eq(1).all())
                self.assertTrue(frame.empty_value.isna().all())
                self.assertTrue(frame.r1_price_sum.equals(frame.same_sum))
            filtered = k.prepare(Y, folder, compute_graph_id=9, drop_constant=True)
            self.assertEqual(
                set(result.feature_columns) - set(filtered.feature_columns),
                {"fixed", "empty_value"},
            )
            prediction = k.predict(Y, folder, compute_graph_id=9)
            self.assertEqual(
                set(prediction.features),
                {"r1_price_sum", "same_sum", "segment_frequency", "last_order_age_seconds"},
            )
            self.assertEqual(prediction.features.r1_price_sum.tolist(), [12, 12, 0])
            self.assertEqual(prediction.features.segment_frequency.tolist(), [1 / 3, 2 / 3, 2 / 3])
            self.assertEqual(prediction.features.last_order_age_seconds.iloc[0], 7 * 86400)
            self.assertEqual(result.graph["skipped"], [])
            records[1]["method_ops"][0]["opval"] = "price * 2 AS r1_price"
            updated = k.prepare(Y, folder, compute_graph_id=9)
            self.assertEqual(updated.scoring.r1_price_sum.dropna().to_dict(), {0: 24, 1: 24})
            records[1]["method_ops"][0]["opval"] = "(SELECT 1) AS r1_price"
            with self.assertRaises(ValueError):
                k.prepare(Y, folder, compute_graph_id=9)
            pd.DataFrame({"id": [8, 8], "price": [3, 4]}).to_csv(
                folder / "products.csv", index=False
            )
            with self.assertRaisesRegex(ValueError, "Unverified"):
                k.prepare(Y, folder, compute_graph_id=9)

    def test_login_is_bound_to_server_and_uses_one_session(self):
        session = Mock()
        session.get.return_value = Mock(
            is_redirect=True,
            headers={"Location": "https://id.example/login?state=kurve-client-abc"},
        )
        session.post.return_value = Mock(status_code=200)
        session.post.return_value.json.return_value = {
            "access_token": "access",
            "refresh_token": "refresh",
        }
        with (
            patch.object(Path, "home", return_value=self.path),
            patch("requests.Session") as http,
            patch.object(auth, "browser_code", return_value="code"),
            patch(
                "requests.request", return_value=Mock(status_code=200, is_redirect=False)
            ) as verify,
        ):
            http.return_value.__enter__.return_value = session
            k.login()
            self.assertEqual(
                session.post.call_args.kwargs["data"],
                {"code": "code", "state": "kurve-client-abc"},
            )
            self.assertEqual(verify.call_args.kwargs["cookies"]["jwt_access_cookie"], "access")
            self.assertFalse(verify.call_args.kwargs["allow_redirects"])
            with patch("requests.post") as status:
                status.return_value.status_code = 200
                status.return_value.json.return_value = dict(
                    access_expired=False, refresh_expired=False
                )
                k.login()
                self.assertEqual(session.get.call_count, 1)
                k.login(force=True)
                self.assertEqual(session.get.call_count, 2)
                status.assert_called_once()
                status.return_value.json.return_value = dict(
                    access_expired=True, refresh_expired=True
                )
                k.login()
                self.assertEqual(session.get.call_count, 3)
            with patch.object(auth, "API_BASE", "https://other.example"):
                with self.assertRaises(RuntimeError):
                    auth._load_tokens()
