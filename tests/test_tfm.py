import os
import runpy
import tempfile
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import kurveclient as k
from examples.demo import generate
from kurveclient import auth
from kurveclient._target import offline_plan

TARGET = {
    "entity": "customers.id",
    "event": "orders.placed_at",
    "operation": "exists",
    "horizon": "30d",
    "as_of": "2026-12-01",
}
LIMITS = {
    "context_rows": 10_000,
    "query_rows": 10_000,
    "features": 512,
    "cells": 500_000,
    "bytes": 8 * 1024 * 1024,
}


def reply(code=200, **data):
    response = Mock(status_code=code)
    response.json.return_value = {"data": data}
    return response


def plan(t, tables, days, **kwargs):
    return offline_plan(t, tables, days), None


class TestHostedTFM(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        generate(self.path)
        self.batches = []
        self.limits = LIMITS.copy()

        for target, behavior in (
            ("kurveclient.prediction.hosted_plan", plan),
            ("kurveclient.auth._signed_request", self.respond),
            ("kurveclient._tfm.time.sleep", lambda _: None),
        ):
            mock = patch(target, side_effect=behavior)
            mock.start()
            self.addCleanup(mock.stop)

    def respond(self, url, method, payload=None, **kwargs):
        base = f"{auth.API_BASE}/v1/client/tfm"
        if url == base:
            self.assertEqual(method, "get")
            self.assertIsNone(payload)
            return reply(models=["tabicl", "kumo"], limits=self.limits)
        self.assertEqual(method, "post")
        if url == f"{base}/predict":
            self.assertEqual(set(payload), {"task", "model", "context", "labels", "query"})
            self.batches.append(payload)
            self.pending = True
            return reply(202, ticket="sealed")
        self.assertEqual(url, f"{base}/result")
        self.assertEqual(payload, {"ticket": "sealed"})
        if self.pending:
            self.pending = False
            return reply(202, status="pending")
        batch = self.batches[-1]
        count = len(batch["query"])
        if batch["task"] == "classification":
            return reply(predictions=[1] * count, positive_probabilities=[0.75] * count)
        return reply(predictions=list(range(count)))

    def _run_modal_example(self):
        workspace = {
            "graph_id": 7,
            "compute_graph_id": 9,
            "schema_graph_url": "https://demo.kurve.ai/graphviz/7",
            "compute_graph_url": "https://demo.kurve.ai/compute/9",
        }

        def graph(t, tables, days, compute_graph_id=9, **kwargs):
            self.assertEqual(auth.API_BASE, "https://demo.kurve.ai")
            self.assertEqual(compute_graph_id, workspace["compute_graph_id"])
            return offline_plan(t, tables, days or 90), workspace

        with (
            patch.dict(os.environ),
            patch.object(auth, "API_BASE", "http://127.0.0.1:7777"),
            patch("kurveclient.login") as login,
            patch("kurveclient.prediction.hosted_plan", side_effect=graph) as create,
            patch("kurveclient.prediction.saved_plan", side_effect=graph) as sync,
        ):
            path = Path(__file__).resolve().parents[1] / "examples" / "modal_tfm.py"
            result = runpy.run_path(str(path), run_name="__main__")
        login.assert_called_once_with()
        create.assert_called_once()
        self.assertEqual(sync.call_count, len(result["results"]) - 1)
        return result

    @skipUnless(find_spec("catboost"), "Install .[examples]")
    def test_modal_example_reuses_the_baseline_graph_for_both_hosted_models(self):
        run = self._run_modal_example()
        self.assertEqual([b["model"] for b in self.batches], ["tabicl", "tabicl", "kumo", "kumo"])
        for first, second in zip(self.batches[:2], self.batches[2:]):
            for field in ("context", "labels", "query"):
                self.assertEqual(first[field], second[field])
        self.assertEqual(list(run["metrics"].index), ["CatBoost", "TabICL", "KumoTabular"])
        self.assertEqual(run["predictions"].shape, (180, 3))

    @skipUnless(find_spec("catboost"), "Install .[examples]")
    def test_modal_example_keeps_baseline_when_hosting_is_disabled(self):
        with patch.object(auth, "_signed_request", return_value=reply(503)) as request:
            run = self._run_modal_example()
        request.assert_called_once_with("https://demo.kurve.ai/v1/client/tfm", "get", None)
        self.assertEqual(list(run["predictions"].columns), ["CatBoost"])

    def test_binary_sends_only_encoded_rows_in_two_calls(self):
        result = k.predict(TARGET, self.path, hosted_tfm="tabicl", verbose=False)
        holdout, prod = self.batches
        self.assertEqual(holdout["model"], "tabicl")
        self.assertEqual(holdout["task"], "classification")
        self.assertEqual(holdout["labels"], result.training.outcome.tolist())
        self.assertEqual(prod["labels"], holdout["labels"] + result.holdout.outcome.tolist())
        self.assertEqual(prod["context"], holdout["context"] + holdout["query"])
        self.assertEqual(prod["query"], result.features.to_numpy().tolist())
        self.assertIsInstance(prod["query"][0][0], float)
        self.assertEqual(len(prod["query"][0]), len(result.features.columns))
        self.assertNotIn("id", result.features.columns)
        self.assertEqual(result.metrics["roc_auc"], 0.5)
        self.assertTrue(result.predictions.probability.eq(0.75).all())
        self.assertTrue(result.predictions.prediction.eq(1).all())
        self.assertEqual(len(result.predictions), 180)
        with self.assertRaisesRegex(ValueError, "hosted_tfm"):
            k.predict(TARGET, self.path, offline=True, estimator=result.model)
        prob = result.model.predict_proba(result.features.iloc[:2])
        np.testing.assert_allclose(prob, [[0.25, 0.75]] * 2)
        with self.assertRaisesRegex(ValueError, "training order"):
            result.model.predict(result.features.iloc[:, ::-1])
        with patch.object(auth, "API_BASE", "https://other.example"):
            with self.assertRaisesRegex(ValueError, "server changed"):
                result.model.predict(result.features)

    def test_kumo_regression(self):
        target = dict(TARGET, operation="sum", value="orders.amount")
        result = k.predict(target, self.path, hosted_tfm="kumo", verbose=False)
        self.assertEqual(len(self.batches), 2)
        self.assertEqual(self.batches[0]["model"], "kumo")
        self.assertEqual(self.batches[0]["task"], "regression")
        self.assertIn("mae", result.metrics)
        self.assertNotIn("probability", result.predictions)
        self.assertEqual(result.predictions.prediction.tolist(), list(range(180)))

    def test_rejects_invalid_or_oversized_before_paid_call(self):
        with patch.object(auth, "_signed_request") as send:
            for kwargs in (dict(offline=True), dict(estimator=object())):
                with self.assertRaisesRegex(ValueError, "cannot be combined"):
                    k.predict(TARGET, self.path, hosted_tfm="tabicl", **kwargs)
            with self.assertRaisesRegex(ValueError, "tabicl"):
                k.predict(TARGET, self.path, hosted_tfm="arbitrary")
            send.assert_not_called()
        self.limits["context_rows"] = 600
        with self.assertRaisesRegex(ValueError, "sample_size"):
            k.predict(TARGET, self.path, hosted_tfm="tabicl", verbose=False)
        self.assertFalse(self.batches)

    def test_unavailable_no_local_fallback(self):
        with patch.object(auth, "_signed_request", return_value=reply(503)) as request:
            with self.assertRaisesRegex(RuntimeError, "503"):
                k.predict(TARGET, self.path, hosted_tfm="tabicl")
            request.assert_called_once()
            self.assertIsNone(request.call_args.args[2])

    def test_reject_bad_scores_and_never_resubmit(self):
        from kurveclient._tfm import hosted_estimator

        estimator = hosted_estimator("kumo", True)
        X = pd.DataFrame({"x": [1.0, 2.0]})
        estimator.fit(X, pd.Series([0, 1]))
        for result in (
            reply(predictions=[0], positive_probabilities=[0.5]),
            reply(predictions=[0, 1], positive_probabilities=[0.1, 2]),
            reply(predictions=[0, 1], positive_probabilities=[0.1, np.nan]),
        ):
            with patch.object(
                auth, "_signed_request", side_effect=[reply(202, ticket="x"), result]
            ) as send:
                with self.assertRaisesRegex(RuntimeError, "Invalid hosted"):
                    estimator.predict(X)
                self.assertEqual(send.call_count, 2)
        with (
            patch.object(auth, "_signed_request", return_value=reply(202, ticket="x")) as send,
            patch("kurveclient._tfm.time.monotonic", side_effect=[0, 301]),
        ):
            with self.assertRaises(TimeoutError):
                estimator.predict(X)
            send.assert_called_once()
