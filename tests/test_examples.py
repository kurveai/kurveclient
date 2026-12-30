"""Check the examples without requiring a Kurve account or a network by default."""

import json
import os
import runpy
import shlex
import subprocess
import sys
import tempfile
import unittest
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
LIVE = os.getenv("KURVE_TEST_RELBENCH") == "1"
LIVE_SETUP = "Install .[examples,learners], sign in to Kurve and set KURVE_TEST_RELBENCH=1"
OLIST = {"olist_seller_churn", "olist_seller_churn_tabicl"}
HOSTED = {"modal_tfm", "olist_seller_churn_tabicl"}
PREPARE_EXAMPLES = {"relbench_stack_learners", "relbench_avito_tasks", *OLIST}
PAPER = "https://arxiv.org/pdf/2407.20060#page=17"
REFERENCES = {
    "relbench_stack_learners": ("user-badge", "0.6343", "0.8886"),
    "relbench_stack": ("user-badge", "0.6343", "0.8886"),
    "relbench_stack_engagement": ("user-engagement", "0.6339", "0.9059"),
    "relbench_stack_votes": ("post-votes", "0.068", "0.065"),
    "relbench_avito": ("user-visits", "0.5305", "0.6620"),
    "relbench_avito_tasks": ("user-visits", "0.5305", "0.6620", "user-clicks", "0.5360", "0.6590"),
}


def run_example(script):
    # Isolate each run and emulate a kernel previously connected to localhost.
    local = "http://127.0.0.1:7777"
    with (
        patch.dict(os.environ, {"KURVE_API_ENDPOINT": local}),
        patch("kurveclient.auth.API_BASE", local),
    ):
        return runpy.run_path(str(script), run_name="__main__")


class TestExamples(unittest.TestCase):
    @unittest.skipUnless(find_spec("relbench") and find_spec("catboost"), "Install .[examples]")
    def test_examples_switch_to_demo_before_login(self):
        from kurveclient import auth

        class LoginReached(Exception):
            pass

        def check_endpoint():
            self.assertEqual(os.environ["KURVE_API_ENDPOINT"], "https://demo.kurve.ai")
            self.assertEqual(auth.API_BASE, "https://demo.kurve.ai")
            raise LoginReached

        with patch("kurveclient.login", side_effect=check_endpoint):
            for path in sorted(EXAMPLES.glob("*.ipynb")):
                with self.subTest(name=path.stem), self.assertRaises(LoginReached):
                    run_example(path.with_suffix(".py"))

    @unittest.skipUnless(find_spec("nbformat"), "Install .[examples]")
    def test_rebuild_keeps_results_only_until_the_first_code_change(self):
        import nbformat as nb
        from scripts.build_notebooks import keep_outputs

        old = nb.v4.new_notebook()
        for index, code in enumerate(["x = 1", "y = 2", "print(x+y)"], 1):
            output = nb.v4.new_output("stream", name="stdout", text="saved")
            old.cells.append(nb.v4.new_code_cell(code, outputs=[output], execution_count=index))
        new = nb.v4.new_notebook(
            cells=[
                nb.v4.new_markdown_cell("New introduction"),
                nb.v4.new_code_cell("x = 1"),
                nb.v4.new_code_cell("y = 3"),
                nb.v4.new_code_cell("print(x+y)"),
            ]
        )
        keep_outputs(old, new)
        self.assertEqual(new.cells[1].outputs[0].text, "saved")
        self.assertEqual(new.cells[1].execution_count, 1)
        for cell in new.cells[2:]:
            self.assertEqual(cell.outputs, [])
            self.assertIsNone(cell.execution_count)

    def test_portable_pairs(self):
        scripts = {p.stem for p in EXAMPLES.glob("*.py") if p.read_text().startswith("# %%")}
        notebooks = {p.stem for p in EXAMPLES.glob("*.ipynb")}
        self.assertTrue({"demo", "revenue", *HOSTED, *OLIST, *REFERENCES} <= notebooks)
        self.assertEqual(scripts, notebooks)
        for name in notebooks:
            with self.subTest(name=name):
                code = (EXAMPLES / f"{name}.py").read_text()
                method = "prepare" if name in PREPARE_EXAMPLES else "predict"
                self.assertLess(
                    code.index("kurveclient.login()"), code.index(f"kurveclient.{method}(")
                )
                self.assertIn("kurveclient.show_graph(", code)
                self.assertNotIn("offline", code)
                self.assertNotIn(".sample(", code)
                if name.startswith("relbench_") and name != "relbench_avito_tasks":
                    self.assertIn("sample_size = None", code)
                    self.assertIn("sample_size=sample_size", code)
                notebook = json.loads((EXAMPLES / f"{name}.ipynb").read_text())
                self.assertEqual(notebook["nbformat"], 4)
                if name in REFERENCES:
                    prose = "\n".join(
                        "".join(c["source"])
                        for c in notebook["cells"]
                        if c["cell_type"] == "markdown"
                    )
                    for token in (PAPER, *REFERENCES[name]):
                        self.assertIn(token, prose)
                if name in {"relbench_stack", "relbench_stack_learners"}:
                    self.assertIn("lookback_days=3650", code)
                if name in OLIST:
                    self.assertIn("olistbr/brazilian-ecommerce", code)
                    self.assertIn("OLIST_DATA_DIR", code)
                cells = [
                    cell
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code" and "".join(cell["source"]).strip()
                ]
                commands = ["".join(cell["source"]) for cell in cells]
                self.assertEqual(commands.pop(0), "!pip install kurveclient")
                if name not in {"demo", "revenue"}:
                    extras = shlex.split(commands.pop(0))
                    self.assertEqual(extras[:2], ["!pip", "install"])
                    if name in OLIST:
                        self.assertTrue(any(pkg.startswith("kagglehub") for pkg in extras[2:]))
                    self.assertEqual(
                        any(pkg.startswith("catboost") for pkg in extras[2:]),
                        name != "olist_seller_churn_tabicl",
                    )
                for command in commands:
                    compile(command, name, "exec")
                url = "https://colab.research.google.com/github/kurveai/kurveclient/blob/main"
                self.assertIn(f"{url}/examples/{name}.ipynb", (EXAMPLES / "README.md").read_text())
                sources = [
                    block.split("\n", 1)[1].strip()
                    for block in code.split("# %%")[1:]
                    if not block.startswith(" [markdown]")
                ]
                self.assertEqual(sources, commands)

    @unittest.skipUnless(find_spec("catboost"), "Install .[examples]")
    def test_olist_sources_respect_seller_and_event_time(self):
        import pandas as pd

        class InputsChecked(Exception):
            pass

        def check_inputs(target, folder, **kwargs):
            self.assertEqual(target["event"], "purchases.purchased_at")
            tables = {p.stem: pd.read_parquet(p) for p in Path(folder).glob("*.parquet")}
            self.assertEqual(len(tables["sellers"]), 2)
            self.assertEqual(tables["locations"].geolocation_lat.tolist(), [3.0])
            self.assertEqual(len(tables["order_items"]), 5)
            orders = tables["purchases"]
            self.assertEqual(len(orders), 4)
            self.assertEqual(orders.loc[orders.quantity == 2, "amount"].tolist(), [30])
            # A returning buyer and repeat products count once per seller.
            for name in ("new_customers", "new_products", "new_categories"):
                first = tables[name].set_index("seller_id").purchased_at
                self.assertEqual(
                    first.to_dict(),
                    {"a": pd.Timestamp("2018-03-01"), "b": pd.Timestamp("2018-04-01")},
                )
                self.assertEqual(len(first), 2)
            # Both shared and late events must stay out of seller-level feedback.
            payments = tables["payments"]
            self.assertEqual(payments.amount.tolist(), [35])
            self.assertEqual(payments.approved_at.tolist(), [pd.Timestamp("2018-03-02")])
            reviews = tables["reviews"]
            self.assertEqual(reviews.answered_at.tolist(), [pd.Timestamp("2018-03-05")])
            self.assertEqual(reviews.duration_seconds.tolist(), [4 * 86400])
            self.assertEqual(tables["low_reviews"].seller_id.tolist(), ["a"])
            raise InputsChecked

        with tempfile.TemporaryDirectory() as tmp:

            def write(name, header, *rows):
                filename = (
                    "product_category_name_translation"
                    if name == "categories"
                    else f"olist_{name}_dataset"
                )
                Path(tmp, filename + ".csv").write_text("\n".join((header, *rows)) + "\n")

            write("sellers", "seller_id,seller_zip_code_prefix", "a,123", "b,123")
            write(
                "geolocation",
                "geolocation_zip_code_prefix,geolocation_lat,geolocation_lng",
                "123,2,4",
                "123,4,6",
            )
            write(
                "orders",
                "order_id,customer_id,order_purchase_timestamp,order_approved_at",
                "1,c1,2018-03-01,2018-03-02",
                "2,c2,2018-04-01,2018-04-02",
                "3,c3,2018-06-14,2018-06-15",
                "4,c4,2018-08-01,2018-08-02",
            )
            write(
                "order_items",
                "order_id,seller_id,product_id,price,freight_value",
                "1,a,p,10,2",
                "1,a,p,20,3",
                "2,a,p,15,2",
                "2,b,p,25,1",
                "3,a,p,5,1",
                "4,b,q,10,1",
            )
            write("customers", "customer_id,customer_unique_id", "c1,x", "c2,x", "c3,x", "c4,y")
            write("products", "product_id,product_category_name", "p,livros", "q,jogos")
            write(
                "categories",
                "product_category_name,product_category_name_english",
                "livros,books",
                "jogos,games",
            )
            write("order_payments", "order_id,payment_value", "1,35", "2,43", "3,6")
            write(
                "order_reviews",
                "order_id,review_score,review_answer_timestamp",
                "1,2,2018-03-05",
                "2,1,2018-04-08",
                "3,2,2018-06-20",
            )
            for name in OLIST:
                with (
                    self.subTest(name=name),
                    patch.dict(os.environ, {"OLIST_DATA_DIR": tmp}),
                    patch("kurveclient.login"),
                    patch("kurveclient._tfm.hosted_estimator") as hosted,
                    patch("kurveclient.prepare", side_effect=check_inputs),
                    self.assertRaises(InputsChecked),
                ):
                    run_example(EXAMPLES / f"{name}.py")
                if name in HOSTED:
                    hosted.assert_called_once_with("tabicl", binary=True)
                else:
                    hosted.assert_not_called()

    def test_olist_tabicl_keeps_seller_histories_and_scores_in_order(self):
        import math

        import numpy as np
        import pandas as pd

        # Run the two self-contained scoring cells without credentials or GPU calls.
        notebook = json.loads((EXAMPLES / "olist_seller_churn_tabicl.ipynb").read_text())
        scope = dict(
            np=np,
            math=math,
            pd=pd,
            window=pd.Timedelta(days=30),
            test=SimpleNamespace(feature_columns=["signal", "last_order"]),
        )
        for cell in notebook["cells"]:
            code = "".join(cell["source"])
            if code.startswith(("def features(", "def score_split(")):
                exec(code, scope)

        query = pd.DataFrame(
            {
                "seller_id": list("helbickjdagf"),
                "as_of": pd.Timestamp("2018-06-15"),
                "signal": np.arange(12) / 12,
                "last_order": pd.Timestamp("2018-06-10"),
            },
            index=range(30, 42),
        )
        history = pd.concat(
            [
                query.assign(as_of=pd.Timestamp("2018-04-15"), last_order=pd.NaT, churn=0),
                query.assign(
                    as_of=pd.Timestamp("2018-05-15"),
                    last_order=pd.Timestamp("2018-05-14"),
                    churn=1,
                ),
            ],
            ignore_index=True,
        )

        class Model:
            limits = {"context_rows": 100, "query_rows": 100, "cells": 32}

            def fit(self, X, y):
                self.inputs = X
                self.labels = y

            def predict_proba(self, X):
                batches.append((self.inputs, self.labels, X))
                return np.column_stack([1 - X.signal, X.signal])

        batches = []
        risks = scope["score_split"](history, query, Model(), "Test")
        np.testing.assert_allclose(risks, query.signal)
        self.assertGreater(len(batches), 1)
        self.assertEqual(sum(len(rows) for rows, _, _ in batches), len(history))
        for rows, labels, scores in batches:
            self.assertEqual(rows.columns.tolist(), ["signal", "last_order"])
            self.assertEqual(set(labels), {0, 1})
            self.assertLessEqual(rows.size + scores.size, Model.limits["cells"])
            self.assertEqual(set(rows.last_order), {0.0, 86400.0})
            self.assertCountEqual(rows.signal, list(scores.signal) * 2)

    @unittest.skipUnless(find_spec("relbench") and find_spec("catboost"), "Install .[examples]")
    def test_stack_examples_keep_original_tables_and_keys(self):
        import pandas as pd

        # Exercise the actual Parquet inputs without downloading RelBench or fitting a model.
        times = pd.to_datetime(["2020-01-01", "2020-02-01"])
        frames = {
            "users": pd.DataFrame({"Id": [1, 2], "CreationDate": times}),
            "badges": pd.DataFrame({"UserId": [1, 2], "Date": times, "Name": ["A", "B"]}),
            "posts": pd.DataFrame({"Id": [3, 4], "OwnerUserId": [1, None], "CreationDate": times}),
            "comments": pd.DataFrame({"UserId": [2, -1], "PostId": [3, 4], "CreationDate": times}),
            "votes": pd.DataFrame({"UserId": [None, 1], "PostId": [3, 4], "CreationDate": times}),
            "postHistory": pd.DataFrame({"UserId": [2], "PostId": [3]}),
            "postLinks": pd.DataFrame({"PostId": [3], "RelatedPostId": [4]}),
        }
        db = SimpleNamespace(table_dict={k: SimpleNamespace(df=v) for k, v in frames.items()})
        dataset = Mock(test_timestamp=pd.Timestamp("2021-01-01"))
        task = dataset.load_task.return_value
        task.get_db.return_value = db
        task.timedelta = pd.Timedelta(days=91)

        class InputsChecked(Exception):
            pass

        def check_inputs(target, folder, **options):
            self.assertEqual(target["entity"], "users.Id")
            self.assertIsNone(options["sample_size"])
            self.assertEqual(options["lookback_days"], 3650)
            for name, frame in frames.items():
                pd.testing.assert_frame_equal(
                    pd.read_parquet(Path(folder) / f"{name}.parquet"), frame
                )
            activity = Path(folder) / "activity.parquet"
            if engagement:
                self.assertEqual(target["event"], "activity.CreationDate")
                self.assertEqual(target["eligible_from"], "first_event")
                self.assertEqual(pd.read_parquet(activity).UserId.tolist(), [1, 2, 1])
            else:
                self.assertEqual(target["event"], "badges.Date")
                self.assertFalse(activity.exists())
            raise InputsChecked

        with (
            patch("relbench.load_dataset", return_value=dataset),
            patch("kurveclient.login"),
            patch("kurveclient.predict", side_effect=check_inputs),
        ):
            for engagement in (False, True):
                script = "relbench_stack_engagement.py" if engagement else "relbench_stack.py"
                with self.subTest(script=script):
                    task.get_db.reset_mock()
                    with self.assertRaises(InputsChecked):
                        run_example(EXAMPLES / script)
                    task.get_db.assert_called_once_with(upto_test_timestamp=True)

    @unittest.skipUnless(find_spec("relbench") and find_spec("catboost"), "Install .[examples]")
    def test_badge_learners_share_rows_and_score_in_task_order(self):
        import numpy as np
        import pandas as pd
        from sklearn.metrics import roc_auc_score

        cutoff = pd.Timestamp("2021-01-01")
        ids = np.arange(1201)  # Exercise both groups, including an uneven split.
        labels = ids % 2

        def snapshot(days):
            date = cutoff - pd.Timedelta(days=days)
            return pd.DataFrame(
                {
                    "Id": ids,
                    "as_of": date,
                    "event_date": date - pd.to_timedelta(ids + 1, unit="s"),
                    "signal": labels * 0.8 + 0.1,
                }
            )

        data = SimpleNamespace(
            training=snapshot(180).assign(outcome=labels),
            validation=snapshot(90).assign(outcome=labels),
            scoring=snapshot(0),
            feature_columns=["event_date", "signal"],
            graph={"workspace": {"compute_graph_url": "example"}},
        )
        dataset = Mock(test_timestamp=cutoff)
        task = dataset.load_task.return_value
        task.time_col, task.entity_col, task.target_col = "date", "user", "earned"
        task.get_db.return_value.table_dict = {}
        test = pd.DataFrame({"date": cutoff, "user": ids, "earned": labels})
        test = test.sample(frac=1, random_state=1)
        task.get_table.return_value.df = test
        task.evaluate.side_effect = lambda p: {"roc_auc": roc_auc_score(test.earned, p)}

        observed = []

        class Learner:
            classes_ = [1, 0]  # The positive class need not be the last column.

            def __init__(self, *args, **kwargs):
                pass

            def fit(self, x, y):
                observed.append([x, y])
                return self

            def predict_proba(self, x):
                observed[-1].append(x)
                return np.column_stack([x[:, 1], 1 - x[:, 1]])

        modules = {
            "tabpfn": SimpleNamespace(
                TabPFNClassifier=SimpleNamespace(create_default_for_version=Learner)
            ),
            "tabpfn.constants": SimpleNamespace(ModelVersion=SimpleNamespace(V3="v3")),
            "tabicl": SimpleNamespace(TabICLClassifier=Learner),
        }
        with (
            patch("relbench.load_dataset", return_value=dataset),
            patch("kurveclient.login"),
            patch("kurveclient.prepare", return_value=data) as prepare,
            patch("kurveclient.show_graph") as show_graph,
            patch("catboost.CatBoostClassifier", Learner),
            patch.dict(sys.modules, modules),
        ):
            result = run_example(EXAMPLES / "relbench_stack_learners.py")
        prepare.assert_called_once()
        show_graph.assert_called_once_with(data)
        self.assertEqual(prepare.call_args.kwargs, {"lookback_days": 3650, "sample_size": None})
        self.assertEqual(len(observed), 6)
        for i, (train, y, score) in enumerate(observed):
            self.assertEqual(train.shape, (2 * len(score), 2))
            np.testing.assert_array_equal(train[:, 0], np.tile(score[:, 0], 2))
            for actual, expected in zip((train, y, score), observed[i % 2]):
                np.testing.assert_array_equal(actual, expected)
        self.assertTrue(result["results"]["ROC AUC"].eq(1.0).all())
        self.assertEqual(task.evaluate.call_count, 3)

    def test_synthetic_examples(self):
        import kurveclient

        for name in ("demo", "revenue"):
            with self.subTest(name=name):
                with (
                    patch.object(kurveclient, "login") as login,
                    patch.object(
                        kurveclient,
                        "predict",
                        side_effect=partial(kurveclient.predict, offline=True),
                    ) as run,
                ):
                    run_example(EXAMPLES / f"{name}.py")
                login.assert_called_once_with()
                run.assert_called_once()

    @unittest.skipUnless(LIVE, LIVE_SETUP)
    def test_terminal(self):
        for script in sorted(EXAMPLES.glob("*.py")):
            if script.stem in HOSTED:  # Live RelBench tests must not incur GPU charges.
                continue
            if not script.read_text().startswith("# %%"):
                continue
            with self.subTest(script=script.name), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, str(script)],
                    check=False,
                    cwd=directory,
                    env=dict(os.environ, PYTHONPATH=str(ROOT)),
                    capture_output=True,
                    text=True,
                    timeout=7200 if script.stem == "relbench_stack_learners" else 900,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.strip())
                if script.stem == "olist_seller_churn":
                    self.assertIn("Validation ROC AUC", result.stdout)
                    self.assertIn("recency_roc_auc", result.stdout)
                    self.assertIn("average_precision", result.stdout)
                elif script.stem == "relbench_avito_tasks":
                    self.assertIn("user-visits", result.stdout)
                    self.assertIn("user-clicks", result.stdout)
                    self.assertIn("paper_RDL", result.stdout)
                elif script.stem == "relbench_stack_learners":
                    for expected in ("CatBoost", "TabPFN", "TabICL", "Paper test ROC AUC"):
                        self.assertIn(expected, result.stdout)
                elif script.stem.startswith("relbench_"):
                    self.assertIn("Generated", result.stdout)
                    self.assertIn("Holdout metrics", result.stdout)
                    if script.stem == "relbench_avito":
                        self.assertIn("Official user-visits coverage", result.stdout)
                    else:
                        self.assertIn("LightGBM", result.stdout)
                        self.assertNotIn("Run with sample_size = None", result.stdout)

    @unittest.skipUnless(LIVE, LIVE_SETUP)
    def test_notebooks_in_fresh_kernels(self):
        import nbformat
        from nbclient import NotebookClient

        for path in sorted(EXAMPLES.glob("*.ipynb")):
            if path.stem in HOSTED:
                continue
            with self.subTest(notebook=path.name), tempfile.TemporaryDirectory() as directory:
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                timeout = 7200 if path.stem == "relbench_stack_learners" else 900
                NotebookClient(notebook, timeout=timeout, kernel_name="python3").execute(
                    cwd=directory,
                    env=dict(os.environ, PYTHONPATH=str(ROOT)),
                )
