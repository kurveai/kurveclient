import io
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import kurveclient
from kurveclient._plan import Workspace


class GraphDisplayTests(unittest.TestCase):
    def setUp(self):
        self.graph = {
            "entity": "customers.id",
            "label": {"event": "orders.at", "operation": "exists", "horizon": "30d"},
            "lookback_days": 90,
            "sources": {
                "r0": {"table": "orders", "join": "customer_id", "clock": "at"},
                "r1": {"table": "sessions", "join": "customer_id", "clock": "started_at"},
                "r2": {
                    "table": "items",
                    "parent": "orders",
                    "parent_key": "order_id",
                    "join": "order_id",
                    "clock": "created",
                },
                "r3": {
                    "table": "products",
                    "parent": "items",
                    "parent_key": "product_id",
                    "join": "id",
                    "clock": None,
                    "reduce": False,
                },
            },
            "skipped": ["invoices"],
            "operations": [{"opval": "PRIVATE_SQL"}],
        }

    def test_text_includes_only_the_selected_tree_and_handles_legacy_sources(self):
        before = deepcopy(self.graph)
        out = io.StringIO()
        with redirect_stdout(out):
            kurveclient.show_graph(self.graph)
        text = out.getvalue()
        self.assertIn("exists(orders.at) over the next 30d", text)
        self.assertIn("customers.id = orders.customer_id", text)
        self.assertIn("label source", text)
        self.assertIn("orders.order_id = items.order_id", text)
        self.assertIn("products [r3, lookup]", text)
        self.assertIn("items.product_id = products.id", text)
        self.assertLess(text.index("products"), text.index("sessions"))
        self.assertIn("Outside this plan: invoices", text)
        self.assertNotIn("PRIVATE_SQL", text)
        self.assertNotIn("http", text)
        self.assertEqual(before, self.graph)

    def test_schema_shows_ambiguous_joins_and_isolated_tables(self):
        schema = kurveclient.SchemaGraph(
            source_id=1,
            graph_id=2,
            build_id=3,
            schema_graph_url="https://demo.kurve.ai/graphviz/2",
            tables={"users": {}, "posts": {}, "tags": {}},
            relationships=[
                {"table": "posts", "join": field, "parent": "users", "parent_key": "id"}
                for field in ("owner", "editor")
            ],
        )
        out = io.StringIO()
        kurveclient.show_graph(schema, file=out)
        self.assertIn("users.id <- posts.owner", out.getvalue())
        self.assertIn("users.id <- posts.editor", out.getvalue())
        self.assertIn("No joins: tags", out.getvalue())
        self.assertIn(schema.schema_graph_url, out.getvalue())
        self.assertNotIn("Open compute graph", out.getvalue())

    def test_notebook_links_escape_names_and_file_forces_plain_text(self):
        workspace = Workspace(source_id=2, graph_id=7, compute_graph_id=9).links()
        self.graph.update(workspace=workspace, revision=4, skipped=["<script>", "\x1b[2J"])
        self.graph["label"].update(operation="sum", value="orders.amount")
        render = Mock()
        modules = {
            "IPython": SimpleNamespace(get_ipython=lambda: SimpleNamespace(kernel=True)),
            "IPython.display": SimpleNamespace(display=render),
        }
        with patch.dict(sys.modules, modules):
            kurveclient.show_graph(SimpleNamespace(graph=self.graph))
            rendered = render.call_args.args[0]
            html = rendered["text/html"]
            text = rendered["text/plain"]
            self.assertIn("sum(orders.amount)", text)
            self.assertIn("revision 4", text)
            self.assertNotIn("\x1b", text)
            self.assertIn("&lt;script&gt;", html)
            self.assertNotIn("<script>", html)
            for name in ("compute_graph_url", "schema_graph_url"):
                self.assertIn(workspace[name], text)
                self.assertIn(f'href="{workspace[name]}"', html)
            out = io.StringIO()
            kurveclient.show_graph(self.graph, file=out)
            self.assertEqual(out.getvalue(), text + "\n")
            render.assert_called_once()
            workspace["compute_graph_url"] = "javascript:alert(1)"
            kurveclient.show_graph(self.graph)
            self.assertNotIn("javascript:", str(render.call_args))

    def test_invalid_input_explains_the_supported_results(self):
        with self.assertRaisesRegex(TypeError, "prepare"):
            kurveclient.show_graph(None)
