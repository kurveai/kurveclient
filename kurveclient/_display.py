"""Render a saved client graph locally, without fetching data or running a plan."""

import sys
from collections import defaultdict
from html import escape
from urllib.parse import urlsplit

from ._plan import SchemaGraph


def _schema(schema):
    # Schemas can have cycles, multiple joins between two tables, and isolated nodes.
    lines = [f"Schema graph #{schema.graph_id}  |  {len(schema.tables)} tables"]
    connected = set()
    for edge in schema.relationships:
        connected.update([edge.parent, edge.table])
        lines.append(f"{edge.parent}.{edge.parent_key} <- {edge.table}.{edge.join}")
    if isolated := sorted(set(schema.tables) - connected):
        lines.append("No joins: " + ", ".join(isolated))
    return lines, [("Open schema graph", schema.schema_graph_url)]


def _compute(graph):
    root, key = graph["entity"].split(".", 1)
    label = graph["label"]
    event = label["event"]
    outcome = label.get("value") or event
    workspace = graph.get("workspace", {})
    title = "Compute graph"
    if graph_id := workspace.get("compute_graph_id"):
        title += f" #{graph_id}"
    if revision := graph.get("revision"):
        title += f"  |  revision {revision}"
    lines = [
        title,
        f"History: {graph['lookback_days']} days  |  "
        f"Target: {label['operation']}({outcome}) over the next {label['horizon']}",
        "",
        f"{root}.{key}  [entity]",
    ]
    children = defaultdict(list)
    for prefix, source in graph["sources"].items():
        children[source.get("parent") or root].append((prefix, source))

    def visit(parent, indent):
        branch = children.pop(parent, [])
        for i, (prefix, source) in enumerate(branch):
            table = source["table"]
            join = f"{parent}.{source.get('parent_key') or key} = {table}.{source['join']}"
            role = "lookup"
            if source.get("reduce", True):
                role = f"history on {source['clock']}"
            if table == event.split(".", 1)[0]:
                role += ", label source"
            last = i == len(branch) - 1
            lines.append(f"{indent}{'`--' if last else '|--'} {table} [{prefix}, {role}]")
            child_indent = indent + ("    " if last else "|   ")
            lines.append(f"{child_indent}{join}")
            visit(table, child_indent)

    visit(root, "")
    if skipped := graph.get("skipped"):
        lines.extend(["", "Outside this plan: " + ", ".join(skipped)])
    return lines, [
        ("Open compute graph", workspace.get("compute_graph_url")),
        ("Open schema graph", workspace.get("schema_graph_url")),
    ]


def _is_link(url):
    if not isinstance(url, str) or not url.isprintable():
        return False
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        return False


def show_graph(result, *, file=None):
    """Show joins used by prepare() or predict(), or all joins from infer_schema().

    Accepts the result itself or its graph dictionary. Jupyter displays clickable
    graph links. Pass a text stream as file to write the terminal view anywhere.
    No data rows, SQL expressions or credentials are included.
    """
    if isinstance(result, SchemaGraph):
        lines, links = _schema(result)
    else:
        graph = getattr(result, "graph", result)
        if not isinstance(graph, dict) or not {"entity", "label", "sources"} <= graph.keys():
            raise TypeError("Pass a prepare(), predict() or infer_schema() result or a graph.")
        lines, links = _compute(graph)

    links = [(name, url) for name, url in links if _is_link(url)]
    # A file or column name may contain terminal control characters.
    body = "\n".join("".join(c if c.isprintable() else "?" for c in line) for line in lines)
    text = body + "".join(f"\n{name}: {url}" for name, url in links)
    if file is None and "IPython" in sys.modules:
        from IPython import get_ipython

        if getattr(get_ipython(), "kernel", None) is not None:
            from IPython.display import display

            anchors = " &nbsp; ".join(
                f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">'
                f"{name} &#8599;</a>"
                for name, url in links
            )
            html = (
                '<div style="border-left:3px solid #22ab82;padding:6px 14px">'
                f'<pre style="overflow:auto;line-height:1.55">{escape(body)}</pre>{anchors}</div>'
            )
            display({"text/plain": text, "text/html": html}, raw=True)
            return
    print(text, file=file)
