"""Run a saved graph's SQL expressions against bounded in-memory snapshots."""

import json
import re
from typing import Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

# Parse expressions with the same DuckDB version used to run them. No statements,
# table references, extension functions, or arbitrary server-generated code.
FUNCTIONS = frozenset(
    """
    + - * / % // ** abs round floor ceil ceiling greatest least sqrt power log ln exp
    coalesce nullif ifnull lower upper length trim count count_star count_if sum avg
    min max median stddev stddev_pop stddev_samp variance var_pop var_samp bool_and bool_or
    date_diff datediff date_part date_trunc year month day hour minute second epoch
""".split()
)
CLASSES = {
    "COLUMN_REF",
    "CONSTANT",
    "COMPARISON",
    "CONJUNCTION",
    "CASE",
    "PARAMETER",
    "BETWEEN",
    "FUNCTION",
    "CAST",
    "OPERATOR",
}
CASTS = {
    "INTEGER",
    "BIGINT",
    "FLOAT",
    "DOUBLE",
    "DECIMAL",
    "BOOLEAN",
    "DATE",
    "TIMESTAMP",
    "VARCHAR",
    "INTERVAL",
}
CONFIG = {
    "threads": 1,
    "enable_external_access": False,
    "allow_unsigned_extensions": False,
    "autoload_known_extensions": False,
    "autoinstall_known_extensions": False,
}


class Operation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    optype: Literal["aggfunc", "where", "select"]
    opval: str = Field(min_length=1, max_length=4096)


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    node_prefix: str
    method_name: Literal["do_filters", "do_reduce", "do_labels", "do_annotate"]
    method_ops: list[Operation] = Field(max_length=128)
    date_filter_ops: list[Operation] = Field(max_length=16)


def _validate(tree, depth=0):
    if depth > 64:
        raise ValueError("SQL expression too complex.")
    if isinstance(tree, list):
        for item in tree:
            _validate(item, depth + 1)
    if not isinstance(tree, dict):
        return
    if (
        ("class" in tree and tree["class"] not in CLASSES)
        or ("function_name" in tree and tree["function_name"] not in FUNCTIONS)
        or ("cast_type" in tree and tree["cast_type"]["id"] not in CASTS)
        or tree.get("schema")
        or tree.get("catalog")
        or tree.get("export_state")
        or tree.get("orders")
        or tree.get("identifier", "cut") != "cut"
        or len(tree.get("column_names", [])) > 1
    ):
        raise ValueError("Unsupported operation in the saved Python graph.")
    for child in tree.values():
        _validate(child, depth + 1)


def _expression(con, operation, kind):
    if operation.optype != kind:
        raise ValueError("Unexpected SQL operation type.")
    text = "SELECT " + operation.opval
    parsed = json.loads(
        con.execute(
            "SELECT json_serialize_sql(?, skip_empty:=true, skip_null:=true)", [text]
        ).fetchone()[0]
    )
    statements = parsed.get("statements", [])
    if len(statements) != 1:
        raise ValueError("Expected one SQL expression.")
    query = statements[0]["node"]
    if (
        set(query) != {"type", "select_list", "from_table", "aggregate_handling"}
        or query["type"] != "SELECT_NODE"
        or query["from_table"]["type"] != "EMPTY"
        or len(query["select_list"]) != 1
    ):
        raise ValueError("SQL operations cannot change the input relation.")
    expr = query["select_list"][0]
    _validate(expr)
    alias = expr.get("alias", "")
    if (kind == "where" and alias) or (
        kind in ("aggfunc", "select")
        and (not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", alias) or alias.lower() == "__kurve_id")
    ):
        raise ValueError("Invalid operation alias.")
    # Re-emit the parsed expression, dropping any comments or statement delimiters.
    sql = con.execute("SELECT json_deserialize_sql(json_serialize_sql(?))", [text]).fetchone()[0]
    if not sql.startswith("SELECT "):
        raise ValueError("Expected a SQL expression.")
    return sql[7:], alias


def compile_operations(plan, records):
    expected = {("entity", "do_filters")}
    event = plan.label.event.split(".")[0]
    for i, source in enumerate(plan.sources):
        expected.add((f"r{i}", "do_reduce" if source.reduce else "do_annotate"))
        if source.table == event:
            expected.add((f"r{i}", "do_labels"))
    queries = {}
    with duckdb.connect(config=CONFIG) as con:
        for record in records:
            key = (record.node_prefix, record.method_name)
            optional = plan.version == 3 and key == ("entity", "do_annotate")
            if (key not in expected and not optional) or key in queries:
                raise ValueError("Unexpected SQL operation record.")
            kind = "select" if record.method_name == "do_annotate" else "aggfunc"
            fields = [_expression(con, op, kind) for op in record.method_ops]
            names = [name for _, name in fields]
            if len({name.lower() for name in names}) != len(names):
                raise ValueError("Duplicate feature alias.")
            if record.method_name == "do_labels" and names != ["outcome"]:
                raise ValueError("Expected one outcome operation.")
            if record.method_name == "do_filters" and fields:
                raise ValueError("Unexpected eligibility calculation.")
            if {"__kurve_id", "__kurve_fk"}.intersection(n.lower() for n in names):
                raise ValueError("The join key cannot be overwritten.")
            if record.method_name == "do_annotate" and record.date_filter_ops:
                raise ValueError("Projections cannot drop rows.")
            conditions = [_expression(con, op, "where")[0] for op in record.date_filter_ops]
            query = "SELECT __kurve_id" + "".join(", " + sql for sql, _ in fields)
            query += " FROM snapshot"
            if conditions:
                query += " WHERE " + " AND ".join(f"({sql})" for sql in conditions)
            if fields and record.method_name != "do_annotate":
                query += " GROUP BY __kurve_id"
            params = con.extract_statements(query)
            if len(params) != 1 or params[0].named_parameters - {"cut"}:
                raise ValueError("Unexpected SQL statement or parameter.")
            queries[key] = (
                (query, bool(params[0].named_parameters))
                if fields or key[0] == "entity" or record.method_name == "do_annotate"
                else None
            )
    if not expected.issubset(queries):
        raise ValueError("Incomplete SQL operations for the saved graph.")
    return queries


def _run(con, query, rows, cut):
    sql, bind_cut = query
    con.register("snapshot", rows)
    try:
        return con.execute(sql, {"cut": cut} if bind_cut else {}).df()
    except duckdb.Error as exc:
        raise ValueError(f"Saved SQL operation failed: {exc}") from exc
    finally:
        con.unregister("snapshot")


def operation_snapshot(con, plan, tables, parent, sources, cut, training):
    """Clip raw inputs before any editable SQL so edits cannot move rows across cutoffs."""
    root = plan.entity.split(".")[0]
    eligible = tables[root].copy(deep=False)
    eligible[plan.eligible_from] = parent.start
    eligible["__kurve_id"] = parent.id
    ids = _run(con, plan._queries["entity", "do_filters"], eligible.loc[parent.start < cut], cut)
    ids = ids["__kurve_id"].sort_values().reset_index(drop=True)
    if ids.empty:
        raise ValueError(f"No eligible entities at {cut}.")
    if plan.version == 3:
        return _tree_snapshot(con, plan, tables, eligible, sources, ids, cut, training)
    start = cut - pd.Timedelta(days=plan.lookback_days)
    features, y = [], None
    for i, source in enumerate(plan.sources):
        prefix = f"r{i}"
        prepared = sources[source.table]
        frame = tables[source.table].copy(deep=False)
        frame[source.clock] = prepared.ts
        frame["__kurve_id"] = prepared.fk
        for index, column in enumerate(source.measures):
            frame[column] = prepared[f"v{index}"]
        if "amount" in prepared:
            frame[plan.label.value.split(".")[1]] = prepared.amount
        history = (prepared.ts < cut) & (prepared.ts > start)
        query = plan._queries[prefix, "do_reduce"]
        if query:
            block = _run(con, query, frame.loc[history], cut).set_index("__kurve_id")
            features.append(block.reindex(ids).add_prefix(prefix + "_"))
        if training and (prefix, "do_labels") in plan._queries:
            end = cut + pd.Timedelta(plan.label.horizon)
            labels = (prepared.ts > cut) & (prepared.ts < end)
            if "_match" in prepared:
                labels &= prepared["_match"]
            result = _run(con, plan._queries[prefix, "do_labels"], frame.loc[labels], cut)
            y = ids.map(result.set_index("__kurve_id")["outcome"]).fillna(0)
            if plan.label.operation == "exists":
                if not y.isin([0, 1]).all():
                    raise ValueError("An exists label must return zero or one.")
                y = y.astype(int)
            else:
                y = y.astype(float)
    return ids, features, y


def _tree_snapshot(con, plan, tables, eligible, sources, ids, cut, training):
    """Replay a server-planned tree bottom up, keeping one row per lookup key."""
    root = plan.entity.split(".")[0]
    event = plan.label.event.split(".")[0]
    start = cut - pd.Timedelta(days=plan.lookback_days)
    children = {}
    blocks = {}
    outcome = None
    for link in plan.sources:
        children.setdefault(link.parent, []).append(link)

    def attach(table, frame):
        added = []
        for child in children.get(table, []):
            block = blocks.pop(child.table)
            if not len(block.columns):
                continue
            if not block.index.is_unique or {c.lower() for c in frame}.intersection(
                c.lower() for c in block
            ):
                raise ValueError(f"Non-unique lookup key or duplicate feature for {child.table}.")
            # The key comes from the verified comparison, never from an edited expression.
            left = frame.copy(deep=False)
            left["__kurve_fk"] = frame[child.parent_key]
            con.register("base_rows", left)
            con.register("child_rows", block.reset_index(names="__kurve_fk"))
            try:
                frame = con.sql(
                    "SELECT * EXCLUDE (__kurve_fk) FROM base_rows "
                    "LEFT JOIN child_rows USING (__kurve_fk)"
                ).df()
            finally:
                con.unregister("base_rows")
                con.unregister("child_rows")
            added.extend(block.columns)
        return frame, added

    for i in reversed(range(len(plan.sources))):
        link = plan.sources[i]
        prefix, table = f"r{i}", link.table
        raw = tables[table]
        if link.reduce:
            prepared = sources[table]
            # A missing owner at any point in the path means this row has
            # no entity. Keep it out of feature SQL, including window functions.
            clipped = prepared.fk.notna() & (prepared.ts > start) & (prepared.ts < cut)
            frame = raw.loc[clipped, link.columns].copy()
            frame[link.clock] = prepared.ts.loc[clipped]
            if training and table == event:
                future = (prepared.ts > cut) & (
                    prepared.ts < cut + pd.Timedelta(plan.label.horizon)
                )
                if "_match" in prepared:
                    future &= prepared["_match"]
                labels = raw.loc[future, link.columns].copy()
                labels[link.clock] = prepared.ts.loc[future]
                labels["__kurve_id"] = prepared.fk.loc[future]
                if "amount" in prepared:
                    labels[plan.label.value.split(".")[1]] = prepared.amount.loc[future]
                totals = _run(con, plan._queries[prefix, "do_labels"], labels, cut)
                outcome = ids.map(totals.set_index("__kurve_id")["outcome"]).fillna(0)
                if plan.label.operation == "exists":
                    if not outcome.isin([0, 1]).all():
                        raise ValueError("An exists label must return zero or one.")
                    outcome = outcome.astype(int)
        else:
            frame = raw.loc[:, link.columns].copy()
        frame["__kurve_id"] = frame[link.join]
        frame, extra = attach(table, frame)
        query = plan._queries[prefix, "do_reduce" if link.reduce else "do_annotate"]
        block = (
            _run(con, query, frame, cut).set_index("__kurve_id")
            if query
            else pd.DataFrame(index=frame["__kurve_id"].drop_duplicates())
        )
        if not link.reduce and extra:
            block = block.join(frame.set_index("__kurve_id")[extra], validate="one_to_one")
        blocks[table] = block

    base = eligible.loc[eligible["__kurve_id"].isin(ids)]
    base, extra = attach(root, base)
    values = base.set_index("__kurve_id")[extra]
    annotate = plan._queries.get(("entity", "do_annotate"))
    if annotate:
        values = values.join(
            _run(con, annotate, base, cut).set_index("__kurve_id"), validate="one_to_one"
        )
    return ids, [values.reindex(ids)] if len(values.columns) else [], outcome
