"""Declarative GraphReduce plans. Only schema profiles leave this process."""

import hmac
import json
import os
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Annotated, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from . import auth
from ._operations import Record, compile_operations


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Source(_Strict):
    table: str
    join: str
    clock: str | None
    reduce: bool = True
    columns: list[str] = Field(default_factory=list, max_length=128)
    primary_key: str | None = None
    parent: str | None = None
    parent_key: str | None = None
    measures: list[str] = Field(default_factory=list, max_length=4)

    def comparison(self):
        if self.reduce:
            return Check(
                table=self.table, join=self.join, parent=self.parent, parent_key=self.parent_key
            )
        return Check(
            table=self.parent, join=self.parent_key, parent=self.table, parent_key=self.join
        )


class Check(_Strict):
    table: str
    join: str
    parent: str
    parent_key: str

    def edge(self):
        return self.table, self.join, self.parent, self.parent_key


class SchemaChallenge(_Strict):
    version: Literal[2]
    session: str = Field(min_length=1, max_length=800000)
    checks: list[Check] = Field(max_length=128)


class Challenge(SchemaChallenge):
    checks: list[Check] = Field(min_length=1, max_length=128)


class Label(_Strict):
    event: str
    operation: Literal["exists", "count", "sum"]
    value: str | None
    horizon: str


Days = Annotated[int, Field(ge=1, le=3650)]


class Plan(_Strict):
    _queries: dict | None = PrivateAttr(default=None)
    _revision: int | None = PrivateAttr(default=None)
    _operations: list[Record] = PrivateAttr(default_factory=list)
    version: Literal[1, 2, 3]
    engine: Literal["graphreduce.duckdb"]
    entity: str
    eligible_from: str
    sources: list[Source] = Field(min_length=1, max_length=128)
    label: Label
    lookback_days: Days
    feature_families: list[Literal["base"]] = Field(min_length=1, max_length=1)
    base_distribution_features: Literal[False]
    base_rate_features: Literal[False]
    ts_periods: list[Days] = Field(min_length=1, max_length=32)
    train_offsets: list[int] = Field(min_length=1, max_length=32)
    validation_offset: int

    def check(self, target, tables, days, verified):
        parent, pk = target["entity"].split(".")
        if self.version not in (2, 3):
            raise ValueError("Unsupported Kurve prediction plan version.")
        if self.version == 3 and any(
            str(c).lower() in {"__kurve_id", "__kurve_fk"}
            for frame in tables.values()
            for c in frame
        ):
            raise ValueError("The columns __kurve_id and __kurve_fk are reserved for execution.")
        event, clock = target["event"].split(".")
        expected = {key: target.get(key) for key in Label.model_fields}
        if self.entity != target["entity"] or self.label.model_dump() != expected:
            raise ValueError("The plan does not match the requested target.")
        if target.get("eligible_from") == "first_event":
            if self.eligible_from != "__kurve_first_event":
                raise ValueError("Expected first-event eligibility in the plan.")
        elif self.eligible_from not in tables[parent] or (
            "eligible_from" in target
            and f"{parent}.{self.eligible_from}" != target["eligible_from"]
        ):
            raise ValueError("Invalid entity eligibility timestamp in the plan.")
        if self.lookback_days != days or max(self.ts_periods) > days:
            raise ValueError("Invalid feature window in the plan.")
        offsets = self.train_offsets + [self.validation_offset]
        if offsets != sorted(set(offsets), reverse=True) or min(offsets) < 1 or max(offsets) > 100:
            raise ValueError("Invalid historical windows in the plan.")
        if self.ts_periods != sorted(set(self.ts_periods)):
            raise ValueError("Invalid feature periods in the plan.")
        seen = {parent}
        timed = {parent}
        nullable = set()
        for source in self.sources:
            name = source.table
            if name in seen or name not in tables:
                raise ValueError("Invalid source table in the plan.")
            edge = source.comparison().edge()
            if (
                source.parent not in seen
                or edge not in verified
                or (source.reduce and source.parent == parent and source.parent_key != pk)
            ):
                raise ValueError(f"Unverified or out-of-order join for {name}.")
            if (
                source.join == source.clock
                or source.join not in tables[name]
                or (source.reduce and source.clock not in tables[name])
                or (not source.reduce and (source.clock is not None or self.version != 3))
            ):
                raise ValueError(f"Unknown join key or clock for {name}.")
            if source.reduce and (
                source.parent in nullable or tables[name][source.join].isna().any()
            ):
                if self.version != 3 or name == event:
                    raise ValueError(
                        f"Missing parent keys on the label path or legacy plan for {name}."
                    )
                nullable.add(name)
            if self.version == 3 and (
                not set(source.columns).issubset(tables[name])
                or source.join not in source.columns
                or (source.reduce and source.clock not in source.columns)
                or len({c.lower() for c in source.columns}) != len(source.columns)
            ):
                raise ValueError(f"Invalid projection for {name}.")
            if len(set(source.measures)) != len(source.measures) or any(
                col in (source.join, source.clock)
                or col not in tables[name]
                or not pd.api.types.is_numeric_dtype(tables[name][col])
                for col in source.measures
            ):
                raise ValueError(f"Invalid historical measure for {name}.")
            if name == event and (
                source.clock != clock
                or (
                    "via" in target
                    and (source.parent != parent or f"{name}.{source.join}" != target["via"])
                )
            ):
                raise ValueError("The planned event join does not match the target.")
            seen.add(name)
            if source.reduce and source.parent in timed:
                timed.add(name)
        if event not in timed:
            raise ValueError("The plan is missing the event table.")


def _kind(column):
    values = column.dropna()
    if pd.api.types.is_datetime64_any_dtype(values) or pd.api.types.infer_dtype(values) in {
        "date",
        "datetime",
    }:
        return "timestamp"
    if pd.api.types.is_bool_dtype(values):
        return "other"
    if pd.api.types.is_numeric_dtype(values):
        return "number"
    if pd.api.types.is_string_dtype(values):
        if (
            len(values)
            and values.str.len().min() >= 8
            and pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce").notna().all()
        ):
            return "timestamp"
        return "text"
    return "other"


def _run_checks(checks, tables, metadata, *, allow_nullable=False):
    # Only permit equality checks between named columns of the user's input.
    # Neither identifiers nor expressions from the server become SQL.
    seen = set()
    for check in checks:
        table, fk, parent, pk = check.edge()
        kind = metadata.get(table, {}).get(fk)
        if (
            table == parent
            or check.edge() in seen
            or kind not in ("number", "text")
            or kind != metadata.get(parent, {}).get(pk)
        ):
            raise ValueError("Invalid Kurve relationship check.")
        seen.add(check.edge())

    results = []
    verified = set()
    with duckdb.connect(config={"threads": 1}) as con:
        for check in checks:
            table, fk, parent, pk = check.edge()
            con.register("children", tables[table][fk].to_frame("fk"))
            con.register("parents", tables[parent][pk].to_frame("pk"))
            # A semi-join cannot inflate coverage when parent keys repeat.
            counts = con.execute("""
                SELECT count(*), count(fk), count(DISTINCT fk),
                       (SELECT count(*) FROM children SEMI JOIN parents ON fk = pk),
                       (SELECT count(*) FROM parents),
                       (SELECT count(pk) FROM parents),
                       (SELECT count(DISTINCT pk) FROM parents)
                FROM children
            """).fetchone()
            fields = (
                "rows",
                "non_null",
                "distinct",
                "matched",
                "parent_rows",
                "parent_non_null",
                "parent_distinct",
            )
            results.append(dict(zip(fields, counts)))
            rows, non_null, _, matched, parent_rows, _, parent_distinct = counts
            required = non_null if allow_nullable else rows
            if 0 < required == matched and 0 < parent_rows == parent_distinct:
                verified.add(check.edge())
    return results, verified


class Workspace(_Strict):
    source_id: int = Field(gt=0)
    graph_id: int = Field(gt=0)
    compute_graph_id: int = Field(gt=0)

    def links(self):
        # Build links against the authenticated server origin only.
        return {
            **self.model_dump(),
            "home_url": f"{auth.API_BASE}/?source_id={self.source_id}",
            "schema_graph_url": f"{auth.API_BASE}/graphviz/{self.graph_id}",
            "compute_graph_url": (
                f"{auth.API_BASE}/v1/graph/{self.graph_id}/computegraph/"
                f"{self.compute_graph_id}/visualize"
            ),
        }


class Proposed(_Strict):
    data: Challenge


class _SchemaBuild(_Strict):
    source_id: int = Field(gt=0)
    build_id: int = Field(gt=0)
    awaiting_review: bool


class _BuildResponse(_Strict):
    data: _SchemaBuild


class ProposedSchema(_Strict):
    data: SchemaChallenge | None


class _SchemaData(_Strict):
    source_id: int = Field(gt=0)
    graph_id: int = Field(gt=0)
    relationships: list[Check] = Field(max_length=128)


class _SchemaResponse(_Strict):
    data: _SchemaData


class SchemaGraph(_SchemaData):
    build_id: int
    tables: dict[str, dict[str, str]]
    schema_graph_url: str


class Planned(_Strict):
    data: Plan
    workspace: Workspace | None = None
    operations: list[Record] | None = Field(default=None, max_length=260)


class Saved(_Strict):
    revision: int = Field(gt=0)
    operations: list[Record] = Field(min_length=1, max_length=260)
    data: Plan
    workspace: Workspace
    filtered: bool


def _read(response, model):
    response.raise_for_status()
    try:
        return model.model_validate(response.json())
    except (TypeError, ValidationError) as exc:
        raise ValueError("Unsupported Kurve prediction plan or relationship check.") from exc


def _filter_id(where):
    """Keep distinct filtered targets separate without disclosing the filter."""
    # Keep a random key per server across logins. A plain digest would let a
    # server guess low-cardinality values such as status codes.
    path = auth._config().with_suffix(".filter-key")
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(os.urandom(32))
            tmp.flush()
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass  # A concurrent first run installed the key.
    encoded = json.dumps(where, sort_keys=True).encode()
    return hmac.digest(path.read_bytes(), encoded, "sha256").hex()


def _post_response(path, payload, *, where=None):
    # Older clients require every timed row to have a parent. Older servers
    # ignore the capability and return the original, stricter plan.
    options = {"headers": {"X-Kurve-Nullable-Features": "1"}} if path == "/complete" else {}
    if where:
        options["headers"] = {"X-Kurve-Filter-Id": _filter_id(where)}
    response = auth._signed_request(
        f"{auth.API_BASE}/v1/client/inference{path}", "post", payload, **options
    )
    if response.status_code == 400:
        raise ValueError(response.json().get("error", "Invalid prediction target."))
    if response.status_code == 404:
        if path.startswith("/schema"):
            raise RuntimeError("Update or restart Kurve to enable schema build review.")
        raise RuntimeError(
            "This Kurve server does not support prediction plans with local checks."
        )
    if response.status_code == 413:
        raise ValueError("Schema profile exceeds the server limit. Use fewer tables or columns.")
    return response


def _post(path, payload, model):
    return _read(_post_response(path, payload), model)


def read_tables(path_to_data):
    directory = Path(path_to_data).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("Pass the directory containing your CSV or Parquet files.")
    files = sorted(
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in (".csv", ".parquet") and not f.name.startswith(".")
    )
    if (
        not files
        or len({f.stem for f in files}) != len(files)
        or any(f.is_symlink() for f in files)
    ):
        raise ValueError("Use distinct CSV or Parquet table names and no symlinks.")
    return {
        f.stem: (
            pd.read_csv(f)
            if f.suffix.lower() == ".csv"
            else pd.read_parquet(f).reset_index(drop=True)
        )
        for f in files
    }


def _types(tables):
    return {
        name: {col: _kind(table[col].head(100)) for col in table} for name, table in tables.items()
    }


def _review_schema(tables, metadata, open_browser):
    # Check every row locally. Send only the names of eligible columns.
    eligible = {
        name: [
            col
            for col, kind in columns.items()
            if kind in ("number", "text")
            and len(tables[name])
            and tables[name][col].notna().all()
            and tables[name][col].is_unique
        ]
        for name, columns in metadata.items()
    }
    build = _post(
        "/schema/builds", {"tables": metadata, "eligible_primary_keys": eligible}, _BuildResponse
    ).data
    url = f"{auth.API_BASE}/?source_id={build.source_id}&review_primary_keys={build.build_id}"
    if build.awaiting_review:
        print(
            f"Schema build #{build.build_id}: confirm primary keys in Kurve. "
            f"Keep Python running.\n{url}",
            flush=True,
        )
        if open_browser:
            webbrowser.open(url)
    status_url = f"{auth.API_BASE}/v1/client/inference/schema/builds/{build.build_id}"
    deadline = time.monotonic() + 900
    while True:
        response = auth._signed_request(status_url, "get")
        if response.status_code == 409:
            raise RuntimeError("This schema build has stopped. Run infer_schema() to start again.")
        if response.status_code == 400:
            raise ValueError(response.json().get("error", "Unable to plan relationship checks."))
        challenge = _read(response, ProposedSchema).data
        if challenge is not None:
            return build, challenge
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Review the primary keys and rerun infer_schema() to resume. {url}"
            )
        time.sleep(2)


def infer_schema(path, *, open_browser=True) -> SchemaGraph:
    """Infer a private schema graph from CSV/Parquet files, without a target or training.

    Confirm the suggested primary keys in Kurve while this call waits. Use
    open_browser=False to print the review link without opening a tab.
    Only schema metadata, eligible key names and aggregate relationship checks
    go to Kurve. Files, sample rows and the directory path stay on this machine.
    """
    tables = read_tables(path)
    metadata = _types(tables)
    build, challenge = _review_schema(tables, metadata, open_browser)
    results, verified = _run_checks(challenge.checks, tables, metadata, allow_nullable=True)
    saved = _post(
        "/complete", {"session": challenge.session, "results": results}, _SchemaResponse
    ).data
    if saved.source_id != build.source_id or any(
        link.edge() not in verified for link in saved.relationships
    ):
        raise ValueError("The schema contains an unverified relationship.")
    return SchemaGraph(
        **saved.model_dump(),
        build_id=build.build_id,
        tables=metadata,
        schema_graph_url=f"{auth.API_BASE}/graphviz/{saved.graph_id}",
    )


def saved_plan(target, tables, days, compute_graph_id, *, inferred=None):
    response = auth._signed_request(
        f"{auth.API_BASE}/v1/client/compute-graphs/{compute_graph_id}", "get"
    )
    if response.status_code == 404:
        raise ValueError("Saved compute graph not found for this account.")
    saved = _read(response, Saved)
    if saved.workspace.compute_graph_id != compute_graph_id:
        raise ValueError("The server returned a different compute graph.")
    if saved.filtered != bool(target.get("where")):
        raise ValueError("The saved graph requires the original filter setting.")
    filter_id = response.headers.get("X-Kurve-Filter-Id")
    if isinstance(filter_id, str) and filter_id != _filter_id(target.get("where")):
        raise ValueError("The saved graph requires the original local filter.")
    plan = saved.data
    if inferred is not None and (saved.workspace != inferred.workspace or plan != inferred.data):
        raise ValueError("The saved graph differs from the inferred relationships.")
    if any(str(col).lower() == "__kurve_id" for table in tables.values() for col in table):
        raise ValueError("The column __kurve_id is reserved for local graph execution.")
    checks = [s.comparison() for s in plan.sources]
    _, verified = _run_checks(checks, tables, _types(tables), allow_nullable=plan.version == 3)
    plan.check(target, tables, days if days is not None else plan.lookback_days, verified)
    plan._queries = compile_operations(plan, saved.operations)
    plan._revision = saved.revision
    plan._operations = saved.operations
    return plan, saved.workspace.links()


def hosted_plan(target, tables, days, *, save_graphs, schema_graph_id=None, report=None):
    metadata = _types(tables)
    # Dates, filter values, paths and every individual column value stay local.
    fields = ("entity", "event", "operation", "value", "horizon", "eligible_from", "via")
    payload = {
        "plan_version": 3,
        "target": {key: target[key] for key in fields if key in target},
        "tables": metadata,
        "lookback_days": days,
    }
    if schema_graph_id is not None:
        payload["schema_graph_id"] = schema_graph_id
    if save_graphs:
        payload.update(save_graphs=True, filtered=bool(target.get("where")))
    response = _post_response("", payload, where=target.get("where") if save_graphs else None)
    challenge = _read(response, Proposed).data
    matched = response.headers.get("X-Kurve-Schema-Graph-Id")
    if isinstance(matched, str) and matched.isdecimal():
        if schema_graph_id and int(matched) != schema_graph_id:
            raise ValueError("The server selected a different schema graph.")
        schema_graph_id = int(matched)
    if report:
        if schema_graph_id:
            report(f"Reusing schema graph #{schema_graph_id}.")
        else:
            report("Running schema inference with Kurve.")
        report(f"Checking {len(challenge.checks)} candidate joins locally.")
    results, verified = _run_checks(challenge.checks, tables, metadata, allow_nullable=True)
    if report:
        report(f"Verified {len(verified)} joins. Resolving the compute graph for this target.")
    result = _post("/complete", {"session": challenge.session, "results": results}, Planned)
    result.data.check(target, tables, days, verified)
    if save_graphs != (result.workspace is not None):
        raise ValueError("The server did not confirm the requested graph storage setting.")
    if result.workspace and schema_graph_id and result.workspace.graph_id != schema_graph_id:
        raise ValueError("The compute graph belongs to a different schema graph.")
    # Inference may have matched an existing edited graph. Always fetch the latest
    # saved records, just as for an explicit compute_graph_id. Never replay stale SQL.
    if result.workspace:
        if report:
            report(f"Syncing compute graph #{result.workspace.compute_graph_id} from Kurve.")
        return saved_plan(target, tables, days, result.workspace.compute_graph_id, inferred=result)
    if result.data.version == 3:
        result.data._queries = compile_operations(result.data, result.operations or [])
        result.data._operations = result.operations
    return result.data, None
