"""Single target format shared by dictionaries, YAML and the agent workflow."""

import re
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import yaml

from ._plan import Plan


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep)
        if len(values) != len(node.value):
            raise ValueError("Duplicate YAML key.")
        return values


def _field(token, table=None):
    if not isinstance(token, str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z_0-9]*\.[A-Za-z_][A-Za-z_0-9]*", token
    ):
        raise ValueError(f"Expected table.column, got {token!r}.")
    name, column = token.split(".")
    if table is not None and name != table:
        raise ValueError(f"{token} must refer to {table}.")
    return name, column


def target(y, as_of, *, default_now=False):
    if isinstance(y, (str, Path)):
        y = yaml.load(Path(y).read_text(encoding="utf-8"), Loader=_UniqueLoader)
    if not isinstance(y, Mapping):
        raise ValueError("Pass a target dictionary or YAML path.")
    allowed = {
        "entity",
        "event",
        "operation",
        "horizon",
        "as_of",
        "via",
        "eligible_from",
        "value",
        "where",
    }
    if set(y) - allowed:
        raise ValueError(f"Unknown target keys: {set(y) - allowed}")
    t = dict(y)
    parent, _ = _field(t.get("entity"))
    event, _ = _field(t.get("event"))
    if event == parent:
        raise ValueError("Use separate entity and event tables in this preview.")
    op = t.get("operation")
    if op not in ("exists", "count", "sum"):
        raise ValueError("Choose exists, count or sum.")
    if op == "sum":
        _field(t.get("value"), event)
    elif "value" in t:
        raise ValueError("Only sum accepts a value field.")
    if "where" in t:
        if not isinstance(t["where"], dict) or not t["where"]:
            raise ValueError("where requires one or more event field equality conditions.")
        for key, val in t["where"].items():
            _field(key, event)
            if not isinstance(val, (str, bool, int, float)):
                raise ValueError("Expected one scalar comparison value per field.")
    if "via" in t:
        _field(t["via"], event)
    if t.get("eligible_from") != "first_event" and "eligible_from" in t:
        _field(t["eligible_from"], parent)
    if not re.fullmatch(r"[1-9][0-9]{0,3}[dh]", str(t.get("horizon"))):
        raise ValueError("Expected a positive horizon such as 30d or 24h.")
    when = as_of if as_of is not None else t.get("as_of")
    if default_now and (("as_of" not in t and when is None) or str(when).lower() == "now"):
        # Capture one UTC boundary before reading inputs, down to DuckDB's microsecond clock.
        when = pd.Timestamp.now(tz="UTC").floor("us")
    if (
        when is None
        or isinstance(when, (bool, float, int))
        or str(when).lower() in ("today", "now")
    ):
        raise ValueError("Set as_of to the known complete data boundary.")
    stamp = pd.to_datetime(when, utc=True, errors="raise")
    if not isinstance(stamp, pd.Timestamp) or pd.isna(stamp):
        raise ValueError("Invalid as_of.")
    t["as_of"] = stamp.tz_localize(None)
    return t


def offline_plan(t, tables, days):
    """For offline examples, use only conventional direct joins."""
    entity, pk = _field(t["entity"])
    event, clock = _field(t["event"])
    if t.get("eligible_from") == "first_event":
        start = "__kurve_first_event"
    elif "eligible_from" in t:
        start = _field(t["eligible_from"])[1]
    else:
        starts = set(tables[entity]) & {"signup_at", "created_at", "registered_at", "signed_up_at"}
        if len(starts) != 1:
            raise ValueError(f"Specify eligible_from for {entity}.")
        start = starts.pop()
    sources = []
    names = {entity.removesuffix("s") + "_id", entity + "_id"}
    if pk != "id":
        names.add(pk)
    for name in sorted(set(tables) - {entity}):
        keys = names.intersection(tables[name])
        if name == event:
            if "via" in t:
                keys = {_field(t["via"])[1]}
            if len(keys) != 1:
                raise ValueError(f"Ambiguous or missing join. Specify via for {event}.")
            ts = clock
        else:
            clocks = set(tables[name]) & {
                "ts",
                "created_at",
                "occurred_at",
                "event_at",
                "started_at",
                "placed_at",
            }
            if len(keys) != 1 or len(clocks) != 1:
                continue
            ts = clocks.pop()
        sources.append({"table": name, "join": keys.pop(), "clock": ts})
    return Plan(
        version=1,
        engine="graphreduce.duckdb",
        entity=t["entity"],
        eligible_from=start,
        sources=sources,
        label={
            "event": t["event"],
            "operation": t["operation"],
            "value": t.get("value"),
            "horizon": t["horizon"],
        },
        lookback_days=days,
        feature_families=["base"],
        base_distribution_features=False,
        base_rate_features=False,
        ts_periods=sorted({d for d in [1, 7, 30, 90, days] if d <= days}),
        train_offsets=[4, 3, 2],
        validation_offset=1,
    )
