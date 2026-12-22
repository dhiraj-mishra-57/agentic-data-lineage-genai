from __future__ import annotations
from typing import Any, Callable

from src.tools.graph_tools import check_freshness, trace_downstream, trace_upstream
from src.tools.hygiene_tools import find_duplicate_columns, simulate_column_change


ToolFn = Callable[[dict[str, Any]], dict[str, Any]]


TOOLS: dict[str, ToolFn] = {
    "trace_upstream": trace_upstream,
    "trace_downstream": trace_downstream,
    "check_freshness": check_freshness,
    "find_duplicate_columns": find_duplicate_columns,
    "simulate_column_change": simulate_column_change,
}


DEFAULT_ROLE_TOOLS: dict[str, set[str]] = {
    "analyst": {"trace_upstream", "trace_downstream", "check_freshness", "find_duplicate_columns"},
    "reg_reporting": set(TOOLS.keys()),
    "admin": set(TOOLS.keys()),
}