from __future__ import annotations


import json
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_FIXTURE_PATH = Path("data/lineage_fixture_expanded.json")




def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))




def load_graph(fixture_path: Path | str = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    path = Path(fixture_path)
    data = json.loads(path.read_text(encoding="utf-8"))


    nodes = {n["id"]: n for n in data.get("nodes", [])}
    upstream: dict[str, list[tuple[str, str]]] = defaultdict(list)
    downstream: dict[str, list[tuple[str, str]]] = defaultdict(list)


    for edge in data.get("edges", []):
        src = edge["src"]
        dst = edge["dst"]
        etype = edge.get("type", "RELATED_TO")
        downstream[src].append((dst, etype))
        upstream[dst].append((src, etype))


    return {
        "snapshot_ts": data.get("snapshot_ts", ""),
        "nodes": nodes,
        "edges": data.get("edges", []),
        "upstream": upstream,
        "downstream": downstream,
        "duplicate_columns": data.get("duplicate_columns", []),
    }




def _bfs_trace(
    node_id: str,
    max_hops: int,
    adjacency: dict[str, list[tuple[str, str]]],
    direction: str,
    fixture_path: Path | str = DEFAULT_FIXTURE_PATH,
) -> dict[str, Any]:
    graph = load_graph(fixture_path)
    snapshot_ts = graph["snapshot_ts"]
    nodes = graph["nodes"]


    if node_id not in nodes:
        return {
            "found": False,
            "snapshot_ts": snapshot_ts,
            "source": node_id,
            "direction": direction,
            "citations": [],
            "tags": [],
            "results": [],
            "error": f"Node '{node_id}' not found in lineage graph.",
        }


    visited = {node_id}
    queue: deque[tuple[str, int, list[str]]] = deque([(node_id, 0, [])])
    results: list[dict[str, Any]] = []
    citations = {node_id}
    tags = set(nodes[node_id].get("tags", []))


    while queue:
        curr, hop, path = queue.popleft()
        if hop >= max_hops:
            continue
        for nxt, etype in adjacency.get(curr, []):
            edge_str = (
                f"{curr} -[{etype}]-> {nxt}"
                if direction == "downstream"
                else f"{nxt} -[{etype}]-> {curr}"
            )
            next_path = path + [edge_str]
            meta = nodes.get(nxt, {})
            nxt_tags = meta.get("tags", [])
            tags.update(nxt_tags)
            citations.add(nxt)


            results.append(
                {
                    "node_id": nxt,
                    "type": meta.get("type", "Unknown"),
                    "hop": hop + 1,
                    "owner": meta.get("owner", "unknown"),
                    "etl_status": meta.get("etl_status", "UNKNOWN"),
                    "last_success_ts": meta.get("last_success_ts"),
                    "tags": nxt_tags,
                    "path": next_path,
                }
            )
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, hop + 1, next_path))


    return {
        "found": True,
        "snapshot_ts": snapshot_ts,
        "source": node_id,
        "direction": direction,
        "max_hops": max_hops,
        "citations": sorted(citations),
        "tags": sorted(tags),
        "results": results,
    }




def trace_upstream(args: dict[str, Any]) -> dict[str, Any]:
    node_id = str(args["node_id"])
    max_hops = int(args.get("max_hops", 4))
    fixture_path = args.get("fixture_path", DEFAULT_FIXTURE_PATH)
    graph = load_graph(fixture_path)
    return _bfs_trace(node_id, max_hops, graph["upstream"], "upstream", fixture_path)




def trace_downstream(args: dict[str, Any]) -> dict[str, Any]:
    node_id = str(args["node_id"])
    max_hops = int(args.get("max_hops", 4))
    fixture_path = args.get("fixture_path", DEFAULT_FIXTURE_PATH)
    graph = load_graph(fixture_path)
    return _bfs_trace(node_id, max_hops, graph["downstream"], "downstream", fixture_path)




def check_freshness(args: dict[str, Any]) -> dict[str, Any]:
    stale_hours = float(args.get("stale_hours", 24))
    include_failed_etl = bool(args.get("include_failed_etl", True))
    fixture_path = args.get("fixture_path", DEFAULT_FIXTURE_PATH)


    graph = load_graph(fixture_path)
    snapshot_ts = graph["snapshot_ts"]
    ref_dt = _parse_ts(snapshot_ts)


    flagged: list[dict[str, Any]] = []
    citations: set[str] = set()
    tags: set[str] = set()


    for node_id, node in sorted(graph["nodes"].items()):
        status = node.get("etl_status", "UNKNOWN")
        last_ts = node.get("last_success_ts")
        age_hours: float | None = None
        if last_ts:
            age_hours = round((ref_dt - _parse_ts(last_ts)).total_seconds() / 3600, 1)


        is_stale = age_hours is not None and age_hours > stale_hours
        is_failed = include_failed_etl and status != "OK"


        if is_stale or is_failed:
            node_tags = node.get("tags", [])
            citations.add(node_id)
            tags.update(node_tags)
            flagged.append(
                {
                    "node_id": node_id,
                    "type": node.get("type", "Unknown"),
                    "owner": node.get("owner", "unknown"),
                    "etl_status": status,
                    "age_hours": age_hours,
                    "last_success_ts": last_ts,
                    "tags": node_tags,
                    "sme_notes": node.get("sme_notes", ""),
                }
            )


    return {
        "snapshot_ts": snapshot_ts,
        "stale_hours_threshold": stale_hours,
        "flagged_count": len(flagged),
        "citations": sorted(citations),
        "tags": sorted(tags),
        "flagged_nodes": flagged,
    }