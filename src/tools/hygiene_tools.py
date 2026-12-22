from __future__ import annotations


from pathlib import Path
from typing import Any, Literal


from src.tools.graph_tools import DEFAULT_FIXTURE_PATH, load_graph, trace_downstream


Severity = Literal["LOW", "MEDIUM", "HIGH"]




def find_duplicate_columns(args: dict[str, Any]) -> dict[str, Any]:
    cluster_filter = args.get("cluster")
    table_filter = args.get("table_id")
    fixture_path = args.get("fixture_path", DEFAULT_FIXTURE_PATH)


    graph = load_graph(fixture_path)
    clusters = graph["duplicate_columns"]
    citations: set[str] = set()
    tags: set[str] = set()
    matches: list[dict[str, Any]] = []


    for entry in clusters:
        cluster_name = entry.get("cluster", "")
        canonical = entry.get("canonical", "")
        variants = entry.get("variants", [])


        if cluster_filter and cluster_name != cluster_filter:
            continue


        all_refs = [canonical, *variants]
        if table_filter and not any(ref.startswith(f"{table_filter}.") for ref in all_refs):
            continue


        referenced_nodes = {ref.rsplit(".", 1)[0] for ref in all_refs if "." in ref}
        for nid in referenced_nodes:
            node = graph["nodes"].get(nid)
            if node:
                citations.add(nid)
                tags.update(node.get("tags", []))


        matches.append(
            {
                "cluster": cluster_name,
                "canonical": canonical,
                "variants": variants,
                "variant_count": len(variants),
            }
        )


    return {
        "snapshot_ts": graph["snapshot_ts"],
        "cluster_count": len(matches),
        "citations": sorted(citations),
        "tags": sorted(tags),
        "clusters": matches,
    }




def simulate_column_change(args: dict[str, Any]) -> dict[str, Any]:
    table_id = str(args["table_id"])
    column_name = str(args["column_name"])
    change_type = str(args.get("change_type", "TYPE_NARROWING"))
    max_hops = int(args.get("max_hops", 4))
    fixture_path = args.get("fixture_path", DEFAULT_FIXTURE_PATH)


    downstream = trace_downstream(
        {"node_id": table_id, "max_hops": max_hops, "fixture_path": fixture_path}
    )
    if not downstream.get("found"):
        return {
            "found": False,
            "snapshot_ts": downstream["snapshot_ts"],
            "table_id": table_id,
            "column_name": column_name,
            "severity": "LOW",
            "citations": [],
            "tags": [],
            "error": downstream.get("error", "Target table not found."),
        }


    impacted = downstream["results"]
    observed_tags = set(downstream["tags"])


    if "REGULATORY" in observed_tags or "HIGH_SEVERITY" in observed_tags:
        severity: Severity = "HIGH"
    elif impacted or change_type in {"RENAME", "DROP", "TYPE_NARROWING"}:
        severity = "MEDIUM"
    else:
        severity = "LOW"


    # Surface any duplicate column clusters touching this table/column
    dup_info = find_duplicate_columns({"table_id": table_id, "fixture_path": fixture_path})
    related_clusters = [
        c
        for c in dup_info["clusters"]
        if column_name in c["canonical"] or any(column_name in v for v in c["variants"])
    ]


    citations = sorted(set(downstream["citations"]) | set(dup_info["citations"]))


    return {
        "found": True,
        "snapshot_ts": downstream["snapshot_ts"],
        "table_id": table_id,
        "column_name": column_name,
        "change_type": change_type,
        "severity": severity,
        "requires_hitl": severity == "HIGH",
        "impacted_count": len(impacted),
        "impacted_consumers": impacted,
        "related_duplicate_clusters": related_clusters,
        "citations": citations,
        "tags": sorted(observed_tags | set(dup_info["tags"])),
    }