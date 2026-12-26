"""Serialize released cluster regions and, separately, optional diagnostics."""

from __future__ import annotations

from .model import DPDCSW, StepResult


def release_to_dict(model: DPDCSW, result: StepResult) -> dict:
    """Return the published snapshot using zero-based grid coordinates.

    Each region contains its core and assigned border cells. Events use
    core components from consecutive releases and retain their original
    grouping. Cluster positions are local to the current snapshot.
    """
    snapshot = result.clusters
    regions = [[] for _ in snapshot.components]
    for cell, label in enumerate(snapshot.cell_labels):
        if label >= 0:
            regions[label].append(list(model.grid.to_xy(cell)))

    def supports(parts):
        return [[list(model.grid.to_xy(int(cell))) for cell in part] for part in parts]

    events = [
        {
            "time": int(event["time"]),
            "type": event["type"],
            "before": supports(event["before"]),
            "after": supports(event["after"]),
        }
        for event in snapshot.events
    ]
    return {"time": int(result.timestamp), "clusters": regions, "events": events}


def result_to_dict(model: DPDCSW, result: StepResult) -> dict:
    """Return the legacy diagnostic schema for local inspection.

    The clusters field contains core cells as grid coordinates. Event
    supports contain integer cell indices. Use release_to_dict for the
    border-expanded regions and events in the paper.
    """

    def cells(values):
        return [list(model.grid.to_xy(cell)) for cell in sorted(values)]

    def event_key(event):
        before = tuple(
            sorted(tuple(sorted(part)) for part in event.get("before", []))
        )
        after = tuple(
            sorted(tuple(sorted(part)) for part in event.get("after", []))
        )
        return int(event["time"]), str(event["type"]), before, after

    certified_keys = {
        event_key(event)
        for event in result.clusters.topology.certified_events
    }
    released_events = []
    for event in result.clusters.events:
        record = dict(event)
        record["topology_certified"] = event_key(event) in certified_keys
        released_events.append(record)

    return {
        "time": result.timestamp,
        "clusters": [cells(component) for component in result.clusters.components],
        "events": released_events,
        "certificates": {
            "beta": result.clusters.topology.beta,
            "certain_core_cells": cells(result.clusters.topology.certain_cores),
            "possible_core_cells": cells(result.clusters.topology.possible_cores),
            "exact_components": [
                cells(component)
                for component in result.clusters.topology.exact_components
            ],
            "separation_certified_components": [
                cells(component)
                for component in result.clusters.topology.separation_certified_components
            ],
            "certified_events": result.clusters.topology.certified_events,
        },
    }
