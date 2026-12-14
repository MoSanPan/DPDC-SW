"""Serialize a private release without raw coordinates or point IDs."""

from __future__ import annotations

from .model import DPDCSW, StepResult


def result_to_dict(model: DPDCSW, result: StepResult) -> dict:
    """Serialize core components, events, and optional certificates.

    The clusters field contains core cells as grid coordinates. Event
    supports contain the corresponding integer cell indices.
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
