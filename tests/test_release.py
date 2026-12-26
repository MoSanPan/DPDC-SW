"""Regression checks for the published region and event schema."""

import json

import pytest

from dpdc_sw import DPDCConfig, DPDCSW, release_to_dict, result_to_dict


def make_model():
    return DPDCSW(DPDCConfig(
        x_max=22, y_max=22, grid_size=22, radius=2.5, min_pts=10,
        window_size=1, epsilon=100, seed=42, enable_topology_certificates=True,
    ))


def test_border_regions_and_core_events_use_the_same_coordinates():
    model = make_model()
    left, middle, right = ([(x, 10.5)] * 30 for x in (6.5, 10.5, 14.5))
    apart = left + right
    joined = apart + middle
    previous = []
    observed = set()
    for ts, points in enumerate([apart, joined, apart, [], left, [(7.5, 10.5)] * 30]):
        result = model.step(ts, points)
        snapshot = result.clusters
        payload = json.loads(json.dumps(release_to_dict(model, result)))
        assert set(payload) == {"time", "clusters", "events"}
        assert payload["time"] == ts
        regions = payload["clusters"]
        assert len(regions) == len(snapshot.components)
        current = []
        for label, component in enumerate(snapshot.components):
            expected = [
                list(model.grid.to_xy(cell))
                for cell, owner in enumerate(snapshot.cell_labels)
                if owner == label
            ]
            assert regions[label] == expected
            cores = [list(model.grid.to_xy(cell)) for cell in sorted(component)]
            assert len(cores) < len(expected)
            current.append(cores)

        assert len(payload["events"]) == len(snapshot.events)
        for record, raw in zip(payload["events"], snapshot.events):
            observed.add(record["type"])
            assert set(record) == {"time", "type", "before", "after"}
            assert record["time"] == ts and record["type"] == raw["type"]
            for side, components in [("before", previous), ("after", current)]:
                expected = [[list(model.grid.to_xy(c)) for c in part] for part in raw[side]]
                assert record[side] == expected
                assert all(part in components for part in expected)
        previous = current
    assert observed == {"birth", "death", "merge", "split", "shrink"}


def test_empty_snapshot_and_diagnostic_compatibility():
    model = make_model()
    result = model.step(0, [])
    assert release_to_dict(model, result) == {"time": 0, "clusters": [], "events": []}
    assert "certificates" in result_to_dict(model, result)


@pytest.mark.parametrize("example", ["minimal_stream", "csv_stream"])
def test_examples_emit_only_public_fields(example, monkeypatch, capsys):
    from examples import csv_stream, minimal_stream
    from pathlib import Path

    csv_file = Path(__file__).resolve().parents[1] / "dataset" / "synthetic.csv"
    monkeypatch.setattr("sys.argv", ["csv_stream", "--input", str(csv_file)])
    {"minimal_stream": minimal_stream, "csv_stream": csv_stream}[example].main()
    snapshots = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert snapshots
    assert all(set(row) == {"time", "clusters", "events"} for row in snapshots)
