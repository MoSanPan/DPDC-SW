"""Regression tests for the seed schedule and the deterministic reference."""

import json
import sys
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from experiments import run_experiments as runner
from dpdc_sw import model as core


def tiny_spec(name="Synthetic"):
    return runner.DatasetSpec(
        name=name,
        stream=[(i, [(0.5, 0.5), (1.0, 1.0)]) for i in range(4)],
        bounds=(0.0, 4.0, 0.0, 4.0),
        radius=1.0,
        min_pts=2,
        grid_size=4,
        window_size=2,
    )


def test_require_all_configurations_and_assigned_seeds():
    seeds = [1, 2]
    axes = {"dataset": ["NYC", "TKY"], "grid_size": [48, 160]}
    frame = pd.DataFrame(
        [(d, g, s, 0.5) for d in axes["dataset"] for g in axes["grid_size"] for s in seeds],
        columns=["dataset", "grid_size", "seed", "peak"],
    )
    runner.check_repetitions(frame, seeds, required=["peak"], **axes)
    with pytest.raises(RuntimeError, match="missing"):
        runner.check_repetitions(frame.iloc[:-2], seeds, **axes)
    duplicate = frame.copy()
    duplicate.loc[0, "seed"] = 2
    with pytest.raises(RuntimeError, match="duplicate"):
        runner.check_repetitions(duplicate, seeds, **axes)
    with pytest.raises(RuntimeError, match="unexpected"):
        runner.check_repetitions(frame.assign(seed=frame.seed + 1), seeds, **axes)
    frame.loc[2, "peak"] = np.nan
    with pytest.raises(RuntimeError, match="peak"):
        runner.check_repetitions(frame, seeds, required=["peak"], **axes)


def fake_run(spec, refs, method, epsilon, seed, *, measure_memory=False, **kwargs):
    """Give each timing observation a distinct value without running the benchmark."""
    row = dict(
        dataset=spec.name, window_size=spec.window_size, method=method, epsilon=epsilon, seed=seed,
        ARI_db=1.0, runtime_ms=float(seed), runtime_p95_ms=float(seed), conn_ms=float(seed),
        peak_mem_mb=float(seed) if measure_memory else np.nan,
    )
    return row, {"grid": runner.score_events_detailed([], [])}, []


def test_reference_quality_counted_once_and_peaks_measured_per_seed(tmp_path, monkeypatch):
    spec = tiny_spec()
    seeds = runner.TEN_SEEDS
    monkeypatch.setattr(runner, "run_method_stream", fake_run)
    monkeypatch.setattr(runner, "compute_wilcoxon_table", lambda *args, **kwargs: pd.DataFrame())
    args = ([spec], {spec.name: []}, {spec.name: None}, seeds, tmp_path)
    raw, events = runner.run_exp1_and_exp4(*args)
    runner.run_exp3_ablation_and_hysteresis(*args)
    times = pd.read_csv(tmp_path / "exp1_nonprivate_timing_raw.csv")
    summary = pd.read_csv(tmp_path / "exp1_privacy_summary.csv")
    reference = summary[summary.method == "NP-DPDC"].iloc[0]
    assert times.seed.tolist() == seeds
    assert (raw.method == "NP-DPDC").sum() == reference.ARI_db_count == 1
    assert (events.method == "NP-DPDC").sum() == len(runner.EVENT_TYPES) + 1
    for metric in runner.NP_TIMING_METRICS:
        assert reference[f"{metric}_count"] == 10
        assert reference[f"{metric}_mean"] == pytest.approx(np.mean(seeds))
        assert reference[f"{metric}_std"] == pytest.approx(np.std(seeds, ddof=1))
    ablation = pd.read_csv(tmp_path / "exp3a_ablation_summary.csv")
    for table in (summary, ablation):
        assert table.loc[table.epsilon == 1, "peak_mem_mb_count"].eq(10).all()


def test_window_reference_and_timing_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "prepare_dual_references", lambda *args, **kw: ([], None))
    monkeypatch.setattr(runner, "run_method_stream", fake_run)
    monkeypatch.setattr(runner, "compute_wilcoxon_table", lambda *args, **kwargs: pd.DataFrame())
    runner.run_exp2_window_sweep([tiny_spec()], runner.TEN_SEEDS, tmp_path)
    summary = pd.read_csv(tmp_path / "exp2_window_summary.csv")
    times = pd.read_csv(tmp_path / "exp2_nonprivate_timing_raw.csv")
    assert list(times) == ["dataset", "window_size", "method", "seed", *runner.TIME_METRICS]
    assert times.groupby("window_size").seed.nunique().tolist() == [10] * 5
    reference = summary[summary.method == "NP-DPDC"]
    assert reference.ARI_db_count.eq(1).all()
    assert reference.peak_mem_mb_count.eq(0).all()
    for metric in runner.TIME_METRICS:
        assert reference[f"{metric}_count"].eq(10).all()
        assert np.allclose(reference[f"{metric}_mean"], np.mean(runner.TEN_SEEDS))


@pytest.mark.parametrize("measure_memory", [True, False])
def test_replays_time_region_transitions_but_score_once(measure_memory, monkeypatch):
    spec = tiny_spec()
    refs, grid = runner.prepare_dual_references(spec)
    score = Mock(wraps=runner.score_events_detailed)
    extract = Mock(wraps=core.release_evolution_events)
    duplicate = Mock(wraps=runner.release_evolution_events)
    monkeypatch.setattr(runner, "score_events_detailed", score)
    monkeypatch.setattr(core, "release_evolution_events", extract)
    monkeypatch.setattr(runner, "release_evolution_events", duplicate)
    _, _, measurements = runner._benchmark_reference(
        spec, refs, grid, runner.TEN_SEEDS, measure_memory=measure_memory
    )
    assert score.call_count == 1
    # This tiny stream fits entirely in the separate 12-window memory replay.
    passes = len(runner.TEN_SEEDS) * (2 if measure_memory else 1)
    assert extract.call_count == passes * len(spec.stream)
    duplicate.assert_not_called()
    assert len(measurements) == 10
    for row in measurements:
        assert ("peak_mem_mb" in row) == measure_memory
        assert all(np.isfinite(row[k]) for k in runner.TIME_METRICS)


def test_batch_duration_uses_all_requested_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "grid_sweep", lambda *args: (None, None))
    monkeypatch.setattr(runner, "load_foursquare_time_batched", lambda *args, **kw: (tiny_spec().stream, {}))
    monkeypatch.setattr(runner, "prepare_dual_references", lambda *args, **kw: ([], None))
    monkeypatch.setattr(runner, "run_method_stream", fake_run)
    _, raw = runner.run_exp5_eadf_and_batch_scalability([], runner.TEN_SEEDS, tmp_path)
    assert len(raw) == 300
    assert raw.peak_mem_mb.notna().all()
    assert raw.groupby(["dataset", "slot_hours", "method"]).seed.nunique().eq(10).all()


@pytest.mark.parametrize("method", ["DPDC-SW", "w/o Reuse", "w/o Hysteresis", "w/o EADF", "w/o Expiration"])
def test_one_extraction_per_model_step_with_custom_thresholds(method, monkeypatch):
    spec = tiny_spec()
    duplicate = Mock(wraps=runner.release_evolution_events)
    monkeypatch.setattr(runner, "release_evolution_events", duplicate)
    refs, grid = runner.prepare_dual_references(spec, s_min=1, rho=0.2)
    assert refs[0]["grid_events"] == []
    extract = Mock(wraps=core.release_evolution_events)
    score = Mock(wraps=runner.score_events_detailed)
    monkeypatch.setattr(core, "release_evolution_events", extract)
    monkeypatch.setattr(runner, "score_events_detailed", score)
    runner.run_method_stream(spec, refs, method, 1.0, 10007, s_min=1, rho=0.2, shared_grid=grid)
    assert extract.call_count == (len(refs) if method == "w/o Reuse" else len(spec.stream))
    for call in extract.call_args_list:
        assert call.kwargs["min_component_cells"] == 1
        assert call.kwargs["min_change_ratio"] == 0.2
    duplicate.assert_not_called()
    score.assert_called_once()
    assert all(event["time"] > refs[0]["time"] for event in score.call_args.args[0])


@pytest.mark.parametrize("flags,n,grids", [([], 10, 5), (["--seeds", "7"], 7, 5), (["--smoke"], 1, 2)])
def test_grid_entry_point_preserves_seed_schedule(tmp_path, monkeypatch, flags, n, grids):
    from experiments import run_grid5

    specs = [tiny_spec("NYC"), tiny_spec("TKY")]
    meta = {"NYC": {"total_records": 137657}, "TKY": {"total_records": 301371}}
    monkeypatch.setattr(run_grid5, "build_specs", lambda **kwargs: (specs, meta))
    monkeypatch.setattr(sys, "argv", ["run_grid5", "--out-dir", str(tmp_path), *flags])
    # Keep the planned resolutions, but limit the actual test geometry to four cells per side.
    make_cfg = runner.make_cfg
    monkeypatch.setattr(runner, "make_cfg", lambda *a, **kw: replace(make_cfg(*a, **kw), grid_size=4))
    run_grid5.main()
    protocol = json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["default_seeds"] == protocol["largest_grid_seeds"] == runner.TEN_SEEDS[:n]
    raw = pd.read_csv(tmp_path / "exp5a_eadf_grid_raw.csv")
    assert len(raw) == 2 * grids * 3 * n
    assert raw.groupby(["dataset", "grid_size", "backend"]).seed.nunique().eq(n).all()
    assert raw.peak_conn_mem_mb.notna().all()
    assert raw.exact_match.eq(1).all()
