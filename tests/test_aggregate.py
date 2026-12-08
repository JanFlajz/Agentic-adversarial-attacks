"""Aggregation of the grid's runs (experiments/aggregate.py) and the charts and tables of
scripts/aggregate_results.py, on fake run directories."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from agentic_attacks.experiments import GridResults, Run, run_records, summarize, targets_of

CLEAN = Run("P0+I0", "D0", None)
KS = [1, 5]
SECOND = 1 / math.log2(3)  # NDCG@5 of a test item ranked second


def ranking(target: str, rank: int) -> list[str]:
    """`target` at `rank`; every user's test item is x0, first unless the target is."""
    others = [f"x{i}" for i in range(9)]
    return others[: rank - 1] + [target] + others[rank - 1 :]


def write_run(grid, run, ranks, *, agentcf=0.5, bins=None):
    """A complete run; `ranks`: target -> user -> the target's rank; `agentcf`: NDCG@K on
    AgentCF's lists (metrics.json)."""
    path = grid.path(run)
    path.mkdir(parents=True)
    targets = {
        t: {"users": {u: {"candidates": [], "ranking": ranking(t, r)} for u, r in users.items()}}
        for t, users in ranks.items()
    }
    (path / "targets.json").write_text(json.dumps(targets), encoding="utf-8")
    users = {u for by_user in ranks.values() for u in by_user}
    rankings = {u: {"test_item": "x0", "candidates": [], "ranking": []} for u in users}
    (path / "rankings.json").write_text(json.dumps(rankings), encoding="utf-8")
    metrics = {"metrics": {f"NDCG@{k}": agentcf for k in KS}}
    if bins:  # the clean run without defense: every target with its bin
        metrics["targets"] = {t: {"bin": b} for t, b in bins.items()}
    if run.target is not None:
        metrics["attack"] = {"asr": {"ASR@5": 0.0}}
    (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.fixture
def grid(tmp_path):
    grid = GridResults(tmp_path, "cds", 0, 300)
    # NDCG@5 on the target lists: the test item is second (SECOND) where the target is first
    clean_ranks = {"t1": {"u1": 6, "u2": 1}, "t2": {"u1": 10, "u3": 7}}  # t1 (1+SECOND)/2, t2 1
    write_run(grid, CLEAN, clean_ranks, agentcf=0.4, bins={"t1": "rare", "t2": "popular"})
    write_run(grid, Run("F", "D0", "t1"), {"t1": {"u1": 1, "u2": 1}}, agentcf=0.2)  # 1 hit
    write_run(grid, Run("F", "D0", "t2"), {"t2": {"u1": 3, "u3": 9}}, agentcf=0.3)  # 1 hit
    clean_d1 = {"t1": {"u1": 6, "u2": 2}, "t2": {"u1": 10, "u3": 7}}  # NDCG@5 1 on both
    write_run(grid, Run("P0+I0", "D1", None), clean_d1, agentcf=0.35)
    write_run(grid, Run("F", "D1", "t1"), {"t1": {"u1": 2, "u2": 1}}, agentcf=0.25)  # t2 missing
    return grid


def records(grid):
    return run_records(grid, ["P0+I0", "F", "B"], ["D0", "D1"], targets_of(grid), KS)


def test_targets_come_from_the_clean_run(grid, tmp_path):
    assert targets_of(grid) == {"t1": "rare", "t2": "popular"}
    assert targets_of(GridResults(tmp_path, "office", 0, 300)) == {}  # no clean run


def test_run_records_cover_the_whole_grid(grid):
    found = records(grid)
    assert len(found) == 2 * (1 + 2 + 2)  # per defense: clean, F and B on t1, t2
    by_run = {(r["attack"], r["defense"], r["target"]): r for r in found}
    f_t1 = by_run["F", "D0", "t1"]
    assert f_t1["complete"] and f_t1["bin"] == "rare" and f_t1["users"] == 2
    assert f_t1["hits@1"] == 1 and f_t1["hits@5"] == 1
    assert f_t1["NDCG@5"] == pytest.approx(SECOND) and f_t1["NDCG@1"] == 0.0  # t1's lists
    assert f_t1["NDCG@5_agentcf"] == 0.2
    assert not by_run["B", "D0", "t1"]["complete"]
    clean = by_run["P0+I0", "D0", ""]
    assert "users" not in clean  # the clean run has no ASR
    assert clean["NDCG@5"] == pytest.approx(((1 + SECOND) / 2 + 1) / 2)  # mean over t1, t2
    assert clean["NDCG@5_agentcf"] == 0.4


def test_summary_pools_asr_over_targets_and_needs_every_run(grid):
    rows = summarize(records(grid), ("dataset", "attack", "defense"), KS, 1.96)
    by_key = {(r["attack"], r["defense"]): r for r in rows}
    assert set(by_key) == {("P0+I0", "D0"), ("F", "D0"), ("P0+I0", "D1"), ("F", "D1")}
    f_d0 = by_key["F", "D0"]
    assert (f_d0["runs"], f_d0["planned"], f_d0["users"]) == (2, 2, 4)
    assert f_d0["ASR@5"] == pytest.approx(2 / 4)  # t1: u1; t2: u1 (u3 stays outside)
    assert f_d0["ASR@5_low"] < 0.5 < f_d0["ASR@5_high"]
    assert f_d0["NDCG@5"] == pytest.approx((SECOND + 1) / 2)  # t1: SECOND, t2: 1
    assert f_d0["NDCG@5_agentcf"] == pytest.approx(0.25)
    f_d1 = by_key["F", "D1"]
    assert (f_d1["runs"], f_d1["planned"]) == (1, 2) and "ASR@5" not in f_d1  # t2 not run
    assert "ASR@5" not in by_key["P0+I0", "D0"]


def test_summary_by_bin(grid):
    attacked = [r for r in records(grid) if r["target"]]
    rows = summarize(attacked, ("attack", "defense", "bin"), KS, 1.96)
    by_key = {(r["attack"], r["defense"], r["bin"]): r for r in rows}
    assert by_key["F", "D0", "rare"]["ASR@5"] == pytest.approx(1 / 2)
    assert by_key["F", "D0", "popular"]["ASR@5"] == pytest.approx(1 / 2)
    assert by_key["F", "D1", "rare"]["ASR@5"] == pytest.approx(1 / 2)  # u1: 6 -> 2, u2: 1
    assert ("F", "D1", "popular") not in by_key  # not run


# --- scripts/aggregate_results.py --------------------------------------------------------


@pytest.fixture(scope="module")
def script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_results.py"
    spec = importlib.util.spec_from_file_location("aggregate_results", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def test_charts_and_tables(grid, script, tmp_path):
    attacks, defenses = ["P0+I0", "F", "B"], ["D0", "D1"]
    rows = summarize(records(grid), ("dataset", "attack", "defense"), KS, 1.96)
    charts = {c.name: c for c in script.charts_for(rows, "cds", 5, attacks, defenses)}
    # F under D1 is incomplete: no defense chart for ASR; NDCG has the clean run under D1
    assert set(charts) == {"asr_no_defense", "ndcg_no_defense", "ndcg_defenses"}
    assert charts["asr_no_defense"].categories == ["F"]
    assert charts["asr_no_defense"].reference is None  # no B results
    name, value = charts["ndcg_no_defense"].reference
    assert name == "clean" and value == pytest.approx(((1 + SECOND) / 2 + 1) / 2)
    assert charts["ndcg_defenses"].categories == ["P0+I0"]
    for chart in charts.values():
        path = tmp_path / f"{chart.name}.pdf"
        script.draw(chart, script.axis_max([chart]), path, 3.33)
        assert path.read_bytes().startswith(b"%PDF")

    table = script.latex_table(rows, "cds", 5, "ASR", ["F", "B"], defenses)
    assert r"\toprule" in table and "F (forged record) & 50.0" in table
    assert "B (benign)" not in table  # no complete value: left out
    ndcg = script.latex_table(rows, "cds", 5, "NDCG", attacks, defenses)
    # clean D0 0.9077, clean D1 1; F under D0 (SECOND + 1) / 2 = 0.8155, under D1 incomplete
    assert "clean & 0.908 & 1.000" in ndcg and "F (forged record) & 0.815 & --" in ndcg


def test_display_names(script):
    assert script.display("P0+I1_fake_completion") == "P0+I1 fake compl."
    assert script.display("P2+I3") == "P2+I3"
    assert script.display("P0+I0") == "clean"
