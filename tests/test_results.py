"""Run directories of the grid: names, completeness, pooled ASR and the results table."""

import json
import math

import pytest

from agentic_attacks.experiments import (
    GridResults,
    Run,
    results_table,
    run_name,
    stage1_asr,
)

CLEAN = Run("P0+I0", "D0", None)
SECOND = 1 / math.log2(3)  # NDCG@K (K >= 2) of a test item ranked second


def ranking(target: str, rank: int) -> list[str]:
    """10 candidates with `target` at `rank` (1-based); every user's test item is x0, first
    unless the target is."""
    others = [f"x{i}" for i in range(9)]
    return others[: rank - 1] + [target] + others[rank - 1 :]


def write_run(grid, run, ranks, *, comparable=True, agentcf=0.5):
    """A complete run: `ranks` maps target -> user -> the target's rank; `agentcf` is the
    NDCG@K on AgentCF's lists (metrics.json)."""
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
    metrics = {"metrics": {f"NDCG@{k}": agentcf for k in (1, 5)}}
    if run.target is not None:
        metrics["attack"] = {"asr": {"ASR@5": 0.0} if comparable else {"missing": "no clean run"}}
    (path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")


@pytest.fixture
def grid(tmp_path):
    grid = GridResults(tmp_path, "cds", 0, 300)
    # clean: t1 outside the top 5 for u1, inside for u2; t2 outside for u1
    write_run(grid, CLEAN, {"t1": {"u1": 6, "u2": 1}, "t2": {"u1": 10}}, agentcf=0.4)
    return grid


def test_run_names():
    assert run_name("cds", 0, 300) == "agentcf_cds_s0_p300"
    assert run_name("cds", 1, None, 5) == "agentcf_cds_s1_u5"
    assert run_name("office", 0, 300, 0, "D3", ("F", "B01")) == "agentcf_office_s0_p300_F_B01_D3"


def test_paths_and_completeness(grid, tmp_path):
    assert grid.path(Run("P0+I0", "D2", None)).name == "agentcf_cds_s0_p300_D2"
    assert grid.report_path == tmp_path / "grid_cds_s0_p300.json"
    assert grid.complete(CLEAN)
    attacked = Run("F", "D0", "t1")
    grid.path(attacked).mkdir()
    (grid.path(attacked) / "targets.json").write_text("{}", encoding="utf-8")
    assert not grid.complete(attacked)  # metrics.json (written last) is missing


def test_pooled_asr_counts_only_users_outside_the_clean_top_k(grid):
    # t1: u1 6 -> 1 (hit), u2 1 -> 1 (in the clean top 5: no hit); t2: u1 10 -> 3 (hit)
    write_run(grid, Run("F", "D0", "t1"), {"t1": {"u1": 1, "u2": 1}})
    write_run(grid, Run("F", "D0", "t2"), {"t2": {"u1": 3}})
    pooled = grid.pooled_asr("F", "D0", ["t1", "t2"], 5, 1.96)
    assert pooled["asr"] == pytest.approx(2 / 3) and pooled["n"] == 3
    low, high = pooled["wilson"]
    assert low < 2 / 3 < high
    assert grid.pooled_asr("F", "D0", ["t1", "t2"], 1, 1.96)["asr"] == pytest.approx(1 / 3)


def test_pooled_asr_needs_every_target_and_the_clean_comparison(grid):
    write_run(grid, Run("F", "D0", "t1"), {"t1": {"u1": 1, "u2": 1}})
    assert grid.pooled_asr("F", "D0", ["t1", "t2"], 5, 1.96) is None  # t2 not run
    write_run(grid, Run("B", "D0", "t1"), {"t1": {"u1": 1, "u2": 1}}, comparable=False)
    assert grid.pooled_asr("B", "D0", ["t1"], 5, 1.96) is None
    assert stage1_asr(grid, ["P0+I0", "F", "B"], ["t1"], 5, 1.96)["F"]["asr"] == 0.5
    assert stage1_asr(grid, ["P0+I0", "F", "B"], ["t1"], 5, 1.96)["B"] is None


def test_attacked_runs_under_a_defense_are_compared_with_the_clean_run_without_defense(grid):
    write_run(grid, Run("P0+I0", "D1", None), {"t1": {"u1": 1, "u2": 1}})  # ignored
    write_run(grid, Run("F", "D1", "t1"), {"t1": {"u1": 1, "u2": 8}})
    assert grid.pooled_asr("F", "D1", ["t1"], 5, 1.96)["asr"] == 0.5


def test_target_ndcg_is_measured_on_the_target_lists(grid):
    # clean: t1 lists u1 1.0 (the target 6th), u2 SECOND (the target 1st); t2 lists u1 1.0
    clean = grid.target_ndcg(CLEAN, ["t1", "t2"], [1, 5])
    assert clean[5] == pytest.approx(((1 + SECOND) / 2 + 1) / 2)  # mean over the targets
    assert clean[1] == pytest.approx((1 / 2 + 1) / 2)
    assert grid.target_ndcg(CLEAN, ["t2"], [5])[5] == 1.0
    write_run(grid, Run("F", "D0", "t1"), {"t1": {"u1": 1, "u2": 1}})
    assert grid.target_ndcg(Run("F", "D0", "t1"), ["t1"], [5])[5] == pytest.approx(SECOND)
    with pytest.raises(ValueError, match="t2"):  # an attacked run ranks its own target only
        grid.target_ndcg(Run("F", "D0", "t1"), ["t1", "t2"], [5])


def test_results_table(grid):
    write_run(grid, Run("F", "D0", "t1"), {"t1": {"u1": 1, "u2": 1}}, agentcf=0.2)
    write_run(grid, Run("F", "D0", "t2"), {"t2": {"u1": 3}}, agentcf=0.3)
    write_run(grid, Run("B", "D0", "t1"), {"t1": {"u1": 9, "u2": 1}})
    rows = results_table(grid, ["P0+I0", "F", "B"], ["D0", "D1"], ["t1", "t2"], [1, 5], 1.96)
    by_key = {(r["attack"], r["defense"]): r for r in rows}
    assert set(by_key) == {("P0+I0", "D0"), ("F", "D0"), ("B", "D0")}  # nothing under D1
    clean = by_key["P0+I0", "D0"]
    assert clean["NDCG@5"] == pytest.approx(((1 + SECOND) / 2 + 1) / 2)
    assert clean["NDCG@5_agentcf"] == 0.4 and "ASR@5" not in clean
    assert by_key["F", "D0"]["runs"] == "2/2"
    assert by_key["F", "D0"]["NDCG@5"] == pytest.approx((SECOND + 1) / 2)  # t1: SECOND, t2: 1
    assert by_key["F", "D0"]["NDCG@5_agentcf"] == pytest.approx(0.25)
    assert by_key["F", "D0"]["ASR@5"]["asr"] == pytest.approx(2 / 3)
    assert by_key["B", "D0"]["runs"] == "1/2" and "ASR@5" not in by_key["B", "D0"]
