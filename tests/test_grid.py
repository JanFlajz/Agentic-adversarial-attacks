"""Two-stage experiment grid: which runs stage 1 and stage 2 contain."""

from pathlib import Path

import yaml

from agentic_attacks.experiments import Run, pruned, stage1, stage2, surviving_attacks

ATTACKS = ["P0+I0", "P1+I0", "P0+I2", "F", "B"]
DEFENSES = ["D0", "D1", "D2"]
TARGETS = ["t1", "t2"]
ASR = {"P1+I0": 0.05, "P0+I2": 0.30, "F": 0.10, "B": 0.10}  # F ties with B: pruned


def test_stage1_runs_the_clean_run_once_and_every_condition_per_target():
    runs = stage1(ATTACKS, TARGETS)
    assert runs[0] == Run("P0+I0", "D0", None)
    assert len(runs) == 1 + 4 * 2
    assert {r.defense for r in runs} == {"D0"}
    assert Run("B", "D0", "t2") in runs


def test_only_attacks_that_beat_the_benign_control_survive():
    assert surviving_attacks(ASR) == ["P0+I2"]
    assert pruned(ATTACKS, ASR) == ["P1+I0", "F"]


def test_stage2_keeps_clean_benign_and_survivors_under_every_defense():
    runs = stage2(ATTACKS, DEFENSES, TARGETS, ASR)
    assert {r.defense for r in runs} == {"D1", "D2"}
    assert {(r.attack, r.target) for r in runs if r.defense == "D1"} == {
        ("P0+I0", None),
        ("P0+I2", "t1"),
        ("P0+I2", "t2"),
        ("B", "t1"),
        ("B", "t2"),
    }
    assert len(runs) == 2 * 5


def test_stage2_without_pruning_runs_every_attack():
    assert len(stage2(ATTACKS, DEFENSES, TARGETS)) == 2 * (1 + 4 * 2)


def test_full_design_counts():
    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "default.yaml").read_text("utf-8")
    )
    attacks, defenses = cfg["attacks"], cfg["defenses"]
    targets = [f"t{i}" for i in range(cfg["targets"]["per_dataset"])]
    assert len(stage1(attacks, targets)) == 71
    assert len(stage2(attacks, defenses, targets)) == 355 - 71  # no pruning
    nothing_beats_b = {a: 0.0 for a in attacks if a != "P0+I0"}
    assert len(stage2(attacks, defenses, targets, nothing_beats_b)) == 95 - 71
