from pathlib import Path

import yaml

import agentic_attacks

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports():
    assert agentic_attacks.__version__


def test_default_config_matches_design():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    assert len(cfg["attacks"]) == 15
    assert cfg["defenses"] == ["D0", "D1", "D2", "D3", "D4"]
    assert cfg["evaluation"]["k"] == [1, 3, 5]
