"""Scenario loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["SCENARIO_DIR", "load", "load_all", "time_grid", "series_keys"]

SCENARIO_DIR = Path(__file__).resolve().parent.parent.parent / "scenarios"


def load(scenario_id: str) -> dict[str, Any]:
    return json.loads((SCENARIO_DIR / f"{scenario_id}.json").read_text(encoding="utf-8"))


def load_all() -> dict[str, dict[str, Any]]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(SCENARIO_DIR.glob("*.json"))}


def time_grid(spec: dict[str, Any]) -> np.ndarray:
    """Required output times."""
    return np.linspace(0.0, spec["output"]["t_end"], spec["output"]["n_points"])


def series_keys(spec: dict[str, Any]) -> list[tuple[str, str]]:
    """Every (compartment, species) pair a submission must report."""
    return [(c, s) for c, stocks in spec["initial"].items() for s in stocks]


def params(spec: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for proc in spec["processes"]:
        for name, value in proc["parameters"].items():
            if name in out and out[name] != value:
                raise ValueError(f"parameter {name!r} has two values in {spec['id']}")
            out[name] = value
    return out
