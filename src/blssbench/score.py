"""Score a submission against the reference solutions.

Submission format
-----------------
``stocks``: long table with columns ``scenario``, ``time``, ``compartment``,
``species``, ``amount`` (mol), reported on the time grid each scenario defines.

``boundary`` (required only for open scenarios): long table with columns
``scenario``, ``time``, ``species``, ``cumulative``, the cumulative net import
of each species in mol.

Metrics
-------
``accuracy``: the largest normalized root-mean-square error over all series
in the scenario. Each series is normalized by the largest absolute reference
value in that series, or by 1 mol when the reference is identically zero.

``conservation``: for each element, the largest absolute departure of the
inventory change from the cumulative boundary flux, divided by the largest
absolute inventory of that element. The scenario value is the largest over
elements. This metric uses only the submission, so it measures the internal
consistency of the model output.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .reference import reference
from .scenarios import load_all, series_keys

__all__ = ["ACCURACY_LIMIT", "CONSERVATION_LIMIT", "score_scenario", "score", "to_markdown"]

ACCURACY_LIMIT = 1e-3
CONSERVATION_LIMIT = 1e-6


def _series(stocks: pd.DataFrame, comp: str, species: str, t: np.ndarray) -> np.ndarray:
    rows = stocks[(stocks["compartment"] == comp) & (stocks["species"] == species)].sort_values("time")
    if len(rows) != len(t) or not np.allclose(rows["time"].to_numpy(), t, rtol=0, atol=1e-9):
        raise ValueError(f"series {comp}/{species} is not reported on the required time grid")
    return rows["amount"].to_numpy(dtype=float)


def score_scenario(spec: dict[str, Any], stocks: pd.DataFrame, boundary: pd.DataFrame | None = None) -> dict[str, Any]:
    t, ref_stocks, ref_boundary = reference(spec)
    keys = series_keys(spec)
    sub = {key: _series(stocks, key[0], key[1], t) for key in keys}

    nrmse = {}
    for key in keys:
        scale = np.max(np.abs(ref_stocks[key])) or 1.0
        nrmse[key] = float(np.sqrt(np.mean((sub[key] - ref_stocks[key]) ** 2)) / scale)
    accuracy = max(nrmse.values())

    bnd: dict[str, np.ndarray] = {}
    if ref_boundary:
        if boundary is None:
            raise ValueError(f"scenario {spec['id']} is open and needs a boundary table")
        for species in ref_boundary:
            rows = boundary[boundary["species"] == species].sort_values("time")
            if len(rows) != len(t):
                raise ValueError(f"boundary series {species} is not reported on the required time grid")
            bnd[species] = rows["cumulative"].to_numpy(dtype=float)

    elements = sorted({el for comp in spec["species"].values() for el in comp})
    conservation = 0.0
    for el in elements:
        inv = sum(sub[(c, s)] * spec["species"][s].get(el, 0) for c, s in keys)
        flux = sum(b * spec["species"][s].get(el, 0) for s, b in bnd.items()) if bnd else 0.0
        residual = (inv - inv[0]) - (flux - (flux[0] if bnd else 0.0))
        scale = np.max(np.abs(inv)) or 1.0
        conservation = max(conservation, float(np.max(np.abs(residual)) / scale))

    return {"scenario": spec["id"], "accuracy": accuracy, "conservation": conservation,
            "passed": bool(accuracy <= ACCURACY_LIMIT and conservation <= CONSERVATION_LIMIT),
            "worst_series": "/".join(max(nrmse, key=nrmse.get))}


def score(stocks: pd.DataFrame, boundary: pd.DataFrame | None = None) -> pd.DataFrame:
    """Score every scenario present in a submission."""
    rows = []
    for sid, spec in load_all().items():
        s = stocks[stocks["scenario"] == sid]
        if s.empty:
            rows.append({"scenario": sid, "accuracy": np.nan, "conservation": np.nan, "passed": False, "worst_series": "not submitted"})
            continue
        b = None if boundary is None else boundary[boundary["scenario"] == sid]
        rows.append(score_scenario(spec, s, b))
    return pd.DataFrame(rows)


def to_markdown(results: pd.DataFrame, model: str) -> str:
    lines = [f"### {model}", "", "| Scenario | Accuracy (max NRMSE) | Conservation (max relative residual) | Result |", "|---|---|---|---|"]
    for r in results.itertuples(index=False):
        lines.append(f"| `{r.scenario}` | {r.accuracy:.2e} | {r.conservation:.2e} | {'pass' if r.passed else 'fail'} |")
    return "\n".join(lines) + "\n"
