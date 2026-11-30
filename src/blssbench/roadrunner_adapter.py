"""Run every scenario with libRoadRunner and write a submission.

    python -m blssbench.roadrunner_adapter results/roadrunner

libRoadRunner is an SBML simulation engine developed independently of this
benchmark. Each scenario is translated to an Antimony model, converted to
SBML, and integrated with RoadRunner's CVODE solver. The adapter reads only
the scenario files, never the reference solutions.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .scenarios import load_all, series_keys

__all__ = ["to_antimony", "run_scenario", "run_all"]


def _sid(compartment: str, species: str) -> str:
    clean = species.replace("+", "p").replace("-", "m")
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{compartment}_{clean}")


def _terms(stoich: dict[str, float], compartment: str, sign: int) -> str:
    parts = [f"{abs(c):g} {_sid(compartment, sp)}" for sp, c in stoich.items() if c * sign > 0]
    return " + ".join(parts)


def to_antimony(spec: dict[str, Any]) -> tuple[str, dict[tuple[str, str], str], dict[str, tuple[str, float]]]:
    """Translate a scenario. Returns (model text, stock ids, boundary accumulators)."""
    keys = series_keys(spec)
    ids = {key: _sid(*key) for key in keys}
    lines = [f"model {spec['id']}"]
    accumulators: dict[str, tuple[str, float]] = {}
    for i, proc in enumerate(spec["processes"]):
        rate = proc["rate"]
        for (comp, sp), sid in sorted(ids.items(), key=lambda kv: -len(kv[0][1])):
            rate = rate.replace(f"{comp}.{sp}", sid)
        kind = proc["type"]
        if kind == "transfer":
            eq = f"{_sid(proc['from'], proc['species'])} -> {_sid(proc['to'], proc['species'])}"
        elif kind == "reaction":
            eq = f"{_terms(proc['stoichiometry'], proc['compartment'], -1)} -> {_terms(proc['stoichiometry'], proc['compartment'], 1)}"
        elif kind == "import":
            acc = f"cum_{proc['name']}"
            accumulators[acc] = (proc["species"], 1.0)
            eq = f" -> {_sid(proc['to'], proc['species'])} + {acc}"
        elif kind == "export":
            acc = f"cum_{proc['name']}"
            accumulators[acc] = (proc["species"], -1.0)
            eq = f"{_sid(proc['from'], proc['species'])} -> {acc}"
        else:
            raise ValueError(f"unknown process type {kind!r}")
        lines.append(f"  J{i}: {eq}; {rate};")
        for name, value in proc["parameters"].items():
            decl = f"  {name} = {value!r};"
            if decl not in lines:
                lines.append(decl)
    for (comp, sp), sid in ids.items():
        lines.append(f"  {sid} = {spec['initial'][comp][sp]!r};")
    for acc in accumulators:
        lines.append(f"  {acc} = 0;")
    lines.append("end")
    return "\n".join(lines), ids, accumulators


def run_scenario(spec: dict[str, Any], rtol: float = 1e-11, atol: float = 1e-13) -> tuple[pd.DataFrame, pd.DataFrame]:
    import antimony
    import roadrunner

    text, ids, accumulators = to_antimony(spec)
    antimony.clearPreviousLoads()
    if antimony.loadAntimonyString(text) < 0:
        raise RuntimeError(antimony.getLastError())
    rr = roadrunner.RoadRunner(antimony.getSBMLString(antimony.getMainModuleName()))
    rr.integrator.relative_tolerance = rtol
    rr.integrator.absolute_tolerance = atol
    columns = list(ids.values()) + list(accumulators)
    rr.timeCourseSelections = ["time"] + columns
    out = rr.simulate(0, spec["output"]["t_end"], spec["output"]["n_points"])
    data = pd.DataFrame(out, columns=["time"] + columns)
    stocks = pd.concat([pd.DataFrame({"scenario": spec["id"], "time": data["time"], "compartment": c, "species": sp,
                                      "amount": data[sid]}) for (c, sp), sid in ids.items()], ignore_index=True)
    per_species: dict[str, Any] = {}
    for acc, (species, sign) in accumulators.items():
        per_species[species] = per_species.get(species, 0.0) + sign * data[acc].to_numpy()
    frames = [pd.DataFrame({"scenario": spec["id"], "time": data["time"], "species": sp, "cumulative": v})
              for sp, v in per_species.items()]
    boundary = pd.concat(frames) if frames else pd.DataFrame(columns=["scenario", "time", "species", "cumulative"])
    return stocks, boundary


def run_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = [run_scenario(spec) for spec in load_all().values()]
    return pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)


def main(argv: list[str]) -> int:
    prefix = Path(argv[1]) if len(argv) > 1 else Path("results/roadrunner")
    stocks, boundary = run_all()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    stocks.to_csv(f"{prefix}_stocks.csv", index=False)
    boundary.to_csv(f"{prefix}_boundary.csv", index=False)
    print(f"wrote {prefix}_stocks.csv and {prefix}_boundary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
