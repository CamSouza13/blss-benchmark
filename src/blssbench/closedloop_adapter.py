"""Run every scenario with the closedloop simulator and write a submission.

    python -m blssbench.closedloop_adapter results/closedloop

Requires the closedloop package. The adapter reads only the scenario files,
never the reference solutions.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .scenarios import load_all

__all__ = ["run_scenario", "run_all"]


def _rate(proc: dict[str, Any], keys: list[tuple[str, str]]):
    """Compile a scenario rate expression into a closedloop rate law.

    Stock references such as ``tank.NH4+`` are replaced by variables, and the
    expression is evaluated with only those variables and the process
    parameters in scope. Scenario files are part of this repository.
    """
    expr = proc["rate"]
    names: dict[str, tuple[str, str]] = {}
    for n, (comp, sp) in enumerate(sorted(keys, key=lambda k: -len(k[0] + k[1]))):
        token = f"{comp}.{sp}"
        if token in expr:
            var = f"_x{n}"
            expr = expr.replace(token, var)
            names[var] = (comp, sp)
    code = compile(expr, "<rate>", "eval")
    params = dict(proc["parameters"])

    def rate(t, state):
        scope = {var: state[key] for var, key in names.items()}
        scope.update(params)
        return eval(code, {"__builtins__": {}}, scope)
    return rate


def run_scenario(spec: dict[str, Any], rtol: float = 1e-10, atol: float = 1e-12) -> tuple[pd.DataFrame, pd.DataFrame]:
    from closedloop.sim import Reaction, System

    system = System()
    for compartment, stocks in spec["initial"].items():
        for species, amount in stocks.items():
            system.set_stock(compartment, species, amount)
    signs: dict[str, tuple[str, float]] = {}
    keys = [(c, sp) for c, stocks in spec["initial"].items() for sp in stocks]
    for proc in spec["processes"]:
        rate = _rate(proc, keys)
        kind = proc["type"]
        if kind == "transfer":
            system.add_transfer(proc["name"], proc["species"], proc["from"], proc["to"], rate)
        elif kind == "reaction":
            stoich = {(proc["compartment"], sp): coef for sp, coef in proc["stoichiometry"].items()}
            system.add_reaction(Reaction(proc["name"], stoich, rate))
        elif kind == "import":
            system.add_import(proc["name"], proc["to"], proc["species"], rate)
            signs[proc["name"]] = (proc["species"], 1.0)
        elif kind == "export":
            system.add_export(proc["name"], proc["from"], proc["species"], rate)
            signs[proc["name"]] = (proc["species"], -1.0)
        else:
            raise ValueError(f"unknown process type {kind!r}")
    res = system.simulate(spec["output"]["t_end"], spec["output"]["n_points"], rtol=rtol, atol=atol)
    stocks = res.stocks.stack(["compartment", "species"], future_stack=True).rename("amount").reset_index()
    stocks.insert(0, "scenario", spec["id"])
    frames = []
    if signs:
        ext = res.reaction_extents
        per_species: dict[str, Any] = {}
        for name, (species, sign) in signs.items():
            per_species[species] = per_species.get(species, 0.0) + sign * ext[name].to_numpy()
        for species, cumulative in per_species.items():
            frames.append(pd.DataFrame({"scenario": spec["id"], "time": ext.index, "species": species, "cumulative": cumulative}))
    boundary = pd.concat(frames) if frames else pd.DataFrame(columns=["scenario", "time", "species", "cumulative"])
    return stocks, boundary


def run_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = [run_scenario(spec) for spec in load_all().values()]
    return pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)


def main(argv: list[str]) -> int:
    prefix = Path(argv[1]) if len(argv) > 1 else Path("results/closedloop")
    stocks, boundary = run_all()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    stocks.to_csv(f"{prefix}_stocks.csv", index=False)
    boundary.to_csv(f"{prefix}_boundary.csv", index=False)
    print(f"wrote {prefix}_stocks.csv and {prefix}_boundary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
