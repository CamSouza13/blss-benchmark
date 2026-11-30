"""Closed-form reference solutions for every scenario.

Each function returns ``(stocks, boundary)``. ``stocks`` maps
(compartment, species) to an array over the scenario time grid. ``boundary``
maps species to cumulative net import, or is empty for closed scenarios.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.linalg import expm
from scipy.special import lambertw

from .scenarios import params, time_grid

__all__ = ["reference"]

Stocks = dict[tuple[str, str], np.ndarray]
Boundary = dict[str, np.ndarray]


def _s1(spec, t):
    k = params(spec)["k"]
    x0 = spec["initial"]["cabin"]["CO2"]
    cabin = x0 * np.exp(-k * t)
    return {("cabin", "CO2"): cabin, ("crop", "CO2"): spec["initial"]["crop"]["CO2"] + x0 - cabin}, {}


def _s2(spec, t):
    p = params(spec)
    kf, kr = p["kf"], p["kr"]
    a0, b0 = spec["initial"]["cabin"]["CO2"], spec["initial"]["crop"]["CO2"]
    total = a0 + b0
    a_eq = total * kr / (kf + kr)
    cabin = a_eq + (a0 - a_eq) * np.exp(-(kf + kr) * t)
    return {("cabin", "CO2"): cabin, ("crop", "CO2"): total - cabin}, {}


def _s3(spec, t):
    p = params(spec)
    k1, k2 = p["k1"], p["k2"]
    init = spec["initial"]["reactor"]
    a0 = init["NH4+"]
    a = a0 * np.exp(-k1 * t)
    b = a0 * k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    c = a0 - a - b
    x1 = a0 - a  # extent of nitritation
    x2 = c       # extent of nitratation
    return {
        ("reactor", "NH4+"): a,
        ("reactor", "NO2-"): init["NO2-"] + b,
        ("reactor", "NO3-"): init["NO3-"] + c,
        ("reactor", "O2"): init["O2"] - 1.5 * x1 - 0.5 * x2,
        ("reactor", "H+"): init["H+"] + 2.0 * x1,
        ("reactor", "H2O"): init["H2O"] + x1,
    }, {}


def _s4(spec, t):
    p = params(spec)
    F, k = p["F"], p["k"]
    x0 = spec["initial"]["cabin"]["O2"]
    x = F / k + (x0 - F / k) * np.exp(-k * t)
    return {("cabin", "O2"): x}, {"O2": x - x0}


def _s5(spec, t):
    r = params(spec)["r"]
    init = spec["initial"]["cabin"]
    return {("cabin", "CH2O"): init["CH2O"] - r * t, ("cabin", "O2"): init["O2"] - r * t,
            ("cabin", "CO2"): init["CO2"] + r * t, ("cabin", "H2O"): init["H2O"] + r * t}, {}


def _s6(spec, t):
    p = params(spec)
    vmax, km = p["vmax"], p["km"]
    s0 = spec["initial"]["cabin"]["CO2"]
    # dS/dt = -vmax S / (km + S) integrates to S + km ln S = s0 + km ln s0 - vmax t,
    # which solves to S = km W((s0 / km) exp((s0 - vmax t) / km)).
    cabin = km * np.real(lambertw((s0 / km) * np.exp((s0 - vmax * t) / km)))
    return {("cabin", "CO2"): cabin, ("crop", "CO2"): spec["initial"]["crop"]["CO2"] + s0 - cabin}, {}


def _s7(spec, t):
    p = params(spec)
    P, q, k = p["P"], p["q"], p["k"]
    tank, filt = spec["initial"]["tank"], spec["initial"]["filter"]
    # State: tank NH4+, filter NH4+, filter NO3-, tank NO3-, and a constant 1 that carries the forcing.
    A = np.array([
        [-q, q, 0.0, 0.0, P],
        [q, -(q + k), 0.0, 0.0, 0.0],
        [0.0, k, -q, q, 0.0],
        [0.0, 0.0, q, -q, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    y0 = np.array([tank["NH4+"], filt["NH4+"], filt["NO3-"], tank["NO3-"], 1.0])
    y = np.array([expm(A * ti) @ y0 for ti in t])
    made = (y[:, 2] + y[:, 3]) - (filt["NO3-"] + tank["NO3-"])  # extent of nitrification
    return {
        ("tank", "NH4+"): y[:, 0], ("tank", "NO3-"): y[:, 3],
        ("filter", "NH4+"): y[:, 1], ("filter", "NO3-"): y[:, 2],
        ("filter", "O2"): filt["O2"] - 2.0 * made, ("filter", "H+"): filt["H+"] + 2.0 * made,
        ("filter", "H2O"): filt["H2O"] + made,
    }, {"NH4+": P * t}


def _s8(spec, t):
    p = params(spec)
    r, K = p["r"], p["K"]
    w0, f0 = spec["initial"]["stock"]["CH2O"], spec["initial"]["feed"]["CH2O"]
    w = K / (1.0 + (K / w0 - 1.0) * np.exp(-r * t))
    return {("stock", "CH2O"): w, ("feed", "CH2O"): f0 - (w - w0)}, {}


def _s9(spec, t):
    mu = params(spec)["mu"]
    b0, n0 = spec["initial"]["plant"]["NO3-"], spec["initial"]["solution"]["NO3-"]
    b = b0 * np.exp(mu * t)
    return {("plant", "NO3-"): b, ("solution", "NO3-"): n0 - (b - b0)}, {}


_SOLUTIONS: dict[str, Callable[[dict[str, Any], np.ndarray], tuple[Stocks, Boundary]]] = {
    "s1_first_order_transfer": _s1, "s2_reversible_exchange": _s2, "s3_nitrification_chain": _s3,
    "s4_import_with_loss": _s4, "s5_buffer_drawdown": _s5, "s6_saturating_uptake": _s6,
    "s7_recirculating_biofilter": _s7, "s8_logistic_growth": _s8, "s9_exponential_uptake": _s9,
}


def reference(spec: dict[str, Any]) -> tuple[np.ndarray, Stocks, Boundary]:
    """Return ``(time, stocks, boundary)`` for a scenario."""
    t = time_grid(spec)
    stocks, boundary = _SOLUTIONS[spec["id"]](spec, t)
    return t, stocks, boundary
