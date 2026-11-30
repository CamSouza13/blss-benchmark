import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

import blssbench as bb
from blssbench.scenarios import params

SPECS = bb.load_all()


def reference_submission(sid):
    spec = SPECS[sid]
    t, stocks, boundary = bb.reference(spec)
    s = pd.concat([pd.DataFrame({"scenario": sid, "time": t, "compartment": c, "species": sp, "amount": v})
                   for (c, sp), v in stocks.items()])
    b = pd.concat([pd.DataFrame({"scenario": sid, "time": t, "species": sp, "cumulative": v})
                   for sp, v in boundary.items()]) if boundary else None
    return s, b


def test_nine_scenarios_are_defined():
    assert len(SPECS) == 9
    for sid, spec in SPECS.items():
        assert spec["id"] == sid
        assert set(k for k in bb.series_keys(spec)) == set(bb.reference(spec)[1])


@pytest.mark.parametrize("sid", sorted(SPECS))
def test_reference_scores_perfectly_against_itself(sid):
    s, b = reference_submission(sid)
    r = bb.score_scenario(SPECS[sid], s, b)
    assert r["accuracy"] == 0.0
    assert r["conservation"] < 1e-12
    assert r["passed"]


@pytest.mark.parametrize("sid", sorted(SPECS))
def test_reference_conserves_every_element_and_charge(sid):
    spec = SPECS[sid]
    t, stocks, boundary = bb.reference(spec)
    charge = {"NH4+": 1, "NO2-": -1, "NO3-": -1, "H+": 1}
    total_charge = sum(v * charge.get(sp, 0) for (_, sp), v in stocks.items())
    imported = sum(v * charge.get(sp, 0) for sp, v in boundary.items()) if boundary else 0.0
    assert np.ptp(total_charge - imported) < 1e-9


def test_initial_conditions_match_scenario_files():
    for spec in SPECS.values():
        _, stocks, _ = bb.reference(spec)
        for (c, sp), v in stocks.items():
            assert v[0] == pytest.approx(spec["initial"][c][sp], abs=1e-12)


def test_s3_closed_form_matches_independent_numerical_integration():
    spec = SPECS["s3_nitrification_chain"]
    p = params(spec)
    t, stocks, _ = bb.reference(spec)

    def rhs(_, y):
        a, b, c = y
        return [-p["k1"] * a, p["k1"] * a - p["k2"] * b, p["k2"] * b]
    sol = solve_ivp(rhs, (0, t[-1]), [5.0, 0.0, 0.0], t_eval=t, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(sol.y[0], stocks[("reactor", "NH4+")], atol=1e-8)
    np.testing.assert_allclose(sol.y[1], stocks[("reactor", "NO2-")], atol=1e-8)
    np.testing.assert_allclose(sol.y[2], stocks[("reactor", "NO3-")], atol=1e-8)


def test_s4_closed_form_matches_independent_numerical_integration():
    spec = SPECS["s4_import_with_loss"]
    p = params(spec)
    t, stocks, _ = bb.reference(spec)
    sol = solve_ivp(lambda _, y: [p["F"] - p["k"] * y[0]], (0, t[-1]), [0.0], t_eval=t, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(sol.y[0], stocks[("cabin", "O2")], atol=1e-8)


def test_inaccurate_submission_fails_accuracy_only():
    s, b = reference_submission("s1_first_order_transfer")
    cabin = (s["compartment"] == "cabin")
    shift = 0.05 * np.sin(s.loc[cabin, "time"].to_numpy())
    s.loc[cabin, "amount"] += shift
    s.loc[~cabin, "amount"] -= shift  # mass moved between compartments, so totals still balance
    r = bb.score_scenario(SPECS["s1_first_order_transfer"], s, b)
    assert r["accuracy"] > bb.ACCURACY_LIMIT
    assert r["conservation"] < 1e-12
    assert not r["passed"]


def test_leaky_submission_fails_conservation():
    s, b = reference_submission("s5_buffer_drawdown")
    mask = (s["species"] == "CO2")
    s.loc[mask, "amount"] *= 0.999
    r = bb.score_scenario(SPECS["s5_buffer_drawdown"], s, b)
    assert r["conservation"] > bb.CONSERVATION_LIMIT
    assert not r["passed"]


def test_open_scenario_requires_boundary_table():
    s, _ = reference_submission("s4_import_with_loss")
    with pytest.raises(ValueError, match="boundary"):
        bb.score_scenario(SPECS["s4_import_with_loss"], s, None)


def test_wrong_time_grid_is_rejected():
    s, b = reference_submission("s1_first_order_transfer")
    with pytest.raises(ValueError, match="time grid"):
        bb.score_scenario(SPECS["s1_first_order_transfer"], s[s["time"] < 10], b)


def test_missing_scenario_is_reported():
    s, _ = reference_submission("s1_first_order_transfer")
    results = bb.score(s)
    assert int(results["passed"].sum()) == 1
    assert (results["worst_series"] == "not submitted").sum() == 8


def test_closedloop_adapter_passes_every_scenario():
    pytest.importorskip("closedloop")
    from blssbench.closedloop_adapter import run_all
    stocks, boundary = run_all()
    results = bb.score(stocks, boundary)
    assert bool(results["passed"].all()), results
    assert results["accuracy"].max() < 1e-6


def test_s6_closed_form_matches_independent_numerical_integration():
    spec = SPECS["s6_saturating_uptake"]
    p = params(spec)
    t, stocks, _ = bb.reference(spec)
    sol = solve_ivp(lambda _, y: [-p["vmax"] * y[0] / (p["km"] + y[0])], (0, t[-1]), [10.0], t_eval=t, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(sol.y[0], stocks[("cabin", "CO2")], atol=1e-8)


def test_roadrunner_adapter_passes_every_scenario():
    pytest.importorskip("roadrunner")
    pytest.importorskip("antimony")
    from blssbench.roadrunner_adapter import run_all
    stocks, boundary = run_all()
    results = bb.score(stocks, boundary)
    assert bool(results["passed"].all()), results


def test_s7_matrix_exponential_matches_independent_numerical_integration():
    spec = SPECS["s7_recirculating_biofilter"]
    p = params(spec)
    t, stocks, boundary = bb.reference(spec)

    def rhs(_, y):
        a, f, nf, nt = y
        return [p["P"] - p["q"] * a + p["q"] * f, p["q"] * a - (p["q"] + p["k"]) * f,
                p["k"] * f - p["q"] * nf + p["q"] * nt, p["q"] * nf - p["q"] * nt]
    sol = solve_ivp(rhs, (0, t[-1]), [2.0, 0.0, 0.0, 0.0], t_eval=t, rtol=1e-12, atol=1e-13)
    for row, key in enumerate([("tank", "NH4+"), ("filter", "NH4+"), ("filter", "NO3-"), ("tank", "NO3-")]):
        np.testing.assert_allclose(sol.y[row], stocks[key], atol=1e-8)
    total_n = sum(stocks[k] for k in stocks if k[1] in ("NH4+", "NO3-"))
    np.testing.assert_allclose(total_n - total_n[0], boundary["NH4+"], atol=1e-9)


def test_s8_and_s9_closed_forms_match_independent_numerical_integration():
    spec = SPECS["s8_logistic_growth"]; p = params(spec)
    t, stocks, _ = bb.reference(spec)
    sol = solve_ivp(lambda _, y: [p["r"] * y[0] * (1 - y[0] / p["K"])], (0, t[-1]), [1.0], t_eval=t, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sol.y[0], stocks[("stock", "CH2O")], atol=1e-8)
    assert stocks[("feed", "CH2O")].min() > 0
    spec = SPECS["s9_exponential_uptake"]; p = params(spec)
    t, stocks, _ = bb.reference(spec)
    sol = solve_ivp(lambda _, y: [p["mu"] * y[0]], (0, t[-1]), [0.1], t_eval=t, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sol.y[0], stocks[("plant", "NO3-")], atol=1e-8)
    assert stocks[("solution", "NO3-")].min() > 0
