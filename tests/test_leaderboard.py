import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from blssbench import leaderboard as lb

ROOT = Path(__file__).resolve().parent.parent


def make(tmp_path, name, stocks, boundary=None, **meta):
    d = tmp_path / "submissions" / name
    d.mkdir(parents=True)
    stocks.to_csv(d / "stocks.csv", index=False)
    if boundary is not None:
        boundary.to_csv(d / "boundary.csv", index=False)
    (d / "meta.json").write_text(json.dumps({"model": name, "version": "1.0", "submitter": "Tester", **meta}))
    return d


@pytest.fixture
def good():
    return pd.read_csv(ROOT / "results" / "closedloop_stocks.csv"), pd.read_csv(ROOT / "results" / "closedloop_boundary.csv")


def test_committed_submissions_pass_every_scenario(tmp_path):
    entries = lb.build(ROOT / "submissions", tmp_path, built="2026-11-30")
    assert {e["id"] for e in entries} == {"closedloop", "roadrunner"}
    for e in entries:
        assert e["passed"] == e["total"] == 9
    assert [e["rank"] for e in entries] == [1, 2]
    assert entries[0]["worst_accuracy"] <= entries[1]["worst_accuracy"]


def test_committed_page_matches_committed_json():
    data = json.loads((ROOT / "docs" / "leaderboard.json").read_text())
    page = (ROOT / "docs" / "index.html").read_text()
    for e in data["entries"]:
        assert f"{e['passed']} of {e['total']}" in page and e["model"] in page
    assert lb.render(data["entries"], data["built"]) == page


def test_ranking_orders_by_passes_then_accuracy(tmp_path, good):
    stocks, boundary = good
    make(tmp_path, "exact", stocks, boundary)
    noisy = stocks.copy()
    noisy.loc[noisy["scenario"] == "s1_first_order_transfer", "amount"] *= 1.05
    make(tmp_path, "inaccurate", noisy, boundary)
    partial = stocks[stocks["scenario"].isin(["s1_first_order_transfer", "s2_reversible_exchange"])]
    make(tmp_path, "partial", partial)
    entries = lb.build(tmp_path / "submissions", tmp_path / "out", built="2026-11-30")
    assert [e["id"] for e in entries] == ["exact", "inaccurate", "partial"]
    assert [e["passed"] for e in entries] == [9, 8, 2]
    assert entries[2]["submitted"] == 2
    page = (tmp_path / "out" / "index.html").read_text()
    assert "not submitted" in page and "3 submissions" in page


def test_metadata_is_escaped(tmp_path, good):
    make(tmp_path, "x", good[0], good[1], notes="<script>alert(1)</script>", url="javascript:alert(1)")
    lb.build(tmp_path / "submissions", tmp_path / "out")
    page = (tmp_path / "out" / "index.html").read_text()
    assert "<script>alert" not in page and "javascript:" not in page


@pytest.mark.parametrize("breakage, message", [
    (lambda d: (d / "meta.json").unlink(), "meta.json is missing"),
    (lambda d: (d / "meta.json").write_text('{"model": "m"}'), "is missing"),
    (lambda d: (d / "stocks.csv").unlink(), "stocks table"),
    (lambda d: (d / "boundary.csv").unlink(), "needs a boundary table"),
])
def test_broken_submissions_are_reported_by_name(tmp_path, good, breakage, message):
    d = make(tmp_path, "broken", good[0], good[1])
    breakage(d)
    with pytest.raises(ValueError, match=f"broken: .*{message}"):
        lb.build(tmp_path / "submissions", tmp_path / "out")


def test_empty_directory_is_an_error(tmp_path):
    (tmp_path / "submissions").mkdir()
    with pytest.raises(ValueError, match="no submissions"):
        lb.build(tmp_path / "submissions", tmp_path / "out")
