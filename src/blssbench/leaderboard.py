"""Score every submission and build the public leaderboard.

    python -m blssbench.leaderboard [submissions_dir] [output_dir]

A submission is a directory with a ``meta.json`` file and the two result
tables. ``meta.json`` fields:

    model      (required) name of the simulator or model
    version    (required) version that produced the results
    submitter  (required) person or group responsible for the submission
    url        (optional) where the model can be obtained
    notes      (optional) one or two sentences on how the scenarios were run
    stocks     (optional) path to the stocks table, default ``stocks.csv``
    boundary   (optional) path to the boundary table, default ``boundary.csv``
               when that file exists

Ranking: scenarios passed, most first. Ties are ordered by the worst accuracy
over the submitted scenarios, smallest first, then by the worst conservation
residual.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import sys
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

from .score import ACCURACY_LIMIT, CONSERVATION_LIMIT, score

__all__ = ["load_submission", "evaluate", "rank", "render", "build"]

REQUIRED = ("model", "version", "submitter")
_CSS = """:root{--fg:#1a1a1a;--mut:#5c5c5c;--line:#d0d0d0;--bg:#fff;--soft:#f4f4f2;--bad:#8a1c1c;--ok:#1d5b2e}
*{box-sizing:border-box}body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--fg);background:var(--bg);margin:0}
main{max-width:960px;margin:0 auto;padding:24px 20px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}
p.lead{color:var(--mut);margin:0 0 18px}label{display:block;font-size:13px;color:var(--mut);margin:10px 0 3px}
input,select,textarea{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:4px;width:100%;background:#fff;color:var(--fg)}
textarea{font:13px/1.4 ui-monospace,Menlo,Consolas,monospace;min-height:150px}
button{font:inherit;padding:7px 14px;border:1px solid var(--fg);border-radius:4px;background:var(--fg);color:#fff;cursor:pointer;margin:10px 8px 0 0}
button.alt{background:#fff;color:var(--fg)}table{border-collapse:collapse;width:100%;margin:8px 0;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 10px;border-bottom:1px solid var(--line);font-size:14px}th{font-weight:600;background:var(--soft)}
td.num,th.num{text-align:right}.error{color:var(--bad);margin:10px 0;font-weight:600}.note{color:var(--mut);font-size:13px}
.warn{color:var(--bad)}.pass{color:var(--ok);font-weight:600}.fail{color:var(--bad);font-weight:600}
nav.tabs button{background:#fff;color:var(--fg);margin:0 6px 12px 0}nav.tabs button.on{background:var(--fg);color:#fff}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0 16px}.hide{display:none}
@media print{button,nav.tabs,.noprint{display:none!important}main{padding:0}textarea{display:none}}
"""


def load_submission(directory: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame | None]:
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"{directory.name}: meta.json is missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if not str(meta.get(k, "")).strip()]
    if missing:
        raise ValueError(f"{directory.name}: meta.json is missing {missing}")
    stocks_path = directory / meta.get("stocks", "stocks.csv")
    if not stocks_path.is_file():
        raise ValueError(f"{directory.name}: stocks table {stocks_path.name} not found")
    boundary_path = directory / meta.get("boundary", "boundary.csv")
    if "boundary" in meta and not boundary_path.is_file():
        raise ValueError(f"{directory.name}: boundary table {boundary_path.name} not found")
    boundary = pd.read_csv(boundary_path) if boundary_path.is_file() else None
    return meta, pd.read_csv(stocks_path), boundary


def evaluate(directory: Path) -> dict[str, Any]:
    """Score one submission directory."""
    meta, stocks, boundary = load_submission(directory)
    try:
        results = score(stocks, boundary)
    except ValueError as exc:
        raise ValueError(f"{directory.name}: {exc}") from exc
    submitted = results[results["worst_series"] != "not submitted"]
    return {
        "id": directory.name,
        **{k: meta[k] for k in REQUIRED},
        "url": meta.get("url", ""),
        "notes": meta.get("notes", ""),
        "passed": int(results["passed"].sum()),
        "submitted": int(len(submitted)),
        "total": int(len(results)),
        "worst_accuracy": float(submitted["accuracy"].max()) if len(submitted) else math.inf,
        "worst_conservation": float(submitted["conservation"].max()) if len(submitted) else math.inf,
        "scenarios": [
            {"scenario": r.scenario,
             "accuracy": None if pd.isna(r.accuracy) else float(r.accuracy),
             "conservation": None if pd.isna(r.conservation) else float(r.conservation),
             "passed": bool(r.passed)}
            for r in results.itertuples(index=False)],
    }


def rank(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(entries, key=lambda e: (-e["passed"], e["worst_accuracy"], e["worst_conservation"], e["id"]))
    for n, e in enumerate(ordered, 1):
        e["rank"] = n
    return ordered


def _sci(v: float | None) -> str:
    return "not submitted" if v is None else f"{v:.2e}"


def render(entries: list[dict[str, Any]], built: str) -> str:
    rows = []
    for e in entries:
        name = (f'<a href="{escape(e["url"])}">{escape(e["model"])}</a>' if e["url"].startswith(("https://", "http://"))
                else escape(e["model"]))
        rows.append(f"<tr><td>{e['rank']}</td><td>{name} {escape(e['version'])}</td><td>{escape(e['submitter'])}</td>"
                    f"<td class=num>{e['passed']} of {e['total']}</td><td class=num>{_sci(e['worst_accuracy'])}</td>"
                    f"<td class=num>{_sci(e['worst_conservation'])}</td></tr>")
    detail = []
    for e in entries:
        body = "".join(
            f"<tr><td><code>{escape(s['scenario'])}</code></td><td class=num>{_sci(s['accuracy'])}</td>"
            f"<td class=num>{_sci(s['conservation'])}</td><td class=\"{'pass' if s['passed'] else 'fail'}\">"
            f"{'pass' if s['passed'] else 'fail'}</td></tr>" for s in e["scenarios"])
        notes = f'<p class="note">{escape(e["notes"])}</p>' if e["notes"] else ""
        detail.append(f"<h2 id=\"{escape(e['id'])}\">{escape(e['model'])} {escape(e['version'])}</h2>{notes}"
                      "<table><thead><tr><th>Scenario</th><th class=num>Accuracy (max NRMSE)</th>"
                      "<th class=num>Conservation (max relative residual)</th><th>Result</th></tr></thead>"
                      f"<tbody>{body}</tbody></table>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mass-balance model benchmark: leaderboard</title><style>{_CSS}</style></head><body><main>
<h1>Mass-balance model benchmark</h1>
<p class="lead">Results of simulators on reference scenarios with exact solutions. {len(entries)} submissions. Built {escape(built)}.</p>
<table><thead><tr><th>Rank</th><th>Model</th><th>Submitted by</th><th class=num>Scenarios passed</th>
<th class=num>Worst accuracy</th><th class=num>Worst conservation</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p class="note">A scenario passes when accuracy is at most {ACCURACY_LIMIT:g} and conservation is at most {CONSERVATION_LIMIT:g}.
Rank orders by scenarios passed, then by worst accuracy, then by worst conservation. Differences below solver tolerance carry no
meaning. Results are computed from the submitted tables by the scoring code in this repository. Submitters run their own models.</p>
{''.join(detail)}
<h2>Submit a model</h2>
<p>See <code>SUBMITTING.md</code> in the repository. A submission is two CSV tables and a short metadata file.</p>
</main></body></html>
"""


def build(submissions: Path, output: Path, built: str | None = None) -> list[dict[str, Any]]:
    dirs = sorted(d for d in submissions.iterdir() if d.is_dir())
    if not dirs:
        raise ValueError(f"no submissions found in {submissions}")
    entries = rank([evaluate(d) for d in dirs])
    built = built or _dt.date.today().isoformat()
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(render(entries, built), encoding="utf-8")
    (output / "leaderboard.json").write_text(json.dumps({"built": built, "entries": entries}, indent=2) + "\n", encoding="utf-8")
    return entries


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(__file__).resolve().parents[2]
    submissions = Path(argv[0]) if argv else root / "submissions"
    output = Path(argv[1]) if len(argv) > 1 else root / "docs"
    for e in build(submissions, output):
        print(f"{e['rank']}. {e['model']} {e['version']}: {e['passed']} of {e['total']} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
