"""Keep the baseline visible at publication separate from subsequent stats pulls."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from ffai.decision_lab import bundle
from ffai.decision_lab.canonical import content_id, q


def reference_path(season: int, week: int) -> str:
    return f"predictions/{season}/baseline_{week:02d}.json"


def _identity(payload: dict) -> dict:
    return {k: payload[k] for k in ("season", "week", "model_version", "generated_at_utc")}


def _forecasts(rows: list[dict], field: str) -> str:
    values = sorted((r["player_id"], r["position"], r["candidate"], r[field]) for r in rows)
    if len({r[0] for r in values}) != len(values):
        raise ValueError("duplicate player in weekly forecast")
    return content_id([list(v) for v in values])


def capture(previous: bundle.Bundle, payload: dict) -> dict:
    """Read verified inputs before the first outcome is attached. Never use a replay."""
    sid = previous.manifest["latest_weekly_snapshot_id"]
    snap = previous.inputs_snapshot(sid)
    if (
        snap["mode"] != "published_weekly"
        or previous.snapshot_entry(sid)["outcomes"] is not None
        or snap["publication"]["status"] != "published"
        or _identity(snap) != _identity(payload)
        or snap["data_cutoff"] != payload["data_through"]
        or snap["scoring_format"] != "ppr"
        or any(r.get("actual") is not None for r in payload["predictions"])
        or _forecasts(payload["predictions"], "prediction")
        != _forecasts(snap["rows"], "projection")
    ):
        raise ValueError("baseline does not belong to the unscored publication")
    return {
        **_identity(payload),
        "snapshot_id": sid,
        "inputs_file_sha256": previous.snapshot_entry(sid)["inputs"]["file_sha256"],
        "forecast_sha256": _forecasts(snap["rows"], "projection"),
        "baselines": {r["player_id"]: r["baseline"] for r in snap["rows"]},
    }


def preserve(artifacts: Path, season: int, week: int) -> None:
    """Freeze the previous release once. A later stat correction cannot replace it."""
    root = artifacts / "decision_lab"
    path = artifacts / reference_path(season, week)
    if path.exists() or not (root / bundle.MANIFEST_NAME).exists():
        return
    previous = bundle.load_bundle(root)
    sid = previous.manifest["latest_weekly_snapshot_id"]
    if not sid:
        return
    entry = previous.snapshot_entry(sid)
    if (entry["season"], entry["week"]) != (season, week):
        # An earlier export may have failed. Keep the original rolling comparison.
        return
    pred = path.with_name(f"week_{week:02d}.json")
    record = capture(previous, json.loads(pred.read_text(encoding="utf-8")))
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1, sort_keys=True) + "\n")


def reference_mae(pin: dict, pred: dict, rows: list[dict]) -> float:
    """Score frozen predictions against attached outcomes, independent of the gold mart."""
    forecasts = pred["predictions"]
    baselines = pin["baselines"]
    if (
        _identity(pin) != _identity(pred)
        or not re.fullmatch("[a-f0-9]{64}", pin["inputs_file_sha256"])
        or pin["forecast_sha256"] != _forecasts(forecasts, "prediction")
        or pin["forecast_sha256"] != _forecasts(rows, "prediction")
        or set(baselines) != {r["player_id"] for r in forecasts}
    ):
        raise ValueError("published baseline and forecast population differ")
    actuals = {r["player_id"]: r.get("actual") for r in forecasts}
    for row in rows:
        pid = row["player_id"]
        if q(row["baseline"]) != baselines[pid] or q(row["actual"]) != q(actuals[pid]):
            raise ValueError(f"weekly evidence differs for player {pid}")
    errors = [abs(actual - baselines[pid]) for pid, actual in actuals.items() if actual is not None]
    if not errors:
        raise ValueError("published baseline has no observed outcomes")
    return math.fsum(errors) / len(errors)


def scoring_run(rolling: dict | None, runs: list[dict], season: int, week: int) -> dict:
    """Require the original rolling metrics to match the logged scoring run, including revisions."""
    entries = [w for w in (rolling or {}).get("weeks", []) if w["week"] == week]
    if len(entries) != 1 or rolling.get("season") != season:
        raise ValueError(f"missing or ambiguous rolling evaluation for {season} week {week}")
    entry = entries[0]
    logs = [
        r
        for r in runs
        if r.get("at_utc") == entry["scored_at_utc"]
        and r.get("season") == season
        and r.get("action") in ("PUBLISH", "PROMOTE")
        and not r.get("dry_run")
        for step in r["steps"]
        if step.get("step") == "rolling_eval"
        and step.get("week") == week
        and step.get("champion") == entry["champion"]
    ]
    if len(logs) != 1:
        raise ValueError(f"rolling metrics disagree with score log for {season} week {week}")
    return logs[0]
