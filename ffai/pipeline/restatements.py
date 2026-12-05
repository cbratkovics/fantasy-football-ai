"""Verify late weekly outcomes against the last published mart and retry dbt once."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import pandas as pd

from ffai.data import contracts
from ffai.models import registry
from ffai.pipeline import score
from ffai.scoring import RULES_ID


class Unverified(ValueError):
    """A known reason to keep the original HOLD."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise Unverified(reason)


Champion = tuple[str, str | dict[str, str]]
Payload = dict[str, Any]


def _prepare(
    rows: list[Payload],
    stats: pd.DataFrame,
    artifacts: Path,
    season: int,
    week: int,
    champion: Champion,
) -> dict[int, Payload]:
    """No writes. A single ambiguous record rejects the entire batch."""
    changes: dict[int, dict[str, Any]] = {}
    mart = artifacts / "marts/fct_player_week.parquet"
    with duckdb.connect() as conn:
        for row in rows:
            w, pid = row["week"], row["player_id"]
            _require(
                row["source"] == "weekly" and row["season"] == season and 0 < w < week,
                "Only completed weekly outcomes in the current season can be revised",
            )
            path = score.predictions_path(season, w, artifacts)
            _require(
                Path(row["source_file"]).parts[-3:] == path.parts[-3:], "Unexpected source file"
            )
            if w not in changes:
                changes[w] = json.loads(path.read_text(encoding="utf-8"))
            payload = changes[w]
            records = [p for p in payload["predictions"] if p["player_id"] == pid]
            _require(len(records) == 1, "Missing or ambiguous prediction")
            rec = records[0]
            old, new = row["actual_recorded"], row["actual_from_stats"]
            _require(
                (payload["season"], payload["week"]) == (season, w)
                and payload["model_version"] == row["model_version"] == champion[0]
                and payload["candidate"] == champion[1]
                and rec["candidate"]
                == row["candidate"]
                == registry.candidate_for(champion[1], rec["position"])
                and rec.get("actual") == old
                and math.isfinite(old)
                and math.isfinite(new)
                and abs(old - new) > 0.01,
                "Prediction identity, model or prior value changed",
            )
            prior = conn.execute(
                """
                select actual, actual_source, prediction from read_parquet(?)
                where source = 'weekly' and season = ? and week = ? and player_id = ?
                  and model_version = ? and candidate = ? and target_scoring_format = 'ppr'
                """,
                [str(mart), season, w, pid, row["model_version"], row["candidate"]],
            ).fetchall()
            _require(
                len(prior) == 1
                and prior[0][1:] == ("stats", rec["prediction"])
                and abs(prior[0][0] - old) <= 0.01,
                "Last published stats do not corroborate the recorded outcome",
            )
            fresh = stats[(stats.season == season) & (stats.week == w) & (stats.player_id == pid)]
            _require(len(fresh) == 1, "Missing or ambiguous current stat row")
            before = {k: v for k, v in rec.items() if k.startswith("actual")}
            revised, _ = score.attach_actuals(
                {"season": season, "week": w, "predictions": [rec]}, fresh
            )
            _require(
                rec.get("actual_rules_id") == RULES_ID
                and before.get("actual_rules_id", RULES_ID) == RULES_ID
                and rec["actual_source_revision"] != before.get("actual_source_revision")
                and abs(rec["actual"] - new) <= 0.01
                and abs(rec["actuals_by_format"]["ppr"] - new) <= 0.01
                and abs(rec["actuals_by_format"]["ppr"] - rec["actual"]) <= 0.01,
                "Current source, revision or scoring rules disagree",
            )
            payload.setdefault("outcome_revisions", []).append(
                {
                    "player_id": pid,
                    "previous": before,
                    "replacement": {k: v for k, v in rec.items() if k.startswith("actual")},
                    "revised_at_utc": revised["actuals_attached_at_utc"],
                }
            )
    return changes


def reconcile(
    report: dict[str, Any],
    *,
    stats: pd.DataFrame,
    artifacts: Path,
    champion: Champion,
    contract_args: dict[str, Any],
) -> tuple[dict[str, Any], dict[int, Payload]]:
    """Stage a complete copy of weekly inputs. Never edit tracked files during validation."""
    failed = [c for c in report["checks"] if not c["ok"]]
    if [c["name"] for c in failed] != [contracts.ACTUALS_TEST]:
        return report, {}
    dbt = report["summary"]["dbt"]
    rows = dbt.get("actuals_sample", [])
    try:
        _require(
            dbt.get("returncode") == 1
            and failed[0]["detail"]["status"] == "fail"
            and 0 < len(rows) == failed[0]["detail"]["failures"],
            "Incomplete failure evidence or dbt error. Inspect actuals_audit before retrying",
        )
        changes = _prepare(
            rows,
            stats,
            artifacts,
            contract_args["target_season"],
            contract_args["target_week"],
            champion,
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(artifacts / "predictions", root / "predictions")
            for payload in changes.values():
                score.write_predictions(payload, root)
            retry = contracts.run_silver_contracts(
                **{
                    **contract_args,
                    "weekly_predictions_path": (root / "predictions/*/week_*.json").as_posix(),
                }
            )
        retry["summary"]["original_dbt"] = dbt
        # Compare node IDs because several different tests share a display name.
        required = {c["detail"]["node"] for c in report["checks"]}
        passed = {c["detail"]["node"] for c in retry["checks"] if c["detail"]["status"] == "pass"}
        if retry["ok"] and retry["summary"]["dbt"]["returncode"] == 0 and required <= passed:
            retry["summary"][
                "restatement"
            ] = "Verified against published mart and fresh stats. Staged pending publication."
            return retry, changes
        if not retry["ok"]:
            retry["summary"]["restatement"] = "Retry failed. No revisions applied."
            return retry, {}
        raise Unverified("Retry did not pass every original check")
    except Unverified as exc:
        dbt["restatement"] = str(exc)
    except Exception as exc:
        # Exceptions may contain credentials, file contents or connection strings.
        dbt["restatement"] = (
            f"Verification unavailable ({type(exc).__name__}). No revisions applied."
        )
    return report, {}
