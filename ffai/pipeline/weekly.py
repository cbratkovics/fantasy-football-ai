"""The autonomous weekly job.

Steps (each appends to the run log):

1. Determine the current season / next week from nflverse schedules (or the CLI overrides).
2. Load stats through the last completed week; run the data contracts (dbt silver tests via
   ``ffai.data.contracts``); failure → HOLD.
3. Drift: PSI of the last four completed weeks of played rows against the training reference;
   the training-time week-of-season bucket while the window sits inside one season, the
   training seasons' rows at the window's own week positions when it crosses a season boundary
   (ADR-0031); median monitored PSI > 0.25 (or ≥ 2 features > 0.5) → HOLD, any feature > 0.25 →
   warn (ADR-0010). Every run writes ``artifacts/drift/<run_id>.json``.
4. Build as-of features for the upcoming week and score the champion →
   ``artifacts/predictions/<season>/week_<ww>.json``.
5. Attach last week's actuals to last week's predictions file and append champion + challenger
   MAE / baseline MAE / within-±3 to ``artifacts/eval/rolling_<season>.json``.
6. PROMOTE rule (``registry.should_promote``): challenger beats champion on rolling MAE in each
   of the last four scored weeks and on the frozen test set → swap manifest slots and rescore.
7. On publication update ``manifest.json`` and regenerate ``docs/MODEL_CARD.md``.
8. The workflow (not this module) commits the artifacts and opens an issue on HOLD, using the run
   log written to ``artifacts/runs/<run_id>.json``.

``decide`` is a pure function over the step results so the policy is unit-testable without data.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ffai.config import ARTIFACTS_DIR, MIN_SEASON, POSITIONS, REPO_ROOT, regular_season_weeks
from ffai.data import contracts, nflverse
from ffai.decision_lab import published
from ffai.eval import drift, evaluator, model_card
from ffai.features import asof
from ffai.models import registry
from ffai.pipeline import restatements, score

ACTION_PUBLISH, ACTION_HOLD, ACTION_PROMOTE = "PUBLISH", "HOLD", "PROMOTE"
# Drift is measured on the last N completed weeks of played rows, against the training deciles
# of the same week-of-season bucket; structural features (week_of_season, games_played_prior) and
# season-to-date averages (which reset every season) are excluded. See ADR-0010.
DRIFT_WINDOW_WEEKS = 4
DRIFT_EXCLUDED_FEATURES = frozenset(asof.TEMPORAL_FEATURES)


def decide(
    *,
    contract_ok: bool,
    drift_status: str,
    promote_ok: bool,
    promote_reason: str = "",
    contract_failures: list[str] | None = None,
    drift_features: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Pure policy: map step outcomes to (action, reasons)."""
    if not contract_ok:
        return ACTION_HOLD, [f"data contract failed: {', '.join(contract_failures or ['unknown'])}"]
    if drift_status == "hold":
        return ACTION_HOLD, [f"drift PSI > hold threshold on {', '.join(drift_features or [])}"]
    reasons = []
    if drift_status == "warn":
        reasons.append(f"drift warning on {', '.join(drift_features or [])}")
    if promote_ok:
        return ACTION_PROMOTE, reasons + [f"promotion rule satisfied: {promote_reason}"]
    return ACTION_PUBLISH, reasons + [
        "contracts ok, drift within limits",
        f"no promotion: {promote_reason}".rstrip(": "),
    ]


def _describe_failure(check: dict[str, Any]) -> str:
    """Human-readable contract failure from a dbt test result (name, status, failing rows)."""
    d = check.get("detail") or {}
    status, failures = d.get("status"), d.get("failures")
    if check["name"] == "freshness":
        exp = d.get("expected_through") or ["?", "?"]
        return (
            f"freshness: nflverse has no complete stats through season {exp[0]} week {exp[1]} "
            "(dbt test assert_stats_fresh_through_expected_week failed)"
        )
    if status == "error":
        return f"{check['name']}: dbt error: {str(d.get('message') or '').strip()[:200]}"
    if failures:
        return f"{check['name']}: {failures} failing row(s)"
    return check["name"]


def _prior_rows(artifacts: Path, manifest: dict[str, Any]) -> int | None:
    """A HOLD advances the ingestion checkpoint but never the publication manifest."""
    published = manifest.get("last_run") or {}
    latest = max((artifacts / "runs").glob("run-*.json"), default=None)
    if latest and latest.stem > published.get("run_id", ""):
        log = json.loads(latest.read_text(encoding="utf-8"))
        if log.get("action") == ACTION_HOLD and not log.get("dry_run"):
            stats_step = next(s for s in log["steps"] if s["step"] == "stats")
            return int(stats_step["rows_before_target_week"])
    return published.get("stats_rows")


def rolling_path(season: int, artifacts: Path) -> Path:
    return artifacts / "eval" / f"rolling_{season}.json"


def read_rolling(season: int, artifacts: Path) -> dict[str, Any]:
    p = rolling_path(season, artifacts)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"season": season, "weeks": []}


def _weighted_test_mae(meta: dict[str, Any], candidate: str | dict[str, str]) -> float:
    num = den = 0.0
    for pos in POSITIONS:
        cand = registry.candidate_for(candidate, pos)
        p = meta["positions"][pos]
        num += p["candidates"][cand]["test_mae"] * p["n_test"]
        den += p["n_test"]
    return num / den


def _week_metrics(payload: dict[str, Any], history: pd.DataFrame) -> dict[str, Any] | None:
    rows = [
        {
            "player_id": r["player_id"],
            "season": payload["season"],
            "week": payload["week"],
            "position": r["position"],
            "prediction": r["prediction"],
            "actual": r["actual"],
        }
        for r in payload["predictions"]
        if r.get("actual") is not None
    ]
    if not rows:
        return None
    enriched = evaluator.add_causal_baseline(rows, history.to_dict("records"))
    m = evaluator._metrics(enriched, "prediction")
    b = evaluator._metrics(enriched, "trailing_mean_baseline")
    return {
        "n": m["n"],
        "mae": m["mae"],
        "within_3_rate": m["within_3_rate"],
        "baseline_mae": b["mae"],
    }


def run_weekly(
    *,
    artifacts: Path = ARTIFACTS_DIR,
    season: int | None = None,
    week: int | None = None,
    today: dt.date | None = None,
    dry_run: bool = False,
    write_model_card: bool = True,
) -> dict[str, Any]:
    """Execute the weekly job; return the run log (also written to artifacts/runs/ unless dry)."""
    now = dt.datetime.now(dt.UTC)
    run_id = f"run-{now:%Y%m%dT%H%M%SZ}"
    log: dict[str, Any] = {
        "run_id": run_id,
        "at_utc": now.isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "steps": [],
    }

    def step(name: str, **info: Any) -> None:
        log["steps"].append({"step": name, **info})

    manifest = registry.read_manifest(artifacts / "manifest.json")
    champ_version, champ_cand = registry.slot(manifest, "champion")
    chall_version, chall_cand = registry.slot(manifest, "challenger")
    meta = registry.read_model_metadata(champ_version, artifacts)

    # 1. season / week
    if season is None or week is None:
        year = (today or dt.date.today()).year
        schedules = nflverse.load_schedules([year - 1, year])
        season, week = nflverse.current_season_week(schedules, today)
    log["season"], log["week"] = int(season), int(week)
    step("season_week", season=season, week=week)

    # 2. stats + contracts. Rows of the target week itself (and anything later) are dropped
    # before any check: they are incomplete by definition while the week is being played.
    loaded = nflverse.load_weekly_stats(range(MIN_SEASON, season + 1))
    stats = loaded[
        (loaded["season"] < season) | ((loaded["season"] == season) & (loaded["week"] < week))
    ].reset_index(drop=True)
    if week > 1:
        expected_through = (season, week - 1)
    else:
        expected_through = (season - 1, regular_season_weeks(season - 1))
    prior_rows = _prior_rows(artifacts, manifest)
    # The contracts are dbt tests on the silver layer (ADR-0015); the wrapper passes the exact
    # cache file just loaded, the target week to drop, the expected freshness, and the prior
    # row count as dbt vars and maps the run results back into this report.
    contract_args = dict(
        stats_path=nflverse.cache_path_for("player_stats", range(MIN_SEASON, season + 1)),
        target_season=season,
        target_week=week,
        expected_through=expected_through,
        prior_row_count=prior_rows,
    )
    report = contracts.run_silver_contracts(**contract_args)
    revisions = {}
    if not report["ok"]:
        report, revisions = restatements.reconcile(
            report,
            stats=stats,
            artifacts=artifacts,
            champion=(champ_version, champ_cand),
            contract_args=contract_args,
        )
    report["summary"].update(
        {
            "rows": int(len(stats)),
            "players": int(stats["player_id"].nunique()) if len(stats) else 0,
            "latest": (
                [
                    int(stats["season"].max()),
                    int(stats[stats["season"] == stats["season"].max()]["week"].max()),
                ]
                if len(stats)
                else [0, 0]
            ),
        }
    )
    failures = [_describe_failure(c) for c in report["checks"] if not c["ok"]]
    step(
        "stats",
        loaded_rows=int(len(loaded)),
        rows_before_target_week=int(len(stats)),
        dropped_partial_rows=int(len(loaded) - len(stats)),
    )
    step("contracts", ok=report["ok"], failures=failures, summary=report["summary"])
    contract_ok = report["ok"]

    drift_status, drift_feats, promote_ok, promote_reason = "skipped", [], False, "not evaluated"
    predictions_payload = None
    rolling = read_rolling(season, artifacts)
    if contract_ok:
        # 3. drift: last DRIFT_WINDOW_WEEKS completed weeks of *played* rows (the same population
        # the training deciles describe) against the week-of-season-matched training reference.
        prior = stats[
            (stats["season"] < season) | ((stats["season"] == season) & (stats["week"] < week))
        ]
        played = asof.training_frame(asof.build_features(prior))
        periods = played[["season", "week"]].drop_duplicates().sort_values(["season", "week"])
        recent = periods.tail(DRIFT_WINDOW_WEEKS)
        window = played.merge(recent, on=["season", "week"])
        training_rows = played[played["season"].isin(meta["seasons"]["train"])]
        drift_by_pos = {}
        drift_full = {}
        worst = "ok"
        for pos in POSITIONS:
            cand = registry.candidate_for(champ_cand, pos)
            pm = meta["positions"][pos]
            monitored = [
                f
                for f in pm["candidates"][cand]["top_feature_importance"]
                if f not in DRIFT_EXCLUDED_FEATURES and not f.endswith("_season_avg")
            ]
            ref, ref_meta = drift.reference_for_window(
                window[window["position"] == pos],
                pm["drift_reference"],
                training_rows[training_rows["position"] == pos],
                monitored,
            )
            rep = drift.drift_report(
                window[window["position"] == pos], ref, monitored, reference=ref_meta
            )
            drift_full[pos] = rep
            drift_by_pos[pos] = {
                "status": rep["status"],
                "median_monitored": rep["median_monitored"],
                "flagged": rep["flagged"],
                "severe": rep["severe"],
                "n": rep["n"],
                "reference_mode": ref_meta["mode"],
            }
            drift_feats += [f"{pos}:{f}" for f in rep["flagged"]]
            if rep["status"] == "hold" or (rep["status"] == "warn" and worst == "ok"):
                worst = rep["status"]
        drift_status = worst
        drift_artifact = drift.run_report(
            run_id=run_id,
            at_utc=log["at_utc"],
            season=season,
            week=week,
            model_version=champ_version,
            status=drift_status,
            positions=drift_full,
        )
        if not dry_run:
            drift.write_run_report(drift_artifact, artifacts)
        step(
            "drift",
            status=drift_status,
            window_weeks=drift.window_weeks(window),
            positions=drift_by_pos,
            report=f"drift/{run_id}.json",
        )

        if drift_status != "hold":
            # Re-evaluate revised outcomes and subsequent baselines. Catch up published
            # weeks that missed attachment during a HOLD. Never invent a missed forecast.
            pending = dict(revisions)
            for completed in range(1, week):
                path = score.predictions_path(season, completed, artifacts)
                if not path.exists():
                    continue
                payload = revisions.get(completed) or json.loads(path.read_text(encoding="utf-8"))
                unattached = not payload.get("actuals_attached_at_utc") and not any(
                    p.get("actual") is not None for p in payload["predictions"]
                )
                if not unattached and completed < min(revisions, default=week):
                    continue
                if payload["model_version"] != champ_version or payload["candidate"] != champ_cand:
                    step(
                        "rolling_eval",
                        week=completed,
                        note="Historical model differs. Review manually.",
                    )
                    continue
                if unattached:
                    payload, n_attached = score.attach_actuals(payload, stats)
                    pending[completed] = payload
                else:
                    n_attached = sum(p.get("actual") is not None for p in payload["predictions"])
                history = stats[
                    (stats["season"] < season)
                    | ((stats["season"] == season) & (stats["week"] < completed))
                ][["player_id", "season", "week", "position", "fantasy_points_ppr"]].rename(
                    columns={"fantasy_points_ppr": "actual"}
                )
                champ_m = _week_metrics(payload, history)
                shadow = score.score_week(
                    stats,
                    season,
                    completed,
                    model_version=chall_version,
                    candidate=chall_cand,
                    artifacts=artifacts,
                )
                shadow, _ = score.attach_actuals(shadow, stats)
                chall_m = _week_metrics(shadow, history)
                if champ_m and chall_m:
                    rolling["weeks"] = [w for w in rolling["weeks"] if w["week"] != completed]
                    rolling["weeks"].append(
                        {
                            "week": completed,
                            "n": champ_m["n"],
                            "champion": champ_m,
                            "challenger": chall_m,
                            "scored_at_utc": now.isoformat(timespec="seconds"),
                        }
                    )
                    rolling["weeks"].sort(key=lambda w: w["week"])
                step(
                    "rolling_eval",
                    week=completed,
                    actuals_attached=n_attached,
                    champion=champ_m,
                    challenger=chall_m,
                    revised=completed in revisions,
                )
            if week == 1:
                step("rolling_eval", week=None, note="week 1: no prior week to score")

            # 6. promotion rule
            recent_c = [w["champion"]["mae"] for w in rolling["weeks"]]
            recent_x = [w["challenger"]["mae"] for w in rolling["weeks"]]
            promote_ok, promote_reason = registry.should_promote(
                recent_c,
                recent_x,
                _weighted_test_mae(meta, champ_cand),
                _weighted_test_mae(meta, chall_cand),
            )
            step(
                "promotion_rule",
                promote=promote_ok,
                reason=promote_reason,
                weeks_scored=len(rolling["weeks"]),
            )

    action, reasons = decide(
        contract_ok=contract_ok,
        drift_status=drift_status,
        promote_ok=promote_ok,
        promote_reason=promote_reason,
        contract_failures=failures,
        drift_features=drift_feats,
    )
    if action == ACTION_PROMOTE:
        manifest["champion"], manifest["challenger"] = (
            {"model_version": chall_version, "candidate": chall_cand},
            {"model_version": champ_version, "candidate": champ_cand},
        )
        champ_version, champ_cand = chall_version, chall_cand

    if action in (ACTION_PUBLISH, ACTION_PROMOTE):
        # 4. score the upcoming week with the (possibly new) champion
        predictions_payload = score.score_week(
            stats,
            season,
            week,
            model_version=champ_version,
            candidate=champ_cand,
            artifacts=artifacts,
        )
        if not dry_run:
            for completed in pending:
                published.preserve(artifacts, season, completed)
            for payload in pending.values():
                score.write_predictions(payload, artifacts)
            rolling_path(season, artifacts).parent.mkdir(parents=True, exist_ok=True)
            rolling_path(season, artifacts).write_text(
                json.dumps(rolling, indent=2) + "\n", encoding="utf-8"
            )
            path = score.write_predictions(predictions_payload, artifacts)
            manifest["predictions"] = {"latest": str(path.relative_to(artifacts))}
        step("score", week=week, n=predictions_payload["n"], model_version=champ_version)

    log["action"], log["reasons"] = action, reasons
    if not dry_run and action != ACTION_HOLD:
        manifest["last_run"] = {
            "run_id": run_id,
            "at_utc": log["at_utc"],
            "season": season,
            "week": week,
            "action": action,
            "reasons": reasons,
            "stats_rows": int(len(stats)),
        }
        manifest["data_through"] = {
            "season": int(stats["season"].max()),
            "week": int(stats[stats["season"] == stats["season"].max()]["week"].max()),
        }
        registry.write_manifest(manifest, artifacts / "manifest.json")
        if write_model_card and registry.evaluations(manifest):
            model_card.write_model_card(
                manifest, artifacts=artifacts, out_path=REPO_ROOT / "docs" / "MODEL_CARD.md"
            )
    if not dry_run:
        runs = artifacts / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{run_id}.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return log
