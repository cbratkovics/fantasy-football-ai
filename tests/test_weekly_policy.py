"""The weekly publish/hold/promote policy on synthetic step outcomes."""

from __future__ import annotations

import pytest

from ffai.pipeline import weekly


def test_publish_when_everything_is_clean() -> None:
    action, reasons = weekly.decide(
        contract_ok=True, drift_status="ok", promote_ok=False, promote_reason="challenger won 2/4"
    )
    assert action == weekly.ACTION_PUBLISH
    assert any("contracts ok" in r for r in reasons)
    assert any("no promotion" in r for r in reasons)


def test_hold_on_contract_failure_regardless_of_drift() -> None:
    action, reasons = weekly.decide(
        contract_ok=False,
        drift_status="ok",
        promote_ok=True,
        contract_failures=["grain_unique_player_season_week", "freshness"],
    )
    assert action == weekly.ACTION_HOLD
    assert "grain_unique_player_season_week" in reasons[0] and "freshness" in reasons[0]


def test_hold_on_drift_even_if_promotion_rule_passes() -> None:
    action, reasons = weekly.decide(
        contract_ok=True,
        drift_status="hold",
        promote_ok=True,
        drift_features=["RB:targets_L3_avg"],
    )
    assert action == weekly.ACTION_HOLD
    assert "RB:targets_L3_avg" in reasons[0]


def test_promote_carries_the_rule_reason_and_drift_warning() -> None:
    action, reasons = weekly.decide(
        contract_ok=True,
        drift_status="warn",
        promote_ok=True,
        promote_reason="challenger won all 4 recent weeks and frozen test (4.40 < 4.55)",
        drift_features=["WR:receiving_yards_L1"],
    )
    assert action == weekly.ACTION_PROMOTE
    assert reasons[0].startswith("drift warning on WR:receiving_yards_L1")
    assert "promotion rule satisfied" in reasons[1]


def test_rolling_file_roundtrip(tmp_path) -> None:
    assert weekly.read_rolling(2025, tmp_path) == {"season": 2025, "weeks": []}
    p = weekly.rolling_path(2025, tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text('{"season": 2025, "weeks": [{"week": 3}]}', encoding="utf-8")
    assert weekly.read_rolling(2025, tmp_path)["weeks"] == [{"week": 3}]


def _relax_for_fixture(monkeypatch, stats) -> None:
    """The 40-player fixture is far smaller than a real pull: drop the size-dependent contract
    and drift thresholds and the committed manifest's prior row count."""
    from ffai.data import contracts, nflverse
    from ffai.eval import drift
    from ffai.models import registry

    real_read = registry.read_manifest

    def read_without_last_run(*args, **kwargs):
        m = real_read(*args, **kwargs)
        m.pop("last_run", None)
        return m

    monkeypatch.setattr(registry, "read_manifest", read_without_last_run)
    monkeypatch.setattr(nflverse, "load_weekly_stats", lambda seasons, **kw: stats)

    # The contracts are dbt tests (ADR-0015); the offline suite stubs the dbt invocation and
    # records the vars the job hands to it (tests/test_contracts.py covers the mapping).
    calls: list[dict] = []

    def fake_dbt(**kwargs):
        calls.append(kwargs)
        return {"ok": True, "checks": [], "summary": {"dbt": {"stubbed": True}}}

    monkeypatch.setattr(contracts, "run_silver_contracts", fake_dbt)
    monkeypatch.setattr(weekly, "_dbt_calls", calls, raising=False)
    monkeypatch.setattr(drift, "HOLD_PSI", 99.0)
    monkeypatch.setattr(drift, "SEVERE_PSI", 99.0)


def test_first_week_of_a_season_has_nothing_to_score(monkeypatch, stats) -> None:
    """Week 1: no prior predictions file → the rolling step records the reason and the job
    still scores the week."""
    from ffai.config import ARTIFACTS_DIR

    if not (ARTIFACTS_DIR / "manifest.json").exists():
        pytest.skip("no committed manifest")
    season = int(stats["season"].max()) + 1
    _relax_for_fixture(monkeypatch, stats)
    log = weekly.run_weekly(season=season, week=1, dry_run=True, write_model_card=False)
    steps = {s["step"]: s for s in log["steps"]}
    assert steps["contracts"]["ok"]
    call = weekly._dbt_calls[0]
    assert (call["target_season"], call["target_week"]) == (season, 1)
    assert call["expected_through"] == (season - 1, 18)
    assert str(call["stats_path"]).endswith(".parquet")
    assert steps["rolling_eval"]["week"] is None and "week 1" in steps["rolling_eval"]["note"]
    assert log["action"] == weekly.ACTION_PUBLISH
    assert steps["score"]["week"] == 1 and steps["score"]["n"] > 0
    assert weekly.read_rolling(season, ARTIFACTS_DIR) == {"season": season, "weeks": []}


def test_partial_target_week_rows_are_dropped_before_contracts(monkeypatch, stats) -> None:
    from ffai.config import ARTIFACTS_DIR

    if not (ARTIFACTS_DIR / "manifest.json").exists():
        pytest.skip("no committed manifest")
    last = stats.sort_values(["season", "week"]).iloc[-1]
    season, week = int(last["season"]), int(last["week"])
    _relax_for_fixture(monkeypatch, stats)
    # Scoring the last fixture week: its own rows are "partial" and must not be used.
    log = weekly.run_weekly(season=season, week=week, dry_run=True, write_model_card=False)
    st = {s["step"]: s for s in log["steps"]}["stats"]
    assert st["dropped_partial_rows"] == int(
        ((stats.season == season) & (stats.week == week)).sum()
    )
    assert st["rows_before_target_week"] + st["dropped_partial_rows"] == st["loaded_rows"]
    # dbt drops the same rows through the target_season / target_week vars.
    call = weekly._dbt_calls[0]
    assert (call["target_season"], call["target_week"]) == (season, week)
    assert call["expected_through"] == (season, week - 1)


def test_describe_failure_names_the_missing_week() -> None:
    msg = weekly._describe_failure(
        {
            "name": "freshness",
            "ok": False,
            "detail": {"status": "fail", "failures": 1, "expected_through": [2026, 2]},
        }
    )
    assert "season 2026 week 2" in msg and "assert_stats_fresh_through_expected_week" in msg
    assert weekly._describe_failure({"name": "grain_unique_player_season_week", "ok": False}) == (
        "grain_unique_player_season_week"
    )


@pytest.mark.parametrize("mode", ["publish", "dry_run", "drift_hold"])
def test_recovery_after_missed_weeks(monkeypatch, stats, tmp_path, mode):
    """Revisions and missed actuals only reach disk on publication. No retroactive forecasts."""
    import json
    import shutil

    from ffai.config import ARTIFACTS_DIR
    from ffai.models import registry
    from ffai.pipeline import score

    _relax_for_fixture(monkeypatch, stats)
    shutil.copy(ARTIFACTS_DIR / "manifest.json", tmp_path)
    (tmp_path / "models").symlink_to(ARTIFACTS_DIR / "models", target_is_directory=True)
    manifest = registry.read_manifest(tmp_path / "manifest.json")
    version, candidate = registry.slot(manifest, "champion")
    season = int(stats.season.max())
    for week in (14, 15):
        payload = score.score_week(
            stats, season, week, model_version=version, candidate=candidate, artifacts=tmp_path
        )
        if week == 14:
            corrected, _ = score.attach_actuals(payload, stats)
            original = json.loads(json.dumps(corrected))
            next(p for p in original["predictions"] if p["actual"] is not None)["actual"] += 1
            score.write_predictions(original, tmp_path)
        else:
            score.write_predictions(payload, tmp_path)

    def failed(**kwargs):
        return {"ok": False, "checks": [], "summary": {"dbt": {}}}

    def staged(*args, **kwargs):
        return {"ok": True, "checks": [], "summary": {"dbt": {}}}, {14: corrected}

    monkeypatch.setattr(weekly.contracts, "run_silver_contracts", failed)
    monkeypatch.setattr(weekly.restatements, "reconcile", staged)
    if mode == "drift_hold":
        monkeypatch.setattr(weekly.drift, "HOLD_PSI", -1)
        monkeypatch.setattr(weekly.drift, "SEVERE_PSI", -1)
    log = weekly.run_weekly(
        season=season,
        week=18,
        artifacts=tmp_path,
        dry_run=mode == "dry_run",
        write_model_card=False,
    )
    assert (log["action"] == "HOLD") == (mode == "drift_hold")

    def saved(w):
        return json.loads(score.predictions_path(season, w, tmp_path).read_text())

    assert saved(14) == (corrected if mode == "publish" else original)
    assert ("actuals_attached_at_utc" in saved(15)) == (mode == "publish")
    assert not any(score.predictions_path(season, w, tmp_path).exists() for w in (16, 17))
    assert score.predictions_path(season, 18, tmp_path).exists() == (mode == "publish")
    weeks = weekly.read_rolling(season, tmp_path)["weeks"]
    assert [w["week"] for w in weeks] == ([14, 15] if mode == "publish" else [])


def test_hold_preserves_publication_but_advances_ingestion_checkpoint(monkeypatch, stats, tmp_path):
    import json
    import shutil

    from ffai.config import ARTIFACTS_DIR

    _relax_for_fixture(monkeypatch, stats)
    manifest = tmp_path / "manifest.json"
    shutil.copy(ARTIFACTS_DIR / "manifest.json", manifest)
    original = manifest.read_bytes()
    (tmp_path / "models").symlink_to(ARTIFACTS_DIR / "models", target_is_directory=True)
    monkeypatch.setattr(
        weekly.contracts,
        "run_silver_contracts",
        lambda **kw: {
            "ok": False,
            "checks": [{"name": "freshness", "ok": False}],
            "summary": {"dbt": {}},
        },
    )
    log = weekly.run_weekly(artifacts=tmp_path, season=int(stats.season.max()), week=18)
    assert log["action"] == "HOLD" and manifest.read_bytes() == original
    recorded = json.loads((tmp_path / "runs" / f"{log['run_id']}.json").read_text())
    expected = next(s["rows_before_target_week"] for s in recorded["steps"] if s["step"] == "stats")
    assert weekly._prior_rows(tmp_path, {}) == expected
    assert (
        weekly._prior_rows(
            tmp_path, {"last_run": {"run_id": "run-99990101T000000Z", "stats_rows": 123}}
        )
        == 123
    )
