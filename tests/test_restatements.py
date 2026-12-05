"""Late-stat recovery must prove both revisions and pass the same dbt checks again."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from ffai.data import contracts
from ffai.pipeline import restatements, score


@pytest.fixture
def case(tmp_path):
    stats = pd.read_csv("tests/fixtures/player_stats_sample.csv")
    players = stats[(stats.season == 2024) & (stats.week == 17)].head(2)
    records = []
    for r in players.itertuples():
        records.append(
            dict(
                player_id=r.player_id,
                name=r.player_display_name,
                position=r.position,
                team=r.team,
                candidate="rf",
                prediction=10.0,
                floor=2.0,
                ceiling=20.0,
                actual=round(r.fantasy_points_ppr + 1, 2),
            )
        )
    payload = dict(
        season=2024,
        week=17,
        model_version="test",
        candidate="rf",
        predictions=records,
        generated_at_utc="2024-12-20T00:00:00Z",
        n=2,
    )
    path = score.write_predictions(payload, tmp_path)
    mart = tmp_path / "marts/fct_player_week.parquet"
    mart.parent.mkdir()
    pd.DataFrame(
        [
            dict(
                season=2024,
                week=17,
                model_version="test",
                candidate="rf",
                player_id=r["player_id"],
                prediction=10.0,
                actual=r["actual"],
                actual_source="stats",
                source="weekly",
                target_scoring_format="ppr",
            )
            for r in records
        ]
    ).to_parquet(mart)
    rows = [
        dict(
            source="weekly",
            source_file=str(path),
            season=2024,
            week=17,
            model_version="test",
            candidate="rf",
            player_id=r["player_id"],
            actual_recorded=r["actual"],
            actual_from_stats=r["actual"] - 1,
        )
        for r in records
    ]
    report = dict(
        ok=False,
        checks=[
            dict(
                name=contracts.ACTUALS_TEST,
                ok=False,
                detail=dict(status="fail", failures=2, node="test.ffai_dbt.actuals"),
            )
        ],
        summary=dict(dbt=dict(returncode=1, actuals_sample=rows)),
    )
    args = dict(
        stats=stats,
        artifacts=tmp_path,
        champion=("test", "rf"),
        contract_args=dict(target_season=2024, target_week=18),
    )
    return path, report, args


def test_real_dbt_restatement(case, monkeypatch, tmp_path):
    pytest.importorskip("dbt.cli.main")
    path, _, args = case
    original = path.read_bytes()
    monkeypatch.setenv("FFAI_DUCKDB_PATH", str(tmp_path / "check.duckdb"))
    project = tmp_path / "dbt"
    shutil.copytree("dbt", project, ignore=shutil.ignore_patterns("target", "logs", ".user.yml"))
    if not (project / "dbt_packages/dbt_utils").is_dir():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "dbt.cli.main",
                "deps",
                "--project-dir",
                str(project),
                "--profiles-dir",
                str(project),
            ],
            check=True,
        )
    args["contract_args"].update(
        project_dir=project,
        target="dev",
        stats_path="tests/fixtures/player_stats_sample.csv",
        weekly_predictions_path=str(tmp_path / "predictions/*/week_*.json"),
    )
    first = contracts.run_silver_contracts(**args["contract_args"])
    dbt = first["summary"]["dbt"]
    assert not first["ok"] and dbt["actuals_failures"] == 2, first["summary"]
    assert all(r["delta"] == pytest.approx(-1) for r in dbt["actuals_sample"])
    assert contracts._actuals_sample("dev", "wrong-invocation") == []
    retry, changes = restatements.reconcile(first, **args)
    assert retry["ok"], retry["summary"]
    assert retry["summary"]["dbt"]["n_checks"] == dbt["n_checks"]
    assert retry["summary"]["original_dbt"] == dbt
    assert path.read_bytes() == original
    assert len(changes[17]["outcome_revisions"]) == 2
    for old, new in zip(
        json.loads(original)["predictions"], changes[17]["predictions"], strict=True
    ):
        assert new["actual"] == pytest.approx(old["actual"] - 1)
        assert new["actuals_by_format"]["ppr"] == new["actual"]
        assert new["actual_source_revision"] == new["actual_receptions_revision"]
        assert all(new[k] == old[k] for k in old if k != "actual")
    assert restatements.reconcile(retry, **args) == (retry, {})


@pytest.mark.parametrize(
    "problem",
    [
        "frozen_test",
        "out_of_sample_season",
        "truncated",
        "duplicate",
        "wrong_prior",
        "other_failure",
        "rules",
        "same_revision",
        "missing_mart",
        "future",
        "stale",
        "missing",
    ],
)
def test_unverified_corrections_remain_on_hold(case, problem, monkeypatch):
    path, report, args = case
    original = path.read_bytes()
    rows = report["summary"]["dbt"]["actuals_sample"]
    row = rows[-1]
    stats = args["stats"]
    match = (stats.player_id == row["player_id"]) & (stats.season == 2024) & (stats.week == 17)
    if problem in ("frozen_test", "out_of_sample_season"):
        row["source"] = problem
    elif problem == "truncated":
        rows.pop()
    elif problem == "duplicate":
        args["stats"] = pd.concat([stats, stats[match]])
    elif problem == "wrong_prior":
        mart = args["artifacts"] / "marts/fct_player_week.parquet"
        frame = pd.read_parquet(mart)
        frame.loc[1, "actual"] += 1
        frame.to_parquet(mart)
    elif problem == "other_failure":
        report["checks"].append(dict(name="freshness", ok=False))
    elif problem == "rules":
        stats.loc[match, "rushing_tds"] = stats.loc[match, "rushing_tds"].fillna(0) + 1
    elif problem == "same_revision":
        payload = json.loads(original)
        updated, _ = score.attach_actuals(json.loads(original), stats)
        payload["predictions"][1]["actual_source_revision"] = updated["predictions"][1][
            "actual_source_revision"
        ]
        path.write_text(json.dumps(payload))
        original = path.read_bytes()
    elif problem == "missing_mart":
        (args["artifacts"] / "marts/fct_player_week.parquet").unlink()
    elif problem == "future":
        args["contract_args"]["target_week"] = 17
    elif problem == "stale":
        row["actual_from_stats"] += 3
    elif problem == "missing":
        args["stats"] = stats[~match]
    monkeypatch.setattr(
        contracts, "run_silver_contracts", lambda **kw: pytest.fail("unexpected retry")
    )
    result, changes = restatements.reconcile(report, **args)
    assert not result["ok"] and not changes and path.read_bytes() == original


@pytest.mark.parametrize("problem", ["failed", "incomplete", "exception"])
def test_retry_is_fail_closed(case, problem, monkeypatch):
    path, report, args = case
    original = path.read_bytes()
    attempts = []

    def retry(**kw):
        attempts.append(kw)
        assert Path(kw["weekly_predictions_path"].split("*")[0]).exists()
        assert path.read_bytes() == original
        if problem == "exception":
            raise RuntimeError("secret")
        return dict(ok=problem == "incomplete", checks=[], summary=dict(dbt=dict(returncode=0)))

    monkeypatch.setattr(contracts, "run_silver_contracts", retry)
    result, changes = restatements.reconcile(report, **args)
    assert not result["ok"] and not changes and len(attempts) == 1
    assert "secret" not in str(result)
    assert not Path(attempts[0]["weekly_predictions_path"].split("*")[0]).exists()
    assert path.read_bytes() == original


def test_hold_cli_reports_current_run_and_signed_delta(monkeypatch, tmp_path, capsys):
    from scripts import run_weekly

    output = tmp_path / "output"
    sample = dict(
        season=2026,
        week=9,
        player_display_name="Test Player",
        player_id="id",
        candidate="rf",
        source="weekly",
        actual_recorded=4.0,
        actual_from_stats=3.0,
        delta=-1.0,
    )
    log = dict(
        action="HOLD",
        season=2026,
        week=13,
        run_id="this-run",
        steps=[dict(step="contracts", summary=dict(dbt=dict(actuals_sample=[sample])))],
    )
    monkeypatch.setattr(run_weekly.weekly, "run_weekly", lambda **kwargs: log)
    monkeypatch.setattr(sys, "argv", ["weekly", "--github-output", str(output), "--dry-run"])
    assert run_weekly.main() == 2
    assert output.read_text().splitlines() == [
        "action=HOLD",
        "season=2026",
        "week=13",
        "run_id=this-run",
    ]
    assert "2026 W9 Test Player (id) weekly rf 4.0 -> 3.00 (delta -1.00)" in capsys.readouterr().out
