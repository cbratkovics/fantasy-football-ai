"""Weekly replay evidence must stay independent of the exported mart."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ffai.config import REPO_ROOT
from ffai.decision_lab import exporter, published

ARTIFACTS = REPO_ROOT / "artifacts"


@pytest.mark.parametrize(
    "week, original_hash",
    [
        (9, "7e8276531af0177b2b7feb1d57628c40e671aa2c7a5929e28097051746349fde"),
        (14, "6cddc8eedec422a8e649f2a450b27d26bc4b24c32db0441cb64fa3ec94a32ee0"),
    ],
)
def test_pregame_baselines_and_later_stat_revisions(week, original_hash):
    pin = json.loads((ARTIFACTS / published.reference_path(2026, week)).read_text())
    assert pin["inputs_file_sha256"] == original_hash
    pred = json.loads((ARTIFACTS / f"predictions/2026/week_{week:02d}.json").read_text())
    ev = exporter.Evidence(ARTIFACTS)
    rows = [r for r in ev.mart_rows("weekly", 2026, pred["model_version"]) if r["week"] == week]
    ev.con.close()
    rolling, logs = ev.rolling(2026), ev.run_logs()
    published.scoring_run(rolling, logs, 2026, week)
    original = published.reference_mae(pin, pred, rows)
    result = exporter.reconcile_rolling(rows, rolling, 2026, week, published_mae=original)
    assert result["status"] == "matched"
    expected = result["expected"]["ALL"]
    assert expected["baseline_reference"] == published.reference_path(2026, week)
    champion = next(w["champion"] for w in rolling["weeks"] if w["week"] == week)
    assert expected["scoring_history_baseline_mae"] == champion["baseline_mae"]
    champion["baseline_mae"] += 0.01
    with pytest.raises(ValueError, match="score log"):
        published.scoring_run(rolling, logs, 2026, week)

    row = next(r for r in rows if r["actual"] is not None)
    outcome = next(r for r in pred["predictions"] if r["player_id"] == row["player_id"])
    row["actual"] += 1
    with pytest.raises(ValueError, match="weekly evidence"):
        published.reference_mae(pin, pred, rows)
    outcome["actual"] = row["actual"]
    revised = published.reference_mae(pin, pred, rows)
    assert revised != original
    assert (
        exporter.reconcile_rolling(rows, rolling, 2026, week, published_mae=revised)["status"]
        == "mismatch"
    )
    row["baseline"] += 0.001
    with pytest.raises(ValueError, match="weekly evidence"):
        published.reference_mae(pin, pred, rows)
    row["prediction"] += 1
    with pytest.raises(ValueError, match="population"):
        published.reference_mae(pin, pred, rows)


def test_freeze_unscored_publication_once(tmp_path, monkeypatch):
    identity = dict(season=2026, week=9, model_version="m", generated_at_utc="before")
    player = dict(player_id="p", position="RB", candidate="rf")
    pred = dict(**identity, data_through=8, predictions=[dict(**player, prediction=11)])
    snap = dict(
        **identity,
        mode="published_weekly",
        data_cutoff=8,
        scoring_format="ppr",
        publication={"status": "published"},
        rows=[dict(**player, projection=11, baseline=9)],
    )
    entry = dict(**identity, outcomes=None, inputs={"file_sha256": "a" * 64})
    previous = SimpleNamespace(
        manifest={"latest_weekly_snapshot_id": "id"},
        inputs_snapshot=lambda sid: snap,
        snapshot_entry=lambda sid: entry,
    )
    monkeypatch.setattr(published.bundle, "load_bundle", lambda root: previous)
    root = tmp_path / "decision_lab"
    root.mkdir()
    (root / "manifest.json").touch()
    path = tmp_path / published.reference_path(2026, 9)
    path.parent.mkdir(parents=True)
    path.with_name("week_09.json").write_text(json.dumps(pred))
    published.preserve(tmp_path, 2026, 9)
    snap["rows"][0]["baseline"] = 12
    published.preserve(tmp_path, 2026, 9)
    assert json.loads(path.read_text())["baselines"] == {"p": 9}
    entry["outcomes"] = {"n_observed": 1}
    with pytest.raises(ValueError, match="unscored"):
        published.capture(previous, pred)
