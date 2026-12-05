import json

import pytest

from scripts.publication_status import OUTPUT, render, summarize


def test_committed_status_tracks_weekly_artifacts():
    assert OUTPUT.read_text() == render()


def test_hold_dry_run_and_recovery():
    status = json.loads(render())
    predictions = status["published"]
    published = dict(
        season=predictions["season"],
        week=predictions["week"],
        action="PUBLISH",
        dry_run=False,
        run_id="first",
        at_utc="2026-09-01T14:00:00Z",
    )
    hold = dict(
        published,
        action="HOLD",
        run_id="held",
        at_utc="2026-09-08T14:00:00Z",
        reasons=["data contract failed: private detail"],
    )
    manifest = {"last_run": published}
    lab = {"latest_weekly_snapshot_id": "weekly", "lineage": {"manifest_last_run": published}}
    recovery = dict(published, run_id="recovered", at_utc="2026-09-15T14:00:00Z")
    rows = [hold, published, dict(recovery, dry_run=True)]
    result = summarize(rows, manifest, predictions, lab)
    assert result["consecutive_holds"] == 1 and result["reason"] == "Data contract"
    assert result["lab_matches"] and "private detail" not in str(result)
    with pytest.raises(ValueError, match="disagree"):
        summarize(rows + [recovery], manifest, predictions, lab)
    restored = summarize(rows + [recovery], {"last_run": recovery}, predictions, lab)
    assert restored["consecutive_holds"] == 0 and not restored["lab_matches"]
