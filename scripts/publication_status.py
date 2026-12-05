"""Build a small, public weekly status from the committed record, independent of the API."""

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "frontend-next/src/data/publication-status.json"


def summarize(runs, manifest, predictions, lab):
    attempts = sorted(
        (r for r in runs if r["dry_run"] is False),
        key=lambda r: datetime.fromisoformat(r["at_utc"]),
        reverse=True,
    )
    if not attempts:
        raise ValueError("No recorded weekly attempt")
    latest = attempts[0]
    holds = 0
    for run in attempts:
        if run["action"] != "HOLD":
            break
        holds += 1
    published = manifest["last_run"]
    if (
        holds == len(attempts)
        or any(attempts[holds][k] != published[k] for k in ("run_id", "season", "week", "action"))
        or any(published[k] != predictions[k] for k in ("season", "week"))
    ):
        raise ValueError("Publication pointer and run history disagree")
    if published["action"] not in {"PUBLISH", "PROMOTE"}:
        raise ValueError("Expected a published run")
    # Expose categories only. Logs may contain row-level diagnostics.
    reason = None
    if holds:
        reason = "Quality gate"
        if any(r.startswith("data contract failed") for r in latest["reasons"]):
            reason = "Data contract"
        elif any(r.startswith("drift PSI") for r in latest["reasons"]):
            reason = "Feature drift"
    return {
        "attempt": {k: latest[k] for k in ("run_id", "season", "week", "action", "at_utc")},
        "consecutive_holds": holds,
        "reason": reason,
        "published": {
            k: predictions[k] for k in ("season", "week", "generated_at_utc", "data_through")
        },
        "lab_matches": lab.get("latest_weekly_snapshot_id") is not None
        and lab["lineage"]["manifest_last_run"]["run_id"] == published["run_id"],
    }


def render(root=ROOT):
    artifacts = root / "artifacts"
    manifest = json.loads((artifacts / "manifest.json").read_text())
    status = summarize(
        [json.loads(p.read_text()) for p in (artifacts / "runs").glob("run-*.json")],
        manifest,
        json.loads((artifacts / manifest["predictions"]["latest"]).read_text()),
        json.loads((root / "frontend-next/public/decision-lab/manifest.json").read_text()),
    )
    return json.dumps(status, indent=2) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(render())
