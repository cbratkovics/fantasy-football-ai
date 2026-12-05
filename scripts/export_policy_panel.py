"""Publish the floor-filter dashboard from matched v1/v2 exports without changing the API."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ffai.serve.marts import EXPORT_MANIFEST, MartStore, mart_table  # noqa: E402

OUTPUT = ROOT / "frontend-next/src/data/policy-panel.json"
VERSION = 2
V1 = mart_table("fct_decision_policy", 1)
V2 = mart_table("fct_decision_policy", VERSION)
EXTRA = {"recommendation_within_3_rate", "recommendation_interval_coverage"}
# Keep the public v1 shape independent of changes to the latest dbt definition.
V1_TYPES = {
    **dict.fromkeys(
        "season week period_key eligible_decisions recommendations reviews recommendations_with_outcome".split(),
        "INTEGER",
    ),
    **dict.fromkeys("position model_version candidate".split(), "VARCHAR"),
    **dict.fromkeys(
        "min_floor recommendation_rate review_rate recommendation_mae review_mae mean_regret hit_rate downside_rate".split(),
        "DOUBLE",
    ),
}
KEY = ("season", "week", "position", "model_version", "candidate", "min_floor")


def equivalent(left, right):
    if isinstance(left, float) and isinstance(right, float):
        return math.isclose(left, right, abs_tol=1e-10, rel_tol=0)
    return left == right


def validate(store: MartStore):
    entries = json.loads((store.dir / EXPORT_MANIFEST).read_text())
    rows = {}
    release = None
    for name in (V1, V2):
        matches = [e for e in entries if e["model"] == name]
        if len(matches) != 1 or name not in store.tables:
            raise ValueError(f"missing or duplicate decision export: {name}")
        entry = matches[0]
        identity = tuple(
            entry[k] for k in ("invocation_id", "exported_at_utc", "target", "code_commit")
        )
        if not identity[0] or not identity[1] or (release and release != identity):
            raise ValueError("mixed or unidentified policy releases")
        release = identity
        types = {c[0]: c[1] for c in store.con.execute(f"describe {name}").fetchall()}
        expected = V1_TYPES if name == V1 else V1_TYPES | dict.fromkeys(EXTRA, "DOUBLE")
        if types != expected:
            raise ValueError(f"unexpected decision-policy schema: {name}")
        records = store._rows(f"select * from {name}")
        keyed = {tuple(row[k] for k in KEY): row for row in records}
        if (
            not records
            or any(None in key for key in keyed)
            or len(keyed) != len(records)
            or len(records) != entry["row_count"]
        ):
            raise ValueError(f"invalid grain or manifest count: {name}")
        rows[name] = keyed
    if rows[V1].keys() != rows[V2].keys():
        raise ValueError("policy key sets differ")
    for key, old in rows[V1].items():
        new = rows[V2][key]
        for field, value in old.items():
            if not equivalent(value, new[field]):
                raise ValueError(f"shared measure differs: {field} at {key}")
        for field in EXTRA:
            value = new[field]
            if new["recommendations_with_outcome"] == 0:
                if value is not None:
                    raise ValueError(f"expected null {field} at {key}")
            elif value is None or not 0 <= value <= 1:
                raise ValueError(f"invalid {field} at {key}")
    return {
        "exported_at_utc": release[1],
        "target": release[2],
        "code_commit": release[3],
        "row_count": len(rows[V2]),
    }


def generate(directory: Path) -> dict:
    store = MartStore(directory)
    try:
        store.con.execute("set threads=1")
        metadata = validate(store)
        floors = store.min_floors(version=VERSION)
        seasons = [
            r[0]
            for r in store.con.execute(
                f"select distinct season from {V2} order by season"
            ).fetchall()
        ]
        groups = []
        for floor in floors:
            for season in [None, *seasons]:
                data = store.decisions(min_floor=floor, season=season, version=VERSION)
                # Stable serialization across platforms. Only the display copy is rounded.
                summary = [
                    {k: round(v, 10) if isinstance(v, float) else v for k, v in row.items()}
                    for row in data["summary"]
                ]
                groups.append(
                    {
                        "min_floor": floor,
                        "season": season,
                        "n": len(data["rows"]),
                        "summary": summary,
                    }
                )
        return {
            "mart": V2,
            "mart_version": VERSION,
            "export": metadata,
            "available_min_floors": floors,
            "seasons": seasons,
            "groups": groups,
        }
    finally:
        store.con.close()


def render(directory: Path) -> str:
    return (
        json.dumps(generate(directory), sort_keys=True, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render(ROOT / "artifacts/marts")
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text() != text:
            raise SystemExit("Stale floor-filter panel. Run python scripts/export_policy_panel.py")
    else:
        OUTPUT.write_text(text)


if __name__ == "__main__":
    main()
