"""Verify the deployed summary with an independent player-level calculation."""

import json
import shutil

import duckdb
import pytest

from scripts.export_policy_panel import EXTRA, OUTPUT, ROOT, V1, V2, generate, render

MARTS = ROOT / "artifacts/marts"


def test_published_summary_matches_every_floor_season_and_cohort():
    assert OUTPUT.read_text() == render(MARTS)
    panel = json.loads(OUTPUT.read_text())
    assert panel["mart_version"] == 2 and panel["mart"] == V2
    with duckdb.connect() as con:
        con.read_parquet(str(MARTS / "fct_player_decisions.parquet")).create_view("players")
        for floor in panel["available_min_floors"]:
            expected = con.execute(
                """
                select season, coalesce(position,'ALL'), count(*),
                    count(actual) filter (where prediction_floor >= ?),
                    avg((abs(prediction - actual) <= 3)::int) filter (where prediction_floor >= ?),
                    avg((actual between prediction_floor and prediction_ceiling)::int)
                        filter (where prediction_floor >= ?)
                from players
                group by grouping sets ((season,position), (position), (season), ())
                """,
                [floor] * 3,
            ).fetchall()
            actual = {
                (g["season"], row["cohort"]): row
                for g in panel["groups"]
                if g["min_floor"] == floor
                for row in g["summary"]
            }
            assert set(actual) == {(row[0], row[1]) for row in expected}
            for season, cohort, eligible, realized, within, coverage in expected:
                row = actual[season, cohort]
                assert row["eligible_decisions"] == eligible
                assert row["recommendations_with_outcome"] == realized
                for field, value in [
                    ("recommendation_within_3_rate", within),
                    ("recommendation_interval_coverage", coverage),
                ]:
                    if value is None:
                        assert row[field] is None
                    else:
                        assert row[field] == pytest.approx(value, abs=1e-9)


@pytest.fixture
def exports(tmp_path):
    for filename in ["_export_manifest.json", V1 + ".parquet", V2 + ".parquet"]:
        shutil.copyfile(MARTS / filename, tmp_path / filename)
    return tmp_path


def test_refuse_mixed_publications_and_missing_successor(exports):
    manifest = exports / "_export_manifest.json"
    entries = json.loads(manifest.read_text())
    next(e for e in entries if e["model"] == V2)["invocation_id"] = "other"
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="mixed"):
        generate(exports)
    (exports / (V2 + ".parquet")).unlink()
    with pytest.raises(ValueError, match="missing"):
        generate(exports)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("recommendations + 1 as recommendations", "shared measure"),
        ("season + 100 as season", "key sets"),
        ("null::double as recommendation_interval_coverage", "invalid recommendation"),
        ("0.0::double as recommendation_within_3_rate", "expected null"),
        ("reviews::bigint as reviews", "unexpected decision-policy schema"),
    ],
)
def test_reject_drift_without_touching_committed_exports(exports, change, message):
    path = exports / (V2 + ".parquet")
    with duckdb.connect() as con:
        con.execute(
            "create table modified as select * replace (" + change + ") from read_parquet(?)",
            [str(path)],
        )
        con.table("modified").to_parquet(str(path))
    with pytest.raises(ValueError, match=message):
        generate(exports)


def test_v1_only_release_remains_readable(exports):
    from ffai.serve.marts import MartStore

    (exports / (V2 + ".parquet")).unlink()
    store = MartStore(exports)
    try:
        old = store.decisions(min_floor=store.min_floors()[0])
        assert old["rows"] and old["summary"]
        assert all(EXTRA.isdisjoint(row) for row in old["rows"] + old["summary"])
    finally:
        store.con.close()
