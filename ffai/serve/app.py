"""FastAPI application serving committed artifacts.

Startup reads ``artifacts/manifest.json`` and loads: the champion pipelines per position (to
validate the artifact set and expose versions), the tiers artifact, every predictions file, the
champion's frozen-test and out-of-sample season predictions, and every registered evaluation
artifact. It fails fast with a clear error when the manifest is missing. There is no database,
cache, auth, payment, or language-model code.

Run locally:  ``uvicorn ffai.serve.app:app --port 7860``
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from ffai import __version__
from ffai.config import ARTIFACTS_DIR, POSITIONS, cors_origins
from ffai.context.snapshot import load_snapshot
from ffai.models import registry
from ffai.scoring import RULES_DESCRIPTION, RULES_ID
from ffai.serve import marts, schemas
from ffai.serve.actuals import resolve_actual

log = logging.getLogger("ffai.serve")

# Local dev plus the deployed site (ffai.config.PROJECT.site_origins, ADR-0028).
DEFAULT_ORIGINS = cors_origins()


class State:
    """Everything loaded at startup."""

    manifest: dict[str, Any]
    model_version: str
    candidate: str | dict[str, str]
    metadata: dict[str, Any]
    pipelines: dict[str, Any]
    tiers: dict[str, Any] | None
    tiers_meta: dict[str, Any] | None
    evaluations: dict[str, dict[str, Any]]  # eval_id -> artifact (insertion order = manifest)
    predictions: dict[tuple[int, int], dict[str, Any]]
    scored_seasons: list[tuple[str, pd.DataFrame]]  # (source, champion rows with actuals)
    marts: marts.MartStore | None  # exported gold parquet, or None when not exported
    loaded_at_utc: str


def _champion_rows(df: pd.DataFrame, candidate: str | dict[str, str]) -> pd.DataFrame:
    mask = df.apply(
        lambda r: r["candidate"] == registry.candidate_for(candidate, r["position"]), axis=1
    )
    return df[mask].reset_index(drop=True)


def load_state(artifacts: Path = ARTIFACTS_DIR) -> State:
    manifest = registry.read_manifest(artifacts / "manifest.json")
    s = State()
    s.manifest = manifest
    s.model_version, s.candidate = registry.slot(manifest, "champion")
    s.metadata = registry.read_model_metadata(s.model_version, artifacts)
    s.pipelines = registry.load_pipelines(s.model_version, s.candidate, artifacts)

    s.tiers, s.tiers_meta = None, None
    tv = manifest.get("tiers_version")
    if tv:
        tdir = artifacts / "tiers" / tv
        s.tiers = json.loads((tdir / "tiers.json").read_text(encoding="utf-8"))
        s.tiers_meta = json.loads((tdir / "metadata.json").read_text(encoding="utf-8"))

    s.evaluations = {}
    for entry in registry.evaluations(manifest):
        p = artifacts / entry["path"]
        if p.exists():
            art = json.loads(p.read_text(encoding="utf-8"))
            art.setdefault("kind", entry.get("kind", "frozen_test"))
            art.setdefault("season", entry.get("season"))
            s.evaluations[entry["eval_id"]] = art

    s.predictions = {}
    pdir = artifacts / "predictions"
    if pdir.exists():
        for f in sorted(pdir.glob("*/week_*.json")):
            payload = json.loads(f.read_text(encoding="utf-8"))
            s.predictions[(int(payload["season"]), int(payload["week"]))] = payload

    s.scored_seasons = []
    mdir = registry.model_dir(s.model_version, artifacts)
    tp = mdir / s.metadata.get("test_predictions_path", "test_predictions.csv")
    if tp.exists():
        s.scored_seasons.append(("frozen_test", _champion_rows(pd.read_csv(tp), s.candidate)))
    for f in sorted(mdir.glob("oos_predictions_*.csv")):
        s.scored_seasons.append(
            ("out_of_sample_season", _champion_rows(pd.read_csv(f), s.candidate))
        )

    s.marts = marts.load_marts(artifacts / "marts")

    s.loaded_at_utc = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    return s


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifacts = Path(os.environ.get("FFAI_ARTIFACTS_DIR", ARTIFACTS_DIR))
    try:
        app.state.s = load_state(artifacts)
    except FileNotFoundError as exc:  # fail fast, clearly
        raise RuntimeError(f"cannot start: {exc}") from exc
    st: State = app.state.s
    log.info(
        "loaded model %s (%s) tiers=%s evaluations=%s predictions=%d marts=%s",
        st.model_version,
        st.candidate,
        st.manifest.get("tiers_version"),
        list(st.evaluations),
        len(st.predictions),
        st.marts.export["exported_at_utc"] if st.marts else None,
    )
    yield


app = FastAPI(
    title="ffai — fantasy football projections",
    version=__version__,
    description="Artifact-backed weekly projections. Every response names its model and feature version.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("FFAI_CORS_ORIGINS", ",".join(DEFAULT_ORIGINS)).split(","),
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _state() -> State:
    return app.state.s


def _reception_weight(fmt: str) -> float:
    return {"ppr": 0.0, "half": 0.5, "standard": 1.0}[fmt]


@app.get("/", response_model=schemas.Root)
def root() -> schemas.Root:
    return schemas.Root(
        name="ffai — fantasy football projections",
        version=__version__,
        docs="/docs",
        health="/health",
        performance="/performance",
        manifest="/manifest",
        marts="/marts/weekly_eval" if _state().marts else None,
    )


@app.get("/health", response_model=schemas.Health)
def health() -> schemas.Health:
    s = _state()
    return schemas.Health(
        status="ok",
        model_version=s.model_version,
        feature_version=s.metadata["feature_version"],
        tiers_version=s.manifest.get("tiers_version"),
        eval_id=s.manifest.get("eval_id"),
        evaluations=list(s.evaluations),
        data_through=s.manifest.get("data_through", s.metadata["data_through"]),
        loaded_at_utc=s.loaded_at_utc,
        positions_loaded=sorted(s.pipelines),
        marts_exported_at_utc=s.marts.export["exported_at_utc"] if s.marts else None,
    )


@app.get("/manifest", response_model=schemas.ManifestResponse)
def manifest() -> schemas.ManifestResponse:
    return schemas.ManifestResponse(manifest=_state().manifest)


@app.get("/context")
def context_snapshot() -> dict[str, Any]:
    """Optional normalized companion; never fetch data or turn app health into readiness.

    Operators explicitly export to artifacts/context/snapshot.json. Absence or malformed
    optional context does not stop artifact-backed predictions or historical replay.
    """
    root = Path(os.environ.get("FFAI_ARTIFACTS_DIR", ARTIFACTS_DIR))
    path = root / "context" / "snapshot.json"
    if not path.exists():
        raise HTTPException(404, {"reason": "context_unavailable"})
    try:
        return load_snapshot(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, {"reason": "context_invalid"}) from exc


@app.get("/prediction-periods", response_model=schemas.PredictionPeriodsResponse)
def prediction_periods() -> schemas.PredictionPeriodsResponse:
    """A read-only index over loaded files, independent of calendar and optional services."""
    periods = [
        schemas.PredictionPeriod(
            season=season,
            week=week,
            model_version=payload["model_version"],
            feature_version=payload["feature_version"],
            generated_at_utc=payload["generated_at_utc"],
            n=len(payload["predictions"]),
        )
        for (season, week), payload in sorted(_state().predictions.items(), reverse=True)
    ]
    return schemas.PredictionPeriodsResponse(
        latest=periods[0] if periods else None, periods=periods
    )


@app.get("/predictions/{season}/{week}", response_model=schemas.PredictionsResponse)
def predictions(
    season: int,
    week: int,
    scoring: Annotated[schemas.ScoringFormat, Query()] = "ppr",
    position: Annotated[str | None, Query()] = None,
) -> schemas.PredictionsResponse:
    s = _state()
    payload = s.predictions.get((season, week))
    if payload is None:
        available = sorted(s.predictions)
        raise HTTPException(404, f"no predictions for {season} week {week}; available: {available}")
    if position is not None and position not in POSITIONS:
        raise HTTPException(422, f"position must be one of {POSITIONS}")
    w = _reception_weight(scoring)
    out = []
    outcomes = s.marts.actual_outcomes(season, week) if s.marts else {}
    for r in payload["predictions"]:
        if position and r["position"] != position:
            continue
        adj = w * r["receptions_estimate"]
        out.append(
            schemas.PredictionRecord(
                player_id=r["player_id"],
                name=r.get("name"),
                team=r.get("team"),
                position=r["position"],
                prediction=round(r["prediction"] - adj, 2),
                floor=round(max(0.0, r["floor"] - adj), 2),
                ceiling=round(r["ceiling"] - adj, 2),
                receptions_estimate=r["receptions_estimate"],
                model_version=payload["model_version"],
                candidate=r["candidate"],
                **resolve_actual(r, scoring, outcomes=outcomes.get(r["player_id"], ())).fields(),
            )
        )
    out.sort(key=lambda r: (-r.prediction, r.player_id))
    return schemas.PredictionsResponse(
        season=season,
        week=week,
        scoring=scoring,
        scoring_derivation=payload["scoring"]["derivation"],
        scoring_rules_id=RULES_ID,
        scoring_rules_description=RULES_DESCRIPTION,
        interval_method=payload["scoring"]["interval"],
        model_version=payload["model_version"],
        feature_version=payload["feature_version"],
        generated_at_utc=payload["generated_at_utc"],
        data_through=payload["data_through"],
        n=len(out),
        predictions=out,
    )


@app.get("/players/{player_id}", response_model=schemas.PlayerResponse)
def player(player_id: str) -> schemas.PlayerResponse:
    s = _state()
    rows: list[schemas.PlayerHistoryRow] = []
    name = team = position = None
    for source, frame in s.scored_seasons:
        sub = frame[frame["player_id"] == player_id]
        for r in sub.itertuples(index=False):
            name, team, position = r.player_display_name, r.team, r.position
            observation = resolve_actual({"actual": r.actual}, "ppr").fields()
            if observation["actual"] is not None:
                observation["actual_source"] = f"{source}_predictions_ppr"
            rows.append(
                schemas.PlayerHistoryRow(
                    season=int(r.season),
                    week=int(r.week),
                    prediction=float(r.prediction),
                    floor=float(r.prediction_floor),
                    ceiling=float(r.prediction_ceiling),
                    **observation,
                    model_version=s.model_version,
                    source=source,
                )
            )
    for (season, week), payload in sorted(s.predictions.items()):
        for r in payload["predictions"]:
            if r["player_id"] == player_id:
                name, team, position = r.get("name"), r.get("team"), r["position"]
                outcomes = s.marts.actual_outcomes(season, week) if s.marts else {}
                rows.append(
                    schemas.PlayerHistoryRow(
                        season=season,
                        week=week,
                        prediction=r["prediction"],
                        floor=r["floor"],
                        ceiling=r["ceiling"],
                        **resolve_actual(r, "ppr", outcomes=outcomes.get(player_id, ())).fields(),
                        model_version=payload["model_version"],
                        source="weekly",
                    )
                )
    if not rows:
        raise HTTPException(404, f"no predictions on record for player {player_id}")
    rows.sort(key=lambda r: (r.season, r.week))
    return schemas.PlayerResponse(
        player_id=player_id,
        name=name,
        team=team,
        position=position,
        model_version=s.model_version,
        feature_version=s.metadata["feature_version"],
        generated_at_utc=s.loaded_at_utc,
        history=rows,
    )


@app.get("/tiers/{position}", response_model=schemas.TiersResponse)
def tiers(position: str) -> schemas.TiersResponse:
    s = _state()
    if s.tiers is None or s.tiers_meta is None:
        raise HTTPException(404, "no tiers artifact in manifest")
    if position not in s.tiers["positions"]:
        raise HTTPException(404, f"no tiers for position {position!r}")
    ev = (s.tiers_meta.get("evaluation") or {}).get("positions", {}).get(position)
    return schemas.TiersResponse(
        position=position,
        season=s.tiers["season"],
        tier_version=s.tiers["tier_version"],
        method=s.tiers_meta["method"],
        inputs=s.tiers_meta["inputs"],
        evaluation=ev,
        generated_at_utc=s.tiers_meta["generated_at_utc"],
        tiers=[schemas.Tier(**t) for t in s.tiers["positions"][position]],
    )


@app.get("/performance", response_model=schemas.EvaluationsResponse)
def performance() -> schemas.EvaluationsResponse:
    """Every registered evaluation artifact (frozen test and out-of-sample seasons)."""
    s = _state()
    if not s.evaluations:
        raise HTTPException(404, "no evaluation artifact in manifest")
    return schemas.EvaluationsResponse(
        model_version=s.model_version,
        feature_version=s.metadata["feature_version"],
        evaluations=list(s.evaluations.values()),
    )


@app.get("/performance/{eval_id}")
def performance_one(eval_id: str) -> dict[str, Any]:
    """One evaluation artifact by id (the original single-artifact shape)."""
    s = _state()
    art = s.evaluations.get(eval_id)
    if art is None:
        raise HTTPException(404, f"unknown eval_id {eval_id!r}; known: {list(s.evaluations)}")
    return art


# --- gold marts: parquet exported by the weekly dbt build, read in-process (ADR-0018) ---

MART_SOURCE = "gold marts exported by the weekly build"
POLICY_TEXT = "recommend when prediction_floor >= min_floor, else review (dbt var min_floor_grid)"
REPLACEMENT_TEXT = (
    "prediction of the rank-k player at the position that week "
    "(dbt var replacement_rank: QB 12, RB 24, WR 24, TE 12)"
)


def _marts() -> marts.MartStore:
    m = _state().marts
    if m is None:
        raise HTTPException(
            404,
            "no gold marts exported (artifacts/marts/); run the weekly build or make dbt-export",
        )
    return m


def _export(m: marts.MartStore) -> schemas.MartExport:
    return schemas.MartExport(**m.export)


@app.get("/marts/weekly_eval", response_model=schemas.WeeklyEvalResponse)
def marts_weekly_eval(
    cohort: Annotated[str, Query(pattern="^(ALL|QB|RB|WR|TE)$")] = "ALL",
    season: Annotated[int | None, Query()] = None,
    candidate: Annotated[str | None, Query(pattern="^(rf|xgb)$")] = None,
    model_version: Annotated[str | None, Query()] = None,
) -> schemas.WeeklyEvalResponse:
    """Per-week evaluation from fct_weekly_eval (every window: frozen test, out of sample, weekly)."""
    m = _marts()
    rows = m.weekly_eval(
        cohort=cohort, season=season, candidate=candidate, model_version=model_version
    )
    return schemas.WeeklyEvalResponse(
        source=MART_SOURCE,
        mart="fct_weekly_eval",
        export=_export(m),
        cohort=cohort,
        n=len(rows),
        rows=rows,
    )


@app.get("/marts/player_week/{player_id}", response_model=schemas.PlayerWeekResponse)
def marts_player_week(
    player_id: str,
    candidate: Annotated[str | None, Query(pattern="^(rf|xgb|all)$")] = None,
) -> schemas.PlayerWeekResponse:
    """A player's rows from fct_player_week; the champion candidate per position unless ``candidate`` is given."""
    s = _state()
    m = _marts()
    cand: str | dict[str, str] | None = s.candidate if candidate is None else candidate
    if candidate == "all":
        cand = None
    rows = m.player_week(player_id, candidate=cand)
    if not rows:
        raise HTTPException(404, f"no mart rows for player {player_id}")
    last = rows[-1]
    dim = m._rows(
        "select player_display_name, team, position from dim_player where player_id = ?",
        [player_id],
    )
    name = dim[0]["player_display_name"] if dim else None
    team = dim[0]["team"] if dim else None
    position = dim[0]["position"] if dim else last["position"]
    return schemas.PlayerWeekResponse(
        source=MART_SOURCE,
        mart="fct_player_week",
        export=_export(m),
        player_id=player_id,
        name=name,
        team=team,
        position=position,
        candidate=cand if cand is not None else "all",
        n=len(rows),
        rows=rows,
    )


@app.get("/marts/decisions", response_model=schemas.DecisionsResponse)
def marts_decisions(
    min_floor: Annotated[float, Query()] = 6.0,
    season: Annotated[int | None, Query()] = None,
    position: Annotated[str | None, Query(pattern="^(QB|RB|WR|TE)$")] = None,
    candidate: Annotated[str | None, Query(pattern="^(rf|xgb)$")] = None,
) -> schemas.DecisionsResponse:
    """Floor-policy outcomes from fct_decision_policy for one min_floor of the sweep grid."""
    m = _marts()
    grid = m.min_floors(version=marts.DECISIONS_MART_VERSION)
    if min_floor not in grid:
        raise HTTPException(422, f"min_floor must be one of the exported grid {grid}")
    result = m.decisions(
        version=marts.DECISIONS_MART_VERSION,
        min_floor=min_floor,
        season=season,
        position=position,
        candidate=candidate,
    )
    return schemas.DecisionsResponse(
        source=MART_SOURCE,
        mart="fct_decision_policy",
        mart_version=marts.DECISIONS_MART_VERSION,
        export=_export(m),
        min_floor=min_floor,
        available_min_floors=grid,
        policy=POLICY_TEXT,
        replacement_level=REPLACEMENT_TEXT,
        n=len(result["rows"]),
        summary=result["summary"],
        rows=result["rows"],
    )
