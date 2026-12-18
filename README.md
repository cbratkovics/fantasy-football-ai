---
title: Fantasy Football AI
emoji: 🏈
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

<!-- The YAML block above is Hugging Face Space configuration. This README is mirrored to the
     Space (cbratkovics/fantasy-football-ai) by the weekly job, so the block must stay. -->

<p align="center">
  <img src="docs/assets/readme-hero.svg" alt="Win My League — Decision Lab" width="100%">
</p>

<h1 align="center">Fantasy Football Projections</h1>

<p align="center">
  <strong>An evidence-first ML pipeline.</strong><br>
  The model is deliberately simple. The evaluation harness is the product.
</p>

<p align="center">
  <a href="https://github.com/cbratkovics/fantasy-football-ai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/cbratkovics/fantasy-football-ai/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/cbratkovics/fantasy-football-ai/actions/workflows/weekly.yml"><img alt="Weekly job" src="https://github.com/cbratkovics/fantasy-football-ai/actions/workflows/weekly.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green.svg"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-artifact--backed-009688?logo=fastapi&logoColor=white">
  <img alt="Next.js 14" src="https://img.shields.io/badge/Next.js-14-000000?logo=nextdotjs&logoColor=white">
  <img alt="dbt Core" src="https://img.shields.io/badge/dbt-medallion%20on%20MotherDuck-FF694B?logo=dbt&logoColor=white">
  <img alt="Runs for $0/month" src="https://img.shields.io/badge/runtime-%240%2Fmonth-C7F36B">
</p>

<p align="center">
  <a href="https://fantasy-football-ai.vercel.app"><b>Live demo</b></a> ·
  <a href="https://cbratkovics-fantasy-football-ai.hf.space/docs"><b>API docs</b></a> ·
  <a href="docs/MODEL_CARD.md"><b>Model card</b></a> ·
  <a href="https://cbratkovics.github.io/fantasy-football-ai/"><b>dbt docs</b></a> ·
  <a href="docs/ARCHITECTURE.md"><b>Architecture</b></a> ·
  <a href="docs/DECISIONS.md"><b>Decisions</b></a> ·
  <a href="AUDIT.md"><b>Audit</b></a>
</p>

---

Weekly NFL fantasy-point projections for QB / RB / WR / TE, built so that **every number can be
traced to the artifact that produced it**: a random-forest model per position, strictly lagged
features with a leakage test on real data, evaluation on two complete seasons against a baseline
that cannot see the future, and a GitHub Actions job that re-scores each week and decides on its
own whether to **publish**, **hold**, or **promote** a challenger.

<table>
  <tr>
    <th align="left">🧮 Model</th>
    <th align="left">🧪 Evidence</th>
    <th align="left">⚙️ Operations</th>
    <th align="left">🏛️ Warehouse</th>
  </tr>
  <tr>
    <td valign="top">One as-of feature module (65 lagged features) · RandomForest champion, XGBoost challenger, per position · residual-quantile floor / ceiling · GMM preseason draft tiers</td>
    <td valign="top">Frozen 2024 test season · full 2025 season scored out of sample · causal trailing-mean baseline · rolling-origin folds · every figure is a JSON artifact with input hash, commit, and metric definitions</td>
    <td valign="top">Weekly job: data contracts → drift (PSI) → score → shadow-evaluate → publish / hold / promote · stateless FastAPI reading committed artifacts · in-process DuckDB for Parquet queries, no warehouse credentials</td>
    <td valign="top">dbt Core + dbt-duckdb medallion (bronze → silver → gold) on MotherDuck's free tier · contracts as dbt tests · enforced gold contracts · a reconciliation test that fails the build if a mart disagrees with a published artifact · marts exported to parquet for the API</td>
  </tr>
</table>

---

## Results

Both evaluations score the **same frozen artifact** (`20260911-asof_v1-d333de20`). 2024 was the
held-out test season at training time; 2025 was scored afterwards with no training, tuning, or
selection decision ever touching it. The baseline is a causal trailing mean of each player's
earlier realized points — what a careful person with a spreadsheet would do.

| Season · kind | n (player-games) | MAE model | MAE baseline | Δ | within ±3 model | within ±3 baseline | rolling-origin MAE (17 folds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2025** · out-of-sample season | 5,914 | **4.49** | 4.80 | −0.31 | **46.0%** | 43.2% | **4.44** vs 5.18 |
| **2024** · frozen test season | 5,747 | **4.55** | 4.86 | −0.31 | **44.9%** | 42.4% | **4.52** vs 5.27 |

By position, 2025 (model vs baseline MAE): QB 6.63 vs 7.08 · RB 4.54 vs 4.79 · WR 4.36 vs 4.76 · TE 3.59 vs 3.75.

> This is a modest, consistent edge over a strong baseline on a noisy target, not a breakthrough:
> a player's weekly PPR score has a standard deviation of about 8 points (2019–2025 player-games).
> Figures are copied from `artifacts/eval/eval-…-rf.json` and `…-rf-oos2025.json` as of
> 2026-09-11; [**docs/MODEL_CARD.md**](docs/MODEL_CARD.md) is regenerated from the artifacts and
> is canonical.

---

## Decision Lab

`/decision-lab` turns the evidence above into one inspectable start/sit decision: nominate two to
eight alternatives for a QB / RB / WR / TE / FLEX slot, see the PPR projections, the causal
baseline, the model floor/ceiling, the data cutoff and the eligibility assumptions, write down a
prediction, compute the recommendation, change one assumption and watch what moves, record a
hypothetical replay or a self-reported real choice (or decline), reveal the observed outcomes
separately, and export a replayable receipt that `python -m ffai.decision_lab.replay`
re-validates. It runs from committed files only: `artifacts/decision_lab/` is exported from the
gold marts and the prediction / evaluation artifacts by `scripts/export_decision_lab.py`,
reconciled to the evaluation artifacts, digest-verified in the browser, and mirrored into the
frontend build.

* Policy: a small pure function with a versioned specification (`ffai/decision_lab/policy_spec.json`),
  a Python reference and a TypeScript mirror that must agree on shared golden fixtures. Statuses
  are `recommend` / `review` / `hold`; invalid evidence is a HOLD that no threshold can unblock;
  a tie or a gap below the margin is a REVIEW that no floor relaxation can bypass.
* Three labelled contexts: historical replay (recorded evaluations, hindsight-conditioned
  population), published weekly snapshot (dated artifact, user-assumed availability), synthetic
  sandbox (regression behaviour, never mixed with history).
* Outcome metrics have their own eligibility and null reasons: chosen points, complete-choice-set
  regret, points versus the baseline's choice, and a hypothetical model-versus-baseline comparison
  that is never attributed to the user.
* Receipts: `decision_id` is the digest of the canonical inputs; actions and outcomes are appended
  events with their own ids; import replays the policy and rejects tampered results. Digests are
  integrity checks, not signatures.

Documentation: [docs/DECISION_LAB.md](docs/DECISION_LAB.md) · ADR-0032, ADR-0033, ADR-0034.
Commands: `make lab-build`, `make lab-check`, `make lab-test`, `make lab-e2e`, `make lab-replay RECEIPT=…`.

---

## How the numbers are earned

| | |
|---|---|
| 🔒 **No leakage, by construction and by test** | Every feature for target week *t* is computed from games strictly before *t*, shifted inside the player's history. `tests/test_asof_no_leakage.py` recomputes 200 random real rows from scratch using only earlier games and asserts equality, then perturbs the target week's stats and asserts nothing changes. |
| 🧩 **One feature module** | Training, evaluation, and serving all call `ffai/features/asof.py` (`asof_v1`: 65 lagged features — QB 44 / RB 40 / WR 27 / TE 27). There is no second implementation to drift. |
| 🧾 **Scoring reconciled to the cent** | Standard, half-PPR, and PPR are computed from explicit rules and checked row-for-row against nflverse's own `fantasy_points` / `fantasy_points_ppr`: exact match on all 34,293 rows 2019–2024, and again on 2025. Half-PPR is a rule, not a multiplier. |
| ⏳ **Temporal validation only** | Train 2019–2022, validate 2023, test 2024; then rolling-origin folds inside each evaluated season (refit on everything strictly before a week, score that week). Never a random split. |
| 🧭 **A baseline that can't see the future** | The causal trailing mean adds a week's outcomes only after that week is scored. Beating a position mean is easy; beating this is meaningful. |
| 📦 **Artifacts, not claims** | Each evaluation is one JSON with the input SHA-256, code commit, split, metric definitions, cohorts, and folds. The API serves each evaluation verbatim. The floor-filter panel uses a separate [versioned export](docs/adr/0035-policy-panel-migration.md). The model card is generated from the same files. |

---

## What runs every Tuesday

[Weekly delivery history](https://github.com/cbratkovics/fantasy-football-ai/actions/workflows/weekly.yml) · [Latest recorded attempt and publication](frontend-next/src/data/publication-status.json)

The site shows the last committed attempt separately from the last published week and its input cutoff. A HOLD keeps earlier projections available for historical review. The count resets on the next committed PUBLISH or PROMOTE. The site flags attempts older than eight days from September through January, allowing one day beyond the weekly schedule. February through August is archival.

The weekly workflow regenerates this summary with `python scripts/publication_status.py` after any Decision Lab rollback. It never treats a dry run as a publication. If a job fails before committing, the site keeps the last record. Check the Actions summary for the warehouse, bundle, commit and API mirror stages. To verify recovery, match the published week and model across the manifest, API and Decision Lab before relying on them.

```
nflverse pull ─▶ data contracts ─▶ drift (PSI) ─▶ as-of features ─▶ score champion
                     │ fail            │ broad shift          │
                     ▼                 ▼                      ▼
                    HOLD              HOLD          shadow-score challenger ─▶ PUBLISH / PROMOTE
```

1. **Pull** the latest weekly stats from nflverse; rows of the week being scored are dropped (they are incomplete by definition).
2. **Data contracts** — dbt tests on the silver layer, run against MotherDuck: grain uniqueness (player × season × week), freshness through the expected week, null and range checks, row count vs prior week, scoring reconciliation. For verified stat corrections the job retries the full contract suite once against staged data. Unresolved failures trigger a `HOLD` with the failed check.
3. **Drift** — PSI per monitored feature over the last four played weeks against the training reference: the training-time week-of-season bucket while the window sits inside one season, the training seasons' rows at the window's own week positions when it crosses a season boundary (ADR-0031). Broad or repeated severe shifts trigger a `HOLD`. An isolated spike triggers a warning (ADR-0010). Each published run writes `artifacts/drift/<run_id>.json` with the per-feature PSI and the reference it used.
4. **Score** the upcoming week with the champion.
5. **Score last week's actuals** against last week's predictions; append to the season's rolling evaluation.
6. **Shadow-score** the XGBoost challenger. **Promote** only if it beats the champion in each of the last four scored weeks *and* on the frozen test season.
7. **Publish** — write `artifacts/manifest.json` and `artifacts/predictions/<season>/week_NN.json`, regenerate the model card, run the full dbt build on MotherDuck (gold contracts + the artifact reconciliation), export the gold marts to `artifacts/marts/*.parquet`, commit, and mirror to the Hugging Face Space. A `HOLD` opens a GitHub Issue with the diagnosis; a warehouse failure after scoring fails the run before anything is committed.

The policy is pure Python, unit-tested on synthetic run logs for the publish / hold-contract / hold-drift / promote cases. No LLM is involved anywhere.

---

## Architecture

```mermaid
flowchart TB
  N["nflverse via nflreadpy"] --> C["data contracts + drift"]
  C --> F["as-of features · asof_v1"]
  F --> T["train · RF champion, XGB challenger"]
  F --> S["score upcoming week"]
  T --> A[("artifacts/ · manifest, models, tiers, eval, predictions")]
  S --> A
  A --> API["FastAPI · Hugging Face Space"]
  API --> UI["Next.js · Vercel"]
  A --> B["Decision Lab bundle and v2 floor summaries"]
  B --> UI
  W["weekly.yml · Tuesdays"] -. runs .-> C
  W -. commits .-> A
```

```
ffai/            data/ (loader, contracts wrapper) · features/asof.py · scoring.py · models/ (train, tiers, registry)
                 eval/ (evaluator, drift, model card) · pipeline/ (weekly job) · serve/ (FastAPI + marts)
dbt/             ffai_dbt — bronze / silver / gold models, tests, macros, exposures (dbt Core + dbt-duckdb)
artifacts/       committed, versioned: manifest.json · models/<version>/ · tiers/<version>/ · eval/<eval_id>.json · predictions/<season>/ · marts/*.parquet
frontend-next/   Next.js 14 with API reads, an offline Decision Lab bundle, publication status and a static v2 policy panel
tests/           leakage, grain, scoring, contracts wrapper, evaluator, drift, registry, tiers, API contract (incl. marts), weekly policy, interfaces + schemas, config mirrors, dbt incremental equivalence
docs/            MODEL_CARD (generated) · ARCHITECTURE · DECISIONS · DATA_SOURCES · REBUILD_REPORT · DECISION_LAB
```

Serving image: `python:3.11-slim`, 9 runtime packages, artifacts loaded from the repo at startup.
Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Analytics warehouse

A dbt medallion project (`dbt/`, **dbt Core 1.12 + dbt-duckdb**) turns the repository's own files
into a warehouse: developed against a local DuckDB file, deployed to **MotherDuck** (free tier:
10 GB, 10 compute-hours/month; one build per week uses minutes of it). The warehouse computes
*evaluation and decision* marts; model features stay in the one Python feature module.

```mermaid
flowchart TB
  subgraph src["sources · the repo's own files"]
    S1["data/cache/player_stats_*.parquet"]
    S2["artifacts/predictions · test_predictions.csv · oos_predictions_*.csv"]
    S3["artifacts/eval/*.json · tiers/*/tiers.json · manifest.json · models/*/metadata.json"]
  end
  subgraph bronze["bronze · brz_* (typed tables, one per file family)"]
    B["9 tables"]
  end
  subgraph silver["silver · slv_* (grain enforced, deduplicated, contracts as tests)"]
    V["slv_player_stats · slv_actuals · slv_predictions · slv_eval_metrics · slv_eval_folds · slv_rolling_weeks · slv_tiers"]
  end
  subgraph gold["gold · dim_* / fct_* (enforced contracts)"]
    G["dim_player · dim_model_version · fct_player_week · fct_weekly_eval · fct_player_decisions · fct_decision_policy · fct_tier_outcomes"]
  end
  src --> bronze --> silver --> gold
  gold -- "export_gold → artifacts/marts/*.parquet" --> API["FastAPI /marts/* (in-process duckdb, no token)"]
  API --> UI["Next.js site"]
  gold --> P["Export Decision Lab snapshots and v2 policy summaries"]
  P --> UI
  E["artifacts/eval/*.json"] -. "reconciliation test · MAE and within-k to 1e-4" .-> gold
```

| Layer | What it guarantees |
|---|---|
| **Bronze** | Nine sources declared once with descriptions and freshness; each copied into a typed table so MotherDuck holds every input and downstream layers never touch files. |
| **Silver** | Grain uniqueness at every table; the former Python data contracts are now dbt tests (`unique_combination_of_columns`, `expect_column_values_to_be_between`, `accepted_values`, `not_null`, a custom `row_count_within_pct_of_prior_period`, var-driven freshness and row-count tests) plus a singular test that the SQL scoring macro reproduces nflverse's points on every row. The weekly job runs `dbt build --select +tag:silver` and HOLDs on failure. |
| **Gold** | Every model has `contract: enforced` with DuckDB-enforced not-null / primary-key / check constraints and a description per column. `fct_weekly_eval` recomputes MAE and within-±k in SQL from `fct_player_week`; `fct_decision_policy` sweeps a floor policy over a threshold grid. |
| **Reconciliation** | `tests/gold/assert_marts_reconcile_to_eval_artifacts.sql`: for every committed evaluation artifact and cohort, the n-weighted aggregate of the marts must match the published n exactly and MAE / within-3 / within-5 to 1e-4, or the build fails. The marts never replace the artifacts; they must agree with them. |
| **Depth** | `slv_player_stats` is incremental (delete+insert, 4-period restatement lookback, equivalence proven by `tests/test_dbt_incremental.py`); `snp_player` is an SCD2 snapshot of the player dimension with `dim_player_current` / `dim_player_asof` views; `fct_decision_policy` powers the [v2 historical floor filter](https://fantasy-football-ai.vercel.app/performance#decision-policy) while the [v1 API contract remains available](docs/adr/0035-policy-panel-migration.md); pull requests run slim CI (`state:modified+` with `--defer` to the cached `main` dev build). |
| **Coverage** | [dbt exposures](dbt/models/gold/_exposures.yml) track the API, dashboard and offline Decision Lab. The [CI logs](https://github.com/cbratkovics/fantasy-football-ai/actions/workflows/ci.yml) report model and test counts for each build. |

`make dbt-dev` builds and tests locally; `make dbt-prod` needs `MOTHERDUCK_TOKEN`; `make dbt-export`
writes the parquet marts the API reads. CI builds the `dev` target from the committed fixture,
lints with `sqlfluff` (dbt templater), and publishes `dbt docs` to
[GitHub Pages](https://cbratkovics.github.io/fantasy-football-ai/). Design records:
[ADR-0013 … ADR-0027](docs/DECISIONS.md).

---

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | model, feature, and tier versions · registered evaluations · data-through week |
| `GET /predictions/{season}/{week}?scoring=ppr\|half\|standard&position=` | predictions with floor / ceiling (validation-residual quantiles) and model version |
| `GET /players/{player_id}` | prediction-vs-actual history (frozen test, out-of-sample, weekly) |
| `GET /tiers/{position}` | preseason GMM draft tiers with their honest evaluation |
| `GET /performance` · `GET /performance/{eval_id}` | the evaluation artifacts, verbatim |
| `GET /manifest` | current champion / challenger / tier versions and the last run |
| `GET /marts/weekly_eval` · `GET /marts/player_week/{player_id}` · `GET /marts/decisions?min_floor=` | gold marts exported by the weekly dbt build (parquet, read in-process), each response carrying its export provenance |

Interactive docs at [`/docs`](https://cbratkovics-fantasy-football-ai.hf.space/docs).

---

## Run locally

```bash
make install                    # uv venv, training deps, editable install (Python 3.11)
make test                       # Python tests using the committed fixture and artifacts
FFAI_TEST_DATA=full make test   # the same tests on the full 2019–2024 pull

make api                        # FastAPI on :7860, loading committed artifacts
npm ci --prefix frontend-next   # install the frontend dependencies before first use
make frontend                   # Next.js on :3000 (NEXT_PUBLIC_API_URL=http://localhost:7860)
make lab-build                  # export artifacts/decision_lab from committed evidence + mirror into frontend-next/public
make lab-check                  # rebuild into a temp dir and compare with the committed bundle (never rewrites it)
make lab-test                   # Python lab tests + frontend unit / parity tests; make lab-e2e for the browser flow

make train && make evaluate     # retrain → new versioned artifact → frozen-test evaluation + model card
make evaluate ARGS="--kind out_of_sample_season --season 2025"
make tiers SEASON=2024          # compares against the manifest's tiers; --update-manifest to adopt
make weekly                     # dry run of the weekly job
make dbt-dev                    # dbt deps + build + test the medallion warehouse locally (.duckdb/)
make dbt-prod                   # the same against MotherDuck (export MOTHERDUCK_TOKEN=...)
make dbt-export DBT_TARGET=prod # COPY every gold table to artifacts/marts/*.parquet
```

Docker: `docker build -t ffai . && docker run -p 7860:7860 ffai` · `docker compose up` runs API + frontend.

<details>
<summary><b>Deployment</b></summary>

* **API** — Hugging Face Space `cbratkovics/fantasy-football-ai` (Docker SDK, port 7860), a mirror of
  `main`'s working tree including `artifacts/`, refreshed by the weekly job after every
  `PUBLISH` / `PROMOTE` and on demand by the `deploy-space` job in `ci.yml` (both need the
  `HF_TOKEN` repository secret).
* **Frontend** — Vercel project `fantasy-football-ai` (root `frontend-next`, production branch
  `main`) with `NEXT_PUBLIC_API_URL` set to the Space URL.
* **Warehouse** — MotherDuck database `ffai` (schemas `bronze`, `silver`, `gold`), rebuilt by
  the weekly job with the `MOTHERDUCK_TOKEN` repository secret; the API never connects to it.
* **dbt docs** — GitHub Pages, published by `ci.yml` on every push to `main`.
* Nothing else runs anywhere.
</details>

---

## Draft tiers

Per position: prior-season aggregates → StandardScaler → PCA (≥ 90 % variance) → Gaussian
mixture with components chosen by BIC, capped at one component per eight players. Tiers are
evaluated by Spearman correlation between tier rank and realized rank and by within-band rate; a
new tier artifact replaces the old one only if it is not worse on both. Numbers are in the
[model card](docs/MODEL_CARD.md).

## Limitations

* Features are the player's own prior production only: no opponent, injury, depth chart, weather,
  or market inputs. The model is blind to a Friday injury report.
* Players with no prior stat row get no prediction; rookies get no tier.
* Floor / ceiling are residual quantiles; their empirical coverage is not yet tracked weekly.
* The weekly job scores, monitors, and promotes; it does not retrain. Retraining is `make train`.
* Predictions depend on nflverse publishing; a late feed holds the run by design.

## Data and provenance

nflverse weekly player stats, schedules, and rosters via `nflreadpy`, cached locally as parquet;
no other source ([docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)).

This repository was rebuilt in September 2026 after a read-only audit of the previous version
([AUDIT.md](AUDIT.md)) found metrics that weren't traceable to code and models that weren't wired
to the API. The rebuild put the evaluation layer first; what was built and what remains is in
[docs/REBUILD_REPORT.md](docs/REBUILD_REPORT.md). The audit stays in the repo because finding and
fixing that is the most useful thing the project demonstrates.

## License

MIT. Data © nflverse under its own terms.
