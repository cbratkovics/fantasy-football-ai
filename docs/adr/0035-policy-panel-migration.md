# ADR-0035 · Migrate the historical floor filter while preserving the decisions API

[Open the panel](https://fantasy-football-ai.vercel.app/performance#decision-policy) ·
[Original versioning decision](0025-versioned-decisions-mart.md)

## Decision

The historical floor filter needs two additional measures. Existing clients expect the
original response shape. The panel has a finite set of floor and season controls, so the
weekly export can compute every supported selection. Publishing the summaries with the site
lets the dashboard move independently of the API deployment. The tradeoff is a larger static
bundle and a refresh tied to site publication. Custom position and candidate queries remain
available through the legacy route.

| Consumer | Read path | Guarantees |
|---|---|---|
| Existing clients and the legacy panel | `GET /marts/decisions?min_floor=6` | v1, original alias, filters, row and summary fields |
| Default panel | `fct_decision_policy_v2.parquet` → `scripts/export_policy_panel.py` → `frontend-next/src/data/policy-panel.json` | v2 aggregate groups, within-three rate and interval coverage, no player rows |

Both versions use season, week, position, model version, candidate and minimum floor as
their key. A player can contribute multiple candidate scores. This is a historical filter
over scored rows. It does not measure lineup wins or the accuracy of the published champion
alone. Both added rates use recommended rows with realized outcomes. Within-three means an
absolute error of at most three PPR points. Coverage includes both endpoints of the predicted
interval. Weight group rates by realized recommendations. An empty denominator yields null.

## Release and rollback

1. Keep the API on v1. Build both contracts. The [dbt test](../../dbt/tests/gold/assert_decision_policy_versions_agree.sql)
   checks both directions at the full grain, including missing keys, counts, nulls and shared
   measures. Floating-point differences up to 1e-10 are allowed. The existing evaluation
   reconciliation still runs at the inclusive threshold.
2. On PUBLISH or PROMOTE, validate both Parquet files against the same manifest invocation,
   target, timestamp and commit. Verify physical types, key uniqueness, row counts, shared
   values and the new rate domains. A mismatch stops the commit. A HOLD retains the last
   published summary. The weekly job stages the validated summary alongside the marts.
3. Deploy the site. Select a floor and season, then switch versions. Check export times and
   commits before comparing values. Each mode takes all its metrics from one release.
   A failed legacy request shows an error. The panel never fills missing v2 rates with zero.
4. For immediate inspection choose **v1 · Legacy API**. To roll back the site default, set
   `NEXT_PUBLIC_POLICY_VERSION=1` and rebuild the frontend. Remove the override and rebuild to
   restore v2. If a release fails validation, keep the previous publication and fix the
   producing model or export before retrying. Never bypass the comparison to publish.
5. The API default has not migrated. Keep both versions building and exporting. Before any
   retirement, inventory clients, migrate the legacy route separately, confirm adoption and
   observe the full-season notice period in ADR-0025. No retirement date is scheduled.

## Reproduce from the committed release

```sh
python scripts/export_policy_panel.py --check
python -m pytest tests/test_policy_panel.py tests/test_api.py tests/test_dbt_showcase.py
cd frontend-next
npm test -- DecisionsPanel
```

The tests recompute both added rates from individual player decisions for every selection.
They also exercise a v1-only reader, changed grain, type and measure drift, a mixed export,
the legacy JSON contract, version switching and rollback. The model inspector reads the
version-specific column exclusions from dbt. Historical evaluation artifacts remain separate.
