# Actual scoring and provenance

`ffai.scoring` defines `ffai-nflverse-v1`: passing yards /25, four points per passing TD,
minus two per interception; rushing/receiving yards /10, six per TD; two per conversion,
minus two per fumble lost and six per special-teams TD. Reception points are zero (standard),
one half (half-PPR), or one (PPR). No yardage bonuses apply. Custom PPR leagues may differ.

The model predicts PPR. Non-PPR forecasts remain estimates derived using estimated receptions;
scoring reconciliation establishes the rules, not the accuracy of those estimates. Actuals
never use `receptions_estimate`.

`GET /predictions/{season}/{week}?scoring=standard|half|ppr` returns actuals in the requested
format and declares `actual_scoring_format`, `actual_source`, and `actual_null_reason` per row.
Player history, evaluation, and existing mart-history responses remain PPR and declare that
format. Legacy stored `actual` still means PPR. Frozen evaluation artifacts and published forecasts stay fixed. Weekly outcomes can be revised under the checks below.
Weekly player-history observations use the same resolver as the predictions route, including
revision/conflict checks, and expose the same additive actual-source and null-reason metadata.
This prevents a withheld prediction actual from reappearing as an unqualified history value.

`ffai.serve.actuals.resolve_actual` uses this precedence, validating agreement before resolving:

1. Legacy PPR actual for PPR; explicitly declared rules and format values for other formats.
2. Complete realized stat components from the same named outcome revision, scored by the
   existing scoring function. Provider-defined null components mean no opportunity; absent
   rows or columns cannot become zero.
3. Realized receptions with the same outcome revision: standard = PPR minus receptions;
   half-PPR = PPR minus half the receptions.
4. The exported `fct_player_week` fact at the same player, season, week and source family.
   All model/candidate duplicate outcomes must agree before reduction. The mart's PPR value
   must agree with any stored PPR actual before its non-PPR value can be used.

Values agree to 0.011 points (the existing artifacts round to hundredths). Zero and negative
observations are valid; nonfinite values are rejected. Conflicts, custom rules, absent conversion
evidence and inconsistent revisions return null with an explicit reason. Optional missing marts
and missing format columns do not prevent legacy PPR serving. The API performs no network repair.

Future `attach_actuals` calls add format-specific values and a digest of the realized components
only when the complete component row reconciles with the stored PPR observation. Refresh replaces
one revision atomically, clearing stale conversion evidence when a corrected row is missing or
incomplete. This changes future output only; no published benchmark is regenerated.

Focused verification:

```bash
.venv/bin/python -m pytest tests/test_actual_resolution.py tests/test_scoring_reconciliation.py tests/test_weekly_policy.py tests/test_api.py
```

Browser component tests cover format labels and missing versus observed actuals. Recommendations
support only the existing PPR Decision Lab policy; browsing support for other formats does not
expand the decision policy's scoring support.

## Weekly stat corrections and HOLD recovery

The recorded PPR test still fails on every absolute difference above 0.01, across all
prediction families. The weekly job can retry once when this is the only failed check.
The first invocation and up to ten failing records are kept in the run report. The dbt
table `actuals_audit.assert_recorded_actuals_match_stats` contains the latest invocation's
failures and is replaced on the next build, including a successful retry.

For automatic recovery all failed rows must fit in the sample and refer to completed
current-season weekly forecasts from the current champion. Each old outcome and forecast
must match a unique stats-backed record in the last published player-week mart. The
new outcome must have a unique fresh stat row, agree with nflverse and independently
recomputed scoring, and carry a changed component revision where one existed. An
unverified row, frozen evaluation, conflicting source or missing evidence keeps the HOLD.

The retry substitutes a temporary copy of weekly JSON files and runs the same silver
selection, target, stats snapshot and thresholds. A clean retry still goes through drift
and the normal publication gates. The workflow runs the full warehouse build before
committing. Weekly JSON keeps the original forecast and an `outcome_revisions` history
with the prior and replacement outcome fields. Rolling metrics are recomputed from the
first revision forward for matching models, using the published champion forecasts and
a replay of the challenger. Weeks with a published forecast but no attached results
can catch up. Weeks without forecasts stay missing.

For a production check, dispatch **weekly** with **dry_run** enabled and automatic
season/week selection. This runs prod dbt and can refresh warehouse tables. It does
not commit files, mirror artifacts or open a HOLD issue. Inspect the current job log
for the initial discrepancies, retry and drift status. On HOLD, compare the reported
player, week, source and values with the last published mart and current raw stats.
Investigate older restatements outside the incremental window separately (ADR-0023).
A full refresh cannot by itself reconcile a changed historical observation.

The publication manifest describes the last PUBLISH or PROMOTE. A HOLD leaves it and
the Decision Lab bundle together at the last published revision. See the latest
`artifacts/runs/run-*.json` for the current attempt. Its pre-target row count remains
the next run's monotonicity checkpoint, even after consecutive HOLDs.
