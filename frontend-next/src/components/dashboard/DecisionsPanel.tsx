'use client'

import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getDecisions } from '@/lib/api/marts'
import type { DecisionSummaryRow } from '@/lib/api/types'
import panel from '@/data/policy-panel.json'
import { fmtInt, fmtNum, fmtPct, fmtUtc, shortHash } from '@/lib/format'
import { COHORTS, UNITS } from '@/lib/project'
import { PERFORMANCE_COPY } from '@/content/performance'
import { ErrorState, LoadingState } from '@/components/ui/States'
import Link from 'next/link'

const DEFAULT_MIN_FLOOR = 6
const SUMMARY_ORDER = COHORTS
const COPY = PERFORMANCE_COPY.decisions

type DisplayRow = DecisionSummaryRow & {
  recommendation_within_3_rate?: number | null
  recommendation_interval_coverage?: number | null
}

export function DecisionsPanel() {
  const [legacy, setLegacy] = useState(process.env.NEXT_PUBLIC_POLICY_VERSION === '1')
  const [minFloor, setMinFloor] = useState<number>(DEFAULT_MIN_FLOOR)
  const [season, setSeason] = useState<number | undefined>(undefined)
  const decisions = useQuery({
    queryKey: ['marts', 'decisions', 1, minFloor, season],
    queryFn: async () => {
      const result = await getDecisions({ min_floor: minFloor, season })
      if (result.mart_version !== 1 || result.min_floor !== minFloor) throw new Error('Unexpected legacy policy contract')
      return result
    },
    enabled: legacy,
  })
  const group = panel.groups.find(g => g.min_floor === minFloor && g.season === (season ?? null))
  const d = legacy ? decisions.data : group && {
    ...group, mart: panel.mart, mart_version: panel.mart_version, export: panel.export,
    policy: 'Recommend when the prediction floor meets the selected threshold. Otherwise review.',
    replacement_level: 'Predicted points at the weekly position rank cutoff (QB 12, RB 24, WR 24, TE 12).',
  }
  const grid = legacy ? decisions.data?.available_min_floors ?? [minFloor] : panel.available_min_floors
  const summary: DisplayRow[] = [...(d?.summary ?? [])].sort((x, y) => SUMMARY_ORDER.indexOf(x.cohort) - SUMMARY_ORDER.indexOf(y.cohort))
  const overall = summary.find(s => s.cohort === 'ALL')
  const seasons = panel.seasons

  return (
    <section id="decision-policy" className="method-grid scroll-mt-24" aria-label="Decision policy from the gold marts">
      <article style={{ gridColumn: '1 / -1' }}>
        <small>07 / DECISIONS · READ FROM GOLD MARTS EXPORTED BY THE WEEKLY BUILD</small>
        <h2>{COPY.title}</h2>
        <p>
          {COPY.intro} {legacy ? 'the v1 API' : 'a v2 summary published with the site'}.
          Each model and candidate counts separately, so a player can appear more than once.
          {' '}<Link className="font-bold underline" href={`/data-platform?model=model.ffai_dbt.fct_decision_policy.v${legacy ? 1 : 2}#model-inspector`}>Inspect this model</Link>.
        </p>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Policy contract">
          {[false, true].map(v1 => <button key={String(v1)} aria-pressed={legacy === v1}
            className="rounded-md border border-[#176e5a] px-3 py-2 text-sm font-semibold aria-pressed:bg-[#145744] aria-pressed:text-white"
            onClick={() => setLegacy(v1)}>{v1 ? 'v1 · Legacy API' : 'v2 · Published summary'}</button>)}
        </div>
        <p className="mt-3 text-sm" role="status">
          {legacy ? 'The legacy API omits both interval metrics. Check its export date before comparing releases.'
            : `Shared fields matched v1 across all ${fmtInt(panel.export.row_count)} rows in the ${fmtUtc(panel.export.exported_at_utc)} export.`}
        </p>

        <div className="evaluation-toolbar">
          <div>
            <small>Min floor</small>
            <div role="group" aria-label="Minimum floor threshold">
              {grid.map((v) => (
                <button key={v} className={v === minFloor ? 'active' : ''} onClick={() => setMinFloor(v)}>
                  {v}
                </button>
              ))}
            </div>
          </div>
          <div>
            <small>Season</small>
            <div role="group" aria-label="Season">
              <button className={season === undefined ? 'active' : ''} onClick={() => setSeason(undefined)}>
                all
              </button>
              {seasons.map((s) => (
                <button key={s} className={s === season ? 'active' : ''} onClick={() => setSeason(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        </div>

        {legacy && decisions.isPending && <LoadingState label="Reading fct_decision_policy…" />}
        {legacy && decisions.isError && <ErrorState error={decisions.error} context="GET /marts/decisions" />}

        {(!legacy || decisions.isSuccess) && !overall && <p role="status">No rows for these filters in this release.</p>}
        {d && overall && (
          <>
            <div className="evaluation-kpis">
              <article>
                <div><span>Recommended · ALL</span></div>
                <strong>{fmtPct(overall.recommendation_rate)}</strong>
                <p>{fmtInt(overall.recommendations)} of {fmtInt(overall.eligible_decisions)} {COPY.scoredRows} {minFloor}</p>
              </article>
              <article>
                <div><span>Hit rate · ALL</span></div>
                <strong>{fmtPct(overall.hit_rate)}</strong>
                <p>{COPY.hitRate}</p>
              </article>
              <article>
                <div><span>Downside · ALL</span></div>
                <strong>{fmtPct(overall.downside_rate)}</strong>
                <p>{COPY.downside}</p>
              </article>
              <article>
                <div><span>Rec. MAE · ALL</span></div>
                <strong>{fmtNum(overall.recommendation_mae, 2)}</strong>
                <p>mean regret {fmtNum(overall.mean_regret, 1)} {UNITS} {COPY.regret}</p>
              </article>
            </div>

            {!legacy && <div className="mt-5 rounded-lg border border-[#c7ccc5] bg-white p-4" data-testid="interval-outcomes">
              <h3 className="font-semibold">How often did the forecast land close to the result?</h3>
              {overall.recommendations_with_outcome ? <p>
                Across {fmtInt(overall.recommendations_with_outcome)} recommendations with outcomes, <strong>{fmtPct(overall.recommendation_within_3_rate)}</strong> were within ±3 PPR points.
                {' '}<strong>{fmtPct(overall.recommendation_interval_coverage)}</strong> of actual scores fell inside the predicted floor and ceiling, inclusive.
              </p> : <p>No realized outcomes for these recommendations.</p>}
              <p className="text-sm">Both rates weight each realized recommendation equally. Unplayed games contribute to neither rate.</p>
            </div>}

            <div className="mt-6 overflow-x-auto border border-[#d1d3cd] bg-white">
              <table className="w-full min-w-[640px] text-left font-mono text-xs">
                <thead className="bg-[#f8f7f2] text-[9px] uppercase tracking-widest text-[#61706c]">
                  <tr>
                    <th className="px-3 py-2">Cohort</th>
                    <th className="px-3 py-2 text-right">Eligible</th>
                    <th className="px-3 py-2 text-right">Recommended</th>
                    <th className="px-3 py-2 text-right">Rate</th>
                    <th className="px-3 py-2 text-right">With outcome</th>
                    {!legacy && <><th className="px-3 py-2 text-right">Within ±3</th><th className="px-3 py-2 text-right">Interval coverage</th></>}
                    <th className="px-3 py-2 text-right">Rec. MAE</th>
                    <th className="px-3 py-2 text-right">Mean regret</th>
                    <th className="px-3 py-2 text-right">Hit rate</th>
                    <th className="px-3 py-2 text-right">Downside</th>
                  </tr>
                </thead>
                <tbody>
                  {summary.map((s) => (
                    <tr key={s.cohort} className="border-t border-[#e4e5dd]">
                      <td className="px-3 py-2 font-bold">{s.cohort}</td>
                      <td className="px-3 py-2 text-right">{fmtInt(s.eligible_decisions)}</td>
                      <td className="px-3 py-2 text-right">{fmtInt(s.recommendations)}</td>
                      <td className="px-3 py-2 text-right">{fmtPct(s.recommendation_rate)}</td>
                      <td className="px-3 py-2 text-right">{fmtInt(s.recommendations_with_outcome)}</td>
                      {!legacy && <><td className="px-3 py-2 text-right">{fmtPct(s.recommendation_within_3_rate)}</td><td className="px-3 py-2 text-right">{fmtPct(s.recommendation_interval_coverage)}</td></>}
                      <td className="px-3 py-2 text-right">{fmtNum(s.recommendation_mae, 2)}</td>
                      <td className="px-3 py-2 text-right">{fmtNum(s.mean_regret, 1)}</td>
                      <td className="px-3 py-2 text-right">{fmtPct(s.hit_rate)}</td>
                      <td className="px-3 py-2 text-right">{fmtPct(s.downside_rate)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <ul>
              <li><span>PL</span><div><b>policy</b><p>{d.policy}</p></div></li>
              <li><span>RL</span><div><b>replacement level</b><p>{d.replacement_level}</p></div></li>
              <li>
                <span>EX</span>
                <div>
                  <b>export</b>
                  <p>
                    {d.mart} v{d.mart_version} · {fmtInt('row_count' in d.export ? d.export.row_count : d.export.row_counts[d.mart])} rows · exported {fmtUtc(d.export.exported_at_utc)} from target {d.export.target ?? '—'} ·
                    commit {shortHash(d.export.code_commit)} · {fmtInt(d.n)} policy rows at this threshold
                  </p>
                </div>
              </li>
            </ul>
          </>
        )}
      </article>
    </section>
  )
}
