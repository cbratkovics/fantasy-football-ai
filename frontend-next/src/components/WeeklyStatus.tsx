'use client'

import { useEffect, useState } from 'react'
import status from '@/data/publication-status.json'
import { SITE } from '@/lib/constants'

export function cadence(at: string, now: Date) {
  const month = now.getUTCMonth() + 1
  if (month >= 2 && month <= 8) return 'Off-season archive'
  const age = now.getTime() - Date.parse(at)
  if (!Number.isFinite(age) || age < 0) return 'Timing unknown'
  return age > 8 * 86400000 ? 'Weekly update overdue' : 'In season'
}

export function WeeklyStatus() {
  const { attempt, published, consecutive_holds: holds, reason, lab_matches: matches } = status
  const [label, setLabel] = useState('')
  useEffect(() => {
    const update = () => setLabel(cadence(attempt.at_utc, new Date()))
    update()
    const timer = setInterval(update, 3600000)
    return () => clearInterval(timer)
  }, [attempt.at_utc])
  const through = published.data_through
  return (
    <aside aria-label="Weekly publication status" className="my-4 border-l-4 border-[#916129] bg-[#fff6e4] px-4 py-3 text-sm leading-6 text-[#503714]">
      <strong>{attempt.action} · {attempt.season} Week {attempt.week}</strong>
      {' · '}{attempt.at_utc.slice(0, 10)} UTC{label && ' · ' + label}
      {holds > 0 && <p>{reason} blocked publication. {holds} consecutive {holds === 1 ? 'hold' : 'holds'}. Use the earlier projections for historical review only.</p>}
      <p>Last published projections: {published.season} Week {published.week} ({published.generated_at_utc.slice(0, 10)} UTC).
        {' '}Data through {through.season} Week {through.week}.</p>
      {!matches && <p>The Decision Lab bundle differs from the published projections. Check its period before comparing players.</p>}
      <a className="underline" href={SITE.repoUrl + '/blob/main/artifacts/runs/' + attempt.run_id + '.json'}>Recorded attempt</a>
      {' · '}<a className="underline" href={SITE.repoUrl + '/actions/workflows/weekly.yml'}>Workflow history</a>
    </aside>
  )
}
