import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, describe, expect, it, vi } from 'vitest'
import panel from '@/data/policy-panel.json'
import { getDecisions } from '@/lib/api/marts'
import type { DecisionsResponse } from '@/lib/api/types'
import { fmtPct } from '@/lib/format'
import { DecisionsPanel } from '../DecisionsPanel'

vi.mock('@/lib/api/marts', () => ({ getDecisions: vi.fn() }))
afterEach(() => { cleanup(); vi.resetAllMocks(); vi.unstubAllEnvs() })

function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><DecisionsPanel /></QueryClientProvider>)
}

describe('floor-filter contract migration', () => {
  it('selects published v2 groups without the API and switches back without mixing releases', async () => {
    const user = userEvent.setup()
    const season = panel.seasons[0]
    const floor = panel.available_min_floors[0]
    const group = panel.groups.find(g => g.season === season && g.min_floor === floor)!
    const overall = group.summary.find(s => s.cohort === 'ALL')!
    mount()
    await user.click(within(screen.getByRole('group', { name: 'Season' })).getByText(String(season)))
    await user.click(within(screen.getByRole('group', { name: 'Minimum floor threshold' })).getByText(String(floor)))
    expect(getDecisions).not.toHaveBeenCalled()
    const rates = screen.getByTestId('interval-outcomes')
    expect(rates).toHaveTextContent(fmtPct(overall.recommendation_within_3_rate))
    expect(rates).toHaveTextContent(fmtPct(overall.recommendation_interval_coverage))
    vi.mocked(getDecisions).mockResolvedValue({
      mart_version: 1, mart: 'fct_decision_policy', min_floor: floor, summary: [overall],
      n: group.n, available_min_floors: [floor], export: { row_counts: { fct_decision_policy: group.n } },
      policy: 'Legacy result',
    } as unknown as DecisionsResponse)
    await user.click(screen.getByRole('button', { name: /Legacy API/ }))
    await screen.findByText('Legacy result')
    expect(getDecisions).toHaveBeenCalledWith({ min_floor: floor, season })
    expect(screen.queryByTestId('interval-outcomes')).not.toBeInTheDocument()
    expect(screen.queryByText('Interval coverage')).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /Published summary/ }))
    expect(screen.getByTestId('interval-outcomes')).toHaveTextContent(fmtPct(overall.recommendation_within_3_rate))
    expect(screen.queryByText('Legacy result')).not.toBeInTheDocument()
  })

  it('supports a v1 default and refuses an unexpected response version', async () => {
    vi.stubEnv('NEXT_PUBLIC_POLICY_VERSION', '1')
    vi.mocked(getDecisions).mockResolvedValue({ mart_version: 2, min_floor: 6 } as DecisionsResponse)
    mount()
    expect(screen.getByRole('button', { name: /Legacy API/ })).toHaveAttribute('aria-pressed', 'true')
    await screen.findByText(/Unexpected legacy policy contract/)
    expect(screen.queryByTestId('interval-outcomes')).not.toBeInTheDocument()
  })
})
