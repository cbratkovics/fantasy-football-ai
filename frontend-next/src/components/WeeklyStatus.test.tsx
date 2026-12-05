import { describe, expect, it } from 'vitest'
import { cadence } from './WeeklyStatus'

describe('weekly publication cadence', () => {
  it('allows one day of delay and reports a missed weekly update', () => {
    const at = '2026-11-01T10:00:00Z'
    expect(cadence(at, new Date('2026-11-09T10:00:00Z'))).toBe('In season')
    expect(cadence(at, new Date('2026-11-09T10:00:01Z'))).toBe('Weekly update overdue')
    expect(cadence(at, new Date('2027-03-01T00:00:00Z'))).toBe('Off-season archive')
    expect(cadence(at, new Date('2026-10-31T00:00:00Z'))).toBe('Timing unknown')
  })
})
