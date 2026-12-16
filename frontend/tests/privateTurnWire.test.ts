import { describe, expect, it } from 'vitest'
import { describeOrigin, privatePage, simulatedOutcome } from '../src/lib/privateReview'
import wire from './privateTurnSignalsWire.json'

// The Brain and Web ts48_wire tests pin both sides of this synthetic exchange.
const { room_id, revision, before } = wire.request
const read = (rows: readonly unknown[]) => privatePage(rows, room_id, revision, before)
const { rows } = wire.response

describe('TS48 shared private turn wire', () => {
  it.each([false, true])('keeps both origins diagnostic with turn_signals=%s', detailed => {
    const input = detailed ? rows : rows.map(({ signal_trials: _, ...row }) => row)
    const page = read(input)
    expect(page.rows.map(row => row.kind)).toEqual(['recovered', 'follow_up'])
    for (const row of page.rows) {
      const source = rows.find(item => item.index === row.index)!
      expect(row.evaluation.origin).toBe(source.kind)
      expect(row.signal_trials).toEqual(detailed ? source.signal_trials : undefined)
      expect(describeOrigin(row)).toContain('Sin simulación')
      for (const slot of ['first', 'second', 'third'] as const) {
        expect(row.evaluation[slot]).toEqual({ named: true, intent: 'room_off', target: 'escritorio', percent: null })
        expect(simulatedOutcome(row, slot)).toBeNull()
      }
    }
  })

  it('keeps an ordinary follow-up next to a measured turn when only the first fits', () => {
    const { signal_trials: _, ...ordinary } = rows[0]!
    const page = read([{ ...ordinary, index: 3 }, rows[1]!])
    expect(page.rows.map(row => row.index)).toEqual([1, 3])
    expect(page.rows[0]!.signal_trials).toEqual(rows[1]!.signal_trials)
    expect(page.rows[1]!.signal_trials).toBeUndefined()
    expect(page.rows[1]!.channels).toEqual(ordinary.channels)
    expect(simulatedOutcome(page.rows[1]!, 'first')).toBeNull()
  })

  it('rejects the whole page on crossed or injected evidence in just one turn', () => {
    const follow = rows[0]!
    const recovered = rows[1]!
    const { signal_trials: trials } = recovered
    for (const changed of [
      { ...recovered, evaluation: follow.evaluation },
      { ...recovered, duration_ms: 160 },
      { ...recovered, signal_trials: { ...trials, other_neutral: trials.neutral } },
      { ...recovered, signal_trials: { ...trials, peak: { ...trials.peak, text: 'Texto sintético descartado' } } },
    ]) expect(() => read([follow, changed])).toThrow()
  })
})
