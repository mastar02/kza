import { describe, expect, it } from 'vitest'
import { privatePage, voiceLabel } from '../src/lib/privateReview'

const item = {
  room_id: 'test-office', index: 4, session: 2, kind: 'conversation', voice: 1, admitted: null,
  at_ms: 50000, duration_ms: 1900, expires_at: 4000, continues: false, interrupted: false,
  text: 'Tramo de prueba', alternative: null, check: 'pending', changed: false, older: false,
}

describe('single-room private transcript', () => {
  it('keeps the original and alternative separate and leaves unknown speakers unnamed', () => {
    const page = privatePage([
      { ...item, kind: 'command', session: null, voice: null, admitted: false, changed: true, check: 'done',
        text: 'Una lectura', alternative: 'Otra lectura' },
      { ...item, index: 3, voice: null, at_ms: 48000 },
      { ...item, index: 2, at_ms: 47000 },
      { ...item, index: 1, session: 1, at_ms: 1000 },
    ], 'test-office', 'rev', 0)
    expect(page.rows.map(voiceLabel)).toEqual(['Voz 1', 'Voz 1', 'Voz sin asignar', 'Pedido'])
    expect(page.rows.map(row => row.session)).toEqual([1, 2, 2, null])
    expect(page.rows[3]).toMatchObject({ admitted: false, changed: true, text: 'Una lectura', alternative: 'Otra lectura' })
  })
  it('keeps a bounded chronological page with a strictly decreasing cursor', () => {
    const samples = Array.from({ length: 24 }, (_, i) => ({
      ...item, index: 48 - i, at_ms: item.at_ms - i, older: i === 23,
    }))
    const page = privatePage(samples, 'test-office', 'rev', 49)
    expect(page.older).toEqual(25)
    expect(page.rows.map(row => row.index)).toEqual(samples.map(row => row.index).reverse())
    const older = samples.map(row => ({ ...row, index: row.index - 24, session: 1, older: false }))
    expect(privatePage(older, 'test-office', 'rev', page.older).older).toBe(0)
    expect(() => privatePage(samples, 'test-office', 'rev', 48)).toThrow()
    expect(() => privatePage([...samples, item], 'test-office', 'rev', 49)).toThrow()
    expect(() => privatePage(samples, 'test-office', 'rev', Number.MAX_SAFE_INTEGER + 1)).toThrow()
  })
  it('rejects impossible indexes, wrong rooms, mismatched status and unknown fields used as a speaker', () => {
    for (const patch of [
      { room_id: 'other' }, { session: 5 }, { voice: 9 }, { voice: 'Ana' }, { admitted: true }, { kind: 'command' },
      { expires_at: 96000 }, { changed: true }, { text: ' ' }, { alternative: 'other' }, { check: 'done' },
      { kind: '__proto__' }, { duration_ms: 12001 }, { older: true },
    ]) expect(() => privatePage([{ ...item, ...patch }], 'test-office', 'rev', 0)).toThrow()
    expect(() => privatePage([item, item], 'test-office', 'rev', 0)).toThrow()
    expect(() => privatePage([item], 'test-office', 'rev', 4)).toThrow()
    const page = privatePage([{ ...item, profile_id: 'forbidden', raw_audio: 'forbidden' }], 'test-office', 'rev', 0)
    expect(JSON.stringify(page)).not.toContain('forbidden')
  })
})
