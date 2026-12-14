import { describe, expect, it } from 'vitest'
import { analysisFrom, qualitySignals } from '../src/lib/voiceAnalysis'

function row(id: number, group: number, pattern: number | null, at = id) {
  return { id: id.toString(16).padStart(32, '0'), conversation_index: group, pattern_index: pattern,
    captured_at_unix_ms: at, room_id: 'test-room' }
}

describe('analysis of existing captures', () => {
  it('counts distinct patterns only within each group and preserves unknowns', () => {
    const newest = { ...row(6, 1, 1), profile_id: 'private', transcript: 'hidden', embedding: [0.25] }
    const result = analysisFrom([newest, row(5, 1, 1), row(4, 1, 2), row(3, 2, 1),
      row(2, 2, null), row(1, 2, null)], 'test-room')
    expect(result).toMatchObject({ total: 6, patterns: 3, repeated: 1, unmarked: 2 })
    expect(result.groups.map(group => group.fragments.map(f => [f.at, f.repeats]))).toEqual([
      [[4, false], [5, true], [6, true]], [[1, false], [2, false], [3, false]],
    ])
    expect(JSON.stringify(result)).not.toMatch(/private|hidden|embedding/)
    expect(analysisFrom([row(5, 1, 1)], 'test-room').repeated).toBe(0)
  })

  it('rejects unscoped, duplicate, mixed or unbounded rows', () => {
    const entry = row(1, 1, 1)
    expect(() => analysisFrom([entry], '')).toThrow()
    expect(() => analysisFrom([entry], 'other')).toThrow()
    expect(() => analysisFrom([entry, entry], 'test-room')).toThrow()
    expect(() => analysisFrom(Array.from({ length: 51 }, (_, i) => row(i + 1, 1, 1)), 'test-room')).toThrow()
    for (const extra of [{ conversation_index: null }, { id: 'x' }, { pattern_index: undefined },
      { pattern_index: -1 }, { pattern_index: 1.5 }, { captured_at_unix_ms: 0 },
      { captured_at_unix_ms: Number.MAX_SAFE_INTEGER }, { captured_at_unix_ms: NaN }]) {
      expect(() => analysisFrom([{ ...entry, ...extra }], 'test-room')).toThrow()
    }
  })

  it('flags textual clues without rewriting words or classifying people', () => {
    expect(qualitySignals('Luz luz luz…')).toEqual(['Repetición interna', 'Posible final incompleto'])
    expect(qualitySignals('Sí, sí.')).toEqual(['Fragmento muy breve'])
    expect(qualitySignals('A mí, a mí, A MÍ.')).toEqual(['Repetición interna'])
    expect(qualitySignals('Gracias por ver el video.')).toEqual(['Posible frase de un medio'])
    expect(qualitySignals('Gracias por avisar que llegaste.')).toEqual([])
    expect(qualitySignals('¿Cómo está la luz?')).toEqual([])
    expect(qualitySignals('¿…?')).toEqual(['Sin palabras'])
    expect(qualitySignals('á'.repeat(2047))).toContain('Cerca del límite de la vista previa')
  })
})
