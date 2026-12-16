import { assert, describe, expect, expectTypeOf, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import { compareReference, spokenPhrases } from '../src/lib/privateWords'
import sample from './privateSignalTrials.json'
import incomplete from './privateIncomplete.json'

const row = privatePage([sample], 'fixture', 'test', 0).rows[0]!
const compare = (text: string, id = 'light-off') => compareReference({ ...row, text }, id)
const score = (text: string, id?: string) => compare(text, id)?.rows[0]?.errors
const exact = { substitutions: 0, missing: 0, added: 0, rate: 0 }

describe('private WER against one declared phrase', () => {
  it('requires one of the six known phrases and uses its own word count', () => {
    expect(Object.values(spokenPhrases)).toEqual([
      'Nexa, apagá la luz', 'Nexa, prendé la luz', 'Nexa, prendé el escritorio',
      'Nexa, apagá el escritorio', 'Nexa, ¿qué hora es?', 'Nexa, ¿cómo está la luz del escritorio?',
    ])
    for (const [id, phrase] of Object.entries(spokenPhrases)) {
      const result = compare(phrase.toUpperCase().normalize('NFD'), id)
      expect(result?.words).toBe(id === 'desk-state' ? 7 : 4)
      expect(result?.rows[0]?.errors).toEqual(exact)
    }
    for (const unknown of ['', ' ', 'light-off ', 'Nexa, apagá la luz', 'constructor', '__proto__']) {
      expect(compare(spokenPhrases['light-off'], unknown)).toBeNull()
    }
  })

  it.each([
    [' ¡NEXA.APAGA\u0301 la luz! ', 0, 0, 0],
    ['Nexa apaga la luz', 1, 0, 0],
    ['Néxa, apagá la luz.', 1, 0, 0],
    ['Ñexa, apagá la luz.', 1, 0, 0],
    ['Nexa prendé la luz', 1, 0, 0],
    ['Nexa apagá el escritorio', 2, 0, 0],
    ['Apagá la luz.', 0, 1, 0],
    ['Nexa, luz.', 0, 2, 0],
    ['Nexa, no apagá la luz', 0, 0, 1],
    ['Nexa Nexa, apagá la luz la luz', 0, 0, 3],
    ['Nexa, la apagá luz', 2, 0, 0],
    ['Me dijo que no diga «Nexa, apagá la luz» nunca', 0, 0, 6],
  ] as const)('scores the literal sequence for case %#', (text, substitutions, missing, added) => {
    expect(score(text)).toEqual({ substitutions, missing, added, rate: (substitutions + missing + added) / 4 })
  })

  it('matches an independent full edit matrix across 19530 short sequences with negatives and repeats', () => {
    const reference = ['nexa', 'apagá', 'la', 'luz']
    const vocabulary = [...reference, 'no']
    let cases = 0
    for (let size = 1; size <= 6; size++) {
      for (let id = 0; id < vocabulary.length ** size; id++) {
        const words = Array.from({ length: size }, (_, i) =>
          vocabulary[Math.floor(id / vocabulary.length ** i) % vocabulary.length]!)
        // Use the opposite matrix orientation, one integer cost per cell,
        // without sharing the production tokenizer or its tie-breaking.
        const matrix = Array.from({ length: reference.length + 1 }, (_, i) =>
          Array.from({ length: size + 1 }, (_, j) => i + j))
        for (let i = 1; i <= reference.length; i++) {
          const above = matrix[i - 1]!, current = matrix[i]!
          for (let j = 1; j <= size; j++) {
            current[j] = Math.min(above[j]! + 1, current[j - 1]! + 1,
              above[j - 1]! + Number(reference[i - 1] !== words[j - 1]))
          }
        }
        const expected = matrix[reference.length]![size]!
        const { substitutions, missing, added, rate } = score(words.join(' '))!
        assert.strictEqual(substitutions + missing + added, expected)
        assert.strictEqual(added - missing, size - reference.length)
        assert.strictEqual(rate, expected / reference.length)
        cases++
      }
    }
    expect(cases).toBe(19530)
  })

  it('counts accents without merging words, guesses, aliases or synonyms', () => {
    expect(score('Nexa, como esta la luz del escritorio', 'desk-state'))
      .toEqual({ ...exact, substitutions: 2, rate: 2 / 7 })
    expect(score('Nexa encendé la luz', 'light-on')).toEqual({ ...exact, substitutions: 1, rate: 0.25 })
    expect(score('Nexaapagá la luz')).toEqual({ ...exact, substitutions: 1, missing: 1, rate: 0.5 })
  })

  it('never charges missing, rejected or wordless readings and skips nonexistent profiles', () => {
    const missing = compareReference({ ...row, evaluation: { ...row.evaluation, primary_status: 'failed' } }, 'time')
    expect(missing?.rows.map(({ slot }) => slot)).toEqual(['first', 'second', 'third', 'neutral', 'peak', 'hp100'])
    expect(missing?.rows.map(({ errors }) => errors !== null)).toEqual([false, false, false, true, false, false])
    const capped = privatePage([incomplete], 'fixture', 'test', 0).rows[0]!
    expect(compareReference(capped, 'time')?.rows[0]?.errors).toBeNull()
    expect(score('… … …')).toBeNull()
    expect(score('  ')).toBeNull()
    expect(score('')).toBeNull()
    const original = Intl
    try {
      vi.stubGlobal('Intl', Object.defineProperty(Object.create(original), 'Segmenter', { value: undefined }))
      expect(compare(spokenPhrases.time, 'time')).toBeNull()
    } finally {
      vi.unstubAllGlobals()
    }
    expect(Intl).toBe(original)
    expect(score(spokenPhrases.time, 'time')).toEqual(exact)
  })

  it('keeps the two diagnostic reasons closed and exclusive to unscored readings', () => {
    const first = compare(spokenPhrases['light-off'])!.rows[0]!
    expectTypeOf(first.reason).toEqualTypeOf<'length' | 'wordless' | undefined>()
    assert.isNotNull(first.errors)
    if (first.errors !== null) expectTypeOf(first.reason).toBeUndefined()
    expect(first).toStrictEqual({ slot: 'first', errors: exact })
    for (const text of [null, '', '  ']) {
      const result = compareReference({ ...row, text }, 'time')
      expect(result?.rows[0]).toStrictEqual({ slot: 'first', errors: null })
    }
    for (const text of ['¿…?', '🌙', '.'.repeat(4096)]) {
      expect(compare(text)?.rows[0]).toStrictEqual({ slot: 'first', errors: null, reason: 'wordless' })
    }
    expect(compare('.'.repeat(4097))?.rows[0]).toStrictEqual({ slot: 'first', errors: null, reason: 'length' })
  })

  it('uses the reference denominator beyond 100% and rejects oversized input', () => {
    const maximum = 'a '.repeat(2048)
    expect(score(maximum)).toEqual({ substitutions: 4, missing: 0, added: 2044, rate: 512 })
    expect(score(maximum + 'a')).toBeNull()
    expect(compare(maximum + 'a')?.rows[0]).toEqual({ slot: 'first', errors: null, reason: 'length' })
    expect(compare('… … …')?.rows[0]).toEqual({ slot: 'first', errors: null, reason: 'wordless' })
  })

  it('returns only counts and slot names without populating legacy RegExp state', () => {
    const result = compare('CentinelaSintética, Nexa, apagá la luz.')
    const input = String(Reflect.get(RegExp, 'input')).toLowerCase()
    expect(input).not.toContain('centinelasintética')
    expect(result?.rows[0]).toEqual({ slot: 'first', errors: { ...exact, added: 1, rate: 0.25 } })
    expect(JSON.stringify(result)).not.toMatch(/Centinela|apagá|luz|fixture|Nexa|hall|test/i)
  })
})
