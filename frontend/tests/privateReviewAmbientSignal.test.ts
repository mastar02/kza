import { describe, expect, expectTypeOf, it } from 'vitest'
import { privatePage, simulatedOutcome, type SignalReading } from '../src/lib/privateReview'
import { signalPairs, textPairsWithoutReplay } from '../src/lib/privateSignalPairs'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'

const { signal_trials: trials, ...legacy } = sample
const done = trials.neutral
const replay = { primary_peak: 1, probe_peak: 1, primary_ms: 80, probe_ms: 80 }
const active = { ...done, replay }
const signal_trials = {
  neutral: active, peak: { ...active, text: 'Texto de contraste.' }, hp100: { ...done, text: 'Otra variante.' },
}
const ambient = {
  ...legacy, kind: 'conversation', session: 1, admitted: null, channels: wire.channels,
  evaluation: { ...legacy.evaluation, origin: 'ambient' }, signal_trials,
}
const read = (patch: object = {}) => privatePage([{ ...ambient, ...patch }], 'fixture', 'rev', 0).rows[0]!
const channel = (frames: number) => ({
  ...wire.channels, frames, voice_frames: 1, background_frames: 1,
})

describe('private signal analysis of ambient segments', () => {
  it('keeps optional trials separate from the older conversation contract', () => {
    const { signal_trials: _, channels: __, ...old } = ambient
    const { origin: ___, ...evaluation } = old.evaluation
    const historical = { ...old, evaluation, duration_ms: 12000, continues: true, interrupted: true }
    expect(privatePage([historical], 'fixture', 'rev', 0).rows[0]).not.toHaveProperty('signal_trials')
    expect(read().signal_trials).toEqual(signal_trials)
    expectTypeOf(read().signal_trials?.neutral).toEqualTypeOf<SignalReading | undefined>()
    expect(read({ signal_trials: trials }).signal_trials).toEqual(trials)
    for (const patch of [{ evaluation }, { channels: undefined }, { channels: null },
      { evaluation: { ...evaluation, origin: 'direct' } }, { evaluation: { ...evaluation, origin: null } },
      { evaluation: { ...ambient.evaluation, primary_status: 'ok' } }, { kind: 'command' },
      { admitted: false }, { admitted: true }, { admitted: 0 }, { continues: true }, { interrupted: true },
      { session: 0 }, { session: null }, { session: 3 }, { session: 1.2 }, { session: '1' },
      { text: null, evaluation: { ...ambient.evaluation, first: null } }, { text: ' ' },
      { channels: { ...wire.channels, live_channel: 2 } }, { channels: { ...wire.channels, frames: 24 } },
      { channels: { ...wire.channels, zero_frames: [26, 0] } }, { room_id: 'other' },
    ]) expect(() => read(patch)).toThrow()
    for (const field of ['admitted', 'session', 'continues', 'interrupted', 'channels', 'text']) {
      const missing = { ...ambient }
      Reflect.deleteProperty(missing, field)
      expect(() => privatePage([missing], 'fixture', 'rev', 0)).toThrow()
    }
  })

  it('accepts 10 to 87 whole matching frames, with each replay bounded by that exact duration', () => {
    for (let frames = 10; frames <= 87; frames++) {
      const duration_ms = frames * 80
      const segment = { duration_ms, channels: channel(frames) }
      const project = (primary_ms: number) => read({ ...segment, signal_trials: {
        ...trials, neutral: { ...active, replay: { ...replay, primary_ms } },
      } })
      expect(project(duration_ms + 800).duration).toBe(duration_ms)
      expect(() => project(duration_ms + 880)).toThrow()
      expect(() => read({ ...segment, duration_ms: duration_ms + 1 })).toThrow()
    }
    for (const frames of [1, 9, 10.5, 87.5, 88, 150]) {
      expect(() => read({ channels: channel(frames), duration_ms: frames * 80 })).toThrow()
    }
    for (const duration_ms of ['2000', null, 2000.5, 799, 6961, 7000, NaN]) {
      expect(() => read({ duration_ms })).toThrow()
    }
  })

  it('keeps only the three active-channel variants and fails closed on a malformed mixed page', () => {
    for (const other_neutral of [null, undefined, false, done, trials.peak, trials.hp100]) {
      expect(() => read({ signal_trials: { ...trials, other_neutral } })).toThrow()
    }
    for (const key of ['neutral', 'peak', 'hp100'] as const) {
      const patch = (reading: unknown) => read({ signal_trials: { ...trials, [key]: reading } })
      expect(patch({ ...done, text: 'ñ'.repeat(256) }).signal_trials?.[key].text).toHaveLength(256)
      for (const invalid of [null, undefined, [], { ...active, pcm: 'extra' }, { ...active, text: 'ñ'.repeat(257) },
        { ...active, guess: { ...done.guess, percent: 101 } }, { ...trials.peak, replay },
        { ...active, replay: { ...replay, probe_ms: 2880 } }, { ...active, levels: null }]) {
        expect(() => patch(invalid)).toThrow()
      }
      const partial = { ...signal_trials }
      Reflect.deleteProperty(partial, key)
      const bad = { ...ambient, signal_trials: partial }
      expect(() => privatePage([bad, { ...sample, index: 1 }], 'fixture', 'rev', 0)).toThrow()
    }
  })

  it('never rehearses a named conversation, even with three readings and high detector scores', () => {
    for (const possible_miss of [false, true]) {
      const row = read({
        text: done.text, alternative: done.text, check: 'done', profile_id: 'forbidden', raw_audio: 'forbidden',
        evaluation: { ...ambient.evaluation, status: 'done', text: done.text, possible_miss, replay,
          first: done.guess, second: done.guess, third: done.guess },
      })
      for (const slot of ['first', 'second', 'third'] as const) expect(simulatedOutcome(row, slot)).toBeNull()
      expect(JSON.stringify(row)).not.toContain('forbidden')
    }
  })

  it('excludes conversations from both denominators while keeping full-page positions', () => {
    const rows = privatePage([{ ...ambient, index: 3 }, { ...sample, signal_trials }, { ...ambient, index: 1 }],
      'fixture', 'rev', 0).rows
    const acoustic = signalPairs(rows)
    const texts = textPairsWithoutReplay(rows)
    expect(acoustic).toMatchObject({ paired: 1, different: 1 })
    expect(acoustic.comparisons).toMatchObject([
      { key: 'peak', available: 1, pairs: 1, differences: [{ position: 1 }] },
      { key: 'hp100', available: 1, pairs: 0, differences: [] },
    ])
    expect(texts).toEqual({ paired: 1, different: 1, comparisons: [{ key: 'hp100', pairs: 1, positions: [1] }] })
    for (const compare of [signalPairs, textPairsWithoutReplay]) {
      expect(compare([read()])).toEqual({ paired: 0, different: 0, comparisons: [] })
    }
  })
})
