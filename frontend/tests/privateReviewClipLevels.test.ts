import { describe, expect, it } from 'vitest'
import { privatePage, type ClipLevels } from '../src/lib/privateReview'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'

const replay = { primary_peak: 0.42, probe_peak: 0.92, primary_ms: 80, probe_ms: 480 }
const { neutral: done, peak: pending, hp100: missing } = sample.signal_trials
const profiles = ['neutral', 'other_neutral', 'peak', 'hp100'] as const
const read = (item: unknown) => privatePage([item], 'fixture', 'rev', 0).rows[0]!
const constant = (peak: number, ms = 2000): ClipLevels => {
  const samples = ms * 16
  return {
    samples, peak_abs: peak, rms_floor: peak, bias_abs: peak, zeros: peak ? 0 : samples, zero_run: peak ? 0 : samples,
    repeat_frames: peak ? Math.max(0, Math.floor(ms / 80) - 1) : 0,
    near_full: peak >= 32441 ? samples : 0, rails: peak >= 32767 ? samples : 0,
    x2_limit: peak >= 16384 ? samples : 0, x4_limit: peak >= 8192 ? samples : 0,
  }
}
const levels = constant(16384)
const measured = { ...done, replay, levels }
const item = (value: unknown, duration_ms = 2000) => ({
  ...sample, duration_ms, signal_trials: { ...sample.signal_trials, neutral: { ...measured, levels: value } },
})
const project = (value: unknown, duration_ms = 2000) => read(item(value, duration_ms)).signal_trials!.neutral.levels

describe('private signal levels', () => {
  it.each(profiles)('keeps %s readings independent, strictly tied to eligible replay results', key => {
    const parse = (reading: object) => read({ ...sample, channels: wire.channels,
      signal_trials: { ...sample.signal_trials, [key]: reading } }).signal_trials![key]
    for (const trial of [done, pending, missing, { ...done, replay }, measured]) expect(parse(trial)).toEqual(trial)
    for (const trial of [pending, missing, { ...done, failure: 'empty' }]) {
      expect(() => parse({ ...trial, replay, levels })).toThrow()
    }
    for (const failure of wire.failures) {
      const trial = { ...missing, failure, replay, levels }
      if (['empty', 'quality', 'storage'].includes(failure)) expect(parse(trial)).toEqual(trial)
      else expect(() => parse(trial)).toThrow()
    }
    for (const reading of [{ ...done, levels }, { ...measured, replay: null },
      { ...measured, replay: { ...replay, primary_ms: 2880 } }, { ...measured, levels: null }]) {
      expect(() => parse(reading)).toThrow()
    }
  })

  it('rejects misplaced fields and invalidates the whole page including otherwise valid entries', () => {
    for (const row of [{ ...sample, levels }, { ...sample, evaluation: { ...sample.evaluation, levels } },
      { ...sample, channels: { ...wire.channels, levels } },
      { ...sample, signal_trials: { ...sample.signal_trials, levels } },
      { ...sample, signal_trials: { ...sample.signal_trials, neutral: { ...done, replay: { ...replay, levels } } } }]) {
      expect(() => read(row)).toThrow()
    }
    const bad = { ...item({ ...levels, samples: levels.samples - 1 }), index: 1 }
    expect(() => privatePage([item(levels), bad], 'fixture', 'rev', 0)).toThrow()
    const page = read(item(levels))
    expect(page.signal_trials?.neutral.levels).not.toBe(levels)
    expect(page.signal_trials?.hp100.levels).toBeUndefined()
    expect(page.signal_trials?.other_neutral).toBeUndefined()
  })

  it('accepts each threshold exactly and both possible signs at magnitude 32767', () => {
    for (const peak of [0, 1, 8191, 8192, 16383, 16384, 32440, 32441, 32766, 32767, 32768]) {
      expect(project(constant(peak))).toEqual(constant(peak))
    }
    const negative = { ...constant(32767), rails: 0 }
    expect(project(negative)).toEqual(negative)
    const tiny = { ...constant(1), rms_floor: 0, bias_abs: 0, zeros: 31999, zero_run: 31999, repeat_frames: 0 }
    expect(project(tiny)).toEqual(tiny)
  })

  it('counts complete blocks only, including an incomplete clip ending on a half block', () => {
    for (const ms of [1, 79, 80, 81, 159, 160, 161, 5080, 6960, 7000]) {
      const valid = constant(127, ms)
      expect(project(valid, ms)).toEqual(valid)
      expect(() => project({ ...valid, repeat_frames: valid.repeat_frames + 1 }, ms)).toThrow()
      expect(() => project({ ...valid, samples: valid.samples + 1 }, ms)).toThrow()
    }
    const result = { ...measured, levels: constant(127, incomplete.duration_ms) }
    const row = read({ ...incomplete, signal_trials: { ...incomplete.signal_trials, neutral: result } })
    expect(row.signal_trials?.neutral.levels?.repeat_frames).toBe(62)
    expect(row.admitted).toBe(false)
    expect(row.evaluation.first).toBeNull()
    expect(() => project(constant(127, 7001), 7001)).toThrow()
  })

  it('requires exactly eleven unsigned scalar fields', () => {
    for (const value of [null, undefined, false, {}, [], Object.values(levels), { ...levels, pcm: [] }]) {
      expect(() => project(value)).toThrow()
    }
    for (const key of Object.keys(levels)) {
      const partial = { ...levels }
      Reflect.deleteProperty(partial, key)
      expect(() => project(partial)).toThrow()
      for (const value of [-1, -0, 1.5, '0', NaN, Infinity, null, 2 ** 32, true, {}, [1]]) {
        expect(() => project({ ...levels, [key]: value })).toThrow()
      }
    }
  })

  it('rejects impossible silence, repetition, thresholds and amplitude relationships', () => {
    for (const invalid of [
      constant(32769), { ...levels, bias_abs: 16385 }, { ...levels, rms_floor: 16385 },
      { ...constant(0), zero_run: 31999 }, { ...constant(0), zeros: 31999, zero_run: 31999 },
      { ...constant(1), zeros: 32000, zero_run: 32000, repeat_frames: 0 },
      { ...constant(1), zeros: 32001, zero_run: 3 }, { ...constant(1), zeros: 10, zero_run: 0 },
      { ...constant(1), zeros: 0, zero_run: 1 }, { ...constant(1), zeros: 3, zero_run: 4 },
      { ...constant(1), zeros: 31976, zero_run: 31976, repeat_frames: 24 },
      { ...constant(32767), near_full: 1, rails: 2 }, { ...constant(32768), rails: 0 },
      { ...constant(32766), rails: 1 }, { ...constant(32441), near_full: 0 },
      { ...constant(32440), near_full: 1 }, { ...constant(32441), near_full: 2, x2_limit: 1 },
      { ...levels, x2_limit: 0 }, { ...constant(16383), x2_limit: 1 },
      { ...levels, x2_limit: 2, x4_limit: 1 }, { ...levels, zeros: 1, zero_run: 1 },
      { ...constant(8192), x4_limit: 0 }, { ...constant(8191), x4_limit: 1 },
    ]) expect(() => project(invalid)).toThrow()
  })
})
