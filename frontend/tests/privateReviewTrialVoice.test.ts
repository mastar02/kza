import { describe, expect, it } from 'vitest'
import { privatePage, simulatedOutcome } from '../src/lib/privateReview'
import { signalGuide } from '../src/lib/privateSignalGuide'
import incomplete from './privateIncomplete.json'
import wire from './privateReviewWire.json'
import sample from './privateSignalTrials.json'

const { neutral: done, peak: pending, hp100: missing } = sample.signal_trials
const replay = { primary_peak: 0.42, probe_peak: 0.92, primary_ms: 80, probe_ms: 480 }
const levels = { samples: 32000, peak_abs: 197, rms_floor: 197, bias_abs: 0, zeros: 0, zero_run: 0,
  repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
const activity = { frames: 25, voiced: 20, strong: 15, longest: 6 }
const full = { ...done, replay, levels, trial_voice: activity }
const read = (value: unknown) => privatePage([value], 'fixture', 'revision', 0).rows[0]!
const entry = (neutral: unknown, duration_ms = 2000) =>
  ({ ...sample, duration_ms, signal_trials: { ...sample.signal_trials, neutral } })
const decode = (trial_voice: unknown) => read(entry({ ...full, trial_voice })).signal_trials!.neutral.trial_voice
const profiles = ['neutral', 'other_neutral', 'peak', 'hp100'] as const

describe('private trial activity', () => {
  it.each(profiles)('only accepts %s activity with valid replay and levels, regardless of text', key => {
    const parse = (value: object) => read({ ...sample, channels: wire.channels,
      signal_trials: { ...sample.signal_trials, [key]: value } }).signal_trials![key]
    const diagnostic = { replay, levels, trial_voice: activity }
    expect(parse({ ...done, levels, replay })?.trial_voice).toBeUndefined()
    expect(parse(full)?.trial_voice).toEqual(activity)
    expect(parse(full)?.trial_voice).not.toBe(activity)
    for (const failure of ['empty', 'storage', 'quality']) {
      const reason = failure === 'quality' ? { quality: 4 } : {}
      expect(parse({ ...missing, failure, ...reason, ...diagnostic })?.trial_voice).toEqual(activity)
    }
    for (const invalid of [
      { ...done, trial_voice: activity }, { ...done, levels, trial_voice: activity },
      { ...done, replay, trial_voice: activity }, { ...full, replay: null }, { ...full, levels: undefined },
      { ...pending, ...diagnostic }, { ...missing, ...diagnostic }, { ...missing, failure: 'busy', ...diagnostic },
      { ...full, ...activity }, { ...full, levels: { ...levels, trial_voice: activity } },
      { ...full, replay: { ...replay, trial_voice: activity } },
    ]) expect(() => parse(invalid)).toThrow()
  })

  it('rejects malformed or misplaced data even if another reading is valid', () => {
    for (const invalid of [null, undefined, true, [], Object.values(activity), {}, { ...activity, offsets: [] }]) {
      expect(() => decode(invalid)).toThrow()
    }
    for (const key of Object.keys(activity)) {
      const partial = { ...activity }
      Reflect.deleteProperty(partial, key)
      expect(() => decode(partial)).toThrow()
      for (const value of [-1, -0, 0.5, '0', NaN, Infinity, 2 ** 53, false, null, {}, [1]]) {
        expect(() => decode({ ...activity, [key]: value })).toThrow()
      }
    }
    const source = entry(full)
    const extra = { trial_voice: activity }
    for (const bad of [
      ...['trial_voice', ...Object.keys(activity)].map(key => ({ ...source, [key]: null })),
      { ...source, evaluation: { ...source.evaluation, ...extra } },
      { ...source, channels: { ...wire.channels, ...extra } },
      { ...source, signal_trials: { ...source.signal_trials, ...extra } },
      { ...source, signal_trials: { ...source.signal_trials, peak: { ...full, trial_voice: null } } },
    ]) expect(() => privatePage([source, { ...bad, index: 1 }], 'fixture', 'revision', 0)).toThrow()
  })

  it('uses the floor of the sample count and excludes clips shorter than a full 80 ms', () => {
    for (const ms of [1, 79, 80, 81, 159, 160, 5080, 6959, 6960, 7000]) {
      const frames = Math.floor(ms / 80)
      const parse = (n: number) => read(entry({ ...full, levels: { ...levels, samples: ms * 16 },
        trial_voice: { frames: n, voiced: n, strong: n, longest: n } }, ms)).signal_trials!.neutral.trial_voice
      if (frames) expect(parse(frames)?.longest).toBe(frames)
      else expect(() => parse(0)).toThrow()
      expect(() => parse(frames + 1)).toThrow()
    }
  })

  it('bounds runs by their possible separators, peak and nonzero samples', () => {
    const none = { frames: 25, voiced: 0, strong: 0, longest: 0 }
    expect(decode(none)).toEqual(none)
    expect(decode({ ...none, voiced: 25 })?.strong).toBe(0)
    // Thirteen singleton runs need twelve other frames, distributed one by one.
    expect(decode({ ...activity, strong: 13, longest: 1 })?.longest).toBe(1)
    for (const bad of [
      { voiced: 26 }, { strong: 21 }, { longest: 16 }, { longest: 0 }, { strong: 0 },
      { strong: 14, longest: 1 }, { voiced: 25, strong: 25, longest: 24 },
    ]) expect(() => decode({ ...activity, ...bad })).toThrow()
    const threshold = (peak: number) => read(entry({ ...full, levels: { ...levels, peak_abs: peak, rms_floor: peak } }))
    expect(threshold(197).signal_trials!.neutral.trial_voice).toEqual(activity)
    expect(() => threshold(196)).toThrow()
    const sparse = { ...levels, peak_abs: 8000, rms_floor: 44, zeros: 31999, zero_run: 31999 }
    const parse = (strong: number) => read(entry({ ...full, levels: sparse,
      trial_voice: { ...activity, strong, longest: 1 } }))
    expect(parse(1).signal_trials!.neutral.trial_voice?.strong).toBe(1)
    expect(() => parse(2)).toThrow()
  })

  it('keeps active-channel diagnostics separate from conversation, cut and guide decisions', () => {
    const ambient = { ...entry(full), kind: 'conversation', session: 1, admitted: null, channels: wire.channels,
      evaluation: { ...sample.evaluation, origin: 'ambient' } }
    const partial = { ...incomplete, signal_trials: { ...incomplete.signal_trials, neutral: {
      ...full, levels: { ...levels, samples: 81280 }, trial_voice: { ...activity, frames: 63 },
    } } }
    for (const source of [ambient, partial]) {
      const row = read(source)
      expect(row.signal_trials?.neutral.trial_voice?.longest).toBe(6)
      expect(simulatedOutcome(row, 'first')).toBeNull()
      expect(() => read({ ...source, signal_trials: { ...source.signal_trials, other_neutral: full } })).toThrow()
    }
    expect(signalGuide([read(entry(full))])).toEqual(signalGuide([read(entry({ ...done, replay, levels }))]))
  })

  it('adds at most 65 compact JSON bytes per variant over 24 four-profile rows', () => {
    const page = (extend: boolean) => Array.from({ length: 24 }, (_, i) => {
      const trial = { ...done, text: '"'.repeat(512), replay, levels: { ...levels, samples: 111360 },
        ...(extend ? { trial_voice: { frames: 87, voiced: 87, strong: 87, longest: 87 } } : {}) }
      return { ...sample, index: 24 - i, older: i === 23, channels: { ...wire.channels, frames: 87 },
        duration_ms: 6960, signal_trials: { neutral: trial, other_neutral: trial, peak: trial, hp100: trial } }
    })
    const bytes = (rows: unknown[]) => new TextEncoder().encode(JSON.stringify(rows)).length
    const rows = page(true)
    expect(bytes(rows) - bytes(page(false))).toBe(65 * 4 * 24)
    const parsed = privatePage(rows, 'fixture', 'revision', 0)
    expect(parsed.older).toBe(1)
    expect(parsed.rows).toHaveLength(24)
    expect(parsed.rows.every(r => profiles.every(k => r.signal_trials![k]?.trial_voice?.frames === 87))).toBe(true)
  })
})
