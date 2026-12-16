import { describe, expect, it } from 'vitest'
import { privatePage, simulatedOutcome } from '../src/lib/privateReview'
import { signalGuide } from '../src/lib/privateSignalGuide'
import { signalPairs, textPairsWithoutReplay } from '../src/lib/privateSignalPairs'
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

const turnKinds = ['recovered', 'follow_up'] as const
function turn(kind: typeof turnKinds[number], frames = activity.frames) {
  const measured = { ...full, levels: { ...levels, samples: frames * 1280 },
    trial_voice: { frames, voiced: 1, strong: 1, longest: 1 } }
  return { ...sample, kind, duration_ms: frames * 80, text: done.text,
    channels: { ...wire.channels, frames, voice_frames: 1, background_frames: 0,
      power_ratio_db: [null, null], zero_frames: [0, 0], clipped_samples: [1, 0] },
    evaluation: { ...sample.evaluation, origin: kind, first: done.guess },
    signal_trials: { neutral: measured, peak: { ...measured, text: 'Pico sintético' },
      hp100: { ...done, text: 'Filtro sintético' } } }
}

describe('private turn signal trials', () => {
  it.each(turnKinds)('reads only whole active-channel frames for %s and never simulates a result', kind => {
    for (const frames of [1, 9, 25, 87]) {
      const item = turn(kind, frames)
      const source = { ...item, alternative: done.text, check: 'done',
        evaluation: { ...item.evaluation, status: 'done', text: done.text, second: done.guess, third: done.guess } }
      for (const admitted of [true, false, null]) {
        const row = read({ ...source, admitted })
        expect(row.admitted).toBe(admitted)
        expect(row.signal_trials).toEqual(source.signal_trials)
        expect(row.signal_trials?.neutral.trial_voice?.frames).toBe(frames)
        for (const slot of ['first', 'second', 'third'] as const) expect(simulatedOutcome(row, slot)).toBeNull()
      }
      expect(() => read({ ...source, duration_ms: frames * 80 - 1 })).toThrow()
      expect(() => read({ ...source, duration_ms: frames * 80 + 1 })).toThrow()
    }
    const { channels: _, signal_trials: __, ...previous } = turn(kind)
    const { origin: ___, ...older } = previous.evaluation
    expect(read(previous).signal_trials).toBeUndefined()
    expect(read({ ...previous, evaluation: older }).channels).toBeUndefined()
    expect(read({ ...turn(kind), signal_trials: sample.signal_trials }).signal_trials).toEqual(sample.signal_trials)
    // Isolate channel duration from the sample field of a completed trial.
    for (const duration_ms of [1999, 2001]) {
      expect(() => read({ ...turn(kind), duration_ms, signal_trials: sample.signal_trials })).toThrow()
    }
  })

  it.each(turnKinds)('rejects an entire page if %s has missing, crossed or injected evidence', kind => {
    const row = turn(kind)
    const { evaluation, channels, signal_trials: trials } = row
    const { origin: _, ...unknown } = evaluation
    const invalid = [
      turn(kind, 0), turn(kind, 88), { ...row, evaluation: unknown }, { ...row, turn_signals: true },
      ...['direct', 'ambient', 'secondary', kind === 'recovered' ? 'follow_up' : 'recovered', null]
        .map(origin => ({ ...row, evaluation: { ...evaluation, origin } })),
      ...[undefined, null, { ...channels, frames: 24 }, { ...channels, live_channel: 2 },
        { ...channels, zero_frames: [0, 26] }].map(channels => ({ ...row, channels })),
      { ...row, continues: true }, { ...row, interrupted: true }, { ...row, session: 1 },
      ...[undefined, 0, 'false'].map(admitted => ({ ...row, admitted })),
      { ...row, admitted: null, evaluation: { ...evaluation, primary_status: 'ok' } },
      { ...row, room_id: 'other' }, { ...row, expires_at: 86451 },
      { ...row, evaluation: { ...evaluation, possible_miss: true } },
      { ...row, evaluation: { ...evaluation, primary_status: 'ok' }, admitted: true },
      { ...row, other_neutral: full }, { ...row, signal_trials: { ...trials, other_neutral: full } },
      { ...row, signal_trials: { ...trials, other_neutral: null } },
      { ...row, signal_trials: { ...trials, neutral: { ...full, pcm: 'data' } } },
      { ...row, signal_trials: { ...trials, peak: { ...full,
        channel_timing: { strong_at_zero: 0, confident_halves: 0, contrast: null } } } },
      { ...row, signal_trials: { ...trials, peak: { ...full, trial_voice: { ...activity, frames: 24 } } } },
      { ...row, signal_trials: { ...trials, hp100: { ...done, guess: { ...done.guess, execute: true } } } },
    ]
    for (const key of Object.keys(trials)) {
      const partial = { ...trials }
      Reflect.deleteProperty(partial, key)
      invalid.push({ ...row, signal_trials: partial })
    }
    for (const bad of invalid) {
      expect(() => privatePage([sample, { ...bad, index: 1 }], 'fixture', 'revision', 0)).toThrow()
    }
  })

  it('keeps both comparison populations and the jump positions stable on mixed pages', () => {
    const recovered = turn('recovered')
    const direct = { ...recovered, kind: 'command', evaluation: { ...recovered.evaluation, origin: 'direct' } }
    const rows = privatePage([{ ...turn('follow_up'), index: 3 }, direct, { ...recovered, index: 1 }],
      'fixture', 'revision', 0).rows
    expect(signalPairs(rows)).toMatchObject({ paired: 1, different: 1, comparisons: [
      { key: 'peak', available: 1, differences: [{ position: 1 }] }, { key: 'hp100', available: 1 },
    ] })
    expect(textPairsWithoutReplay(rows)).toMatchObject({ paired: 1, different: 1, comparisons: [
      { key: 'hp100', positions: [1] },
    ] })
    expect(signalGuide(rows)).toMatchObject({ requests: [{ position: 1 }], ambient: [],
      recovered: [{ position: 0 }], follow_up: [{ position: 2 }], comparison: { measured: 0 } })
  })
})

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
