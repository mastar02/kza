import { describe, expect, it } from 'vitest'
import { assertPublicCaptures, privatePage, privateReviewDetails, simulatedOutcome } from '../src/lib/privateReview'
import { signalGuide } from '../src/lib/privateSignalGuide'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'
import incomplete from './privateIncomplete.json'
import turns from './privateTurnSignalsWire.json'

const { neutral: done, peak: pending, hp100: missing } = sample.signal_trials
const replay = { primary_peak: 0.42, probe_peak: 0.92, primary_ms: 80, probe_ms: 480 }
const levels = { samples: 32000, peak_abs: 2048, rms_floor: 520, bias_abs: 0, zeros: 0, zero_run: 0,
  repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0 }
const bands = [11, 24, 36, 29]
const full = { ...done, replay, levels: { ...levels, bands } }
const entry = (neutral: unknown) => ({ ...sample, signal_trials: { ...sample.signal_trials, neutral } })
const read = (...rows: unknown[]) => privatePage(rows, 'fixture', 'revision', 0, privateReviewDetails).rows
const profiles = ['neutral', 'other_neutral', 'peak', 'hp100'] as const

describe('SB1 private energy bands', () => {
  it('requires the complete explicit request and keeps the old projection unchanged', () => {
    const old = entry({ ...done, replay, levels })
    const legacy = (row: unknown) => privatePage([row], 'fixture', 'revision', 0).rows
    expect(read(old)).toEqual(legacy(old))
    expect(read(old)[0]!.signal_trials!.neutral.levels).not.toHaveProperty('bands')
    expect(() => legacy(entry(full))).toThrow()
    const decode = (flags: unknown) =>
      privatePage([entry(full)], 'fixture', 'revision', 0, flags as typeof privateReviewDetails)
    expect(decode({ ...privateReviewDetails }).rows).toEqual(read(entry(full)))
    for (const key of Object.keys(privateReviewDetails)) {
      const partial = { ...privateReviewDetails }
      Reflect.deleteProperty(partial, key)
      expect(() => decode(partial), key).toThrow()
      for (const value of [null, false, 1, 'true']) expect(() => decode({ ...partial, [key]: value }), key).toThrow()
    }
    for (const flags of [null, true, { ...privateReviewDetails, extra: true }]) expect(() => decode(flags)).toThrow()
  })

  it.each(profiles)('copies %s values without requiring a transcript, windows or voice detection', key => {
    for (const result of [done, { ...missing, failure: 'quality', quality: 8 }]) {
      const trial = { ...full, ...result }
      const row = read({ ...sample, channels: wire.channels,
        signal_trials: { ...sample.signal_trials, [key]: trial } })[0]!
      const parsed = row.signal_trials![key]!
      expect(parsed).toEqual(trial)
      expect(parsed.levels!.bands).not.toBe(bands)
      expect(parsed).not.toHaveProperty('trial_voice')
    }
  })

  it('allows tiny nonzero signals, one populated band and extreme durations, but never digital silence', () => {
    const tiny = { ...levels, peak_abs: 1, rms_floor: 0, zeros: 31999, zero_run: 31999 }
    expect(read(entry({ ...full, levels: { ...tiny, bands } }))[0]!.signal_trials!.neutral.levels?.bands).toEqual(bands)
    const silent = { ...tiny, peak_abs: 0, zeros: 32000, zero_run: 32000 }
    expect(read(entry({ ...full, levels: silent }))[0]!.signal_trials!.neutral.levels).toEqual(silent)
    for (const bad of [silent, { ...tiny, peak_abs: 0 }, { ...silent, peak_abs: 1 }]) {
      expect(() => read(entry({ ...full, levels: { ...bad, bands } }))).toThrow()
    }
    for (const duration_ms of [1, 79, 6960, 7000]) {
      const data = { ...levels, samples: duration_ms * 16, bands: [0, 0, 0, 100] }
      const source = { ...entry({ ...full, levels: data }), duration_ms }
      expect(read(source)[0]!.signal_trials!.neutral.levels).toEqual(data)
    }
  })

  it('rejects a whole page on a malformed array, invalid parent or missing replay', () => {
    const wrong: unknown[] = [
      null, undefined, false, {}, { ...bands }, [], [0, 0, 100], [11, 24, 36, 29, 0],
      [0, 0, 0, 0], [11, 24, 36, 28], [11, 24, 36, 30], [-1, 0, 0, 101], [0, 0, 0.5, 99.5],
      [0, 0, , 100], Object.assign([...bands], { extra: true }),
    ]
    for (const bad of [-0, 0.5, '0', true, false, NaN, Infinity, [], null, {}]) {
      wrong.push([bad, 0, 0, 100])
    }
    const measured = full.levels
    for (const trial of [
      ...wrong.map(value => ({ ...full, levels: { ...levels, bands: value } })),
      { ...done, levels: measured }, { ...full, replay: null }, { ...pending, replay, levels: measured },
      { ...missing, failure: 'timeout', replay, levels: measured },
      { ...full, levels: { ...measured, samples: 32001 } },
      { ...full, levels: { ...measured, windows: null } },
    ]) expect(() => read(entry(full), { ...entry(trial), index: 1 })).toThrow()
  })

  it.each(['bands', 'signal_bands'])('closes every location except the negotiated levels field for %s', key => {
    const ordinary = { id: 'synthetic', text: key, extra: [{ blocks: 25, samples: 32000 }] }
    const inject = { [key]: key === 'bands' ? bands : true }
    expect(() => assertPublicCaptures([ordinary])).not.toThrow()
    expect(() => assertPublicCaptures([ordinary, { ...ordinary, ...inject }])).toThrow()
    expect(() => assertPublicCaptures([{ ...ordinary, extra: [{ detail: [inject] }] }])).toThrow()
    const row = entry(full)
    for (const bad of [
      { ...row, ...inject }, { ...row, extra: [{ detail: [inject] }] },
      { ...row, channels: { ...wire.channels, ...inject } },
      { ...row, evaluation: { ...row.evaluation, ...inject } },
      { ...row, signal_trials: { ...row.signal_trials, ...inject } },
      entry({ ...full, ...inject }), entry({ ...full, guess: { ...done.guess, ...inject } }),
      entry({ ...full, replay: { ...replay, ...inject } }), entry({ ...full, levels: { ...full.levels, extra: [inject] } }),
      entry({ ...full, trial_voice: { frames: 25, voiced: 0, strong: 0, longest: 0, ...inject } }),
    ]) expect(() => read(row, { ...bad, index: 1 })).toThrow()
    if (key === 'signal_bands') expect(() => read(entry({ ...full, levels: { ...levels, ...inject } }))).toThrow()
  })

  it('bounds a full page to 22 extra JSON bytes per variant and rejects one bad final profile', () => {
    // Four two-digit shares are the longest valid form. A 100 forces three zeros.
    const page = (include: boolean) => Array.from({ length: 24 }, (_, i) => {
      const trial = include ? full : { ...done, replay, levels }
      return { ...sample, index: 24 - i, older: i === 23, channels: wire.channels,
        signal_trials: { neutral: trial, other_neutral: trial, peak: trial, hp100: trial } }
    })
    const bytes = (rows: unknown[]) => new TextEncoder().encode(JSON.stringify(rows)).length
    const rows = page(true)
    expect(bytes(rows) - bytes(page(false))).toBe(22 * 4 * 24)
    const result = privatePage(rows, 'fixture', 'revision', 0, privateReviewDetails)
    expect(result.older).toBe(1)
    expect(result.rows).toHaveLength(24)
    for (const row of result.rows) {
      for (const key of profiles) expect(row.signal_trials![key]?.levels?.bands).toEqual(bands)
    }
    const malformed = { ...full, levels: { ...levels, bands: [101, 0, 0, 0] } }
    rows[23]!.signal_trials.hp100 = malformed
    expect(() => read(...rows)).toThrow()
  })

  it('does not change interpretation, guide or the alternative-channel restrictions of other origins', () => {
    const first = read({ ...entry(full), channels: wire.channels })[0]!
    const prior = read({ ...entry({ ...done, replay, levels }), channels: wire.channels })[0]!
    expect(simulatedOutcome(prior, 'neutral')).toContain('40 %')
    expect(signalGuide([first])).toEqual(signalGuide([prior]))
    expect(simulatedOutcome(first, 'neutral')).toBe(simulatedOutcome(prior, 'neutral'))
    const ambient = { ...sample, kind: 'conversation', session: 1, admitted: null, channels: wire.channels,
      evaluation: { ...sample.evaluation, origin: 'ambient' } }
    for (const base of [ambient, incomplete, ...turns.response.rows]) {
      const neutral = { ...full, levels: { ...full.levels, samples: base.duration_ms * 16 } }
      const source = { ...base, room_id: 'fixture', signal_trials: { ...sample.signal_trials, neutral } }
      const row = read(source)[0]!
      expect(row.signal_trials!.neutral.levels?.bands).toEqual(bands)
      expect(simulatedOutcome(row, 'neutral')).toBeNull()
      expect(() => read({ ...source, signal_trials: { ...source.signal_trials, other_neutral: neutral } })).toThrow()
    }
  })
})
