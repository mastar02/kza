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
    const { cap_levels: _, literal_probe: __, ...bandsOnly } = privateReviewDetails
    expect(decode(bandsOnly).rows).toEqual(read(entry(full)))
    for (const key of Object.keys(privateReviewDetails)) {
      const partial = { ...privateReviewDetails }
      Reflect.deleteProperty(partial, key)
      if (key === 'cap_levels') expect(decode(partial).rows).toEqual(read(entry(full)))
      else expect(() => decode(partial), key).toThrow()
      for (const value of [null, false, 1, 'true']) expect(() => decode({ ...partial, [key]: value }), key).toThrow()
    }
    for (const flags of [null, true, { ...privateReviewDetails, extra: true }]) expect(() => decode(flags)).toThrow()
  })

  it.each(profiles)('rejects unsolicited bands in a later %s reading on the legacy path', key => {
    const page = (add: object) => [sample, { ...sample, index: 1, channels: wire.channels,
      signal_trials: { ...sample.signal_trials, [key]: { ...done, replay, levels: { ...levels, ...add } } },
    }]
    const legacy = (add: object) => privatePage(page(add), 'fixture', 'revision', 0).rows
    expect(legacy({})).toEqual(read(...page({})))
    expect(read(...page({ bands }))[0]!.signal_trials![key]!.levels?.bands).toEqual(bands)
    for (const add of [{ bands }, { signal_bands: true }]) {
      expect(() => legacy(add)).toThrow('Unexpected private activity')
    }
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
    // Only the additional partition is invalid. The silent levels themselves are valid.
    expect(() => read(entry({ ...full, levels: { ...silent, bands } }))).toThrow()
    // DC contributes energy. A missing measurement is also allowed on this same signal.
    const dc = { ...levels, rms_floor: 2048, bias_abs: 2048, repeat_frames: 24 }
    for (const data of [dc, { ...dc, bands: [100, 0, 0, 0] }]) {
      expect(read(entry({ ...full, levels: data }))[0]!.signal_trials!.neutral.levels).toEqual(data)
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

  it.each(['bands', 'signal_bands'])('rejects misplaced %s in otherwise valid nested objects', key => {
    const inject = { [key]: key === 'bands' ? bands : true }
    const metadata = { extra: [{ detail: [{ text: key, samples: 32000 }] }] }
    const ordinary = { id: 'synthetic', ...metadata }
    expect(() => assertPublicCaptures([ordinary])).not.toThrow()
    expect(() => assertPublicCaptures([ordinary, { ...ordinary, ...inject }])).toThrow()
    expect(() => assertPublicCaptures([{ ...ordinary, extra: [{ detail: [inject] }] }])).toThrow()

    const windows = { blocks: 120, quiet: 0, strong: 120, near_full: 0, gap_runs: 0, gap_blocks: 0, max_gap: 0 }
    const trial_voice = { frames: 30, voiced: 12, strong: 5, longest: 3,
      bounds: { first: 2, last: 24, first_strong: 4, last_strong: 9 } }
    const phase = { blocks: 120, both_quiet: 0, live_quiet_other_strong: 0, other_quiet_live_strong: 0,
      live_gap: 0, other_gap: 0 }
    const paired_windows = { aligned: phase, shifted: { ...phase, blocks: 119 } }
    const channel_timing = { strong_at_zero: 2, confident_halves: 2, contrast: {
      ticks_10ms: 0, live_zero: 0, live_corrected: 0, other_zero: 0, other_corrected: 0,
    } }
    const neutral = { ...full, levels: { ...full.levels, samples: 38400, windows }, trial_voice }
    const other = structuredClone({ ...neutral, paired_windows, channel_timing })
    const row = structuredClone({ ...sample, ...metadata, index: 1, duration_ms: 2400,
      channels: { ...wire.channels, frames: 30, zero_frames: [0, 0], clipped_samples: [0, 0] },
      signal_trials: { ...sample.signal_trials, neutral, other_neutral: other },
    })
    const pair = row.signal_trials.other_neutral
    const base = row.signal_trials.neutral
    const first = entry(full)
    const control = read(first, row)
    expect(control).toHaveLength(2)
    expect(control[0]!.signal_trials).toEqual(row.signal_trials)
    const locations: Record<string, object> = {
      row, metadata: row.extra[0]!.detail[0]!, channels: row.channels, evaluation: row.evaluation,
      signal_trials: row.signal_trials, neutral: base, guess: base.guess, replay: base.replay,
      windows: base.levels.windows, trial_voice: base.trial_voice, bounds: base.trial_voice.bounds,
      paired_windows: pair.paired_windows, aligned: pair.paired_windows.aligned, shifted: pair.paired_windows.shifted,
      channel_timing: pair.channel_timing, contrast: pair.channel_timing.contrast,
    }
    if (key === 'signal_bands') locations.levels = base.levels
    for (const [name, target] of Object.entries(locations)) {
      expect(Object.hasOwn(target, key), name).toBe(false)
      Object.assign(target, inject)
      expect(() => read(first, row), name).toThrow()
      Reflect.deleteProperty(target, key)
    }
    expect(read(first, row)).toEqual(control)

    // turn_signals is a request flag, never a response container. Exercise
    // both real TS48 shapes with exactly one unexpected field in each.
    for (const source of turns.response.rows) {
      const turn = structuredClone({ ...source, room_id: 'fixture', index: 1 })
      expect(read(first, turn)[0]!.kind).toBe(source.kind)
      Object.assign(turn.signal_trials.neutral.levels.windows, inject)
      expect(() => read(first, turn), source.kind).toThrow()
    }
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
