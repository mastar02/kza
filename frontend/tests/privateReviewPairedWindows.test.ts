import { describe, expect, it } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'

const replay = { primary_peak: 0.42, probe_peak: 0.92, primary_ms: 80, probe_ms: 80 }
const live = { blocks: 100, quiet: 30, strong: 40, near_full: 0, gap_runs: 2, gap_blocks: 10, max_gap: 6 }
const other = { ...live, quiet: 40, strong: 45, gap_blocks: 12, max_gap: 7 }
const aligned = { blocks: 100, both_quiet: 8, live_quiet_other_strong: 18, other_quiet_live_strong: 27,
  live_gap: 6, other_gap: 9 }
const shifted = { blocks: 99, both_quiet: 9, live_quiet_other_strong: 21, other_quiet_live_strong: 23,
  live_gap: 5, other_gap: 8 }
const pair = { aligned, shifted }
const levels = (windows: typeof live) => ({
  windows, samples: windows.blocks * 320, peak_abs: 4096, rms_floor: 1250, bias_abs: 1, zeros: 0, zero_run: 0,
  repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0,
})
const neutral = { ...sample.signal_trials.neutral, replay, levels: levels(live) }
const alternate = { ...sample.signal_trials.hp100, failure: 'quality', replay, levels: levels(other) }
const trials = { ...sample.signal_trials, neutral, other_neutral: { ...alternate, paired_windows: pair } }
const source = { ...sample, channels: wire.channels, signal_trials: trials }
const read = (row: unknown) => privatePage([row], 'fixture', 'rev', 0).rows[0]!.signal_trials
const decode = (paired_windows: unknown, a = live, b = other) => read({
  ...source, signal_trials: { ...trials, neutral: { ...neutral, levels: levels(a) },
    other_neutral: { ...alternate, levels: levels(b), paired_windows } },
})?.other_neutral?.paired_windows

describe('simultaneous private neutral windows', () => {
  it('keeps both phases only on the alternate neutral and accepts legacy pages without them', () => {
    for (const origin of ['direct', 'ambiguous']) {
      const row = { ...source, evaluation: { ...sample.evaluation, origin } }
      expect(read(row)).toEqual(trials)
      const legacy = { ...trials, other_neutral: alternate }
      expect(read({ ...row, signal_trials: legacy })).toEqual(legacy)
    }
    expect(read(sample)).toEqual(sample.signal_trials)
    const parsed = decode(pair)
    expect(parsed).toEqual(pair)
    expect(parsed?.aligned).not.toBe(aligned)
    expect(parsed?.shifted).not.toBe(shifted)
  })

  it('requires both replays, both W20 measurements and the same validated whole-frame crop', () => {
    for (const slot of ['neutral', 'other_neutral'] as const) {
      const trial = trials[slot]
      for (const field of ['replay', 'levels', 'windows']) {
        const copy = structuredClone(trial)
        Reflect.deleteProperty(field === 'windows' ? copy.levels : copy, field)
        expect(() => read({ ...source, signal_trials: { ...trials, [slot]: copy } })).toThrow()
      }
      for (const samples of [31999, 32001, 33280]) {
        const mismatch = { ...trial, levels: { ...trial.levels, samples } }
        expect(() => read({ ...source, signal_trials: { ...trials, [slot]: mismatch } })).toThrow()
      }
    }
    for (const origin of ['cut', 'secondary', 'ambient']) {
      expect(() => read({ ...source, evaluation: { ...sample.evaluation, origin } })).toThrow()
    }
    expect(() => read({ ...source, channels: undefined })).toThrow()
    expect(() => read({ ...source, kind: 'conversation', session: 1, admitted: null,
      evaluation: { ...sample.evaluation, origin: 'ambient' } })).toThrow()
  })

  it('rejects the field outside other_neutral including a second copy or a misplaced null', () => {
    for (const paired_windows of [pair, null]) {
      const extra = { paired_windows }
      for (const row of [
        { ...source, ...extra }, { ...source, channels: { ...wire.channels, ...extra } },
        { ...source, evaluation: { ...sample.evaluation, ...extra } },
        { ...source, signal_trials: { ...trials, ...extra } },
        { ...source, signal_trials: { ...trials, other_neutral: { ...alternate, levels: { ...alternate.levels, ...extra } } } },
      ]) expect(() => read(row)).toThrow()
      for (const slot of ['neutral', 'peak', 'hp100']) {
        expect(() => read({ ...source, signal_trials: { ...trials, [slot]: { ...neutral, ...extra } } })).toThrow()
      }
    }
  })

  it('requires two closed objects of nonnegative integer counts and rejects partial or extra data', () => {
    for (const invalid of [null, undefined, [], false, {}, { aligned }, { shifted }, { ...pair, samples: [] }]) {
      expect(() => decode(invalid)).toThrow()
    }
    for (const key of ['aligned', 'shifted'] as const) {
      const phase = pair[key]
      const parse = (value: unknown) => decode({ ...pair, [key]: value })
      for (const invalid of [null, undefined, false, Object.values(phase), { ...phase, positions: [] }]) {
        expect(() => parse(invalid)).toThrow()
      }
      for (const field of Object.keys(phase)) {
        const partial = { ...phase }
        Reflect.deleteProperty(partial, field)
        expect(() => parse(partial)).toThrow()
        for (const invalid of [-1, -0, 0.1, '0', false, [1], null, NaN, Infinity, 65535, 65536, 2 ** 53]) {
          expect(() => parse({ ...phase, [field]: invalid })).toThrow()
        }
      }
    }
  })

  it('bounds both phases independently and only compares aligned to W20', () => {
    for (const key of ['aligned', 'shifted'] as const) {
      const phase = pair[key]
      for (const change of [
        { blocks: key === 'aligned' ? 99 : 100 }, { both_quiet: 60 },
        { live_gap: phase.live_quiet_other_strong + 1 }, { other_gap: phase.other_quiet_live_strong + 1 },
        { both_quiet: 0, live_quiet_other_strong: 48, other_quiet_live_strong: 49, live_gap: 48, other_gap: 49 },
      ]) expect(() => decode({ ...pair, [key]: { ...phase, ...change } })).toThrow()
    }
    const offset = { ...shifted, live_gap: live.gap_blocks + 1 }
    expect(decode({ aligned, shifted: offset })?.shifted).toEqual(offset)
    for (const [a, b] of [
      [{ ...live, quiet: 25 }, other], [live, { ...other, quiet: 34 }],
      [{ ...live, strong: 26 }, other], [live, { ...other, strong: 17 }],
    ] as const) expect(() => decode(pair, a, b)).toThrow()
    for (const change of [{ live_gap: 11 }, { other_gap: 13 }]) {
      expect(() => decode({ aligned: { ...aligned, ...change }, shifted })).toThrow()
    }
    const edge = { aligned: { ...aligned, live_quiet_other_strong: 6, other_quiet_live_strong: 9 }, shifted }
    const a = { ...live, strong: 13 }, b = { ...other, strong: 10 }
    expect(decode(edge, a, b)).toEqual(edge)
    expect(() => decode(edge, { ...a, strong: 12 }, b)).toThrow()
    expect(() => decode(edge, a, { ...b, strong: 9 })).toThrow()
  })

  it('requires all three minimum intersections, including exact equality', () => {
    const windows = (quiet: number) => ({ ...live, quiet, strong: 100 - quiet, gap_runs: 0, gap_blocks: 0, max_gap: 0 })
    for (const [a, b, qq, qs, sq, key] of [
      [70, 40, 10, 60, 30, 'both_quiet'],
      [70, 20, 20, 50, 0, 'live_quiet_other_strong'],
      [20, 70, 20, 0, 50, 'other_quiet_live_strong'],
    ] as const) {
      const phase = { blocks: 100, both_quiet: qq, live_quiet_other_strong: qs, other_quiet_live_strong: sq,
        live_gap: 0, other_gap: 0 }
      const parse = (value: unknown) => decode({ aligned: value, shifted }, windows(a), windows(b))
      expect(parse(phase)?.aligned).toEqual(phase)
      expect(() => parse({ ...phase, [key]: phase[key] - 1 })).toThrow()
    }
  })

  it('uses four blocks per 80 ms frame and drops exactly one from the shifted phase', () => {
    for (const frames of [1, 87, 88]) {
      const blocks = frames * 4
      const channels = { live_channel: 0, frames, voice_frames: 1, background_frames: 0,
        power_ratio_db: [null, null], zero_frames: [0, 0], clipped_samples: [0, 0] }
      const measured = { ...neutral, levels: levels({ blocks, quiet: 0, strong: blocks, near_full: 0,
        gap_runs: 0, gap_blocks: 0, max_gap: 0 }) }
      const phase = { blocks, both_quiet: 0, live_quiet_other_strong: 0, other_quiet_live_strong: 0,
        live_gap: 0, other_gap: 0 }
      const windows = { aligned: phase, shifted: { ...phase, blocks: blocks - 1 } }
      const parse = (paired_windows: unknown) => read({
        ...source, channels, duration_ms: frames * 80,
        signal_trials: { ...trials, neutral: measured, other_neutral: { ...measured, paired_windows } },
      })
      if (frames === 88) expect(() => parse(windows)).toThrow()
      else expect(parse(windows)?.other_neutral?.paired_windows).toEqual(windows)
      if (frames === 1) expect(() => parse({ ...windows, shifted: {
        ...windows.shifted, live_quiet_other_strong: 1, live_gap: 1,
      } })).toThrow()
    }
  })
})
