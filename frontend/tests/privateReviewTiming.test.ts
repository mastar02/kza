import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage, timingWindows } from '../src/lib/privateReview'
import PrivateSignalLevels from '../src/shared/PrivateSignalLevels.svelte'
import sample from './privateSignalTrials.json'

const empty = { strong_at_zero: 0, confident_halves: 0, contrast: null }
const contrast = { ticks_10ms: 10, live_zero: 34, live_corrected: 12, other_zero: 44, other_corrected: 9 }
const timed = { ...empty, confident_halves: 2, contrast }
const zero = { ...timed, strong_at_zero: 2,
  contrast: { ...contrast, ticks_10ms: 0, live_corrected: contrast.live_zero, other_corrected: contrast.other_zero } }

function capture(channel_timing: unknown, frames = 30, active = 1) {
  const blocks = frames * 4
  const channels = { live_channel: active, frames, voice_frames: 1, background_frames: 0,
    power_ratio_db: [null, null], zero_frames: [0, 0], clipped_samples: [0, 0] }
  const reading = () => ({
    ...sample.signal_trials.neutral,
    replay: { primary_peak: 0.3, probe_peak: 0.9, primary_ms: 80, probe_ms: 160 },
    levels: { samples: frames * 1280, peak_abs: 4096, rms_floor: 1250, bias_abs: 1, zeros: 0, zero_run: 0,
      repeat_frames: 0, near_full: 0, rails: 0, x2_limit: 0, x4_limit: 0,
      windows: { blocks, quiet: 40, strong: 60, near_full: 0, gap_runs: 2, gap_blocks: 10, max_gap: 6 } },
  })
  // Full simultaneous totals are 39 live-quiet and 50 other-quiet.
  const paired_windows = {
    aligned: { blocks, both_quiet: 8, live_quiet_other_strong: 18, other_quiet_live_strong: 27, live_gap: 6, other_gap: 9 },
    shifted: { blocks: blocks - 1, both_quiet: 9, live_quiet_other_strong: 21, other_quiet_live_strong: 23, live_gap: 5, other_gap: 8 },
  }
  return { ...sample, channels, duration_ms: 80 * frames, signal_trials: {
    ...sample.signal_trials, neutral: reading(), other_neutral: { ...reading(), paired_windows, channel_timing },
  } }
}

const row = (value: unknown) => privatePage([value], 'fixture', 'rev', 0).rows[0]!
const read = (value: unknown) => row(value).signal_trials!.other_neutral!.channel_timing
const decode = (value: unknown, frames?: number) => read(capture(value, frames))

describe('private channel timing', () => {
  it('preserves absent, abstained, zero and signed contrasts as distinct values', () => {
    const legacy = capture(timed)
    Reflect.deleteProperty(legacy.signal_trials.other_neutral, 'channel_timing')
    expect(read(legacy)).toBeUndefined()
    for (const data of [empty, { ...timed, contrast: null }, zero, timed]) {
      expect(decode(data)).toEqual(data)
    }
    for (const ticks_10ms of [-12, -1, 1, 12]) {
      const data = { ...timed, contrast: { ...contrast, ticks_10ms } }
      const parsed = decode(data, 87)
      expect(parsed).toEqual(data)
      expect(parsed?.contrast).not.toBe(data.contrast)
    }
    const ambiguous = capture(timed)
    ambiguous.evaluation = { ...sample.evaluation, origin: 'ambiguous' }
    expect(read(ambiguous)).toEqual(timed)
  })

  it('rejects orphan, misplaced and malformed copies and fails the whole page', () => {
    const source = capture(timed)
    const trials = source.signal_trials
    const other = trials.other_neutral
    const missing = structuredClone(source)
    Reflect.deleteProperty(missing.signal_trials.other_neutral, 'paired_windows')
    expect(() => read(missing)).toThrow()
    for (const field of ['channel_timing', ...Object.keys(timed), ...Object.keys(contrast)]) {
      expect(() => read({ ...source, [field]: null })).toThrow()
    }
    const extra = { channel_timing: timed }
    for (const invalid of [
      { ...source, channels: { ...source.channels, ...extra } },
      { ...source, evaluation: { ...source.evaluation, ...extra } },
      { ...source, signal_trials: { ...trials, ...extra } },
      { ...source, signal_trials: { ...trials, other_neutral: { ...other, paired_windows: { ...other.paired_windows, ...extra } } } },
      ...['neutral', 'peak', 'hp100'].map(key => ({ ...source, signal_trials: {
        ...trials, [key]: { ...trials.neutral, ...extra },
      } })),
    ]) expect(() => privatePage([source, { ...invalid, index: 1 }], 'fixture', 'rev', 0)).toThrow()
  })

  it('requires closed records and bounded integers for the two halves and four counts', () => {
    for (const bad of [undefined, null, [], {}, false, { ...timed, extra: 1 }]) expect(() => decode(bad)).toThrow()
    for (const bad of [undefined, [], {}, 0, { ...contrast, positions: [] }]) {
      expect(() => decode({ ...timed, contrast: bad })).toThrow()
    }
    for (const data of [timed, contrast]) {
      const parse = (x: unknown) => decode(data === timed ? x : { ...timed, contrast: x })
      for (const field of Object.keys(data)) {
        const missing = { ...data }
        Reflect.deleteProperty(missing, field)
        expect(() => parse(missing)).toThrow()
        if (field === 'contrast') continue
        const invalid = field === 'ticks_10ms' ? [-13, 13] : [-1, data === timed ? 3 : 65536]
        for (const value of [...invalid, -0, true, '1', 0.1, null, NaN, Infinity]) {
          expect(() => parse({ ...data, [field]: value })).toThrow()
        }
      }
    }
  })

  it('compares equal supports, jointly bounds omitted starts and checks zero-lag identities', () => {
    expect(timingWindows(capture(timed).signal_trials.other_neutral.paired_windows)).toBe(215)
    const parse = (change: object) => decode({ ...timed, contrast: { ...contrast, ...change } })
    expect(parse({ live_zero: 15, other_zero: 50 })).toBeDefined()
    for (const bad of [
      { live_zero: 40 }, { other_zero: 51 }, { live_zero: 15, other_zero: 49 },
      { live_corrected: 108, other_corrected: 108 }, { ticks_10ms: 0 },
    ]) expect(() => parse(bad)).toThrow()
    for (const bad of [{ ...timed, confident_halves: 1 }, { ...zero, strong_at_zero: 1 },
      { ...zero, contrast: { ...zero.contrast, other_corrected: 43 } },
      { ...zero, contrast: { ...zero.contrast, live_corrected: 33 } }]) expect(() => decode(bad)).toThrow()
  })

  it('requires an abstention before 30 frames or at the near-full boundary on either channel', () => {
    expect(decode(empty, 29)).toEqual(empty)
    expect(() => decode(timed, 29)).toThrow()
    expect(() => decode({ ...empty, strong_at_zero: 1 }, 29)).toThrow()
    for (const slot of ['neutral', 'other_neutral'] as const) {
      const source = capture(empty)
      const levels = source.signal_trials[slot].levels
      Object.assign(levels, { near_full: 1, x2_limit: 1, x4_limit: 1, peak_abs: 32441 })
      levels.windows.near_full = 1
      source.channels.clipped_samples[slot === 'neutral' ? 1 : 0] = 1
      expect(read(source)).toEqual(empty)
      source.signal_trials.other_neutral.channel_timing = timed
      expect(() => read(source)).toThrow()
    }
  })
})

describe('channel comparison in one private crop', () => {
  it.each([
    [0, timed, '100 ms después'],
    [1, { ...timed, contrast: { ...contrast, ticks_10ms: -12 } }, '120 ms antes'],
    [1, zero, 'Desfase estimado de 0 ms'],
    [0, { ...timed, contrast: null }, 'Las dos mitades dieron estimaciones distintas'],
    [1, { ...empty, confident_halves: 1 }, 'Hacen falta dos mitades'],
  ] as const)('explains the estimate for active channel %i · %o', async (active, data, expected) => {
    const trials = row(capture(data, 30, active)).signal_trials!
    const target = document.createElement('div')
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateSignalLevels, { target, props: { trials, active } })
    try {
      const levels = target.querySelector<HTMLDetailsElement>('details.signal-levels')!
      levels.querySelector('summary')!.click()
      await vi.waitFor(() => expect(levels.querySelector('details.paired-windows')).not.toBeNull())
      const pair = levels.querySelector<HTMLDetailsElement>('details.paired-windows')!
      expect(pair.querySelector('.channel-timing')).toBeNull()
      pair.querySelector('summary')!.click()
      await vi.waitFor(() => expect(pair.querySelector('.channel-timing')).not.toBeNull())
      const timing = pair.querySelector('.channel-timing')!
      expect(timing.textContent).toContain(expected)
      expect(timing.textContent).toContain('no confirman que se hayan perdido palabras')
      expect(timing.querySelector('audio, video, button, form, input, a, [hidden], [title]')).toBeNull()
      if (data.contrast) {
        expect(timing.textContent).toContain('215 ventanas')
        expect(timing.textContent).toContain('no miden duración')
        expect([...timing.querySelectorAll('th[scope="row"]')].map(el => el.textContent))
          .toEqual([active + ' · Activo', (1 - active) + ' · Alternativo'])
        expect([...timing.querySelectorAll('td')].map(el => el.textContent))
          .toEqual(data.contrast.ticks_10ms ? ['34', '12', '44', '9'] : ['34', '34', '44', '44'])
      } else {
        expect(timing.querySelector('table')).toBeNull()
        expect(timing.textContent).not.toContain('0 ms')
      }
      pair.querySelector('summary')!.click()
      await vi.waitFor(() => expect(pair.querySelector('.channel-timing')).toBeNull())
      expect(storage).not.toHaveBeenCalled()
      expect(request).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
      vi.restoreAllMocks()
    }
    expect(target.textContent).toBe('')
  })
})
