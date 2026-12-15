import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import wire from './privateReviewWire.json'

const { neutral: done, peak: pending, hp100: unavailable } = sample.signal_trials
const primary = Math.fround(0.40)
const probe = Math.fround(0.90)
const replay = { primary_peak: primary, probe_peak: probe, primary_ms: 80, probe_ms: 2800 }
const profiles = ['neutral', 'other_neutral', 'peak', 'hp100'] as const
const read = (signal_trials: object, extra: object = {}) =>
  privatePage([{ ...sample, channels: wire.channels, signal_trials, ...extra }], 'fixture', 'rev', 0)

describe('private detector measurements by signal trial', () => {
  it.each(profiles)('binds each optional replay to an eligible %s response', key => {
    const project = (trial: object) => read({ ...sample.signal_trials, [key]: trial }).rows[0]?.signal_trials?.[key]
    for (const trial of [done, pending, unavailable, { ...done, replay }]) expect(project(trial)).toEqual(trial)
    for (const trial of [pending, unavailable, { ...done, failure: 'quality' }]) {
      expect(() => project({ ...trial, replay })).toThrow()
    }
    for (const failure of wire.failures) {
      const trial = { ...unavailable, failure, replay }
      if (['empty', 'quality', 'storage'].includes(failure)) expect(project(trial)).toEqual(trial)
      else expect(() => project(trial)).toThrow()
    }
  })

  it('requires the exact object, score range and frame bounds, including partial final frames', () => {
    const project = (value: unknown, duration_ms = 2000) => read(
      { ...sample.signal_trials, neutral: { ...done, replay: value } }, { channels: wire.channels, duration_ms })
    for (const value of [undefined, null, false, {}, Object.values(replay), ['x']]) expect(() => project(value)).toThrow()
    for (const key of Object.keys(replay)) {
      const partial = { ...replay }
      Reflect.deleteProperty(partial, key)
      expect(() => project(partial)).toThrow()
    }
    for (const patch of [{ primary_peak: 1.01 }, { probe_peak: -0.01 }, { primary_peak: null }, { probe_peak: '0.9' },
      { primary_peak: NaN }, { probe_peak: Infinity }, { primary_ms: 0 }, { probe_ms: 2880 }, { primary_ms: 80.1 },
      { probe_ms: 81 }, { probe_ms: true }, { audio: 'raw' }]) expect(() => project({ ...replay, ...patch })).toThrow()
    for (const duration_ms of [1, 80, 81, 2001, 7000]) {
      const end = 80 * (Math.ceil(duration_ms / 80) + 10)
      const bounded = (primary_ms: number) => privatePage([{ ...sample, duration_ms, signal_trials: {
        ...sample.signal_trials, neutral: { ...done, replay: { primary_peak: 0, probe_peak: 1, primary_ms, probe_ms: 80 } },
      } }], 'fixture', 'rev', 0)
      expect(() => bounded(end)).not.toThrow()
      expect(() => bounded(end + 80)).toThrow()
    }
  })

  it('keeps each channel and adjustment separate, even with unusable text or an uncertain room', async () => {
    const views = {
      neutral: { ...done, replay },
      other_neutral: { ...unavailable, failure: 'empty', replay: { ...replay, primary_peak: primary - 2 ** -25,
        probe_peak: probe - 2 ** -24, primary_ms: 160, probe_ms: 320 } },
      peak: { ...unavailable, failure: 'quality', replay: { ...replay, primary_peak: 0, probe_peak: 0.815, probe_ms: 400 } },
      hp100: pending,
    }
    const page = read(views, { evaluation: { ...sample.evaluation, origin: 'ambiguous' } })
    const target = document.createElement('div')
    const request = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const list = target.querySelector('dl.comparison')!
      const group = list.closest('details')!
      expect(group.open).toBe(false)
      group.querySelector('summary')?.click()
      expect(group.textContent).toContain('primer cruce')
      expect(group.textContent).toContain('máximo')
      expect(group.textContent).toContain('800 ms')
      expect(target.textContent).toContain('Sala incierta')
      const readings = [...list.querySelectorAll('dd')]
      expect(readings.map(node => node.querySelectorAll('.detector').length)).toEqual([2, 2, 2, 0])
      const [regular, alternative, gain] = readings.map(node => [...node.querySelectorAll('.detector')].map(d => d.textContent))
      expect(regular?.[0]).toContain('Alcanza')
      expect(regular?.[1]).toContain('Alcanza')
      expect(regular?.[1]).toContain('0,900 a los 2800 ms')
      expect(alternative?.[0]).toContain('Menos de 0,400 a los 160 ms')
      expect(alternative?.[1]).toContain('Menos de 0,900 a los 320 ms')
      expect(alternative?.every(t => t?.includes('No alcanza'))).toBe(true)
      expect(readings[1]?.textContent).toContain('El motor no devolvió texto.')
      expect(gain?.[0]).toContain('Sin pico')
      expect(gain?.[0]).not.toContain('a los')
      expect(gain?.[1]).toContain('0,815 a los 400 ms')
      expect(readings[2]?.textContent).toContain('filtro de calidad')
      expect(target.querySelector('article button, article a, article form, audio, video, .outcome')).toBeNull()
      expect(request).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
      request.mockRestore()
      storage.mockRestore()
    }
    expect(target.textContent).toBe('')
  })

  it('uses the same f32 thresholds for the earlier detector measurement', async () => {
    const page = read(sample.signal_trials, { evaluation: {
      ...sample.evaluation, status: 'unavailable', third_failure: 'quality', replay,
    } })
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      expect(target.querySelectorAll('.detector')).toHaveLength(2)
      expect(target.querySelectorAll('.detector')[1]?.textContent).toContain('Alcanza la referencia de 0,90')
      expect(target.querySelector('dl.comparison .detector')).toBeNull()
    } finally {
      await unmount(view)
    }
  })
})
