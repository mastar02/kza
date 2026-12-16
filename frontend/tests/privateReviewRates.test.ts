import { mount, unmount } from 'svelte'
import { describe, expect, it, vi } from 'vitest'
import { privatePage } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import incomplete from './privateIncomplete.json'
import wire from './privateReviewWire.json'

const replay = { primary_peak: 0.4, primary_ms: 80, probe_peak: 0.9, probe_ms: 160 }
const rates = { peak_11: Math.fround(0.55) - 2 ** -24, frame_11: 28, peak_12: 0.55, frame_12: 30 }
const { signal_trials, ...base } = sample
const response = { ...sample.evaluation, status: 'unavailable', third_failure: 'quality', replay }
const read = (row: unknown) => privatePage([row], 'fixture', 'revision', 0)
const measured = (rate_replay: unknown, duration_ms = 2000) =>
  read({ ...base, duration_ms, evaluation: { ...response, rate_replay } })

describe('two optional rate peaks on the third private reading', () => {
  it('keeps legacy rows intact and requires the base from that same response', () => {
    for (const evaluation of [sample.evaluation, response]) {
      expect(read({ ...sample, evaluation }).rows[0]?.evaluation).toEqual(evaluation)
    }
    const complete = { ...incomplete.evaluation, replay, rate_replay: rates }
    expect(read({ ...incomplete, evaluation: complete }).rows[0]?.evaluation).toEqual(complete)
    const decode = (evaluation: object) => read({ ...sample, evaluation })
    expect(() => decode({ ...sample.evaluation, replay, rate_replay: rates })).toThrow()
    expect(() => decode({ ...sample.evaluation, status: 'unavailable', rate_replay: rates })).toThrow()
    for (const bad of [undefined, null, Object.values(replay), { ...replay, probe_ms: 2880 }, { ...replay, rate_replay: rates }]) {
      expect(() => decode({ ...response, replay: bad, rate_replay: rates })).toThrow()
    }
    for (const third_failure of wire.failures) {
      const check = () => decode({ ...response, third_failure, rate_replay: rates })
      if (['empty', 'quality', 'storage'].includes(third_failure)) {
        expect(check().rows[0]?.evaluation.rate_replay).toEqual(rates)
      } else expect(check).toThrow()
    }
  })

  it('rejects absent members, invalid types, out-of-range scores and misplaced fields', () => {
    for (const bad of [undefined, null, true, {}, Object.values(rates), { ...rates, audio: 'synthetic' }]) {
      expect(() => measured(bad)).toThrow()
    }
    for (const key of Object.keys(rates)) {
      const partial = { ...rates }
      Reflect.deleteProperty(partial, key)
      expect(() => measured(partial)).toThrow()
      for (const value of [null, true, '1', -1, NaN, Infinity, -Infinity, key.startsWith('peak') ? 1.001 : 0.5]) {
        expect(() => measured({ ...rates, [key]: value })).toThrow()
      }
      expect(() => read({ ...sample, [key]: 1 })).toThrow()
    }
    expect(() => read({ ...sample, rate_replay: rates })).toThrow()
    const trial = { ...signal_trials.neutral, replay }
    for (const profile of ['neutral', 'peak', 'hp100', 'other_neutral']) {
      for (const bad of [{ ...trial, rate_replay: rates }, { ...trial, replay: { ...replay, rate_replay: rates } }]) {
        expect(() => read({ ...sample, channels: wire.channels, signal_trials: { ...signal_trials, [profile]: bad } })).toThrow()
      }
    }
  })

  it('rounds up only the source blocks and keeps complete emitted blocks through the silent tail', () => {
    for (const [duration, frame_11, frame_12] of [
      [1, 12, 13], [80, 12, 13], [81, 13, 14], [2000, 38, 42], [2001, 39, 43], [5080, 81, 88], [12000, 176, 192],
    ] as const) {
      const limit = { peak_11: 0, frame_11, peak_12: 1, frame_12 }
      expect(measured(limit, duration).rows[0]?.evaluation.rate_replay).toEqual(limit)
      for (const key of ['frame_11', 'frame_12'] as const) {
        for (const value of [0, limit[key] + 1]) expect(() => measured({ ...limit, [key]: value }, duration)).toThrow()
      }
    }
    expect(() => measured(rates, 12001)).toThrow()
  })

  it('uses f32 before display rounding and identifies a block ending in added silence', async () => {
    const page = measured(rates)
    const target = document.createElement('div')
    const fetch = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const cards = target.querySelectorAll('.rate-replay .detector')
      expect(cards).toHaveLength(2)
      const group = cards[0]!.closest('details')!
      expect(group.open).toBe(false)
      group.querySelector('summary')!.click()
      expect(group.querySelectorAll('.detector')).toHaveLength(4)
      expect(cards[0]?.textContent).toContain('Menos de 0,550 a unos 2036 ms')
      expect(cards[0]?.textContent).toContain('No alcanza la referencia de 0,55')
      expect(cards[0]?.textContent).toContain('Bloque 28')
      expect(cards[0]?.textContent).toContain('Termina en el silencio añadido')
      expect(cards[1]?.textContent).toContain('0,550 a unos 2000 ms')
      expect(cards[1]?.textContent).toContain('Alcanza la referencia de 0,55')
      expect(cards[1]?.textContent).not.toContain('silencio añadido')
      expect(group.textContent).toContain('recorte original')
      expect(group.textContent).toContain('ni autoriza pedidos')
      expect(target.querySelector('audio, video, a, .outcome')).toBeNull()
      expect(fetch).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
      fetch.mockRestore()
      storage.mockRestore()
    }
    expect(target.textContent).toBe('')
  })

  it('checks the exact endpoint before rounding and skips time labels when there is no peak', async () => {
    // 800 / 12 = 66.67 and 3 * 800 / 11 = 218.18. The latter displays 218
    // but the last fraction extends beyond a 218 ms clip.
    const page = measured({ peak_11: 0.8, frame_11: 3, peak_12: 0, frame_12: 1 }, 218)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const [a, b] = target.querySelectorAll('.rate-replay .detector')
      expect(a?.textContent).toContain('a unos 218 ms')
      expect(a?.textContent).toContain('silencio añadido')
      expect(b?.textContent).toContain('Sin pico')
      expect(b?.textContent).not.toMatch(/Bloque| ms|silencio añadido/)
    } finally {
      await unmount(view)
    }
  })
})
