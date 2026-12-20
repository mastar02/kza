import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { describe, expect, it, vi } from 'vitest'
import { assertPublicCaptures, privatePage, privateReviewDetails, simulatedOutcome } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateSignalTrials.json'
import incomplete from './privateIncomplete.json'
import wire from './privateReviewWire.json'

const replay = { primary_peak: 0.4, primary_ms: 80, probe_peak: 0.9, probe_ms: 160 }
const rate_replay = { peak_11: 0.55, frame_11: 1, peak_12: 0.56, frame_12: 2 }
const response = { ...sample.evaluation, status: 'unavailable', third_failure: 'quality', replay, rate_replay }
const { signal_trials, ...base } = sample
const result = { label: 4, band: 2 }
const row = (literal_probe: unknown, duration_ms = 2000) =>
  ({ ...base, duration_ms, evaluation: { ...response, literal_probe } })
const read = (...rows: unknown[]) => privatePage(rows, 'fixture', 'revision', 0, privateReviewDetails)

describe('private whole-phrase comparison', () => {
  it('requires the explicit literal capability and leaves both earlier projections unchanged', () => {
    const { cap_levels: _, ...literal } = privateReviewDetails
    const { literal_probe, ...previous } = literal
    expect(literal_probe).toBe(true)
    expect(Object.keys(literal).slice(-2)).toEqual(['signal_bands', 'literal_probe'])
    expect(privatePage([row(result)], 'fixture', 'revision', 0, literal)).toEqual(read(row(result)))
    const old = { ...base, evaluation: response }
    for (const details of [undefined, previous]) {
      const decode = (entry: unknown) => privatePage([entry], 'fixture', 'revision', 0, details)
      expect(decode(old)).toEqual(read(old))
      expect(decode(old).rows[0]?.evaluation).not.toHaveProperty('literal_probe')
      for (const value of [result, { label: 0, band: 0 }, null]) expect(() => decode(row(value))).toThrow()
    }
    for (const bad of [{ ...privateReviewDetails, acoustic_only: true }, { literal_probe: true },
      { ...privateReviewDetails, signal_bands: false }, { ...previous, literal_probe: null }]) {
      expect(() => privatePage([old], 'fixture', 'revision', 0, bad as typeof privateReviewDetails)).toThrow()
    }
  })

  it('copies the thirteen possible pairs inside the inclusive duration range', () => {
    for (const duration of [320, 321, 6999, 7000]) {
      for (let label = 0; label <= 4; label++) {
        for (const band of label ? [1, 2, 3] : [0]) {
          const value = { label, band }
          const measured = read(row(value, duration)).rows[0]!.evaluation.literal_probe
          expect(measured).toEqual(value)
          expect(measured).not.toBe(value)
        }
      }
    }
    for (const duration of [319, 320.5, 7001]) expect(() => read(row(result, duration))).toThrow()
  })

  it('rejects the entire page on a partial, inconsistent or non-integer measurement', () => {
    const bad: unknown[] = [null, undefined, false, {}, [1, 2], { label: 0 }, { band: 0 },
      { label: 0, band: 1 }, { label: 1, band: 0 }, { label: 5, band: 1 }, { label: 1, band: 4 },
      { label: -0, band: 0 }, { label: 0, band: -0 }, { ...result, samples: 32000 }, { ...result, recipe: 'test' }]
    for (const key of ['label', 'band']) {
      for (const n of [null, undefined, true, '1', -1, NaN, Infinity, 1.1, [1], {}]) bad.push({ ...result, [key]: n })
    }
    for (const value of bad) expect(() => read(sample, { ...row(value), index: 1 })).toThrow()
  })

  it('requires valid base and rate peaks from this same completed comparison', () => {
    const { replay: _, rate_replay: __, ...bare } = response
    for (const bad of [bare, { ...bare, replay }, { ...bare, rate_replay },
      { ...response, replay: { ...replay, primary_ms: 4000 } },
      { ...response, rate_replay: { ...rate_replay, frame_12: 0 } },
      { ...sample.evaluation, replay, rate_replay }, { ...response, third_failure: 'timeout' }]) {
      expect(() => read({ ...base, evaluation: { ...bad, literal_probe: result } })).toThrow()
    }
    const complete = { ...incomplete.evaluation, replay, rate_replay, literal_probe: result }
    expect(read({ ...incomplete, evaluation: complete }).rows[0]?.evaluation).toEqual(complete)
  })

  it('rejects misplaced measurements and private metadata at any depth in public views', () => {
    for (const extra of [{ literal_probe: result }, { label: 1 }, { band: 0 }]) {
      for (const metadata of [extra, { nested: [null, { metadata: [extra] }] }]) {
        expect(() => assertPublicCaptures([{ blocks: 0 }, metadata])).toThrow()
        expect(() => read({ ...sample, ...metadata })).toThrow()
      }
      for (const wrong of [{ channels: { ...wire.channels, ...extra } },
        { evaluation: { ...response, rate_replay: { ...rate_replay, ...extra } } },
        { signal_trials: { ...signal_trials, neutral: { ...signal_trials.neutral, ...extra } } }]) {
        expect(() => read({ ...sample, ...wrong })).toThrow()
      }
    }
    expect(() => assertPublicCaptures([{ blocks: 0, transcript: 'literal_probe' }])).not.toThrow()
  })

  it('does not change hypotheses, omissions, admission or outcomes, including ambient speech', () => {
    for (const fields of [{}, { kind: 'conversation', session: 1, voice: 1, admitted: null }]) {
      const evaluation = { ...response, origin: 'kind' in fields ? 'ambient' : 'direct' }
      const old = read({ ...base, ...fields, evaluation }).rows[0]!
      const current = read({ ...base, ...fields, evaluation: { ...evaluation, literal_probe: result } }).rows[0]!
      expect(current).toEqual({ ...old, evaluation: { ...old.evaluation, literal_probe: result } })
      for (const slot of ['first', 'second', 'third'] as const) {
        expect(simulatedOutcome(current, slot)).toBe(simulatedOutcome(old, slot))
      }
    }
  })

  it('removes the result on receipt changes even with the same room, revision and index', async () => {
    const pages = writable(read(row(result)))
    const current = fromStore(pages)
    const target = document.createElement('div')
    const view = mount(PrivateTranscripts, {
      target, props: { get page() { return current.current }, busy: false, load() {}, close() {} },
    })
    try {
      const panel = target.querySelector('details.literal-probe')!
      panel.querySelector('summary')!.click()
      await vi.waitFor(() => expect(panel.textContent).toContain('Apagado del escritorio'))
      pages.set(read(row({ label: 1, band: 1 })))
      await tick()
      expect(target.contains(panel)).toBe(false)
      expect(target.querySelector('.literal-probe')).not.toBeNull()
      expect(target.querySelector('.literal-probe[open], .literal-probe p')).toBeNull()
      pages.set(read({ ...base, evaluation: response }))
      await tick()
      expect(target.querySelector('.literal-probe')).toBeNull()
    } finally {
      await unmount(view)
    }
  })

  it.each([
    [0, 0, 'El modelo se abstuvo', ''], [1, 1, 'Encendido de la luz', '0,0001'],
    [2, 2, 'Apagado de la luz', '0,01'], [3, 3, 'Encendido del escritorio', '0,1'],
    [4, 1, 'Apagado del escritorio', '0,0001'],
  ] as const)('shows only a measured result for class %i in a closed, passive panel', async (label, band, name, floor) => {
    const page = read(row({ label, band }), { ...base, index: 1, evaluation: response })
    const target = document.createElement('div')
    const fetch = vi.spyOn(globalThis, 'fetch').mockRejectedValue(new Error('Unexpected request'))
    const storage = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {})
    const view = mount(PrivateTranscripts, { target, props: { page, busy: false, load() {}, close() {} } })
    try {
      const panels = target.querySelectorAll<HTMLDetailsElement>('details.literal-probe')
      expect(panels).toHaveLength(1)
      const panel = panels[0]!
      expect(panel.open).toBe(false)
      const summary = panel.querySelector('summary')!
      expect(summary.textContent).toContain('Frase completa')
      expect(panel.querySelector('p')).toBeNull()
      summary.click()
      expect(panel.open).toBe(true)
      await vi.waitFor(() => expect(panel.textContent).toContain(name))
      if (floor) expect(panel.textContent).toContain('desde ' + floor)
      else expect(panel.textContent).not.toMatch(/0,|desde/)
      expect(panel.textContent).toContain('ni autoriza pedidos')
      expect(panel.textContent).not.toMatch(/literal_probe|label|band\b|WN10|%|Prueba sintética/)
      expect(panel.querySelector('audio, video, a, button, .outcome')).toBeNull()
      summary.click()
      await vi.waitFor(() => expect(panel.querySelector('p')).toBeNull())
      expect(fetch).not.toHaveBeenCalled()
      expect(storage).not.toHaveBeenCalled()
    } finally {
      await unmount(view)
      fetch.mockRestore()
      storage.mockRestore()
    }
    expect(target.textContent).toBe('')
  })
})
