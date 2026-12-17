import { mount, tick, unmount } from 'svelte'
import { fromStore, writable } from 'svelte/store'
import { describe, expect, it, vi } from 'vitest'
import { assertPublicCaptures, privatePage, privateReviewDetails, simulatedOutcome } from '../src/lib/privateReview'
import PrivateTranscripts from '../src/shared/PrivateTranscripts.svelte'
import sample from './privateIncomplete.json'
import command from './privateSignalTrials.json'
import wire from './privateReviewWire.json'

const levels = { live: 1, ch0_dbfs: null, ch1_dbfs: -36 }
const entry = (cap_levels: unknown) => ({ ...sample, evaluation: { ...sample.evaluation, cap_levels } })
const read = (...items: unknown[]) => privatePage(items, 'fixture', 'rev', 0, privateReviewDetails)

describe('levels of an incomplete private interval', () => {
  it('requires the whole literal branch and preserves every earlier projection', () => {
    const { cap_levels, ...literal } = privateReviewDetails
    const { literal_probe, ...bands } = literal
    expect([literal_probe, cap_levels]).toEqual([true, true])
    expect(Object.keys(privateReviewDetails).slice(-2)).toEqual(['literal_probe', 'cap_levels'])
    for (const details of [undefined, bands, literal]) {
      const decode = (item: unknown) => privatePage([item], 'fixture', 'rev', 0, details)
      expect(decode(sample)).toEqual(read(sample))
      expect(decode(sample).rows[0]!.evaluation).not.toHaveProperty('cap_levels')
      expect(() => decode(entry(levels))).toThrow()
    }
    for (const extra of [{ cap_levels: null }, { cap_levels: false }, { cap_levels: 1 }, { cap_levels: 'true' },
      { acoustic_only: true }, { command_origin: true }, { capLevels: true }, { literal_probe: false }]) {
      const flags = { ...privateReviewDetails, ...extra } as typeof privateReviewDetails
      expect(() => privatePage([sample], 'fixture', 'rev', 0, flags)).toThrow()
    }
  })

  it('distinguishes digital zero from full scale without inferring another channel or a decision', () => {
    const original = read(sample).rows[0]!
    for (const live of [0, 1]) for (const ch0_dbfs of [null, -141, -24, 0]) for (const ch1_dbfs of [null, -141, 0]) {
      const cap_levels = { live, ch0_dbfs, ch1_dbfs }
      const row = read(entry(cap_levels)).rows[0]!
      expect(row.evaluation.cap_levels).not.toBe(cap_levels)
      expect(row).toEqual({ ...original, evaluation: { ...original.evaluation, cap_levels } })
      for (const slot of ['first', 'second', 'third'] as const) expect(simulatedOutcome(row, slot)).toBeNull()
    }
  })

  it('is independent of the readings and keeps the literal measurement rules intact', () => {
    const { evaluation, ...other } = entry(levels)
    const empty = { ...evaluation, second: null, third: null, text: null }
    for (const status of [{ status: 'pending' }, { status: 'unavailable', third_failure: 'timeout' }]) {
      const row = { ...other, duration_ms: 7000, alternative: null, check: 'pending', evaluation: { ...empty, ...status } }
      expect(read(row).rows[0]!.evaluation).toEqual(row.evaluation)
      expect(() => read({ ...row, evaluation: { ...row.evaluation, literal_probe: { label: 0, band: 0 } } })).toThrow()
    }
    const complete = { ...evaluation, literal_probe: { label: 4, band: 3 },
      replay: { primary_peak: 0.2, primary_ms: 80, probe_peak: 0.3, probe_ms: 160 },
      rate_replay: { peak_11: 0.4, frame_11: 1, peak_12: 0.3, frame_12: 2 } }
    expect(read({ ...other, evaluation: complete }).rows[0]!.evaluation).toEqual(complete)
    expect(() => read({ ...other, evaluation: { ...complete, literal_probe: { label: 0, band: 2 } } })).toThrow()
  })

  it('rejects the entire page for any malformed level, omission, alias or wrong context', () => {
    const bad: unknown[] = [null, undefined, true, {}, [1, null, -36], { ...levels, extra: 0 },
      { ...levels, live: 2 }, { ...levels, live: -1 }, { ...levels, live: null }]
    for (const key of Object.keys(levels)) {
      const missing = { ...levels }
      Reflect.deleteProperty(missing, key)
      bad.push(missing, Object.assign(Object.create(levels), missing))
      for (const value of ['0', false, true, undefined, NaN, Infinity, -0, -0.5, -142, [], {}]) {
        bad.push({ ...levels, [key]: value })
      }
      if (key !== 'live') bad.push({ ...levels, [key]: 1 })
    }
    const valid = { ...entry(levels), index: 1 }
    expect(read(command, valid).rows).toHaveLength(2)
    for (const value of bad) expect(() => read(command, { ...entry(value), index: 1 })).toThrow()
    for (const extra of [{ channels: wire.channels }, { duration_ms: 5120 }, { admitted: true },
      { signal_trials: { ...sample.signal_trials, other_neutral: sample.signal_trials.neutral } }]) {
      expect(() => read({ ...valid, ...extra })).toThrow()
    }
    for (const extra of [{ capLevels: levels }, { origin: 'direct' }, { vad_voice_ms: 200 }]) {
      expect(() => read({ ...valid, evaluation: { ...valid.evaluation, ...extra } })).toThrow()
    }
  })

  it('keeps the measurement out of commands, trials, derived metadata and public views', () => {
    const { signal_trials, ...bare } = command
    for (const [kind, origin] of [['command', 'direct'], ['command', 'secondary'], ['follow_up', 'follow_up'],
      ['recovered', 'recovered'], ['conversation', 'ambient']] as const) {
      const row = { ...bare, kind, evaluation: { ...bare.evaluation, origin },
        ...(kind === 'conversation' ? { session: 1, admitted: null } : {}) }
      expect(read(row).rows[0]?.kind).toBe(kind)
      expect(() => read({ ...row, evaluation: { ...row.evaluation, cap_levels: levels } })).toThrow()
    }
    for (const field of [{ cap_levels: levels }, { ch0_dbfs: null }, { ch1_dbfs: -141 }]) {
      const metadata = { detail: [{ nested: [field] }] }
      expect(() => assertPublicCaptures([{}, metadata])).toThrow()
      expect(() => read({ ...command, ...metadata })).toThrow()
      expect(() => read({ ...command, signal_trials: { ...signal_trials,
        neutral: { ...signal_trials.neutral, ...field } } })).toThrow()
    }
    expect(() => assertPublicCaptures([{ live: 1, text: 'cap_levels' }])).not.toThrow()
  })

  it.each([
    [0, -141, 0, '-141 dBFS', '0 dBFS'],
    [1, null, -36, 'cero digital', '-36 dBFS'],
    [1, null, null, 'cero digital', 'cero digital'],
  ] as const)('shows channel %i as active only within this private receipt', async (live, ch0_dbfs, ch1_dbfs, a, b) => {
    const pages = writable(read(entry({ live, ch0_dbfs, ch1_dbfs }), { ...sample, index: 1 }))
    const current = fromStore(pages)
    const target = document.createElement('div')
    const load = vi.fn()
    const view = mount(PrivateTranscripts, {
      target, props: { get page() { return current.current }, busy: false, load, close() {} },
    })
    try {
      const boxes = target.querySelectorAll<HTMLDetailsElement>('details.cap-levels')
      expect(boxes).toHaveLength(1)
      const box = boxes[0]!
      expect(box.open).toBe(false)
      expect(box.querySelector('dl')).toBeNull()
      const summary = box.querySelector('summary')!
      expect(summary.textContent).toContain('Nivel de todo el recorte')
      summary.click()
      await vi.waitFor(() => expect(box.querySelectorAll('dd')).toHaveLength(2))
      expect(Array.from(box.querySelectorAll('dd'), item => item.textContent)).toEqual([a, b])
      expect(Array.from(box.querySelectorAll('dt'), item => item.textContent))
        .toEqual([0, 1].map(i => 'Canal ' + i + (i === live ? ' · activo' : '')))
      expect(box.textContent).toContain('últimos 40 ms')
      expect(box.textContent).toContain('no confirma que haya voz')
      expect(box.textContent).toContain('no compara transcripciones ni cambia el canal activo')
      expect(box.textContent).not.toMatch(/Nexa|cap_levels|ch[01]_dbfs/)
      expect(box.querySelector('button, a, audio, video, form, .outcome')).toBeNull()
      summary.click()
      await vi.waitFor(() => expect(box.querySelector('dl')).toBeNull())
      pages.set(read(sample))
      await tick()
      expect(target.querySelector('.cap-levels')).toBeNull()
      expect(load).not.toHaveBeenCalled()
    } finally { await unmount(view) }
  })
})
